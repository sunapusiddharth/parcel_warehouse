use opencv::{
    core::{Mat, Scalar, CV_8UC3},
    imgproc,
};
use regex::Regex;
use std::collections::HashMap;
use tracing::debug;

#[derive(Debug, Clone, PartialEq)]
pub enum ServiceLevel {
    Express,
    Economy,
    SameDay,
}

#[derive(Debug, Clone)]
pub struct ServiceLevelResult {
    pub service_level: ServiceLevel,
    pub confidence: f32,
    pub source: String, // "barcode", "label_text", "label_color", "fallback"
}

pub struct ServiceLevelClassifier {
    // DHL barcode patterns
    express_patterns: Vec<Regex>,
    same_day_patterns: Vec<Regex>,
    economy_patterns: Vec<Regex>,

    // Label text patterns
    express_text_patterns: Vec<Regex>,
    same_day_text_patterns: Vec<Regex>,

    // Color detection thresholds (BGR values)
    express_color_ranges: Vec<(Scalar, Scalar)>, // (lower, upper) in BGR
}

impl ServiceLevelClassifier {
    pub fn new() -> Self {
        Self {
            // DHL Express tracking numbers: typically start with specific prefixes
            express_patterns: vec![
                Regex::new(r"^DHL[0-9]{10,}$").unwrap(), // Standard DHL Express
                Regex::new(r"^JJD[0-9]{10,}$").unwrap(), // DHL eCommerce
                Regex::new(r"^[0-9]{10,}$").unwrap(),    // Numeric-only (some regions)
            ],

            // Same-Day patterns (hypothetical - adjust for your carrier)
            same_day_patterns: vec![
                Regex::new(r"^SD[0-9]{8,}$").unwrap(),
                Regex::new(r"^SAME[0-9]{6,}$").unwrap(),
            ],

            // Economy patterns
            economy_patterns: vec![
                Regex::new(r"^ECO[0-9]{8,}$").unwrap(),
                Regex::new(r"^ECON[0-9]{6,}$").unwrap(),
            ],

            // Label text indicators
            express_text_patterns: vec![
                Regex::new(r"(?i)express").unwrap(),
                Regex::new(r"(?i)guaranteed").unwrap(),
                Regex::new(r"(?i)next flight").unwrap(),
                Regex::new(r"(?i)10:30").unwrap(), // DHL Express 10:30 service
                Regex::new(r"(?i)12:00").unwrap(), // DHL Express 12:00 service
            ],

            same_day_text_patterns: vec![
                Regex::new(r"(?i)same.?day").unwrap(),
                Regex::new(r"(?i)today").unwrap(),
            ],

            // Express labels are often red or yellow
            // BGR ranges for red: (0, 0, 100) to (100, 100, 255)
            // BGR ranges for yellow: (0, 100, 100) to (100, 255, 255)
            express_color_ranges: vec![
                (
                    Scalar::new(0.0, 0.0, 100.0, 0.0),
                    Scalar::new(100.0, 100.0, 255.0, 0.0),
                ), // Red
                (
                    Scalar::new(0.0, 100.0, 100.0, 0.0),
                    Scalar::new(100.0, 255.0, 255.0, 0.0),
                ), // Yellow
            ],
        }
    }

    /// Detect service level from barcode
    pub fn detect_from_barcode(&self, barcode: &str) -> Option<ServiceLevelResult> {
        // Check Same-Day patterns first (most specific)
        for pattern in &self.same_day_patterns {
            if pattern.is_match(barcode) {
                return Some(ServiceLevelResult {
                    service_level: ServiceLevel::SameDay,
                    confidence: 0.95,
                    source: "barcode".to_string(),
                });
            }
        }

        // Check Express patterns
        for pattern in &self.express_patterns {
            if pattern.is_match(barcode) {
                return Some(ServiceLevelResult {
                    service_level: ServiceLevel::Express,
                    confidence: 0.9,
                    source: "barcode".to_string(),
                });
            }
        }

        // Check Economy patterns
        for pattern in &self.economy_patterns {
            if pattern.is_match(barcode) {
                return Some(ServiceLevelResult {
                    service_level: ServiceLevel::Economy,
                    confidence: 0.85,
                    source: "barcode".to_string(),
                });
            }
        }

        None
    }

    /// Detect service level from label text (OCR would go here)
    pub fn detect_from_label_text(&self, label_text: &str) -> Option<ServiceLevelResult> {
        let text_lower = label_text.to_lowercase();

        // Same-Day detection
        for pattern in &self.same_day_text_patterns {
            if pattern.is_match(&text_lower) {
                return Some(ServiceLevelResult {
                    service_level: ServiceLevel::SameDay,
                    confidence: 0.8,
                    source: "label_text".to_string(),
                });
            }
        }

        // Express detection
        for pattern in &self.express_text_patterns {
            if pattern.is_match(&text_lower) {
                return Some(ServiceLevelResult {
                    service_level: ServiceLevel::Express,
                    confidence: 0.75,
                    source: "label_text".to_string(),
                });
            }
        }

        None
    }

    /// Detect service level from label color (red/yellow = express)
    pub fn detect_from_label_color(
        &self,
        frame: &Mat,
        label_roi: Option<opencv::core::Rect>,
    ) -> Option<ServiceLevelResult> {
        let mut roi_mat = Mat::default();

        // Extract label region (assume center 30% of image if no ROI provided)
        let rect = if let Some(r) = label_roi {
            r
        } else {
            opencv::core::Rect::new(
                (frame.cols() / 3) as i32,
                (frame.rows() / 3) as i32,
                (frame.cols() / 3) as i32,
                (frame.rows() / 3) as i32,
            )
        };

        if let Ok(roi) = frame.roi(rect) {
            roi.copy_to(&mut roi_mat)?;
        } else {
            return None;
        }

        // Convert to HSV for better color detection (optional, we'll use BGR for simplicity)
        let mut mask = Mat::default();
        let mut total_express_pixels = 0;

        // Check each express color range
        for (lower, upper) in &self.express_color_ranges {
            let mut range_mask = Mat::default();
            opencv::core::in_range(&roi_mat, *lower, *upper, &mut range_mask)?;

            // Count non-zero pixels
            let express_pixels = opencv::core::count_non_zero(&range_mask)?;
            total_express_pixels += express_pixels;
        }

        // Calculate percentage of express-colored pixels
        let total_pixels = (roi_mat.rows() * roi_mat.cols()) as i32;
        if total_pixels > 0 {
            let express_ratio = total_express_pixels as f32 / total_pixels as f32;

            if express_ratio > 0.1 {
                // At least 10% of label is express color
                let confidence = (express_ratio * 0.7 + 0.3).min(0.8); // Max 80% confidence from color
                return Some(ServiceLevelResult {
                    service_level: ServiceLevel::Express,
                    confidence,
                    source: "label_color".to_string(),
                });
            }
        }

        None
    }

    /// Classify service level from all available sources
    pub fn classify_service_level(
        &self,
        barcode: Option<&str>,
        label_text: Option<&str>,
        frames: &HashMap<String, Mat>,
    ) -> ServiceLevelResult {
        let mut best_result = ServiceLevelResult {
            service_level: ServiceLevel::Economy, // Default fallback
            confidence: 0.0,
            source: "fallback".to_string(),
        };

        // 1. Try barcode first (highest confidence)
        if let Some(bc) = barcode {
            if let Some(result) = self.detect_from_barcode(bc) {
                if result.confidence > best_result.confidence {
                    best_result = result;
                }
            }
        }

        // 2. Try label text
        if let Some(text) = label_text {
            if let Some(result) = self.detect_from_label_text(text) {
                if result.confidence > best_result.confidence {
                    best_result = result;
                }
            }
        }

        // 3. Try label color (use best frame)
        for (_camera_id, frame) in frames {
            if let Some(result) = self.detect_from_label_color(frame, None) {
                if result.confidence > best_result.confidence {
                    best_result = result;
                }
            }
        }

        // If no confident detection, default to Economy
        if best_result.confidence < 0.5 {
            best_result.service_level = ServiceLevel::Economy;
            best_result.confidence = 0.5;
            best_result.source = "default".to_string();
        }

        debug!(
            "Service level detected: {:?} (confidence: {:.2}, source: {})",
            best_result.service_level, best_result.confidence, best_result.source
        );

        best_result
    }
}

use opencv::{
    core::{Mat, CV_8UC1},
    imgproc,
};
use std::collections::HashMap;
use tracing::debug;

#[derive(Debug, Clone, PartialEq)]
pub enum ParcelType {
    Box,
    Envelope,
    Polybag,
    Irregular,
}

#[derive(Debug, Clone)]
pub struct ParcelTypeResult {
    pub parcel_type: ParcelType,
    pub confidence: f32,
}

pub struct ParcelTypeClassifier {
    // Thresholds for shape-based classification
    min_envelope_aspect_ratio: f32, // envelopes are long and thin
    max_box_aspect_ratio: f32,      // boxes are more square
    min_irregular_area_ratio: f32,  // irregular items have complex contours
}

impl ParcelTypeClassifier {
    pub fn new() -> Self {
        Self {
            min_envelope_aspect_ratio: 2.0, // envelopes are at least 2:1
            max_box_aspect_ratio: 1.8,      // boxes are less than 1.8:1
            min_irregular_area_ratio: 0.7,  // irregular items have low area/perimeter ratio
        }
    }

    /// Segment parcel and extract shape features
    fn extract_shape_features(&self, frame: &Mat) -> anyhow::Result<Option<ShapeFeatures>> {
        let mut gray = Mat::default();
        let mut blurred = Mat::default();
        let mut thresh = Mat::default();

        // Convert to grayscale
        if frame.channels()? == 3 {
            imgproc::cvt_color(frame, &mut gray, imgproc::COLOR_BGR2GRAY, 0)?;
        } else {
            gray = frame.clone();
        }

        // Apply Gaussian blur
        imgproc::gaussian_blur(
            &gray,
            &mut blurred,
            opencv::core::Size::new(15, 15),
            0.0,
            0.0,
            opencv::core::BORDER_DEFAULT,
        )?;

        // Apply adaptive threshold
        imgproc::adaptive_threshold(
            &blurred,
            &mut thresh,
            255.0,
            imgproc::ADAPTIVE_THRESH_GAUSSIAN_C,
            imgproc::THRESH_BINARY_INV,
            11,
            2.0,
        )?;

        // Find contours
        let mut contours = opencv::types::VectorOfVectorOfPoint::new();
        let mut hierarchy = Mat::default();
        opencv::imgproc::find_contours(
            &thresh,
            &mut contours,
            &mut hierarchy,
            imgproc::RETR_EXTERNAL,
            imgproc::CHAIN_APPROX_SIMPLE,
            opencv::core::Point::new(0, 0),
        )?;

        if contours.is_empty() {
            return Ok(None);
        }

        // Find the largest contour
        let mut largest_contour = None;
        let mut max_area = 0f64;

        for contour in contours.iter() {
            let area = opencv::imgproc::contour_area(&contour, false)?;
            if area > max_area && area > 1000.0 {
                max_area = area;
                largest_contour = Some(contour);
            }
        }

        if let Some(contour) = largest_contour {
            // Calculate bounding rectangle
            let bounding_rect = opencv::imgproc::bounding_rect(&contour)?;

            // Calculate aspect ratio (width/height)
            let aspect_ratio = if bounding_rect.height > 0 {
                bounding_rect.width as f32 / bounding_rect.height as f32
            } else {
                1.0
            };

            // Calculate area/perimeter ratio (lower = more irregular)
            let perimeter = opencv::imgproc::arc_length(&contour, true)?;
            let area_perimeter_ratio = if perimeter > 0.0 {
                max_area as f32 / (perimeter * perimeter)
            } else {
                0.0
            };

            // Calculate solidity (area / convex hull area)
            let mut hull = opencv::types::VectorOfPoint::new();
            opencv::imgproc::convex_hull(&contour, &mut hull, false, true)?;
            let hull_area = opencv::imgproc::contour_area(&hull, false)?;
            let solidity = if hull_area > 0.0 {
                max_area as f32 / hull_area as f32
            } else {
                1.0
            };

            Ok(Some(ShapeFeatures {
                bounding_width: bounding_rect.width as f32,
                bounding_height: bounding_rect.height as f32,
                aspect_ratio,
                area: max_area as f32,
                area_perimeter_ratio,
                solidity,
            }))
        } else {
            Ok(None)
        }
    }

    /// Classify parcel type based on shape features
    fn classify_from_features(&self, features: &ShapeFeatures) -> ParcelTypeResult {
        // Rule 1: Very high aspect ratio = envelope
        if features.aspect_ratio >= self.min_envelope_aspect_ratio {
            return ParcelTypeResult {
                parcel_type: ParcelType::Envelope,
                confidence: 0.9,
            };
        }

        // Rule 2: Low solidity or low area/perimeter ratio = irregular
        if features.solidity < 0.8 || features.area_perimeter_ratio < self.min_irregular_area_ratio
        {
            return ParcelTypeResult {
                parcel_type: ParcelType::Irregular,
                confidence: 0.85,
            };
        }

        // Rule 3: Medium aspect ratio and high solidity = box
        if features.aspect_ratio <= self.max_box_aspect_ratio {
            return ParcelTypeResult {
                parcel_type: ParcelType::Box,
                confidence: 0.8,
            };
        }

        // Rule 4: Everything else = polybag (flexible, medium aspect ratio)
        ParcelTypeResult {
            parcel_type: ParcelType::Polybag,
            confidence: 0.75,
        }
    }

    /// Classify parcel type from a single frame
    pub fn classify_frame(&self, frame: &Mat) -> Option<ParcelTypeResult> {
        match self.extract_shape_features(frame) {
            Ok(Some(features)) => {
                debug!("Shape features: aspect_ratio={:.2}, solidity={:.2}, area_perimeter_ratio={:.2}", 
                       features.aspect_ratio, features.solidity, features.area_perimeter_ratio);
                Some(self.classify_from_features(&features))
            }
            Ok(None) => {
                debug!("No parcel detected for type classification");
                None
            }
            Err(e) => {
                debug!("Error extracting shape features: {}", e);
                None
            }
        }
    }

    /// Classify from multiple frames (use best confidence)
    pub fn classify_frames(&self, frames: &HashMap<String, Mat>) -> ParcelTypeResult {
        let mut best_result = ParcelTypeResult {
            parcel_type: ParcelType::Box, // Default
            confidence: 0.0,
        };

        for (_camera_id, frame) in frames {
            if let Some(result) = self.classify_frame(frame) {
                if result.confidence > best_result.confidence {
                    best_result = result;
                }
            }
        }

        // If no confident classification, default to Box
        if best_result.confidence < 0.5 {
            best_result.parcel_type = ParcelType::Box;
            best_result.confidence = 0.5;
        }

        best_result
    }
}

#[derive(Debug)]
struct ShapeFeatures {
    bounding_width: f32,
    bounding_height: f32,
    aspect_ratio: f32,
    area: f32,
    area_perimeter_ratio: f32,
    solidity: f32,
}

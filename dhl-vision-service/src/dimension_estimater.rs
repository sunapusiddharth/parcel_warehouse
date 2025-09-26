use nalgebra::Vector3;
use opencv::{
    core::{Mat, Point, Rect, Scalar, CV_8UC1},
    imgproc,
    prelude::*,
};
use std::collections::HashMap;
use tracing::debug;

#[derive(Debug, Clone)]
pub struct DimensionResult {
    /// Dimensions in centimeters [length, width, height]
    pub dimensions_cm: Vector3<f32>,
    pub confidence: f32,
}

pub struct DimensionEstimator {
    /// Calibration: pixels per centimeter (horizontal and vertical)
    pixels_per_cm_x: f32,
    pixels_per_cm_y: f32,
    /// Reference object size in cm (for calibration)
    reference_width_cm: f32,
    reference_height_cm: f32,
}

impl DimensionEstimator {
    pub fn new(
        pixels_per_cm_x: f32,
        pixels_per_cm_y: f32,
        reference_width_cm: f32,
        reference_height_cm: f32,
    ) -> Self {
        Self {
            pixels_per_cm_x,
            pixels_per_cm_y,
            reference_width_cm,
            reference_height_cm,
        }
    }

    /// Create estimator with default calibration (you'll tune this in real facility)
    pub fn default() -> Self {
        // These values depend on your camera setup, distance, and resolution
        // Example: 1920x1080 camera, 100cm from belt, 50cm field of view
        Self::new(8.5, 8.5, 10.0, 10.0) // 8.5 pixels per cm
    }

    /// Segment parcel from background using simple thresholding
    /// Returns bounding rectangle of the largest contour
    fn segment_parcel(&self, frame: &Mat) -> anyhow::Result<Option<Rect>> {
        let mut gray = Mat::default();
        let mut blurred = Mat::default();
        let mut thresh = Mat::default();

        // Convert to grayscale
        if frame.channels()? == 3 {
            imgproc::cvt_color(frame, &mut gray, imgproc::COLOR_BGR2GRAY, 0)?;
        } else {
            gray = frame.clone();
        }

        // Apply Gaussian blur to reduce noise
        imgproc::gaussian_blur(
            &gray,
            &mut blurred,
            Size::new(15, 15),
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
            Point::new(0, 0),
        )?;

        if contours.is_empty() {
            return Ok(None);
        }

        // Find the largest contour (assume it's the parcel)
        let mut largest_contour = None;
        let mut max_area = 0f64;

        for contour in contours.iter() {
            let area = opencv::imgproc::contour_area(&contour, false)?;
            if area > max_area && area > 1000.0 {
                // Minimum area threshold
                max_area = area;
                largest_contour = Some(contour);
            }
        }

        if let Some(contour) = largest_contour {
            let bounding_rect = opencv::imgproc::bounding_rect(&contour)?;
            // Filter out very small or very large rectangles
            if bounding_rect.width > 50 && bounding_rect.height > 50 {
                Ok(Some(bounding_rect))
            } else {
                Ok(None)
            }
        } else {
            Ok(None)
        }
    }

    /// Estimate dimensions from a single frame
    pub fn estimate_from_frame(&self, frame: &Mat) -> Option<DimensionResult> {
        match self.segment_parcel(frame) {
            Ok(Some(bounding_rect)) => {
                // Convert pixel dimensions to cm
                let width_cm = bounding_rect.width as f32 / self.pixels_per_cm_x;
                let height_cm = bounding_rect.height as f32 / self.pixels_per_cm_y;

                // Estimate depth (Z dimension) using heuristic:
                // For boxes, depth is often 60-80% of the smaller of width/height
                let min_xy = width_cm.min(height_cm);
                let depth_cm = min_xy * 0.7; // 70% heuristic

                // Order as [length, width, height] - assuming length is largest
                let mut dims = [width_cm, depth_cm, height_cm];
                dims.sort_by(|a, b| b.partial_cmp(a).unwrap()); // descending order

                let dimensions_cm = Vector3::new(dims[0], dims[1], dims[2]);

                debug!(
                    "Estimated dimensions: {:.1}x{:.1}x{:.1} cm",
                    dimensions_cm.x, dimensions_cm.y, dimensions_cm.z
                );

                Some(DimensionResult {
                    dimensions_cm,
                    confidence: 0.8, // Medium confidence for 2D estimation
                })
            }
            Ok(None) => {
                debug!("No parcel detected in frame");
                None
            }
            Err(e) => {
                debug!("Error segmenting parcel: {}", e);
                None
            }
        }
    }

    /// Estimate dimensions from multiple frames (use best result)
    pub fn estimate_from_frames(&self, frames: &HashMap<String, Mat>) -> Option<DimensionResult> {
        let mut best_result = None;
        let mut best_area = 0f32;

        // Try all frames and pick the one with largest detected area (likely best angle)
        for (_camera_id, frame) in frames {
            if let Some(result) = self.estimate_from_frame(frame) {
                let area = result.dimensions_cm.x * result.dimensions_cm.y;
                if area > best_area {
                    best_area = area;
                    best_result = Some(result);
                }
            }
        }

        best_result
    }

    /// Calibrate using a reference object of known size
    /// This would be called during setup with a calibration image
    pub fn calibrate_from_reference(&mut self, reference_width_px: f32, reference_height_px: f32) {
        self.pixels_per_cm_x = reference_width_px / self.reference_width_cm;
        self.pixels_per_cm_y = reference_height_px / self.reference_height_cm;
        debug!(
            "Calibrated: {} px/cm X, {} px/cm Y",
            self.pixels_per_cm_x, self.pixels_per_cm_y
        );
    }

    pub fn create_calibration_image(&self, width_px: i32, height_px: i32) -> anyhow::Result<Mat> {
        let mut img = Mat::new_rows_cols_with_default(
            height_px,
            width_px,
            opencv::core::CV_8UC3,
            Scalar::new(255.0, 255.0, 255.0, 0.0), // White background
        )?;

        // Draw a reference square (10cm x 10cm)
        let ref_size_px_x = (self.reference_width_cm * self.pixels_per_cm_x) as i32;
        let ref_size_px_y = (self.reference_height_cm * self.pixels_per_cm_y) as i32;

        let top_left = Point::new(50, 50);
        let bottom_right = Point::new(50 + ref_size_px_x, 50 + ref_size_px_y);

        opencv::imgproc::rectangle(
            &mut img,
            top_left,
            bottom_right,
            Scalar::new(0.0, 0.0, 255.0, 0.0), // Red
            2,
            opencv::imgproc::LINE_8,
            0,
        )?;

        Ok(img)
    }
}

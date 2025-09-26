use bardecoder::{BarcodeFormat, Decoder as BarDecoder};
use image::{ImageBuffer, Luma, Rgb};
use opencv::{
    core::{Mat, CV_8UC1, CV_8UC3},
    imgproc,
};
use std::collections::HashMap;
use tracing::debug;

#[derive(Debug, Clone)]
pub struct BarcodeResult {
    pub text: String,
    pub format: BarcodeFormat,
    pub confidence: f32,
    pub source_camera: String,
}

pub struct BarcodeDecoder {
    bardecoder: BarDecoder,
    // zbar_decoder: Option<zbar::Scanner>, // We'll add this as fallback later
}

impl BarcodeDecoder {
    pub fn new() -> Self {
        Self {
            bardecoder: BarDecoder::default(),
        }
    }

    /// Convert OpenCV Mat to image::RgbImage
    fn mat_to_rgb_image(mat: &Mat) -> anyhow::Result<ImageBuffer<Rgb<u8>, Vec<u8>>> {
        let mut rgb_mat = Mat::default();

        // Ensure RGB format
        if mat.channels()? == 1 {
            // Grayscale to RGB
            imgproc::cvt_color(mat, &mut rgb_mat, imgproc::COLOR_GRAY2RGB, 0)?;
        } else if mat.channels()? == 3 {
            // BGR to RGB (OpenCV uses BGR by default)
            imgproc::cvt_color(mat, &mut rgb_mat, imgproc::COLOR_BGR2RGB, 0)?;
        } else {
            return Err(anyhow::anyhow!(
                "Unsupported channel count: {}",
                mat.channels()?
            ));
        }

        let width = rgb_mat.cols() as u32;
        let height = rgb_mat.rows() as u32;
        let data = rgb_mat.data_bytes()?.to_vec();

        Ok(ImageBuffer::from_raw(width, height, data)
            .ok_or_else(|| anyhow::anyhow!("Failed to create RGB image"))?)
    }

    /// Convert OpenCV Mat to grayscale image::GrayImage
    fn mat_to_gray_image(mat: &Mat) -> anyhow::Result<ImageBuffer<Luma<u8>, Vec<u8>>> {
        let mut gray_mat = Mat::default();

        if mat.channels()? == 3 {
            imgproc::cvt_color(mat, &mut gray_mat, imgproc::COLOR_BGR2GRAY, 0)?;
        } else if mat.channels()? == 1 {
            gray_mat = mat.clone();
        } else {
            return Err(anyhow::anyhow!(
                "Unsupported channel count: {}",
                mat.channels()?
            ));
        }

        let width = gray_mat.cols() as u32;
        let height = gray_mat.rows() as u32;
        let data = gray_mat.data_bytes()?.to_vec();

        Ok(ImageBuffer::from_raw(width, height, data)
            .ok_or_else(|| anyhow::anyhow!("Failed to create grayscale image"))?)
    }

    /// Decode barcodes from a single frame
    pub fn decode_from_frame(&self, frame: &Mat, camera_id: &str) -> Vec<BarcodeResult> {
        let mut results = Vec::new();

        // Strategy 1: Decode from RGB image (for QR codes, DataMatrix)
        if let Ok(rgb_image) = Self::mat_to_rgb_image(frame) {
            if let Ok(bar_results) = self.bardecoder.decode(&rgb_image) {
                for result in bar_results {
                    results.push(BarcodeResult {
                        text: result.text,
                        format: result.format,
                        confidence: 0.9, // bardecoder doesn't provide confidence, so we estimate
                        source_camera: camera_id.to_string(),
                    });
                }
            }
        }

        // Strategy 2: Decode from grayscale image (for 1D barcodes like Code128)
        if let Ok(gray_image) = Self::mat_to_gray_image(frame) {
            if let Ok(bar_results) = self.bardecoder.decode(&gray_image) {
                for result in bar_results {
                    // Avoid duplicates
                    if !results.iter().any(|r| r.text == result.text) {
                        results.push(BarcodeResult {
                            text: result.text,
                            format: result.format,
                            confidence: 0.85,
                            source_camera: camera_id.to_string(),
                        });
                    }
                }
            }
        }

        debug!("Found {} barcodes from camera {}", results.len(), camera_id);
        results
    }

    /// Decode barcodes from multiple synchronized frames
    /// Returns the best result across all cameras
    pub fn decode_from_frames(&self, frames: &HashMap<String, Mat>) -> Option<BarcodeResult> {
        let mut all_results = Vec::new();

        // Decode from all cameras
        for (camera_id, frame) in frames {
            let results = self.decode_from_frame(frame, camera_id);
            all_results.extend(results);
        }

        if all_results.is_empty() {
            return None;
        }

        // Select the best result (highest confidence, or longest text as fallback)
        let best = all_results.into_iter().max_by(|a, b| {
            a.confidence
                .partial_cmp(&b.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.text.len().cmp(&b.text.len()))
        });

        best
    }

    /// Fallback decoder using ZBar (if bardecoder fails)
    #[allow(dead_code)]
    pub fn decode_with_zbar(&self, frame: &Mat) -> Option<String> {
        // This is a placeholder - we'll implement if needed
        // ZBar requires more setup and is C-based
        None
    }
}

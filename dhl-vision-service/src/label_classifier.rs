use image::{ImageBuffer, Rgb};
use opencv::{
    core::{Mat, Rect, CV_8UC3},
    imgproc,
};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use tracing::debug;
use tract_onnx::prelude::*;

#[derive(Debug, Clone)]
pub struct LabelClassificationResult {
    pub label_quality: LabelQuality,
    pub is_fragile: bool,
    pub is_hazardous: bool,
    pub destination_code: String,
    pub confidence: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LabelQuality {
    Clear,
    Blurry,
    Torn,
    Missing,
}

pub struct LabelClassifier {
    model: Option<Arc<dyn TypedModel>>,
    input_shape: (usize, usize), // (height, width)
    confidence_threshold: f32,
}

impl LabelClassifier {
    pub fn new(model_path: &Path, confidence_threshold: f32) -> anyhow::Result<Self> {
        let model = if model_path.exists() {
            debug!("Loading ONNX model from: {:?}", model_path);
            let model = tract_onnx::onnx()
                .model_for_path(model_path)?
                .into_optimized()?
                .into_runnable()?;
            Some(Arc::new(model))
        } else {
            debug!("Model not found at {:?}, using mock classifier", model_path);
            None
        };

        // MobileNetV2 typical input size
        let input_shape = (224, 224);

        Ok(Self {
            model,
            input_shape,
            confidence_threshold,
        })
    }

    /// Convert OpenCV Mat to image::RgbImage and resize
    fn mat_to_resized_rgb_image(
        &self,
        mat: &Mat,
        roi: Option<Rect>,
    ) -> anyhow::Result<ImageBuffer<Rgb<u8>, Vec<u8>>> {
        let mut cropped_mat = Mat::default();

        // Crop to region of interest if provided
        if let Some(rect) = roi {
            let rect = Rect::new(
                rect.x.max(0),
                rect.y.max(0),
                rect.width.min(mat.cols() - rect.x.max(0)),
                rect.height.min(mat.rows() - rect.y.max(0)),
            );
            mat.roi(rect)?.copy_to(&mut cropped_mat)?;
        } else {
            cropped_mat = mat.clone();
        }

        // Convert to RGB
        let mut rgb_mat = Mat::default();
        if cropped_mat.channels()? == 3 {
            imgproc::cvt_color(&cropped_mat, &mut rgb_mat, imgproc::COLOR_BGR2RGB, 0)?;
        } else if cropped_mat.channels()? == 1 {
            imgproc::cvt_color(&cropped_mat, &mut rgb_mat, imgproc::COLOR_GRAY2RGB, 0)?;
        } else {
            return Err(anyhow::anyhow!("Unsupported channel count"));
        }

        // Resize to model input size
        let mut resized_mat = Mat::default();
        let (target_h, target_w) = self.input_shape;
        imgproc::resize(
            &rgb_mat,
            &mut resized_mat,
            opencv::core::Size::new(target_w as i32, target_h as i32),
            0.0,
            0.0,
            imgproc::INTER_LINEAR,
        )?;

        // Convert to image::RgbImage
        let width = resized_mat.cols() as u32;
        let height = resized_mat.rows() as u32;
        let data = resized_mat.data_bytes()?.to_vec();

        Ok(ImageBuffer::from_raw(width, height, data)
            .ok_or_else(|| anyhow::anyhow!("Failed to create RGB image"))?)
    }

    /// Mock classification (when no model is available)
    fn mock_classify(&self, _frame: &Mat, _camera_id: &str) -> LabelClassificationResult {
        // In real system, you'd use simple heuristics:
        // - Check label region for blur (Laplacian variance)
        // - Look for fragile symbols (template matching)

        LabelClassificationResult {
            label_quality: LabelQuality::Clear,
            is_fragile: true, // Mock fragile detection
            is_hazardous: false,
            destination_code: "DE-BER-10115".to_string(),
            confidence: 0.95,
        }
    }

    /// Run inference on a single frame
    pub fn classify_frame(&self, frame: &Mat, camera_id: &str) -> LabelClassificationResult {
        if let Some(ref model) = self.model {
            // For now, assume label is in the center 50% of the image
            let label_roi = Rect::new(
                (frame.cols() / 4) as i32,
                (frame.rows() / 4) as i32,
                (frame.cols() / 2) as i32,
                (frame.rows() / 2) as i32,
            );

            match self.mat_to_resized_rgb_image(frame, Some(label_roi)) {
                Ok(rgb_image) => match self.run_inference(&rgb_image) {
                    Ok(result) => return result,
                    Err(e) => debug!("Inference failed for camera {}: {}", camera_id, e),
                },
                Err(e) => debug!("Image conversion failed for camera {}: {}", camera_id, e),
            }
        }

        // Fallback to mock
        self.mock_classify(frame, camera_id)
    }

    /// Run ONNX model inference
    fn run_inference(
        &self,
        image: &ImageBuffer<Rgb<u8>, Vec<u8>>,
    ) -> anyhow::Result<LabelClassificationResult> {
        if self.model.is_none() {
            return Ok(self.mock_classify(&Mat::default(), "mock"));
        }

        let model = self.model.as_ref().unwrap();

        // Convert image to tensor (HWC -> CHW, normalize to [0,1])
        let (height, width) = self.input_shape;
        let mut input_data = vec![0.0f32; height * width * 3];

        for (i, pixel) in image.pixels().enumerate() {
            let base_idx = i * 3;
            input_data[base_idx] = pixel[0] as f32 / 255.0; // R
            input_data[base_idx + 1] = pixel[1] as f32 / 255.0; // G
            input_data[base_idx + 2] = pixel[2] as f32 / 255.0; // B
        }

        // Reshape to NCHW format (1, 3, H, W)
        let input_tensor =
            tract_ndarray::Array4::from_shape_vec((1, 3, height, width), input_data)?.into();

        // Run inference
        let result = model.run(tvec!(input_tensor))?;
        let output: &TypedFact = model.output_fact(0)?;
        let output_shape = output.shape.to_vec();

        debug!("Model output shape: {:?}", output_shape);

        // Parse output based on your model architecture
        // Assuming output format: [label_quality_probs, fragile_prob, hazardous_prob, destination_embedding]
        // For simplicity, we'll assume a classification model with known outputs

        let label_quality = self.parse_label_quality(&result[0])?;
        let (is_fragile, fragile_conf) = self.parse_binary_class(&result[0], 4)?; // index 4 = fragile
        let (is_hazardous, hazardous_conf) = self.parse_binary_class(&result[0], 5)?; // index 5 = hazardous

        let confidence = fragile_conf.max(hazardous_conf);

        Ok(LabelClassificationResult {
            label_quality,
            is_fragile,
            is_hazardous,
            destination_code: "DE-BER-10115".to_string(), // Would extract from OCR in real system
            confidence,
        })
    }

    /// Parse label quality from model output
    fn parse_label_quality(&self, output: &Tensor) -> anyhow::Result<LabelQuality> {
        // Assuming first 4 values are label quality probabilities
        // [clear, blurry, torn, missing]
        let &[f32] = output.as_slice::<f32>()?;

        if data.len() < 4 {
            return Ok(LabelQuality::Clear);
        }

        let max_idx = (0..4)
            .max_by(|&i, &j| data[i].partial_cmp(&data[j]).unwrap())
            .unwrap_or(0);

        match max_idx {
            0 => Ok(LabelQuality::Clear),
            1 => Ok(LabelQuality::Blurry),
            2 => Ok(LabelQuality::Torn),
            3 => Ok(LabelQuality::Missing),
            _ => Ok(LabelQuality::Clear),
        }
    }

    /// Parse binary classification (fragile/hazardous)
    fn parse_binary_class(&self, output: &Tensor, index: usize) -> anyhow::Result<(bool, f32)> {
        let &[f32] = output.as_slice::<f32>()?;

        if data.len() <= index {
            return Ok((false, 0.0));
        }

        let prob = data[index].clamp(0.0, 1.0);
        let is_positive = prob >= self.confidence_threshold;

        Ok((is_positive, prob))
    }

    /// Classify from multiple frames (use best confidence)
    pub fn classify_frames(&self, frames: &HashMap<String, Mat>) -> LabelClassificationResult {
        let mut best_result = self.mock_classify(&Mat::default(), "default");
        let mut best_confidence = 0.0;

        for (camera_id, frame) in frames {
            let result = self.classify_frame(frame, camera_id);
            if result.confidence > best_confidence {
                best_confidence = result.confidence;
                best_result = result;
            }
        }

        best_result
    }
}

use core_affinity;
use logistics_v1::parcel_scan_event::ParcelType;
use logistics_v1::LabelQuality;
use opencv::core::Mat;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio::sync::Mutex;
use tracing::info;

use crate::{
    barcode_decoder::{BarcodeDecoder, BarcodeResult},
    camera_ingest::AsyncCameraIngest,
    config::AppConfig,
    dimension_estimator::{DimensionEstimator, DimensionResult},
    label_classifier::{LabelClassificationResult, LabelClassifier, LabelQuality},
    parcel_type_classifier::{ParcelType, ParcelTypeClassifier},
    scale_reader::AsyncScaleReader,
    service_level_classifier::{ServiceLevel, ServiceLevelClassifier},
    trigger_manager::AsyncTriggerManager,
};

pub struct VisionPipeline {
    config: Arc<AppConfig>,
    camera_ingest: AsyncCameraIngest,
    barcode_decoder: BarcodeDecoder,
    dimension_estimator: DimensionEstimator,
    label_classifier: LabelClassifier,
    scale_reader: Option<AsyncScaleReader>,
    parcel_type_classifier: ParcelTypeClassifier,
    service_level_classifier: ServiceLevelClassifier,
    trigger_manager: Option<AsyncTriggerManager>,
    cpu_cores: Vec<usize>, // Dedicated CPU cores
}

impl VisionPipeline {
    pub async fn new(config: Arc<AppConfig>) -> anyhow::Result<Arc<Self>> {
        info!(
            "Initializing vision pipeline with {} cameras",
            config.cameras.len()
        );
        // Pin to CPU cores 2-3 (leave 0-1 for system/other services)
        let cpu_cores = vec![2, 3];
        if core_affinity::set_for_current(core_affinity::CoreId { id: cpu_cores[0] }) {
            info!("Pinned vision pipeline to CPU core {}", cpu_cores[0]);
        }
        let camera_ingest = AsyncCameraIngest::new(&config.cameras)?;
        let barcode_decoder = BarcodeDecoder::new();
        let dimension_estimator = DimensionEstimator::default();
        let label_classifier =
            LabelClassifier::new(&config.ai_model.path, config.ai_model.confidence_threshold)?;
        let parcel_type_classifier = ParcelTypeClassifier::new();
        let service_level_classifier = ServiceLevelClassifier::new();

        // Initialize scale reader if configured
        let scale_reader = if !config.scale.address.is_empty() {
            match AsyncScaleReader::new(crate::scale_reader::ScaleConfig {
                scale_type: config.scale.scale_type.clone(),
                address: config.scale.address.clone(),
                baud_rate: config.scale.baud_rate,
            })
            .await
            {
                Ok(reader) => {
                    info!("Scale reader initialized");
                    Some(reader)
                }
                Err(e) => {
                    warn!("Failed to initialize scale reader: {}", e);
                    None
                }
            }
        } else {
            None
        };

        // Initialize trigger manager if configured
        let trigger_manager = if !config.trigger.trigger_type.is_empty() {
            match AsyncTriggerManager::new(crate::trigger_manager::TriggerConfig {
                trigger_type: config.trigger.trigger_type.clone(),
                gpio_pin: config.trigger.gpio_pin,
                mock_interval_ms: config.trigger.mock_interval_ms,
            })
            .await
            {
                Ok(manager) => {
                    info!("Trigger manager initialized");
                    Some(manager)
                }
                Err(e) => {
                    warn!("Failed to initialize trigger manager: {}", e);
                    None
                }
            }
        } else {
            None
        };

        Ok(Arc::new(Self {
            config,
            camera_ingest,
            barcode_decoder,
            dimension_estimator,
            label_classifier,
            scale_reader,
            parcel_type_classifier,
            service_level_classifier,
            trigger_manager,
            cpu_cores,
        }))
    }

    /// Capture frames and process a parcel
    pub async fn process_parcel(&self) -> anyhow::Result<logistics_v1::ParcelScanEvent> {
        // Pin current task to dedicated core
        if !self.cpu_cores.is_empty() {
            let _ = core_affinity::set_for_current(core_affinity::CoreId {
                id: self.cpu_cores[0],
            });
        }
        let parcel_capture_time = Instant::now();
        // Step 0: Wait for hardware trigger (if available)
        let trigger_timestamp = if let Some(ref trigger_manager) = self.trigger_manager {
            match trigger_manager.wait_for_trigger(5000).await {
                // 5 second timeout
                Some(trigger) => {
                    info!("Parcel trigger received (seq: {})", trigger.sequence_id);
                    trigger.timestamp
                }
                None => {
                    warn!("No trigger received, using current time");
                    Instant::now()
                }
            }
        } else {
            Instant::now()
        };
        // Step 1: Capture synchronized frames
        let frames = self.camera_ingest.capture_synchronized().await?;
        let camera_ids: Vec<String> = frames.keys().cloned().collect();

        info!("Processing parcel with {} camera frames", frames.len());

        // Step 2: Get weight from scale (if available)
        let weight_kg = if let Some(ref scale_reader) = self.scale_reader {
            scale_reader.cleanup_old_readings().await;
            scale_reader
                .get_weight_for_parcel(parcel_capture_time)
                .await
                .unwrap_or(2.3)
        } else {
            2.3
        };

        // Step 3: Decode barcode from all frames
        // Use spawn_blocking with dedicated runtime for CPU-intensive tasks
        let barcode_result: Option<BarcodeResult> = tokio::task::spawn_blocking({
            let frames_clone = frames.clone();
            let decoder = self.barcode_decoder.clone();
            move || {
                // Pin this thread to CPU core
                if core_affinity::set_for_current(core_affinity::CoreId { id: 2 }) {
                    // debug!("Barcode thread pinned to core 2");
                }
                decoder.decode_from_frames(&frames_clone)
            }
        })
        .await
        .map_err(|e| anyhow::anyhow!("Barcode decoding task panicked: {}", e))?;

        let (parcel_id, barcode_type, barcode_confidence) = if let Some(result) = barcode_result {
            info!(
                "Decoded barcode: {} from camera {}",
                result.text, result.source_camera
            );
            (
                result.text,
                Self::map_barcode_format_to_proto(result.format),
                result.confidence,
            )
        } else {
            warn!("No barcode found in any frame");
            (
                "UNKNOWN".to_string(),
                logistics_v1::parcel_scan_event::BarcodeType::BarcodeTypeUnspecified as i32,
                0.0,
            )
        };

        // Step 4: Classify service level
        let service_level_result: ServiceLevelResult = tokio::task::spawn_blocking({
            let frames_clone = frames.clone();
            let classifier = self.service_level_classifier.clone();
            let barcode_for_service = if parcel_id != "UNKNOWN" {
                Some(parcel_id.as_str())
            } else {
                None
            };
            move || classifier.classify_service_level(barcode_for_service, None, &frames_clone)
        })
        .await
        .map_err(|e| anyhow::anyhow!("Service level classification task panicked: {}", e))?;

        let (service_level, service_level_confidence) = (
            Self::map_service_level_to_proto(service_level_result.service_level),
            service_level_result.confidence,
        );

        // Step 5: Estimate dimensions from all frames
        let dimension_result: Option<DimensionResult> = tokio::task::spawn_blocking({
            let frames_clone = frames.clone();
            let estimator = self.dimension_estimator.clone();
            move || estimator.estimate_from_frames(&frames_clone)
        })
        .await
        .map_err(|e| anyhow::anyhow!("Dimension estimation task panicked: {}", e))?;

        let (dimensions_cm, dimension_confidence) = if let Some(result) = dimension_result {
            info!(
                "Estimated dimensions: {:.1}x{:.1}x{:.1} cm",
                result.dimensions_cm.x, result.dimensions_cm.y, result.dimensions_cm.z
            );
            (
                vec![
                    result.dimensions_cm.x,
                    result.dimensions_cm.y,
                    result.dimensions_cm.z,
                ],
                result.confidence,
            )
        } else {
            warn!("No dimensions estimated");
            (vec![30.0, 20.0, 15.0], 0.0)
        };

        // Step 6: Classify label from all frames
        let label_result: LabelClassificationResult = tokio::task::spawn_blocking({
            let frames_clone = frames.clone();
            let classifier = self.label_classifier.clone();
            move || classifier.classify_frames(&frames_clone)
        })
        .await
        .map_err(|e| anyhow::anyhow!("Label classification task panicked: {}", e))?;

        let (label_quality, is_fragile, is_hazardous, label_confidence) = (
            Self::map_label_quality_to_proto(label_result.label_quality),
            label_result.is_fragile,
            label_result.is_hazardous,
            label_result.confidence,
        );

        // Step 7: Classify parcel type from all frames
        let parcel_type_result: ParcelTypeResult = tokio::task::spawn_blocking({
            let frames_clone = frames.clone();
            let classifier = self.parcel_type_classifier.clone();
            move || classifier.classify_frames(&frames_clone)
        })
        .await
        .map_err(|e| anyhow::anyhow!("Parcel type classification task panicked: {}", e))?;

        let (parcel_type, parcel_type_confidence) = (
            Self::map_parcel_type_to_proto(parcel_type_result.parcel_type),
            parcel_type_result.confidence,
        );

        // Step 8: Extract destination
        let destination_code = if parcel_id != "UNKNOWN" {
            Self::extract_destination_from_parcel_id(&parcel_id)
        } else {
            label_result.destination_code
        };

        // Step 9: Create final event
        use std::time::{SystemTime, UNIX_EPOCH};
        // let timestamp_ns = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64;

        let timestamp_ns = {
            let duration = trigger_timestamp.duration_since(
                std::time::UNIX_EPOCH
                    .unwrap_or(std::time::Instant::now() - std::time::Duration::from_secs(0)),
            );
            duration.as_nanos() as u64
        };
        let event = logistics_v1::ParcelScanEvent {
            scan_id: uuid::Uuid::new_v4().to_string(),
            parcel_id,
            barcode_type,
            destination_code,
            service_level,
            dimensions_cm,
            weight_kg,
            is_fragile,
            is_hazardous,
            parcel_type,
            label_quality,
            confidence_scores: {
                let mut map = std::collections::HashMap::new();
                map.insert("barcode".to_string(), barcode_confidence);
                map.insert("dimensions".to_string(), dimension_confidence);
                map.insert("label".to_string(), label_confidence);
                map.insert(
                    "weight".to_string(),
                    if weight_kg != 2.3 { 0.95 } else { 0.0 },
                );
                map.insert("parcel_type".to_string(), parcel_type_confidence);
                map.insert("service_level".to_string(), service_level_confidence);
                map
            },
            timestamp_ns,
            camera_ids,
        };

        // Release frames back to pool before returning
        if let Ok(mut ingest) = self.camera_ingest.inner.lock().await {
            ingest.release_frames(frames);
        }

        Ok(event)
    }

    fn map_service_level_to_proto(service_level: ServiceLevel) -> i32 {
        use logistics_v1::parcel_scan_event::ServiceLevel;
        match service_level {
            ServiceLevel::Express => ServiceLevel::Express as i32,
            ServiceLevel::Economy => ServiceLevel::Economy as i32,
            ServiceLevel::SameDay => ServiceLevel::SameDay as i32,
        }
    }

    fn map_parcel_type_to_proto(parcel_type: ParcelType) -> i32 {
        use logistics_v1::parcel_scan_event::ParcelType;
        match parcel_type {
            ParcelType::Box => ParcelType::Box as i32,
            ParcelType::Envelope => ParcelType::Envelope as i32,
            ParcelType::Polybag => ParcelType::Polybag as i32,
            ParcelType::Irregular => ParcelType::Irregular as i32,
        }
    }

    fn map_label_quality_to_proto(quality: LabelQuality) -> i32 {
        use logistics_v1::LabelQuality;
        match quality {
            LabelQuality::Clear => LabelQuality::Clear as i32,
            LabelQuality::Blurry => LabelQuality::Blurry as i32,
            LabelQuality::Torn => LabelQuality::Torn as i32,
            LabelQuality::Missing => LabelQuality::Missing as i32,
        }
    }

    fn map_barcode_format_to_proto(format: bardecoder::BarcodeFormat) -> i32 {
        use bardecoder::BarcodeFormat::*;
        use logistics_v1::parcel_scan_event::BarcodeType;

        match format {
            Code128 => BarcodeType::Code128 as i32,
            Code39 => BarcodeType::Code39 as i32,
            QrCode => BarcodeType::QrCode as i32,
            DataMatrix => BarcodeType::DataMatrix as i32,
            _ => BarcodeType::BarcodeTypeUnspecified as i32,
        }
    }
    fn extract_destination_from_parcel_id(parcel_id: &str) -> String {
        // DHL tracking numbers: 10-20 digits, but destination is usually in routing system
        // For now, we'll use a simple mapping
        if parcel_id.starts_with("DHL") && parcel_id.len() >= 13 {
            // Extract last 5 digits as pseudo-ZIP
            let zip_suffix = &parcel_id[parcel_id.len() - 5..];
            format!("DE-BER-{}", zip_suffix)
        } else {
            "UNKNOWN".to_string()
        }
    }
    fn record_performance_metrics(&self, latency_ms: f64, parcel_id: &str) {
        histogram!("parcel_processing_latency_ms").record(latency_ms);
        counter!("parcels_processed_total").increment(1);

        // Log high-latency parcels for debugging
        if latency_ms > 25.0 {
            warn!(
                "High latency detected: {:.2}ms for parcel {}",
                latency_ms, parcel_id
            );
        }
    }
}

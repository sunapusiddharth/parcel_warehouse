use crate::config::CameraConfig;
use crate::memory_pool::MatMemoryPool;
use opencv::{
    core::{Mat, TermCriteria},
    core::{Mat, TermCriteria, CV_8UC3},
    prelude::*,
    videoio::{VideoCapture, VideoCaptureTrait, CAP_ANY},
};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Mutex};
use tracing::{error, info, warn};

/// A single camera handle
pub struct CameraHandle {
    id: String,
    capture: VideoCapture,
    last_frame_time: Instant,
    // Add memory pool reference
    mat_pool: Arc<MatMemoryPool>,
}
impl CameraHandle {
    pub fn new(config: &CameraConfig, mat_pool: Arc<MatMemoryPool>) -> anyhow::Result<Self> {
        let uri = &config.uri;
        let capture = if uri.starts_with("rtsp://") || uri.starts_with("http://") {
            // Network stream
            VideoCapture::from_file(uri, CAP_ANY)?
        } else if uri.starts_with("/") {
            // Device path (e.g., /dev/video0)
            let index: i32 = uri
                .trim_start_matches("/dev/video")
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid camera device: {}", uri))?;
            VideoCapture::new(index, CAP_ANY)?
        } else if uri.starts_with("pylon://") {
            // Placeholder for GenICam - treat as IP camera for now
            let ip = uri.trim_start_matches("pylon://");
            VideoCapture::from_file(&format!("http://{}/video", ip), CAP_ANY)?
        } else {
            // Assume it's a camera index
            let index: i32 = uri.parse()?;
            VideoCapture::new(index, CAP_ANY)?
        };

        if !capture.is_opened()? {
            return Err(anyhow::anyhow!("Failed to open camera: {}", uri));
        }

        // Set reasonable defaults
        let _ = capture.set(opencv::videoio::CAP_PROP_FRAME_WIDTH, 1920.0);
        let _ = capture.set(opencv::videoio::CAP_PROP_FRAME_HEIGHT, 1080.0);
        let _ = capture.set(opencv::videoio::CAP_PROP_FPS, 30.0);

        info!("Initialized camera {} at {}", config.id, uri);
        Ok(Self {
            id: config.id.clone(),
            capture,
            last_frame_time: Instant::now(),
            mat_pool,
        })
    }
    pub fn capture_frame(&mut self) -> anyhow::Result<(Mat, DefaultKey)> {
        let (key, mut frame) = self.mat_pool.acquire();

        if !self.capture.read(&mut frame)? {
            self.mat_pool.release(key, frame);
            return Err(anyhow::anyhow!(
                "Failed to read frame from camera {}",
                self.id
            ));
        }

        if frame.empty() {
            self.mat_pool.release(key, frame);
            return Err(anyhow::anyhow!("Empty frame from camera {}", self.id));
        }

        self.last_frame_time = Instant::now();
        Ok((frame, key))
    }

    pub fn release_frame(&self, key: DefaultKey, frame: Mat) {
        self.mat_pool.release(key, frame);
    }

    pub fn id(&self) -> &str {
        &self.id
    }
}

/// Multi-camera manager
pub struct CameraIngest {
    cameras: HashMap<String, CameraHandle>,
    trigger_enabled: bool,
    mat_pool: Arc<MatMemoryPool>, // Add memory pool
}

impl CameraIngest {
    pub fn new(cameras_config: &[CameraConfig]) -> anyhow::Result<Self> {
        let mat_pool = Arc::new(MatMemoryPool::new(1920, 1080, 3, 20)); // 20 buffers per camera

        let mut cameras = HashMap::new();
        for config in cameras_config {
            match CameraHandle::new(config) {
                Ok(camera) => {
                    cameras.insert(config.id.clone(), camera);
                }
                Err(e) => {
                    error!("Failed to initialize camera {}: {}", config.id, e);
                    // In production, you might want to fail fast
                    // For now, continue with other cameras
                }
            }
        }

        if cameras.is_empty() {
            return Err(anyhow::anyhow!("No cameras initialized successfully"));
        }

        Ok(Self {
            cameras,
            trigger_enabled: false, // We'll add hardware trigger support later
            mat_pool,
        })
    }

    /// Capture synchronized frames with memory pool
    pub fn capture_synchronized(&mut self) -> anyhow::Result<HashMap<String, (Mat, DefaultKey)>> {
        let start = Instant::now();
        let mut frames = HashMap::new();

        for (id, camera) in &mut self.cameras {
            match camera.capture_frame() {
                Ok((frame, key)) => {
                    frames.insert(id.clone(), (frame, key));
                }
                Err(e) => {
                    warn!("Failed to capture from camera {}: {}", id, e);
                }
            }
        }

        if frames.is_empty() {
            return Err(anyhow::anyhow!("No frames captured from any camera"));
        }

        let duration = start.elapsed();
        info!("Captured {} frames in {:?}", frames.len(), duration);
        Ok(frames)
    }

    /// Release frames back to pool
    pub fn release_frames(&mut self, frames: HashMap<String, (Mat, DefaultKey)>) {
        for (id, (frame, key)) in frames {
            if let Some(camera) = self.cameras.get(&id) {
                camera.release_frame(key, frame);
            }
        }
    }

    /// Get list of active camera IDs
    pub fn camera_ids(&self) -> Vec<String> {
        self.cameras.keys().cloned().collect()
    }

    /// Check if a specific camera is healthy
    pub fn is_camera_healthy(&self, camera_id: &str) -> bool {
        // In real system, you'd check last_frame_time and error count
        self.cameras.contains_key(camera_id)
    }
}

// Async wrapper for use in tokio
#[derive(Clone)]
pub struct AsyncCameraIngest {
    inner: Arc<Mutex<CameraIngest>>,
}

impl AsyncCameraIngest {
    pub fn new(cameras_config: &[CameraConfig]) -> anyhow::Result<Self> {
        let ingest = CameraIngest::new(cameras_config)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(ingest)),
        })
    }

    /// Async wrapper for synchronized capture
    pub async fn capture_synchronized(&self) -> anyhow::Result<HashMap<String, Mat>> {
        let mut ingest = self.inner.lock().await;
        tokio::task::spawn_blocking(move || ingest.capture_synchronized())
            .await
            .map_err(|e| anyhow::anyhow!("Capture task panicked: {}", e))?
    }

    pub async fn camera_ids(&self) -> Vec<String> {
        let ingest = self.inner.lock().await;
        ingest.camera_ids()
    }
}

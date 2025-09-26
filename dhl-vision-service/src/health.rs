use std::sync::Arc;
use tokio::sync::Mutex;
use tracing::info;

#[derive(Clone)]
pub struct HealthCheck {
    camera_health: Arc<Mutex<bool>>,
    scale_health: Arc<Mutex<bool>>,
    model_health: Arc<Mutex<bool>>,
    last_check: Arc<Mutex<std::time::Instant>>,
}

#[derive(serde::Serialize)]
pub struct HealthStatus {
    pub status: String, // "healthy" or "unhealthy"
    pub camera: bool,
    pub scale: bool,
    pub model: bool,
    pub last_check: String,
}

impl HealthCheck {
    pub fn new() -> Self {
        Self {
            camera_health: Arc::new(Mutex::new(true)),
            scale_health: Arc::new(Mutex::new(true)),
            model_health: Arc::new(Mutex::new(true)),
            last_check: Arc::new(Mutex::new(std::time::Instant::now())),
        }
    }

    pub async fn update_camera_health(&self, healthy: bool) {
        let mut health = self.camera_health.lock().await;
        *health = healthy;
        info!(camera_healthy = healthy, "Camera health updated");
    }

    pub async fn update_scale_health(&self, healthy: bool) {
        let mut health = self.scale_health.lock().await;
        *health = healthy;
        info!(scale_healthy = healthy, "Scale health updated");
    }

    pub async fn get_status(&self) -> HealthStatus {
        let camera = *self.camera_health.lock().await;
        let scale = *self.scale_health.lock().await;
        let model = *self.model_health.lock().await;
        let last_check = self.last_check.lock().await;

        let status = if camera && scale && model {
            "healthy".to_string()
        } else {
            "unhealthy".to_string()
        };

        HealthStatus {
            status,
            camera,
            scale,
            model,
            last_check: format!("{:?}", last_check.elapsed()),
        }
    }
}

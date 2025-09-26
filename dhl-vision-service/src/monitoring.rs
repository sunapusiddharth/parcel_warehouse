use std::sync::Arc;
use tokio::sync::Mutex;
use tracing::{error, info, warn};

use crate::error::VisionError;

#[derive(Clone)]
pub struct SystemMonitor {
    error_count: Arc<Mutex<u64>>,
    warning_count: Arc<Mutex<u64>>,
    last_error_time: Arc<Mutex<Option<std::time::Instant>>>,
}

impl SystemMonitor {
    pub fn new() -> Self {
        Self {
            error_count: Arc::new(Mutex::new(0)),
            warning_count: Arc::new(Mutex::new(0)),
            last_error_time: Arc::new(Mutex::new(None)),
        }
    }

    pub async fn record_error(&self, error: &VisionError) {
        let mut count = self.error_count.lock().await;
        *count += 1;

        let mut last_time = self.last_error_time.lock().await;
        *last_time = Some(std::time::Instant::now());

        error!("System error #{}: {}", count, error);

        // Alert if too many errors in short time
        if *count % 10 == 0 {
            error!("CRITICAL: {} errors recorded - check system health!", count);
        }
    }

    pub async fn record_warning(&self, message: &str) {
        let mut count = self.warning_count.lock().await;
        *count += 1;
        warn!("System warning #{}: {}", count, message);
    }

    pub async fn get_stats(&self) -> (u64, u64) {
        let errors = *self.error_count.lock().await;
        let warnings = *self.warning_count.lock().await;
        (errors, warnings)
    }
}

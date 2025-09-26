use opentelemetry::trace::{FutureExt, TraceContextExt};
use std::collections::HashMap;
use tokio::task;
use tracing::Span;

#[derive(Debug, Clone)]
pub struct ParcelContext {
    pub scan_id: String,
    pub parcel_id: String,
    pub camera_ids: Vec<String>,
    pub service_level: String,
    pub timestamp_ns: u64,
}

impl ParcelContext {
    pub fn new(
        scan_id: String,
        parcel_id: String,
        camera_ids: Vec<String>,
        service_level: String,
        timestamp_ns: u64,
    ) -> Self {
        Self {
            scan_id,
            parcel_id,
            camera_ids,
            service_level,
            timestamp_ns,
        }
    }

    /// Create a tracing span with parcel context
    pub fn create_span(&self, operation_name: &str) -> Span {
        tracing::info_span!(
            "parcel_operation",
            scan_id = %self.scan_id,
            parcel_id = %self.parcel_id,
            camera_ids = ?self.camera_ids,
            service_level = %self.service_level,
            operation = %operation_name,
            timestamp_ns = %self.timestamp_ns
        )
    }

    /// Execute a future with parcel context
    pub async fn with_context<F, T>(&self, future: F) -> T
    where
        F: std::future::Future<Output = T>,
    {
        let span = self.create_span("async_operation");
        let _enter = span.enter();
        future.await
    }

    /// Execute CPU-intensive work with parcel context
    pub fn spawn_blocking_with_context<F, T>(&self, f: F) -> task::JoinHandle<T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        let span = self.create_span("blocking_operation");
        let span_context = span.context();

        task::spawn_blocking(move || {
            let _guard = span_context.attach();
            f()
        })
    }
}

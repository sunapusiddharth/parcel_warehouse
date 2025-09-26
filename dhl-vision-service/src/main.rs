use std::sync::Arc;
use tokio::runtime::Builder;
use tokio::signal;
use tracing::{error, info};
// Initialize OpenCV (required for some backends)
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;
mod camera_ingest;
mod config;
mod dimension_estimator;
mod grpc_output;
mod label_classifier;
mod parcel_type_classifier;
mod scale_reader;
mod scale_reader;
mod service_level_classifier;
mod trigger_manager;
mod vision_pipeline;

use metrics_exporter_prometheus::PrometheusBuilder;
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Setup logging
    tracing_subscriber::fmt::init();

    // Initialize OpenCV
    opencv::core::set_num_threads(2); // Limit OpenCV threads to avoid oversubscription
    info!(
        "OpenCV initialized with {} threads",
        opencv::core::get_num_threads()
    );

    // Load config
    let config = Arc::new(config::load_config("config/default.yaml")?);
    info!("Loaded config: {:?}", config.grpc.bind_addr);

    // Create vision pipeline
    let pipeline = vision_pipeline::VisionPipeline::new(config.clone()).await?;

    // Start gRPC server
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let grpc_handle = tokio::spawn(grpc_output::start_grpc_server(
        config.grpc.bind_addr.clone(),
        pipeline.clone(),
        shutdown_rx,
    ));

    // Graceful shutdown
    tokio::spawn(async move {
        signal::ctrl_c().await.unwrap();
        info!("Received Ctrl+C, shutting down...");
        let _ = shutdown_tx.send(());
    });

    if let Err(e) = grpc_handle.await {
        error!("gRPC server error: {:?}", e);
    }

    Ok(())
}

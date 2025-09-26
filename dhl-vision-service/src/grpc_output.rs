use futures::Stream;
use std::pin::Pin;
use std::task::{Context, Poll};
use tokio::sync::mpsc;
use tonic::{Request, Response, Status, Streaming};
use tracing::{error, info};

use logistics_v1::vision_service_server::{VisionService, VisionServiceServer};
use logistics_v1::{ParcelScanEvent, ScanAck};

use crate::vision_pipeline::VisionPipeline;

type Error = Box<dyn std::error::Error + Send + Sync>;

pub async fn start_grpc_server(
    addr: String,
    pipeline: std::sync::Arc<VisionPipeline>,
    mut shutdown: tokio::sync::oneshot::Receiver<()>,
) -> Result<(), Error> {
    let addr = addr.parse()?;
    let service = VisionServiceImpl { pipeline };

    info!("Starting gRPC server on {}", addr);
    tonic::transport::Server::builder()
        .add_service(VisionServiceServer::new(service))
        .serve_with_shutdown(addr, async move {
            shutdown.recv().await.ok();
            info!("gRPC server shutting down");
        })
        .await?;

    Ok(())
}

pub struct VisionServiceImpl {
    pipeline: std::sync::Arc<VisionPipeline>,
}

#[tonic::async_trait]
impl VisionService for VisionServiceImpl {
    type StreamScansStream = Pin<Box<dyn Stream<Item = Result<ScanAck, Status>> + Send + 'static>>;

    async fn stream_scans(
        &self,
        request: Request<Streaming<ParcelScanEvent>>,
    ) -> Result<Response<Self::StreamScansStream>, Status> {
        let mut stream = request.into_inner();
        let pipeline = self.pipeline.clone();

        let (tx, rx) = mpsc::channel(100);

        // Spawn processing task
        tokio::spawn(async move {
            while let Some(result) = stream.message().await.unwrap() {
                match pipeline.process_parcel().await {
                    Ok(event) => {
                        // In real system: process the actual scan event
                        info!("Processed parcel: {}", event.parcel_id);
                        let _ = tx
                            .send(Ok(ScanAck {
                                scan_id: event.scan_id.clone(),
                                accepted: true,
                            }))
                            .await;
                    }
                    Err(e) => {
                        error!("Failed to process parcel: {}", e);
                        let _ = tx
                            .send(Ok(ScanAck {
                                scan_id: result.scan_id.clone(),
                                accepted: false,
                            }))
                            .await;
                    }
                }
            }
        });

        let output_stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Response::new(
            Box::pin(output_stream) as Self::StreamScansStream
        ))
    }
}

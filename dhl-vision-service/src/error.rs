use thiserror::Error;

#[derive(Error, Debug)]
pub enum VisionError {
    #[error("Camera error: {0}")]
    CameraError(String),

    #[error("Scale error: {0}")]
    ScaleError(String),

    #[error("AI model error: {0}")]
    AiModelError(String),

    #[error("Trigger error: {0}")]
    TriggerError(String),

    #[error("Barcode decoding error: {0}")]
    BarcodeError(String),

    #[error("Dimension estimation error: {0}")]
    DimensionError(String),

    #[error("Configuration error: {0}")]
    ConfigError(#[from] config::ConfigError),

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("OpenCV error: {0}")]
    OpenCVError(#[from] opencv::Error),

    #[error("JSON error: {0}")]
    JsonError(#[from] serde_json::Error),

    #[error("Timeout error: {0}")]
    TimeoutError(String),

    #[error("Resource exhausted: {0}")]
    ResourceExhausted(String),

    #[error("Unknown error: {0}")]
    Unknown(String),
}
// Convenience type alias
pub type VisionResult<T> = Result<T, VisionError>;

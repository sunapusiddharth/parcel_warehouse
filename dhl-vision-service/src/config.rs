se serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CameraConfig {
    pub id: String,
    pub uri: String, // e.g., "pylon://192.168.1.10" or "/dev/video0"
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ScaleConfig {
    #[serde(rename = "type")]
    pub scale_type: String, // "tcp", "serial"
    pub address: String,    // "192.168.1.20:5000" or "/dev/ttyUSB0"
    #[serde(default)]
    pub baud_rate: Option<u32>, // for serial scales
}


#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AiModelConfig {
    pub path: PathBuf,
    pub confidence_threshold: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GrpcConfig {
    pub bind_addr: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TriggerConfig {
    #[serde(default)]
    pub trigger_type: String, // "gpio", "mock", "plc"
    #[serde(default)]
    pub gpio_pin: Option<u8>,
    #[serde(default)]
    pub mock_interval_ms: Option<u64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AppConfig {
    pub cameras: Vec<CameraConfig>,
    pub scale: ScaleConfig,
    pub ai_model: AiModelConfig,
    pub grpc: GrpcConfig,
    #[serde(default)]
    pub trigger: TriggerConfig, // Add this field
 #[serde(default)]
    pub performance: PerformanceConfig,

}
impl Default for AppConfig {
    fn default() -> Self {
        Self {
            cameras: vec![],
            scale: ScaleConfig {
                scale_type: "tcp".to_string(),
                address: "127.0.0.1:5000".to_string(),
                baud_rate: None,
            },
            ai_model: AiModelConfig {
                path: "models/label_classifier.onnx".into(),
                confidence_threshold: 0.7,
            },
            grpc: GrpcConfig {
                bind_addr: "0.0.0.0:50051".to_string(),
            },
            trigger: TriggerConfig {
                trigger_type: "mock".to_string(), // Default to mock for development
                gpio_pin: None,
                mock_interval_ms: Some(2000), // Every 2 seconds
            },
        }
    }
}

pub fn load_config(config_path: &str) -> anyhow::Result<AppConfig> {
    let config = config::Config::builder()
        .add_source(config::File::with_name(config_path))
        .add_source(config::Environment::with_prefix("VISION"))
        .build()?;
    Ok(config.try_deserialize()?)
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PerformanceConfig {
    #[serde(default = "default_cpu_cores")]
    pub cpu_cores: Vec<usize>,
    #[serde(default = "default_mat_pool_size")]
    pub mat_pool_size: usize,
    #[serde(default = "default_opencv_threads")]
    pub opencv_threads: i32,
}

fn default_cpu_cores() -> Vec<usize> {
    vec![2, 3]
}

fn default_mat_pool_size() -> usize {
    20
}

fn default_opencv_threads() -> i32 {
    2
}
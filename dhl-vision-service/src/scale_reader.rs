use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Mutex, RwLock};
use tokio::time::timeout;
use tracing::{info, warn, error};

#[derive(Debug, Clone)]
pub struct WeightReading {
    pub weight_kg: f32,
    pub timestamp: Instant,
    pub stable: bool,
}

pub struct ScaleConfig {
    pub scale_type: String, // "tcp" or "serial"
    pub address: String,    // "192.168.1.20:5000" or "/dev/ttyUSB0"
    pub baud_rate: Option<u32>, // for serial
}

pub struct ScaleReader {
    config: ScaleConfig,
    weight_buffer: Arc<RwLock<VecDeque<WeightReading>>>,
    shutdown_tx: Option<mpsc::Sender<()>>,
}

impl ScaleReader {
    pub fn new(config: ScaleConfig) -> Self {
        Self {
            config,
            weight_buffer: Arc::new(RwLock::new(VecDeque::new())),
            shutdown_tx: None,
        }
    }

    /// Start the scale reader task
    pub async fn start(&mut self) -> anyhow::Result<()> {
        let (shutdown_tx, shutdown_rx) = mpsc::channel(1);
        self.shutdown_tx = Some(shutdown_tx);

        let buffer = self.weight_buffer.clone();
        let config = self.config.clone();

        match config.scale_type.as_str() {
            "tcp" => {
                info!("Starting TCP scale reader at {}", config.address);
                tokio::spawn(async move {
                    if let Err(e) = Self::run_tcp_reader(config.address, buffer, shutdown_rx).await {
                        error!("TCP scale reader error: {}", e);
                    }
                });
            }
            "serial" => {
                info!("Starting serial scale reader at {}", config.address);
                tokio::spawn(async move {
                    if let Err(e) = Self::run_serial_reader(config, buffer, shutdown_rx).await {
                        error!("Serial scale reader error: {}", e);
                    }
                });
            }
            _ => {
                return Err(anyhow::anyhow!("Unsupported scale type: {}", config.scale_type));
            }
        }

        Ok(())
    }

    /// Get the most recent stable weight reading
    /// Associates with parcel using timestamp window
    pub async fn get_weight_for_parcel(&self, parcel_timestamp: Instant) -> Option<f32> {
        let buffer = self.weight_buffer.read().await;
        
        // Look for weight readings within ±2 seconds of parcel timestamp
        let window_start = parcel_timestamp - Duration::from_secs(2);
        let window_end = parcel_timestamp + Duration::from_secs(2);

        // Find the most recent stable reading in the window
        for reading in buffer.iter().rev() {
            if reading.timestamp >= window_start && reading.timestamp <= window_end && reading.stable {
                return Some(reading.weight_kg);
            }
        }

        None
    }

    /// Clean old readings (older than 10 seconds)
    pub async fn cleanup_old_readings(&self) {
        let mut buffer = self.weight_buffer.write().await;
        let cutoff = Instant::now() - Duration::from_secs(10);
        while let Some(reading) = buffer.front() {
            if reading.timestamp < cutoff {
                buffer.pop_front();
            } else {
                break;
            }
        }
    }

    /// TCP scale reader implementation
    async fn run_tcp_reader(
        address: String,
        buffer: Arc<RwLock<VecDeque<WeightReading>>>,
        mut shutdown_rx: mpsc::Receiver<()>,
    ) -> anyhow::Result<()> {
        loop {
            tokio::select! {
                _ = shutdown_rx.recv() => {
                    info!("TCP scale reader shutting down");
                    return Ok(());
                }
                result = Self::connect_and_read_tcp(&address, &buffer) => {
                    if let Err(e) = result {
                        error!("TCP scale connection error: {}, retrying in 5s", e);
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                }
            }
        }
    }

    async fn connect_and_read_tcp(
        address: &str,
        buffer: &Arc<RwLock<VecDeque<WeightReading>>>,
    ) -> anyhow::Result<()> {
        let mut stream = tokio::net::TcpStream::connect(address).await?;
        let mut buf = [0u8; 1024];

        loop {
            // Read line from scale (assuming scale sends \n terminated lines)
            let n = tokio::io::read_until(&mut stream, b'\n', &mut buf).await?;
            if n == 0 {
                return Err(anyhow::anyhow!("TCP scale disconnected"));
            }

            let line = std::str::from_utf8(&buf[..n])?
                .trim()
                .trim_end_matches(|c| c == '\r' || c == '\n');

            if let Some(weight) = Self::parse_weight_line(line) {
                let mut buffer_write = buffer.write().await;
                buffer_write.push_back(WeightReading {
                    weight_kg: weight,
                    timestamp: Instant::now(),
                    stable: true, // TCP scales usually send stable readings
                });

                // Keep buffer size reasonable
                if buffer_write.len() > 100 {
                    buffer_write.pop_front();
                }
            }
        }
    }

    /// Serial scale reader implementation
    async fn run_serial_reader(
        config: ScaleConfig,
        buffer: Arc<RwLock<VecDeque<WeightReading>>>,
        mut shutdown_rx: mpsc::Receiver<()>,
    ) -> anyhow::Result<()> {
        let baud_rate = config.baud_rate.unwrap_or(9600);
        
        loop {
            tokio::select! {
                _ = shutdown_rx.recv() => {
                    info!("Serial scale reader shutting down");
                    return Ok(());
                }
                result = Self::connect_and_read_serial(&config.address, baud_rate, &buffer) => {
                    if let Err(e) = result {
                        error!("Serial scale connection error: {}, retrying in 5s", e);
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                }
            }
        }
    }

    async fn connect_and_read_serial(
        port: &str,
        baud_rate: u32,
        buffer: &Arc<RwLock<VecDeque<WeightReading>>>,
    ) -> anyhow::Result<()> {
        let mut settings = tokio_serial::SerialPortBuilder::new(port, baud_rate)
            .data_bits(tokio_serial::DataBits::Eight)
            .stop_bits(tokio_serial::StopBits::One)
            .parity(tokio_serial::Parity::None)
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to open serial port {}: {}", port, e))?;

        let mut serial = tokio_serial::SerialStream::open(&settings)
            .map_err(|e| anyhow::anyhow!("Failed to open serial stream: {}", e))?;

        let mut line = String::new();
        let mut buf = [0u8; 1];

        loop {
            let n = timeout(Duration::from_secs(1), serial.read(&mut buf)).await??;
            if n == 0 {
                continue;
            }

            let byte = buf[0] as char;
            if byte == '\n' || byte == '\r' {
                if !line.trim().is_empty() {
                    if let Some(weight) = Self::parse_weight_line(&line) {
                        let mut buffer_write = buffer.write().await;
                        buffer_write.push_back(WeightReading {
                            weight_kg: weight,
                            timestamp: Instant::now(),
                            stable: true,
                        });

                        if buffer_write.len() > 100 {
                            buffer_write.pop_front();
                        }
                    }
                }
                line.clear();
            } else {
                line.push(byte);
            }
        }
    }

    /// Parse weight from scale output line
    /// Handles common scale formats:
    /// - "1.23 kg"
    /// - "1230 g"  
    /// - "ST 1.23" (stable reading)
    /// - "1.23"
    fn parse_weight_line(line: &str) -> Option<f32> {
        // Remove common prefixes/suffixes
        let clean_line = line
            .replace("kg", "")
            .replace("g", "")
            .replace("ST", "") // Stable indicator
            .replace("US", "") // Unstable
            .trim();

        // Extract first number from the line
        let re = regex::Regex::new(r"[-+]?\d*\.?\d+").ok()?;
        if let Some(captures) = re.find(clean_line) {
            let num_str = captures.as_str();
            let mut weight = num_str.parse::<f32>().ok()?;

            // If weight is in grams (likely > 1000), convert to kg
            if weight > 1000.0 {
                weight /= 1000.0;
            }

            // Validate reasonable weight range
            if weight > 0.01 && weight < 50.0 {
                return Some(weight);
            }
        }

        None
    }
}

// Async wrapper for use in vision pipeline
#[derive(Clone)]
pub struct AsyncScaleReader {
    inner: Arc<Mutex<ScaleReader>>,
}

impl AsyncScaleReader {
    pub async fn new(config: ScaleConfig) -> anyhow::Result<Self> {
        let mut reader = ScaleReader::new(config);
        reader.start().await?;
        Ok(Self {
            inner: Arc::new(Mutex::new(reader)),
        })
    }

    pub async fn get_weight_for_parcel(&self, parcel_timestamp: Instant) -> Option<f32> {
        let reader = self.inner.lock().await;
        reader.get_weight_for_parcel(parcel_timestamp).await
    }

    pub async fn cleanup_old_readings(&self) {
        let reader = self.inner.lock().await;
        reader.cleanup_old_readings().await;
    }
}
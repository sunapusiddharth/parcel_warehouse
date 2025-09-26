use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Mutex, Notify};
use tokio::time::timeout;
use tracing::{info, warn, error};

#[derive(Debug, Clone)]
pub struct TriggerConfig {
    pub trigger_type: String, // "gpio", "mock", "plc"
    pub gpio_pin: Option<u8>,  // for GPIO triggers
    pub mock_interval_ms: Option<u64>, // for mock triggers (simulate parcel every X ms)
}

#[derive(Debug, Clone)]
pub struct TriggerEvent {
    pub timestamp: Instant,
    pub sequence_id: u64,
}

pub struct TriggerManager {
    config: TriggerConfig,
    shutdown_tx: Option<mpsc::Sender<()>>,
    trigger_notify: Arc<Notify>,
    last_trigger: Arc<Mutex<Option<TriggerEvent>>>,
    sequence_counter: u64,
}

impl TriggerManager {
    pub fn new(config: TriggerConfig) -> Self {
        Self {
            config,
            shutdown_tx: None,
            trigger_notify: Arc::new(Notify::new()),
            last_trigger: Arc::new(Mutex::new(None)),
            sequence_counter: 0,
        }
    }

    /// Start the trigger listener
    pub async fn start(&mut self) -> anyhow::Result<()> {
        let (shutdown_tx, shutdown_rx) = mpsc::channel(1);
        self.shutdown_tx = Some(shutdown_tx);

        let notify = self.trigger_notify.clone();
        let last_trigger = self.last_trigger.clone();
        let config = self.config.clone();
        let mut sequence_counter = self.sequence_counter;

        match config.trigger_type.as_str() {
            "gpio" => {
                info!("Starting GPIO trigger listener on pin {:?}", config.gpio_pin);
                tokio::spawn(async move {
                    if let Err(e) = Self::run_gpio_listener(config.gpio_pin.unwrap_or(18), notify, last_trigger, &mut sequence_counter, shutdown_rx).await {
                        error!("GPIO trigger error: {}", e);
                    }
                });
            }
            "mock" => {
                let interval_ms = config.mock_interval_ms.unwrap_or(1000);
                info!("Starting mock trigger every {} ms", interval_ms);
                tokio::spawn(async move {
                    if let Err(e) = Self::run_mock_trigger(interval_ms, notify, last_trigger, &mut sequence_counter, shutdown_rx).await {
                        error!("Mock trigger error: {}", e);
                    }
                });
            }
            "plc" => {
                info!("PLC trigger integration not implemented yet (use OPC UA/Modbus)");
                // This would integrate with PLC via OPC UA
                // For now, treat as mock
                tokio::spawn(async move {
                    if let Err(e) = Self::run_mock_trigger(2000, notify, last_trigger, &mut sequence_counter, shutdown_rx).await {
                        error!("PLC mock trigger error: {}", e);
                    }
                });
            }
            _ => {
                return Err(anyhow::anyhow!("Unsupported trigger type: {}", config.trigger_type));
            }
        }

        Ok(())
    }

    /// Wait for the next trigger event (with timeout)
    pub async fn wait_for_trigger(&self, timeout_ms: u64) -> Option<TriggerEvent> {
        let timeout_dur = Duration::from_millis(timeout_ms);
        
        // Check if we already have a recent trigger
        {
            let last = self.last_trigger.lock().await;
            if let Some(event) = &*last {
                let elapsed = event.timestamp.elapsed();
                if elapsed < Duration::from_millis(100) { // Use trigger within 100ms
                    return Some(event.clone());
                }
            }
        }

        // Wait for new trigger
        match timeout(timeout_dur, self.trigger_notify.notified()).await {
            Ok(_) => {
                let last = self.last_trigger.lock().await;
                last.clone()
            }
            Err(_) => {
                warn!("Trigger timeout after {} ms", timeout_ms);
                None
            }
        }
    }

    /// GPIO trigger listener (Linux sysfs)
    async fn run_gpio_listener(
        pin: u8,
        notify: Arc<Notify>,
        last_trigger: Arc<Mutex<Option<TriggerEvent>>>,
        sequence_counter: &mut u64,
        mut shutdown_rx: mpsc::Receiver<()>,
    ) -> anyhow::Result<()> {
        // Initialize GPIO (input, pull-up)
        let gpio = rppal::gpio::Gpio::new()?;
        let mut input_pin = gpio.get(pin)?.into_input_pullup();

        info!("GPIO trigger ready on pin {}", pin);

        loop {
            tokio::select! {
                _ = shutdown_rx.recv() => {
                    info!("GPIO trigger shutting down");
                    return Ok(());
                }
                _ = async {
                    // Wait for falling edge (beam broken)
                    while input_pin.read() == rppal::gpio::Level::High {
                        tokio::time::sleep(Duration::from_micros(100)).await;
                    }
                    
                    // Debounce (wait 10ms to ensure stable)
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    
                    if input_pin.read() == rppal::gpio::Level::Low {
                        *sequence_counter += 1;
                        let event = TriggerEvent {
                            timestamp: Instant::now(),
                            sequence_id: *sequence_counter,
                        };
                        
                        {
                            let mut last = last_trigger.lock().await;
                            *last = Some(event.clone());
                        }
                        
                        notify.notify_waiters();
                        
                        // Wait for rising edge (beam restored) before next trigger
                        while input_pin.read() == rppal::gpio::Level::Low {
                            tokio::time::sleep(Duration::from_micros(100)).await;
                        }
                    }
                } => {}
            }
        }
    }

    /// Mock trigger for development/testing
    async fn run_mock_trigger(
        interval_ms: u64,
        notify: Arc<Notify>,
        last_trigger: Arc<Mutex<Option<TriggerEvent>>>,
        sequence_counter: &mut u64,
        mut shutdown_rx: mpsc::Receiver<()>,
    ) -> anyhow::Result<()> {
        let mut interval = tokio::time::interval(Duration::from_millis(interval_ms));
        info!("Mock trigger started with {} ms interval", interval_ms);

        loop {
            tokio::select! {
                _ = shutdown_rx.recv() => {
                    info!("Mock trigger shutting down");
                    return Ok(());
                }
                _ = interval.tick() => {
                    *sequence_counter += 1;
                    let event = TriggerEvent {
                        timestamp: Instant::now(),
                        sequence_id: *sequence_counter,
                    };
                    
                    {
                        let mut last = last_trigger.lock().await;
                        *last = Some(event.clone());
                    }
                    
                    notify.notify_waiters();
                }
            }
        }
    }
}

// Async wrapper for use in vision pipeline
#[derive(Clone)]
pub struct AsyncTriggerManager {
    inner: Arc<Mutex<TriggerManager>>,
}

impl AsyncTriggerManager {
    pub async fn new(config: TriggerConfig) -> anyhow::Result<Self> {
        let mut manager = TriggerManager::new(config);
        manager.start().await?;
        Ok(Self {
            inner: Arc::new(Mutex::new(manager)),
        })
    }

    pub async fn wait_for_trigger(&self, timeout_ms: u64) -> Option<TriggerEvent> {
        let manager = self.inner.lock().await;
        manager.wait_for_trigger(timeout_ms).await
    }
}
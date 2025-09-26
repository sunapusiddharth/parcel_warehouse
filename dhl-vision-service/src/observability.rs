use opentelemetry::{
    global,
    sdk::{
        propagation::TraceContextPropagator,
        trace::{self, RandomIdGenerator, Sampler},
        Resource,
    },
    KeyValue,
};
use opentelemetry_otlp::WithExportConfig;
use opentelemetry_semantic_conventions as semcov;
use std::collections::HashMap;
use tracing_subscriber::{fmt, layer::SubscriberExt, util::SubscriberInitExt, EnvFilter, Layer};

#[derive(Debug, Clone)]
pub struct ObservabilityConfig {
    pub enable_tracing: bool,
    pub enable_metrics: bool,
    pub enable_structured_logging: bool,
    pub otlp_endpoint: String,
    pub service_name: String,
    pub service_version: String,
}

impl Default for ObservabilityConfig {
    fn default() -> Self {
        Self {
            enable_tracing: true,
            enable_metrics: true,
            enable_structured_logging: true,
            otlp_endpoint: "http://localhost:4317".to_string(),
            service_name: "dhl-vision-service".to_string(),
            service_version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }
}

pub struct Observability {
    _tracer_provider: Option<opentelemetry::sdk::trace::TracerProvider>,
}

impl Observability {
    pub fn new(config: ObservabilityConfig) -> Self {
        let mut layers = Vec::new();

        // Set up OpenTelemetry tracing if enabled
        let tracer_provider = if config.enable_tracing {
            let exporter = opentelemetry_otlp::new_exporter()
                .tonic()
                .with_endpoint(config.otlp_endpoint);

            let resource = Resource::new(vec![
                KeyValue::new(semcov::resource::SERVICE_NAME, config.service_name),
                KeyValue::new(semcov::resource::SERVICE_VERSION, config.service_version),
                KeyValue::new("deployment.environment", "production"),
            ]);

            let provider = opentelemetry_otlp::new_pipeline()
                .tracing()
                .with_exporter(exporter)
                .with_trace_config(
                    trace::config()
                        .with_sampler(Sampler::AlwaysOn)
                        .with_id_generator(RandomIdGenerator::default())
                        .with_resource(resource),
                )
                .install_batch(opentelemetry::runtime::Tokio)
                .expect("Failed to install OpenTelemetry tracer");

            global::set_text_map_propagator(TraceContextPropagator::new());
            Some(provider)
        } else {
            None
        };

        // Set up structured logging
        if config.enable_structured_logging {
            let env_filter =
                EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

            let fmt_layer = fmt::layer()
                .json() // Structured JSON output
                .with_span_list(true)
                .with_target(false);

            layers.push(fmt_layer.with_filter(env_filter).boxed());
        }

        // Initialize tracing subscriber
        tracing_subscriber::registry().with(layers).init();

        // Set up metrics if enabled
        if config.enable_metrics {
            metrics_exporter_prometheus::PrometheusBuilder::new()
                .install()
                .expect("Failed to install Prometheus recorder");
        }

        Self {
            _tracer_provider: tracer_provider,
        }
    }

    pub fn shutdown(&mut self) {
        if self._tracer_provider.is_some() {
            global::shutdown_tracer_provider();
        }
    }
}

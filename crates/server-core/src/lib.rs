//! Startup state, authorization, catalog, and worker foundations for the pareto server.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context;
use pareto_embed::EmbeddingProvider;
use pareto_jobs::WorkerClass;
use pareto_jobs_postgres::ControlPlaneDatabaseUrl;

pub mod auth;
pub mod backfill;
pub mod catalog;
pub mod dataset_pipeline;
pub mod episode_clusters;
mod pipeline_worker;

pub mod registration;
pub mod staged_worker;
pub mod state;
pub mod worker;

pub use auth::{AdminToken, WriteAccess};
pub use pareto_http_dto::{dto, error, events};
pub use pareto_storage::{GCP_ACCESS_TOKEN_ENV_VAR, gcs_auth_from_env};
pub use pareto_temporal::WorkerLifecycleBounds;
pub use state::AppState;

/// Capabilities and worker-local resources for one queue consumer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerExecutionConfig {
    /// Warm worker co-located with the embedding stack: index builds.
    GpuEmbedding,
    /// Preemptible media-GPU worker: run video conversion and preview
    /// transcode backfills.
    GpuMedia {
        work_dir: PathBuf,
        converter_command: PathBuf,
        gpu_endpoint: String,
        gpu_scratch_dir: PathBuf,
        max_materialization_files: usize,
        max_publish_files: usize,
    },
    /// Preemptible CPU-only worker: exact-file acquisition through the
    /// official Hugging Face client, prepared-`LeRobot` normalization,
    /// exports, and non-transcode backfills.
    Cpu {
        scratch_dir: PathBuf,
        hugging_face_command: String,
    },
}

impl WorkerExecutionConfig {
    /// Queue class this worker is allowed to consume.
    #[must_use]
    pub const fn worker_class(&self) -> WorkerClass {
        match self {
            Self::GpuEmbedding => WorkerClass::GpuEmbedding,
            Self::GpuMedia { .. } => WorkerClass::GpuMedia,
            Self::Cpu { .. } => WorkerClass::Cpu,
        }
    }
}

/// Environment variable holding the legacy CLI operator credential.
pub const ADMIN_TOKEN_ENV_VAR: &str = "PARETO_ADMIN_TOKEN";

/// Opens a registered dataset from its stored local path or object-store URI.
///
/// # Errors
///
/// Returns [`pareto_lerobot::LerobotError`] when the root cannot be parsed or
/// the dataset cannot be opened.
pub async fn open_registered_dataset(
    dataset_root: &std::path::Path,
) -> Result<pareto_lerobot::Dataset, pareto_lerobot::LerobotError> {
    pareto_lerobot::open_registered_dataset(dataset_root, &gcs_auth_from_env()).await
}

/// Opens registered dataset metadata and exposes real acquisition/parse edges
/// to long-running job executors.
///
/// # Errors
///
/// Returns [`pareto_lerobot::LerobotError`] when the root cannot be parsed or
/// the dataset metadata cannot be opened.
pub(crate) async fn open_registered_dataset_with_progress<ReportProgress>(
    dataset_root: &std::path::Path,
    report_progress: ReportProgress,
) -> Result<pareto_lerobot::Dataset, pareto_lerobot::LerobotError>
where
    ReportProgress: Fn(pareto_lerobot::DatasetOpenProgress) + Send + Sync + 'static,
{
    pareto_lerobot::open_registered_dataset_with_progress(
        dataset_root,
        &gcs_auth_from_env(),
        report_progress,
    )
    .await
}

/// Configuration for [`run_worker`].
pub struct WorkerConfig {
    /// Data-root URI shared with the API server; the worker reads/writes index
    /// artifacts here while catalog and job state remain in Postgres.
    pub data_root: String,
    /// Embedding provider used for the index builds this worker runs.
    pub provider: Arc<dyn EmbeddingProvider>,
    /// Postgres URL of the control plane (catalog + job records).
    pub database_url: ControlPlaneDatabaseUrl,
    /// Worker name for logs (Temporal derives its own poller identity).
    pub worker_name: String,
    /// Capability class and worker-local resources for this process.
    pub execution: WorkerExecutionConfig,
    /// Maximum jobs executed concurrently; `None` uses the class default.
    pub activity_slots: Option<usize>,
    /// Optional self-termination bounds: elastic one-shot workers exit 0
    /// after N jobs or an idle window; the default runs forever.
    pub lifecycle_bounds: pareto_temporal::WorkerLifecycleBounds,
    /// When set, serve Prometheus worker metrics on this address at
    /// `/metrics` (see [`pareto_temporal::TemporalWorkerConfig`]).
    pub metrics_bind_address: Option<std::net::SocketAddr>,
}

/// Per-worker Postgres pool cap: an elastic fleet runs many worker processes
/// against one small Cloud SQL instance (`max_connections` ≈ 50), so each
/// worker keeps a small pool instead of sqlx's default 10. Workers touch the
/// catalog rarely (registration lookups), never under fan-out load.
const WORKER_DATABASE_MAX_CONNECTIONS: std::num::NonZeroU32 = match std::num::NonZeroU32::new(4) {
    Some(max_connections) => max_connections,
    None => unreachable!(),
};

/// Runs the worker role: polls the class's Temporal task queue forever and
/// executes each delivered job (index builds, exports, backfills) against the
/// shared data root. The delivery carries the spec; the executor's outcome IS
/// the job's terminal state, and redelivered attempts resume idempotent
/// artifacts (per-run build directories, completed export destinations).
///
/// # Errors
///
/// Returns a contextual error when the database, Temporal connection, storage
/// initialization, or the worker loop fails.
pub async fn run_worker(config: WorkerConfig) -> anyhow::Result<()> {
    let WorkerConfig {
        data_root,
        provider,
        database_url,
        worker_name,
        execution,
        activity_slots,
        lifecycle_bounds,
        metrics_bind_address,
    } = config;
    // Every class shells out to ffmpeg for at least one of its job kinds:
    // ingest preview ladders (gpu-embedding), preview transcode backfills
    // (gpu-media), and exports (cpu).
    match tokio::task::spawn_blocking(pareto_media::ensure_ffmpeg).await {
        Ok(Ok(())) => {}
        Ok(Err(media_error)) => {
            tracing::warn!(error = %media_error, "ffmpeg setup failed; jobs will retry on demand");
        }
        Err(join_error) => {
            tracing::warn!(error = %join_error, "ffmpeg setup task failed");
        }
    }

    let pool = pareto_jobs_postgres::connect_and_migrate_with_max_connections(
        &database_url,
        WORKER_DATABASE_MAX_CONNECTIONS,
    )
    .await
    .context("connecting to the control-plane database")?;
    let temporal_client = pareto_temporal::connect_client()
        .await
        .context("connecting to Temporal")?;
    // One env read serves both roles of this process: the epoch it stamps on
    // jobs it submits (publish-step backfills) and the epoch it proves when
    // the min-build fence checks its deliveries.
    let build_epoch = pareto_temporal::build_epoch_from_env();
    let state = AppState::with_control_plane(
        &data_root,
        provider,
        // The worker serves no HTTP; write gating is an API concern.
        WriteAccess::Open,
        Arc::new(pareto_jobs_postgres::PgCatalog::new(pool)),
        Arc::new(pareto_temporal::TemporalJobControlPlane::new(
            temporal_client,
            build_epoch,
        )),
    )
    .await
    .context("opening the worker data root")?;

    let worker_class = execution.worker_class();
    let activity_slots =
        activity_slots.unwrap_or_else(|| pareto_temporal::default_activity_slots(worker_class));
    tracing::info!(worker_name = %worker_name, ?worker_class, activity_slots, "pareto worker consuming the job queue");
    pareto_temporal::run_worker(
        pareto_temporal::TemporalWorkerConfig {
            worker_class,
            activity_slots,
            lifecycle_bounds,
            metrics_bind_address,
            worker_build_epoch: build_epoch,
        },
        worker::job_executor(state.clone(), execution.clone()),
        staged_worker::staged_step_executor(state, execution),
    )
    .await
}

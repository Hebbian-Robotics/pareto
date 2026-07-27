//! The staged-step executor: one named step in, that step's result out.
//!
//! [`staged_step_executor`] builds the [`StagedStepExecutor`] callback behind
//! `ParetoStagedJobWorkflow`'s activities. Every step is idempotent or
//! convergent — the plan freezes create-if-absent, chunks short-circuit on
//! their durable marker, finalize converges on redelivery, and publish is a
//! CAS that treats "already active" as success — so a step may be redelivered
//! at any point without corruption. There is no build-dir claiming, no
//! ownership token, and no cancellation fence: the content-addressed
//! directory plus the marker/CAS kernel replace all of them by construction.

use std::path::PathBuf;
use std::sync::Arc;

use pareto_index::{IndexManifest, IndexProgress};
use pareto_jobs::{
    JobExecutionFailure, JobKind, JobProgressReporter, StagedChunkRange, StagedChunkSummary,
    StagedPlanSummary, StagedStep, StagedStepExecutor, StagedStepRequest,
};
use pareto_lerobot::Dataset;

use crate::dto::RegisterDatasetRequest;
use crate::events::{EventBody, PUBLIC_INDEXING_FAILURE_MESSAGE};
use crate::registration::parse_registration;
use crate::state::AppState;
use crate::worker::{
    JobRunOutcome, index_build_failure_is_transient, precompute_consistency_sidecar,
    record_job_dataset_open_progress,
};

/// Environment override for the staged chunk grain
/// ([`pareto_index::DEFAULT_TARGET_CHUNK_EPISODES`] episodes otherwise).
const CHUNK_EPISODES_ENV_VAR: &str = "PARETO_INGEST_CHUNK_EPISODES";

/// Builds the one [`StagedStepExecutor`] shared by the production Temporal
/// worker and test harnesses.
#[must_use]
pub fn staged_step_executor(
    state: AppState,
    worker_execution: crate::WorkerExecutionConfig,
) -> StagedStepExecutor {
    Arc::new(move |request, reporter| {
        let state = state.clone();
        let worker_execution = worker_execution.clone();
        Box::pin(async move {
            match request.kind {
                JobKind::Ingest => Box::pin(run_ingest_step(state, request, reporter)).await,
                JobKind::Conversion => {
                    Box::pin(crate::pipeline_worker::run_conversion_step(
                        request,
                        reporter,
                        worker_execution,
                    ))
                    .await
                }
                JobKind::Acquisition => {
                    Box::pin(crate::pipeline_worker::run_acquisition_step(
                        request,
                        reporter,
                        worker_execution,
                    ))
                    .await
                }
                other_kind => Err(JobExecutionFailure::business_terminal(format!(
                    "job kind {other_kind:?} has no staged step executor"
                ))),
            }
        })
    })
}

async fn run_ingest_step(
    state: AppState,
    request: StagedStepRequest,
    reporter: Arc<dyn JobProgressReporter>,
) -> JobRunOutcome {
    match request.step.clone() {
        StagedStep::PlanBuild => run_plan_step(&state, &request, &reporter).await,
        StagedStep::BuildChunk {
            build_dir,
            chunk,
            attempt_id,
        } => run_embed_chunk_step(&state, &request, &reporter, &build_dir, chunk, attempt_id).await,
        StagedStep::FinalizeBuild { build_dir } => {
            run_finalize_step(&state, &request, &build_dir).await
        }
        StagedStep::PublishBuild { build_dir } => {
            run_publish_step(&state, &request, &reporter, &build_dir).await
        }
    }
}

/// Everything the dataset-facing steps (plan, chunk) derive from the spec:
/// the reopened dataset and the validated index configuration with the GPU
/// sidecar resolved, exactly as `build_index` submissions resolve them.
struct IngestStepContext {
    overwrite_requested: bool,
    dataset: Dataset,
    validated_config: pareto_index::ValidatedIndexConfig,
}

async fn open_ingest_step_context(
    state: &AppState,
    request: &StagedStepRequest,
    reporter: &Arc<dyn JobProgressReporter>,
) -> Result<IngestStepContext, JobExecutionFailure> {
    let register_request: RegisterDatasetRequest = serde_json::from_value(request.spec.clone())
        .map_err(|spec_error| {
            fail_staged_ingest(
                state,
                &request.dataset,
                &request.actor,
                format!("unreadable ingest job spec: {spec_error}"),
            )
        })?;
    let dataset_path = PathBuf::from(&register_request.path);
    let open_reporter = Arc::clone(reporter);
    let dataset = crate::open_registered_dataset_with_progress(&dataset_path, move |progress| {
        record_job_dataset_open_progress(open_reporter.as_ref(), "ingest", progress);
    })
    .await
    .map_err(|open_error| {
        // Opening a REGISTERED dataset fails for environmental reasons (this
        // worker's scratch dir, a storage blip), not spec reasons.
        JobExecutionFailure::transient(format!(
            "cannot open the dataset on this worker; redelivering: {open_error}"
        ))
    })?;
    let registration = parse_registration(&dataset, register_request).map_err(|parse_error| {
        fail_staged_ingest(
            state,
            &request.dataset,
            &request.actor,
            format!("{}: {}", parse_error.body.code, parse_error.body.message),
        )
    })?;
    let mut index_config = registration.index_config;
    match pareto_index::gpu_service_configs_from_env() {
        Ok(gpu_decode_config) => index_config.apply_gpu_service_configs(gpu_decode_config),
        Err(gpu_service_error) => {
            return Err(fail_staged_ingest(
                state,
                &request.dataset,
                &request.actor,
                // `:#` renders the full anyhow context chain in the operator-
                // facing failure message.
                format!("invalid GPU service ingest configuration: {gpu_service_error:#}"),
            ));
        }
    }
    let validated_config =
        pareto_index::ValidatedIndexConfig::try_from(index_config).map_err(|config_error| {
            fail_staged_ingest(
                state,
                &request.dataset,
                &request.actor,
                format!("invalid ingest configuration: {config_error}"),
            )
        })?;
    Ok(IngestStepContext {
        overwrite_requested: registration.overwrite_requested,
        dataset,
        validated_config,
    })
}

async fn run_plan_step(
    state: &AppState,
    request: &StagedStepRequest,
    reporter: &Arc<dyn JobProgressReporter>,
) -> JobRunOutcome {
    let context = open_ingest_step_context(state, request, reporter).await?;
    let index_root = state.index_storage(&request.dataset);
    let provider = state.provider();
    let plan_request = pareto_index::PlanIngestBuildRequest {
        dataset_id: request.dataset.dataset_id.as_str().to_owned(),
        source_fingerprint: context.dataset.root_identifier().display().to_string(),
        embed_model_id: provider.model_id().to_owned(),
        embed_dimensions: u32::try_from(provider.dimension()).map_err(|_| {
            JobExecutionFailure::business_terminal(format!(
                "embedding dimension {} exceeds u32 range",
                provider.dimension()
            ))
        })?,
        // An overwrite submission gets its own content address per RUN:
        // attempts within the run converge on it, a later overwrite
        // resubmission starts clean again.
        rebuild_salt: context.overwrite_requested.then(|| request.run_id.clone()),
        target_chunk_episodes: target_chunk_episodes(),
    };
    let staged_plan = pareto_index::plan_ingest_build(
        &context.dataset,
        &index_root,
        &context.validated_config,
        plan_request,
    )
    .await
    .map_err(|plan_error| classify_ingest_step_error(state, request, plan_error))?;

    serialize_step_result(StagedPlanSummary {
        build_dir: staged_plan.build_dir,
        chunks: staged_plan
            .chunks
            .iter()
            .map(|chunk| StagedChunkRange {
                chunk_index: chunk.chunk_index,
                start_position: chunk.start_position,
                end_position_exclusive: chunk.end_position_exclusive,
            })
            .collect(),
        total_episodes: staged_plan.total_episodes,
        already_complete: staged_plan.already_complete,
    })
}

async fn run_embed_chunk_step(
    state: &AppState,
    request: &StagedStepRequest,
    reporter: &Arc<dyn JobProgressReporter>,
    build_dir: &str,
    chunk: StagedChunkRange,
    attempt_id: String,
) -> JobRunOutcome {
    let context = open_ingest_step_context(state, request, reporter).await?;
    let index_root = state.index_storage(&request.dataset);
    let build_storage = index_root.child(build_dir);
    let progress_reporter = Arc::clone(reporter);
    let on_progress = move |progress: IndexProgress| {
        if let Ok(snapshot) = serde_json::to_value(&progress) {
            progress_reporter.record_progress(snapshot);
        }
    };
    let marker = pareto_index::embed_chunk(
        &context.dataset,
        state.provider(),
        &build_storage,
        &context.validated_config,
        pareto_index::EmbedChunkRequest {
            chunk: pareto_index::EpisodeChunk {
                chunk_index: chunk.chunk_index,
                start_position: chunk.start_position,
                end_position_exclusive: chunk.end_position_exclusive,
            },
            attempt_id,
        },
        &on_progress,
    )
    .await
    .map_err(|chunk_error| classify_ingest_step_error(state, request, chunk_error))?;

    serialize_step_result(StagedChunkSummary {
        chunk_index: marker.chunk_index,
        episodes: marker.episodes,
        frames_indexed: marker.frames_indexed,
        episodes_quarantined: marker.episodes_quarantined,
    })
}

async fn run_finalize_step(
    state: &AppState,
    request: &StagedStepRequest,
    build_dir: &str,
) -> JobRunOutcome {
    let index_root = state.index_storage(&request.dataset);
    let build_storage = index_root.child(build_dir);
    let report = pareto_index::finalize_build(&build_storage)
        .await
        .map_err(|finalize_error| classify_ingest_step_error(state, request, finalize_error))?;
    serialize_step_result(report)
}

async fn run_publish_step(
    state: &AppState,
    request: &StagedStepRequest,
    reporter: &Arc<dyn JobProgressReporter>,
    build_dir: &str,
) -> JobRunOutcome {
    let dataset_id = request.dataset.dataset_id.as_str();
    let index_root = state.index_storage(&request.dataset);
    let build_storage = index_root.child(build_dir);

    // Publishing an unsealed directory would activate a partial index; the
    // sealed manifest is finalize's LAST write, so its presence proves every
    // artifact it names is durable.
    let sealed_manifest = build_storage
        .get_json::<IndexManifest>("manifest.json")
        .await
        .map_err(|manifest_error| {
            JobExecutionFailure::transient(format!(
                "cannot read the build manifest before publication: {manifest_error}"
            ))
        })?
        .filter(pareto_index::IndexManifest::is_complete)
        .ok_or_else(|| {
            fail_staged_ingest(
                state,
                &request.dataset,
                &request.actor,
                format!("build directory {build_dir} has no sealed manifest; refusing to publish"),
            )
        })?;

    let already_active = pareto_index::read_active_pointer(&index_root)
        .await
        .map_err(|pointer_error| {
            JobExecutionFailure::transient(format!(
                "cannot read the active pointer: {pointer_error}"
            ))
        })?
        .is_some_and(|pointer| pointer.build_dir == build_dir);
    if !already_active {
        let expected_active = pareto_index::read_active_snapshot(&index_root)
            .await
            .map_err(|snapshot_error| {
                JobExecutionFailure::transient(format!(
                    "cannot snapshot the active pointer: {snapshot_error}"
                ))
            })?;
        if let Err(publish_error) =
            pareto_index::publish_build(&index_root, build_dir, &expected_active).await
        {
            // A lost CAS means another publisher moved the pointer since the
            // snapshot. A concurrent attempt of THIS build converged (fine);
            // any other build superseding us must never be clobbered.
            let winner = pareto_index::read_active_pointer(&index_root)
                .await
                .ok()
                .flatten();
            if winner.is_none_or(|pointer| pointer.build_dir != build_dir) {
                return Err(fail_staged_ingest(
                    state,
                    &request.dataset,
                    &request.actor,
                    format!(
                        "index built but publication lost to another publisher: {publish_error}"
                    ),
                ));
            }
        }
    }
    state.invalidate_index_cache(&request.dataset).await;

    // Publication schedules NO derived-artifact backfills: preview and RRD
    // elaborations are experimental and not critical for most datasets, and
    // per-episode fan-out can enqueue thousands of jobs ahead of
    // operator-submitted work. Operators opt in
    // explicitly with `pareto backfill previews|rrd|all`.

    let frames_indexed = sealed_manifest.total_frames_indexed;
    state.emit_event(
        &request.dataset.scope,
        &request.actor,
        EventBody::DatasetIndexed {
            id: dataset_id.to_owned(),
            frames_indexed,
        },
    );

    precompute_consistency_sidecar_best_effort(dataset_id, &build_storage, request, reporter).await;

    serde_json::to_value(IndexProgress::Finished { frames_indexed }).map_err(|serialize_error| {
        JobExecutionFailure::transient(format!(
            "cannot serialize the ingest result: {serialize_error}"
        ))
    })
}

/// Best-effort consistency precompute: needs the raw dataset, so when this
/// worker cannot open it the serve path computes on demand instead.
async fn precompute_consistency_sidecar_best_effort(
    dataset_id: &str,
    build_storage: &pareto_storage::Storage,
    request: &StagedStepRequest,
    reporter: &Arc<dyn JobProgressReporter>,
) {
    let Ok(register_request) =
        serde_json::from_value::<RegisterDatasetRequest>(request.spec.clone())
    else {
        return;
    };
    let dataset_path = PathBuf::from(&register_request.path);
    match crate::open_registered_dataset_with_progress(&dataset_path, |_| {}).await {
        Ok(dataset) => {
            precompute_consistency_sidecar(dataset_id, build_storage, &dataset, reporter).await;
        }
        Err(open_error) => tracing::warn!(
            dataset_id,
            error = %open_error,
            "skipping consistency precompute: cannot open the raw dataset here"
        ),
    }
}

/// Classifies one failed ingest step with the shared transient-vs-terminal
/// taxonomy; terminal failures also emit the product-facing failure event.
fn classify_ingest_step_error(
    state: &AppState,
    request: &StagedStepRequest,
    step_error: pareto_index::IndexError,
) -> JobExecutionFailure {
    if index_build_failure_is_transient(&step_error) {
        JobExecutionFailure::transient(step_error.to_string())
    } else {
        fail_staged_ingest(
            state,
            &request.dataset,
            &request.actor,
            step_error.to_string(),
        )
    }
}

/// Records the product-facing failure event and returns the terminal
/// failure. The staged path keeps no in-process indexing runtime — dataset
/// status derives from the catalog, the control plane, and the manifest.
fn fail_staged_ingest(
    state: &AppState,
    dataset: &pareto_api_types::ScopedDatasetId,
    actor: &str,
    error_message: String,
) -> JobExecutionFailure {
    let dataset_id = dataset.dataset_id.as_str();
    tracing::error!(dataset_id, error = %error_message, "staged ingest step failed");
    state.emit_event(
        &dataset.scope,
        actor,
        EventBody::DatasetIndexFailed {
            id: dataset_id.to_owned(),
            error: PUBLIC_INDEXING_FAILURE_MESSAGE.to_owned(),
        },
    );
    JobExecutionFailure::business_terminal(error_message)
}

fn serialize_step_result<StepResult: serde::Serialize>(result: StepResult) -> JobRunOutcome {
    serde_json::to_value(result).map_err(|serialize_error| {
        JobExecutionFailure::transient(format!(
            "cannot serialize the staged step result: {serialize_error}"
        ))
    })
}

/// The chunk grain: [`CHUNK_EPISODES_ENV_VAR`] when set and positive,
/// [`pareto_index::DEFAULT_TARGET_CHUNK_EPISODES`] otherwise. Only NEW plans
/// consume it — frozen plans keep their partition forever.
fn target_chunk_episodes() -> u64 {
    std::env::var(CHUNK_EPISODES_ENV_VAR)
        .ok()
        .and_then(|raw_value| raw_value.parse::<u64>().ok())
        .filter(|&parsed| parsed > 0)
        .unwrap_or(pareto_index::DEFAULT_TARGET_CHUNK_EPISODES)
}

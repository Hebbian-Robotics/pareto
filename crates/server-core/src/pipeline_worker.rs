//! Execution of capability-isolated acquisition and conversion jobs.
//!
//! external media conversion is episode-artifact based: the durable unit of work is one
//! immutable one-episode `LeRobot` fragment staged in object storage. Prepared
//! `LeRobot` normalization runs on CPU, preserves packed video bytes, publishes
//! files create-if-absent, and seals the same whole-conversion manifest last.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use futures::{StreamExt, stream};
use serde::{Deserialize, Serialize};
use pareto_acquisition::{
    ACQUISITION_PLAN_VERSION, AcquisitionChunkRange, AcquisitionError, AcquisitionManifest,
    AcquisitionPlan, AcquisitionProgress, DEFAULT_TARGET_CHUNK_FILES,
    HuggingFaceAcquisitionSettings, HuggingFaceRepoType, MaterializationProgress,
    acquire_hugging_face, acquisition_manifest_key, finalize_staged_acquisition,
    freeze_acquisition_plan, materialize_acquisition_selection, partition_files_into_chunks,
    read_acquisition_manifest, read_frozen_acquisition_plan, validate_pinned_revision,
};
use pareto_dataset_ingestion::{
    DatasetIngestionError, PackedSubsetPlan, PreparedSubsetSpec, plan_prepared_subset,
};
use pareto_jobs::{
    JobExecutionFailure, JobExecutionRequest, JobProgressReporter, StagedChunkRange,
    StagedChunkSummary, StagedPlanSummary, StagedStep, StagedStepRequest, canonical_spec_hash,
};
use pareto_lerobot::{Dataset, DatasetOpenProgress, DatasetSource, LerobotError};
use pareto_storage::{PutOutcome, Storage};

use crate::dataset_pipeline::{
    MediaConverterSpec, AcquisitionJobSpec, ConversionJobSpec, DatasetConverterSpec,
    PreparedLerobotSubsetSpec, ResolvedAcquisitionJobSpec, ResolvedConversionJobSpec,
};
use crate::{WorkerExecutionConfig, gcs_auth_from_env};

/// The outcome type both pipeline runners return: the terminal result recorded
/// as the job's final progress, or a typed failure.
type PipelineRunOutcome = Result<serde_json::Value, JobExecutionFailure>;

/// Logs and shapes one deterministic pipeline failure.
fn fail_pipeline_job(request: &JobExecutionRequest, error: String) -> JobExecutionFailure {
    tracing::error!(
        job_id = %request.job_id,
        job_kind = ?request.kind,
        %error,
        "dataset pipeline job failed"
    );
    JobExecutionFailure::business_terminal(error)
}

const CONVERSION_MANIFEST_VERSION: u32 = 1;
const CONVERSION_MANIFEST_KEY: &str = "_pareto_conversion_manifest.json";
/// Staging namespace inside the dataset destination; underscore-prefixed so it
/// reads as bookkeeping next to the final `meta/`, `data/`, `videos/` trees.
const CONVERSION_STAGING_PREFIX: &str = "_conversion";
const CONVERSION_PLAN_VERSION: u32 = 1;
const EPISODE_COMPLETION_VERSION: u32 = 1;
/// Handoff-document version shared with the pareto-media-converter CLI.
const EPISODES_FILE_VERSION: u32 = 1;
/// Marker the Python converter seals each local fragment with.
const LOCAL_FRAGMENT_MARKER_NAME: &str = "_fragment.json";
const FRAGMENT_UPLOAD_SWEEP_INTERVAL: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ConversionJobProgress {
    Materializing {
        progress: MaterializationProgress,
    },
    Planning,
    DatasetOpening {
        stage: PreparedDatasetOpenStage,
        progress: PreparedDatasetOpenProgress,
    },
    Converting {
        sealed_episodes: usize,
        total_episodes: usize,
    },
    Finalizing {
        converted_episodes: usize,
        skipped_episodes: usize,
    },
    Publishing {
        published_files: usize,
        total_files: usize,
        published_bytes: u64,
    },
    RelocatingVideos {
        relocated_files: usize,
        total_files: usize,
    },
    Finished {
        manifest_key: String,
        total_files: usize,
        total_bytes: u64,
        conversion_summary: serde_json::Value,
    },
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum PreparedDatasetOpenStage {
    PlanningSourceDataset,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum PreparedDatasetOpenProgress {
    MetadataObjectListingAdvanced {
        objects_discovered: u64,
    },
    MetadataObjectsListed {
        total_objects: u64,
    },
    MetadataObjectDownloadAdvanced {
        object_ordinal: u64,
        total_objects: u64,
        bytes_downloaded: u64,
    },
    MetadataObjectDownloaded {
        completed_objects: u64,
        total_objects: u64,
    },
    EpisodeMetadataRowsParsed {
        rows_parsed: u64,
    },
    EpisodeAnnotationRowsParsed {
        rows_parsed: u64,
    },
}

impl From<DatasetOpenProgress> for PreparedDatasetOpenProgress {
    fn from(progress: DatasetOpenProgress) -> Self {
        match progress {
            DatasetOpenProgress::MetadataObjectListingAdvanced { objects_discovered } => {
                Self::MetadataObjectListingAdvanced { objects_discovered }
            }
            DatasetOpenProgress::MetadataObjectsListed { total_objects } => {
                Self::MetadataObjectsListed { total_objects }
            }
            DatasetOpenProgress::MetadataObjectDownloadAdvanced {
                object_ordinal,
                total_objects,
                bytes_downloaded,
            } => Self::MetadataObjectDownloadAdvanced {
                object_ordinal,
                total_objects,
                bytes_downloaded,
            },
            DatasetOpenProgress::MetadataObjectDownloaded {
                completed_objects,
                total_objects,
            } => Self::MetadataObjectDownloaded {
                completed_objects,
                total_objects,
            },
            DatasetOpenProgress::EpisodeMetadataRowsParsed { rows_parsed } => {
                Self::EpisodeMetadataRowsParsed { rows_parsed }
            }
            DatasetOpenProgress::EpisodeAnnotationRowsParsed { rows_parsed } => {
                Self::EpisodeAnnotationRowsParsed { rows_parsed }
            }
        }
    }
}

/// Completion marker for the whole conversion, written last at the dataset
/// destination root. Its presence makes re-delivery of a finished job a no-op.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ConversionManifest {
    version: u32,
    job_id: String,
    dataset_id: String,
    acquisition_id: String,
    converter: DatasetConverterSpec,
    total_files: usize,
    total_bytes: u64,
    conversion_summary: serde_json::Value,
}

/// One episode named by the frozen conversion plan.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
struct PlanEpisode {
    task: String,
    episode_dir: String,
}

impl PlanEpisode {
    fn describe(&self) -> String {
        format!("{}/{}", self.task, self.episode_dir)
    }

    /// The episode's one source object inside the acquisition — everything
    /// the converter reads per episode is this mcap.
    /// The external converter must accept this source path in its episode handoff.
    fn mcap_source_path(&self) -> String {
        format!("data/train/{}/{}/episode.mcap", self.task, self.episode_dir)
    }
}

/// The frozen conversion plan: episode order, fps, and configuration are fixed
/// once (create-if-absent) so every attempt and every worker converges.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ConversionPlan {
    version: u32,
    acquisition_id: String,
    resolved_revision: String,
    config_hash: String,
    fps: u32,
    probe_episode: String,
    episodes: Vec<PlanEpisode>,
}

/// Durable per-episode checkpoint, written create-if-absent AFTER every file
/// of the winning attempt is uploaded and never modified afterwards.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct EpisodeCompletion {
    version: u32,
    /// The `{run_id}-{attempt}` whose immutable prefix holds the fragment.
    attempt: String,
    #[serde(flatten)]
    outcome: EpisodeCompletionOutcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum EpisodeCompletionOutcome {
    Converted {
        frame_count: u64,
        files: Vec<FragmentFile>,
    },
    Skipped {
        reason: String,
    },
}

/// One uploaded fragment file, relative to the winning attempt prefix.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct FragmentFile {
    path: String,
    size_bytes: u64,
}

/// The seal the Python converter writes last into each local fragment dir.
#[derive(Debug, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum LocalFragmentSeal {
    Converted { frame_count: u64 },
    Skipped { reason: String },
}

#[derive(Debug, Deserialize)]
struct FpsProbeOutput {
    version: u32,
    fps: u32,
    probe_task: String,
    probe_episode_dir: String,
}

/// What one `probe-fps` invocation concluded. "None of these candidates has a
/// recognized station" is a probe RESULT (the worker extends the candidate
/// window and probes on), not a converter failure — corrupt mcaps still exit
/// nonzero. Untagged: the variants require disjoint fields.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum FpsProbeOutcome {
    Found(FpsProbeOutput),
    NoFpsCapableStationInCandidates {
        #[allow(dead_code)]
        no_fps_capable_station_in_candidates: bool,
    },
}

#[derive(Debug, Deserialize)]
struct VideoRelocationMap {
    version: u32,
    relocations: Vec<VideoRelocationEntry>,
}

#[derive(Debug, Deserialize)]
struct VideoRelocationEntry {
    fragment_root: String,
    fragment_path: String,
    final_path: String,
}

#[derive(Serialize)]
struct EpisodesFile<'a> {
    version: u32,
    episodes: &'a [PlanEpisode],
}

/// Deterministic staging key layout under the dataset destination root.
struct ConversionStaging {
    root: String,
}

impl ConversionStaging {
    fn for_config_hash(config_hash: &str) -> Self {
        Self {
            root: format!("{CONVERSION_STAGING_PREFIX}/{config_hash}"),
        }
    }

    fn plan_key(&self) -> String {
        format!("{}/plan.json", self.root)
    }

    fn episode_key(&self, episode: &PlanEpisode) -> String {
        format!(
            "{}/episodes/{}/{}",
            self.root, episode.task, episode.episode_dir
        )
    }

    fn completion_marker_key(&self, episode: &PlanEpisode) -> String {
        format!("{}/complete.json", self.episode_key(episode))
    }

    fn attempt_file_key(&self, episode: &PlanEpisode, attempt: &str, file_path: &str) -> String {
        format!("{}/{}/{}", self.episode_key(episode), attempt, file_path)
    }
}

/// Hash pinning a staging namespace to one (acquisition, converter) identity,
/// so a respecified conversion stages fresh instead of mixing artifacts.
fn conversion_config_hash(acquisition_id: &str, converter: &DatasetConverterSpec) -> String {
    canonical_spec_hash(&serde_json::json!({
        "acquisition_id": acquisition_id,
        "converter": converter,
    }))
}

#[derive(Debug)]
struct LocalDatasetFile {
    path: PathBuf,
    storage_key: String,
    size_bytes: u64,
}

/// Compact terminal result of an acquisition job. The full manifest lives
/// durably in object storage (read via `read_acquisition_manifest`); the job
/// result must stay under Temporal's payload cap regardless of file count,
/// so it carries counts plus the manifest's storage pointer, never the
/// per-object entries.
#[derive(Debug, Serialize)]
struct AcquisitionJobResult {
    acquisition_id: String,
    repo_id: String,
    resolved_revision: String,
    total_files: usize,
    total_bytes: u64,
    /// Storage key of the durable manifest, relative to the destination root.
    manifest_key: String,
}

impl AcquisitionJobResult {
    fn from_manifest(manifest: &AcquisitionManifest) -> Self {
        Self {
            acquisition_id: manifest.acquisition_id.clone(),
            repo_id: manifest.repo_id.clone(),
            resolved_revision: manifest.resolved_revision.clone(),
            total_files: manifest.objects.len(),
            total_bytes: manifest
                .objects
                .iter()
                .map(|object| object.size_bytes)
                .sum(),
            manifest_key: acquisition_manifest_key(&manifest.acquisition_id),
        }
    }
}

fn serialize_acquisition_job_result(manifest: &AcquisitionManifest) -> PipelineRunOutcome {
    serde_json::to_value(AcquisitionJobResult::from_manifest(manifest)).map_err(|serialize_error| {
        JobExecutionFailure::transient(format!(
            "cannot serialize acquisition result: {serialize_error}"
        ))
    })
}

/// Executes one exact-file acquisition using only acquisition-worker resources.
/// Environment override for the staged acquisition chunk grain
/// ([`DEFAULT_TARGET_CHUNK_FILES`] files otherwise).
const ACQUISITION_CHUNK_FILES_ENV_VAR: &str = "PARETO_ACQUISITION_CHUNK_FILES";

/// Runs ONE staged acquisition step. The plan freezes the sorted file
/// selection plus its chunk partition; each chunk is a complete
/// mini-acquisition under a chunk-scoped id, so it reuses the whole transfer
/// kernel (batch checkpointing, revision pinning) and its sealed manifest IS
/// the chunk's durable marker — redelivery and re-runs converge. The finalize
/// verifies every chunk manifest and seals the parent manifest, which is the
/// terminal artifact (acquisition has no publish step).
pub(crate) async fn run_acquisition_step(
    staged: StagedStepRequest,
    reporter: Arc<dyn JobProgressReporter>,
    worker_execution: WorkerExecutionConfig,
) -> PipelineRunOutcome {
    let request = job_request_from_staged(&staged);
    let WorkerExecutionConfig::Cpu {
        scratch_dir,
        hugging_face_command,
    } = worker_execution
    else {
        // Task-queue isolation makes this unreachable; a misrouted delivery is
        // an infrastructure problem, not a business outcome.
        return Err(JobExecutionFailure::transient(format!(
            "acquisition step for {} reached a worker without acquisition resources",
            request.job_id
        )));
    };
    let spec: AcquisitionJobSpec = match serde_json::from_value(request.spec.clone()) {
        Ok(spec) => spec,
        Err(parse_error) => {
            return Err(fail_pipeline_job(
                &request,
                format!("invalid acquisition job spec: {parse_error}"),
            ));
        }
    };
    let resolved = match spec.resolve() {
        Ok(resolved) => resolved,
        Err(validation_error) => {
            return Err(fail_pipeline_job(
                &request,
                format!("invalid acquisition job spec: {validation_error}"),
            ));
        }
    };
    let storage = match Storage::open(&resolved.destination_root, &gcs_auth_from_env()) {
        Ok(storage) => storage,
        Err(storage_error) => {
            return Err(fail_pipeline_job(
                &request,
                format!("cannot open acquisition destination: {storage_error}"),
            ));
        }
    };
    match staged.step {
        StagedStep::PlanBuild => acquisition_plan_step(&request, &storage, &resolved).await,
        StagedStep::BuildChunk { chunk, .. } => {
            let settings = HuggingFaceAcquisitionSettings {
                scratch_dir,
                command: hugging_face_command,
                batch_size: resolved.batch_size.get(),
                max_download_workers: resolved.max_download_workers.get(),
                max_upload_workers: resolved.max_upload_workers.get(),
                xet_high_performance: resolved.xet_high_performance,
                keep_staging_files: false,
                transfer_stall_timeout: pareto_acquisition::DEFAULT_TRANSFER_STALL_TIMEOUT,
            };
            acquisition_chunk_step(&request, &reporter, &storage, &resolved, chunk, settings).await
        }
        StagedStep::FinalizeBuild { .. } => {
            acquisition_finalize_step(&request, &storage, &resolved).await
        }
        StagedStep::PublishBuild { .. } => Err(fail_pipeline_job(
            &request,
            "acquisition has no publish step: the sealed manifest is the terminal artifact"
                .to_owned(),
        )),
    }
}

async fn acquisition_plan_step(
    request: &JobExecutionRequest,
    storage: &Storage,
    resolved: &ResolvedAcquisitionJobSpec,
) -> PipelineRunOutcome {
    let acquisition_id = &resolved.acquisition_id;
    let build_dir = format!("acquisitions/{acquisition_id}");
    let manifest_key = acquisition_manifest_key(acquisition_id);
    let sealed_manifest = storage
        .get_json::<AcquisitionManifest>(&manifest_key)
        .await
        .map_err(|storage_error| {
            JobExecutionFailure::transient(format!(
                "cannot read the acquisition manifest: {storage_error}"
            ))
        })?;
    if sealed_manifest.is_some() {
        return serialize_staged_step_result(StagedPlanSummary {
            build_dir,
            chunks: Vec::new(),
            total_episodes: 0,
            already_complete: true,
        });
    }
    if let Err(revision_error) = validate_pinned_revision(&resolved.revision) {
        return Err(fail_pipeline_job(request, revision_error.to_string()));
    }
    let staged_files_key = &resolved.requested_files_key;
    let selected_files = storage
        .get_json::<Vec<String>>(staged_files_key)
        .await
        .map_err(|storage_error| {
            JobExecutionFailure::transient(format!(
                "cannot read the staged file list: {storage_error}"
            ))
        })?
        .ok_or_else(|| {
            fail_pipeline_job(
                request,
                format!("no staged file list exists at {staged_files_key:?} for this acquisition"),
            )
        })?;
    // The FULL request validates once here (id charset, path safety, dedupe,
    // sorted canonical order) — the frozen plan inherits its canonical list.
    let validated_request = match (pareto_acquisition::HuggingFaceAcquisitionRequest {
        acquisition_id: acquisition_id.clone(),
        repo_id: resolved.repo_id.clone(),
        repo_type: resolved.repo_type,
        revision: resolved.revision.clone(),
        files: selected_files,
    })
    .normalized()
    {
        Ok(validated_request) => validated_request,
        Err(request_error) => {
            return Err(fail_pipeline_job(request, request_error.to_string()));
        }
    };
    let files: Vec<String> = validated_request.files().map(str::to_owned).collect();
    let target_chunk_files = std::env::var(ACQUISITION_CHUNK_FILES_ENV_VAR)
        .ok()
        .and_then(|raw_target| raw_target.parse::<u64>().ok())
        .filter(|&target| target > 0)
        .unwrap_or(DEFAULT_TARGET_CHUNK_FILES);
    let chunk_ranges = partition_files_into_chunks(files.len() as u64, target_chunk_files);
    let proposed_plan = AcquisitionPlan {
        version: ACQUISITION_PLAN_VERSION,
        acquisition_id: acquisition_id.clone(),
        repo_id: resolved.repo_id.clone(),
        repo_type: resolved.repo_type,
        revision: resolved.revision.clone(),
        files,
        chunk_ranges,
    };
    let frozen_plan = freeze_acquisition_plan(storage, proposed_plan)
        .await
        .map_err(|freeze_error| acquisition_step_failure(request, &freeze_error))?;
    let chunks = frozen_plan
        .chunk_ranges
        .iter()
        .map(|range| StagedChunkRange {
            chunk_index: range.chunk_index,
            start_position: range.start_position,
            end_position_exclusive: range.end_position_exclusive,
        })
        .collect();
    serialize_staged_step_result(StagedPlanSummary {
        build_dir,
        chunks,
        // Acquisition counts FILES where ingest counts episodes; the staged
        // wire summary is unit-agnostic by design.
        total_episodes: u32::try_from(frozen_plan.files.len()).unwrap_or(u32::MAX),
        already_complete: false,
    })
}

async fn acquisition_chunk_step(
    request: &JobExecutionRequest,
    reporter: &Arc<dyn JobProgressReporter>,
    storage: &Storage,
    resolved: &ResolvedAcquisitionJobSpec,
    chunk: StagedChunkRange,
    settings: HuggingFaceAcquisitionSettings,
) -> PipelineRunOutcome {
    let plan = read_frozen_acquisition_plan(storage, &resolved.acquisition_id)
        .await
        .map_err(|plan_error| acquisition_step_failure(request, &plan_error))?;
    let chunk_request = plan
        .chunk_request(AcquisitionChunkRange {
            chunk_index: chunk.chunk_index,
            start_position: chunk.start_position,
            end_position_exclusive: chunk.end_position_exclusive,
        })
        .map_err(|range_error| acquisition_step_failure(request, &range_error))?;
    let report_progress = |progress: AcquisitionProgress| {
        send_serialized_progress(reporter.as_ref(), progress);
    };
    // The transfer kernel's early return on the chunk's sealed manifest IS
    // the chunk-marker fast path; mid-chunk redelivery resumes off the
    // chunk-scoped batch state.
    match acquire_hugging_face(chunk_request, storage, &settings, &report_progress).await {
        Ok(chunk_manifest) => serialize_staged_step_result(StagedChunkSummary {
            chunk_index: chunk.chunk_index,
            // Files where ingest counts episodes; bytes where it counts
            // frame rows.
            episodes: u32::try_from(chunk_manifest.objects.len()).unwrap_or(u32::MAX),
            frames_indexed: chunk_manifest.total_bytes,
            episodes_quarantined: 0,
        }),
        Err(acquisition_error) => Err(acquisition_step_failure(request, &acquisition_error)),
    }
}

async fn acquisition_finalize_step(
    request: &JobExecutionRequest,
    storage: &Storage,
    resolved: &ResolvedAcquisitionJobSpec,
) -> PipelineRunOutcome {
    let plan = read_frozen_acquisition_plan(storage, &resolved.acquisition_id)
        .await
        .map_err(|plan_error| acquisition_step_failure(request, &plan_error))?;
    match finalize_staged_acquisition(storage, &plan).await {
        Ok(manifest) => serialize_acquisition_job_result(&manifest),
        Err(finalize_error) => Err(acquisition_step_failure(request, &finalize_error)),
    }
}

/// Transfer-layer failures (subprocess stall/exit, storage or filesystem
/// hiccups) are infrastructure: redelivery resumes from durable state.
/// Everything else is a real defect in the request, the frozen plan, or the
/// source repository.
fn acquisition_step_failure(
    request: &JobExecutionRequest,
    acquisition_error: &AcquisitionError,
) -> JobExecutionFailure {
    match acquisition_error {
        AcquisitionError::TransferStalled { .. }
        | AcquisitionError::TransferFailed { .. }
        | AcquisitionError::TransferLaunch { .. }
        | AcquisitionError::Storage(_)
        | AcquisitionError::Io { .. } => {
            tracing::warn!(
                job_id = %request.job_id,
                error = %acquisition_error,
                "acquisition step failed transiently; redelivery resumes from durable state"
            );
            JobExecutionFailure::transient(acquisition_error.to_string())
        }
        _ => fail_pipeline_job(request, acquisition_error.to_string()),
    }
}

/// Local filesystem layout for one conversion delivery.
struct ConversionWorkspace {
    /// Materialized immutable sources, shared across runs and attempts of the
    /// same acquisition (size-checked reuse makes sharing safe).
    sources_dir: PathBuf,
    /// Run-scoped scratch: fragments and finalize inputs. A fresh submission
    /// gets a fresh directory so stale fragments from an older spec can never
    /// leak into a new staging namespace.
    run_dir: PathBuf,
}

impl ConversionWorkspace {
    fn for_request(work_dir: &Path, request: &JobExecutionRequest, acquisition_id: &str) -> Self {
        Self {
            sources_dir: work_dir
                .join("sources")
                .join(filesystem_safe_component(acquisition_id)),
            run_dir: work_dir.join("runs").join(format!(
                "{}-{}",
                filesystem_safe_component(&request.job_id),
                filesystem_safe_component(&request.run_id)
            )),
        }
    }

    fn fragments_dir(&self) -> PathBuf {
        self.run_dir.join("fragments")
    }

    fn finalize_fragments_dir(&self) -> PathBuf {
        self.run_dir.join("finalize/fragments")
    }

    fn finalize_dataset_dir(&self) -> PathBuf {
        self.run_dir.join("finalize/dataset")
    }

    /// One range activity's private scratch: sibling chunks on the same
    /// worker (and stale attempts of this chunk) can never collide with it,
    /// so the exporter's non-empty-destination refusal cannot trip.
    fn chunk_scratch_dir(&self, chunk_index: u32) -> PathBuf {
        self.run_dir.join(format!("chunks/{chunk_index:05}"))
    }

    /// The export target inside [`Self::chunk_scratch_dir`].
    fn chunk_export_dir(&self, chunk_index: u32) -> PathBuf {
        self.chunk_scratch_dir(chunk_index).join("dataset")
    }
}

fn filesystem_safe_component(raw: &str) -> String {
    raw.chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.') {
                character
            } else {
                '-'
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Staged conversion steps
// ---------------------------------------------------------------------------

/// Environment override for the conversion chunk grain (episodes per chunk).
const CONVERSION_CHUNK_EPISODES_ENV_VAR: &str = "PARETO_CONVERSION_CHUNK_EPISODES";

/// Default episode count per conversion chunk: tens of minutes of GPU
/// transcode per retry unit, never days.
const DEFAULT_CONVERSION_CHUNK_EPISODES: u64 = 100;

fn conversion_chunk_episodes() -> u64 {
    std::env::var(CONVERSION_CHUNK_EPISODES_ENV_VAR)
        .ok()
        .and_then(|raw_value| raw_value.parse::<u64>().ok())
        .filter(|&parsed| parsed > 0)
        .unwrap_or(DEFAULT_CONVERSION_CHUNK_EPISODES)
}

/// Skipped-episode budget of one conversion: mirroring the ingest
/// quarantine budget, mass skipping means a systemic converter problem,
/// never data edges.
fn conversion_skip_budget(total_episodes: usize) -> usize {
    (total_episodes / 100).max(8)
}

/// Rebuilds the executor-contract request every existing conversion helper
/// takes. The fields are identical; per-step deliveries carry no prior
/// progress.
fn job_request_from_staged(staged: &StagedStepRequest) -> JobExecutionRequest {
    JobExecutionRequest {
        dataset: staged.dataset.clone(),
        job_id: staged.job_id.clone(),
        run_id: staged.run_id.clone(),
        kind: staged.kind,
        spec: staged.spec.clone(),
        actor: staged.actor.clone(),
        attempt_number: staged.attempt_number,
        prior_progress: None,
    }
}

fn serialize_staged_step_result<StepResult: Serialize>(result: StepResult) -> PipelineRunOutcome {
    serde_json::to_value(result).map_err(|serialize_error| {
        JobExecutionFailure::transient(format!(
            "cannot serialize the conversion step result: {serialize_error}"
        ))
    })
}

/// Runs ONE staged conversion step. external media conversions get real chunk-grain
/// durability (per-episode markers already exist; a chunk is a contiguous
/// range of the frozen plan). The PREPARED converter is BRIDGED as a
/// chunkless staged job until its per-episode-range materializer lands:
/// its plan returns no chunks and finalize runs the whole existing
/// (internally idempotent) pass.
pub(crate) async fn run_conversion_step(
    staged: StagedStepRequest,
    reporter: Arc<dyn JobProgressReporter>,
    worker_execution: WorkerExecutionConfig,
) -> PipelineRunOutcome {
    let request = job_request_from_staged(&staged);
    let spec: ConversionJobSpec = match serde_json::from_value(request.spec.clone()) {
        Ok(spec) => spec,
        Err(parse_error) => {
            return Err(fail_pipeline_job(
                &request,
                format!("invalid conversion job spec: {parse_error}"),
            ));
        }
    };
    let resolved = match spec.resolve() {
        Ok(resolved) => resolved,
        Err(validation_error) => {
            return Err(fail_pipeline_job(
                &request,
                format!("invalid conversion job spec: {validation_error}"),
            ));
        }
    };
    match resolved.converter.clone() {
        DatasetConverterSpec::MediaConverter(_) => match staged.step.clone() {
            StagedStep::PlanBuild => {
                media_plan_step(&request, &reporter, worker_execution, resolved).await
            }
            StagedStep::BuildChunk { chunk, .. } => {
                media_chunk_step(&request, &reporter, worker_execution, resolved, chunk).await
            }
            StagedStep::FinalizeBuild { .. } => {
                media_finalize_step(&request, &reporter, worker_execution, resolved).await
            }
            StagedStep::PublishBuild { .. } => Err(fail_pipeline_job(
                &request,
                "conversion has no publish step; the sealed manifest is the terminal artifact"
                    .to_owned(),
            )),
        },
        DatasetConverterSpec::PreparedLerobotSubset(prepared_spec) => match staged.step.clone() {
            StagedStep::PlanBuild => {
                prepared_plan_step(
                    &request,
                    &reporter,
                    worker_execution,
                    &resolved,
                    &prepared_spec,
                )
                .await
            }
            StagedStep::BuildChunk { chunk, .. } => {
                prepared_chunk_step(
                    &request,
                    &reporter,
                    worker_execution,
                    &resolved,
                    &prepared_spec,
                    chunk,
                )
                .await
            }
            StagedStep::FinalizeBuild { .. } => {
                prepared_finalize_step(
                    &request,
                    &reporter,
                    worker_execution,
                    &resolved,
                    &prepared_spec,
                )
                .await
            }
            StagedStep::PublishBuild { .. } => Err(fail_pipeline_job(
                &request,
                "conversion has no publish step; the sealed manifest is the terminal artifact"
                    .to_owned(),
            )),
        },
    }
}

/// Destructures the CPU worker scratch dir or classifies the misroute.
fn cpu_scratch_dir(
    request: &JobExecutionRequest,
    worker_execution: WorkerExecutionConfig,
) -> Result<PathBuf, JobExecutionFailure> {
    let WorkerExecutionConfig::Cpu { scratch_dir, .. } = worker_execution else {
        return Err(JobExecutionFailure::transient(format!(
            "prepared conversion step for {} reached a worker without CPU scratch",
            request.job_id
        )));
    };
    Ok(scratch_dir)
}

/// The durable marker one prepared range seals AFTER every final-key put of
/// its artifacts succeeded. Written create-if-absent; the first attempt
/// wins the range.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PreparedRangeCompletion {
    version: u32,
    chunk_index: u32,
    episodes: u32,
    frames: u64,
    files: usize,
    bytes: u64,
}

const PREPARED_RANGE_COMPLETION_VERSION: u32 = 1;

fn prepared_range_marker_key(staging: &ConversionStaging, chunk_index: u32) -> String {
    format!("{}/ranges/{chunk_index:05}.json", staging.root)
}

/// Freezes (or adopts) the prepared subset plan into the staging namespace
/// and returns the chunk partition the workflow drives. Planning needs the
/// whole source once (inventory + validation); chunks later materialize
/// only their own ranges.
// One linear stage sequence; splitting it would scatter the ordering
// contract, same as the external media steps.
#[allow(clippy::too_many_lines)]
async fn prepared_plan_step(
    request: &JobExecutionRequest,
    reporter: &Arc<dyn JobProgressReporter>,
    worker_execution: WorkerExecutionConfig,
    resolved: &ResolvedConversionJobSpec,
    prepared_spec: &PreparedLerobotSubsetSpec,
) -> PipelineRunOutcome {
    let scratch_dir = cpu_scratch_dir(request, worker_execution)?;
    let (source_storage, destination_storage) = conversion_storages(request, resolved)?;
    let config_hash = conversion_config_hash(&resolved.acquisition_id, &resolved.converter);
    let staging = ConversionStaging::for_config_hash(&config_hash);

    if read_existing_conversion_manifest(&destination_storage, request)
        .await?
        .is_some()
    {
        return serialize_staged_step_result(StagedPlanSummary {
            build_dir: staging.root.clone(),
            chunks: Vec::new(),
            total_episodes: 0,
            already_complete: true,
        });
    }

    send_serialized_progress(reporter.as_ref(), ConversionJobProgress::Planning);
    let existing_plan = destination_storage
        .get_json::<PackedSubsetPlan>(&staging.plan_key())
        .await
        .map_err(|storage_error| {
            JobExecutionFailure::transient(format!("cannot read conversion plan: {storage_error}"))
        })?;
    let plan = if let Some(plan) = existing_plan {
        plan
    } else {
        let acquisition_manifest =
            read_acquisition_manifest(&source_storage, &resolved.acquisition_id)
                .await
                .map_err(|manifest_error| {
                    ConversionPhaseFailure::from_acquisition_error(
                        "cannot read acquisition manifest",
                        &manifest_error,
                    )
                    .into_job_failure(request)
                })?;
        validate_prepared_source_manifest(&acquisition_manifest, &prepared_spec.subset)
            .map_err(|validation_error| fail_pipeline_job(request, validation_error))?;
        let workspace =
            ConversionWorkspace::for_request(&scratch_dir, request, &resolved.acquisition_id);
        create_conversion_run_dir(&workspace).await?;
        // Planning derives everything from source metadata (inventory,
        // episode selection, chunk ranges) and validates payloads against
        // the in-memory acquisition manifest; materializing the full
        // multi-TB source here can never finish inside the plan step's
        // start-to-close. Chunks materialize their own ranges.
        let report_materialization_progress = |progress: MaterializationProgress| {
            send_serialized_progress(
                reporter.as_ref(),
                ConversionJobProgress::Materializing { progress },
            );
        };
        let meta_only = |source_path: &str| source_path.starts_with("meta/");
        materialize_acquisition_selection(
            &source_storage,
            &resolved.acquisition_id,
            &workspace.sources_dir,
            prepared_spec.max_materialization_files,
            &report_materialization_progress,
            Some(&meta_only),
        )
        .await
        .map_err(|materialization_error| {
            ConversionPhaseFailure::from_acquisition_error(
                "cannot materialize the source meta for planning",
                &materialization_error,
            )
            .into_job_failure(request)
        })?;
        let source_dataset = open_prepared_source_dataset(request, reporter, &workspace).await?;
        let prepared_subset = prepared_spec.subset.clone();
        let plan = tokio::task::spawn_blocking(move || {
            plan_prepared_subset(&source_dataset, &prepared_subset)
                .map_err(|plan_error| plan_error.to_string())
        })
        .await
        .map_err(|join_error| {
            JobExecutionFailure::transient(format!(
                "prepared dataset planning task did not complete: {join_error}"
            ))
        })?
        .map_err(|planning_error| fail_pipeline_job(request, planning_error))?;
        validate_plan_payloads_were_acquired(&acquisition_manifest, &plan)
            .map_err(|validation_error| fail_pipeline_job(request, validation_error))?;
        match destination_storage
            .put_json_if_absent(&staging.plan_key(), &plan)
            .await
            .map_err(|storage_error| {
                JobExecutionFailure::transient(format!(
                    "cannot freeze conversion plan: {storage_error}"
                ))
            })? {
            PutOutcome::Created => plan,
            // A concurrent submission froze first; its plan wins.
            PutOutcome::AlreadyExists => destination_storage
                .get_json::<PackedSubsetPlan>(&staging.plan_key())
                .await
                .map_err(|storage_error| {
                    JobExecutionFailure::transient(format!(
                        "cannot read conversion plan: {storage_error}"
                    ))
                })?
                .ok_or_else(|| {
                    JobExecutionFailure::transient(
                        "conversion plan disappeared after create race".to_owned(),
                    )
                })?,
        }
    };

    let total_episodes = u64::try_from(plan.episodes.len()).map_err(|_| {
        JobExecutionFailure::business_terminal(
            "conversion plan episode count exceeds u64 range".to_owned(),
        )
    })?;
    let chunks: Vec<StagedChunkRange> =
        pareto_index::partition_episode_chunks(total_episodes, conversion_chunk_episodes())
            .into_iter()
            .map(|chunk| StagedChunkRange {
                chunk_index: chunk.chunk_index,
                start_position: chunk.start_position,
                end_position_exclusive: chunk.end_position_exclusive,
            })
            .collect();
    serialize_staged_step_result(StagedPlanSummary {
        build_dir: staging.root.clone(),
        chunks,
        total_episodes: u32::try_from(plan.episodes.len()).unwrap_or(u32::MAX),
        already_complete: false,
    })
}

/// Materializes ONLY the source meta plus one range's data/video files,
/// range-exports locally, publishes every artifact to its FINAL destination
/// key, and seals the range marker LAST. Idempotent via the marker.
// One linear stage sequence; splitting it would scatter the ordering
// contract, same as the external media steps.
#[allow(clippy::too_many_lines)]
async fn prepared_chunk_step(
    request: &JobExecutionRequest,
    reporter: &Arc<dyn JobProgressReporter>,
    worker_execution: WorkerExecutionConfig,
    resolved: &ResolvedConversionJobSpec,
    prepared_spec: &PreparedLerobotSubsetSpec,
    chunk: StagedChunkRange,
) -> PipelineRunOutcome {
    let scratch_dir = cpu_scratch_dir(request, worker_execution)?;
    let (source_storage, destination_storage) = conversion_storages(request, resolved)?;
    let config_hash = conversion_config_hash(&resolved.acquisition_id, &resolved.converter);
    let staging = ConversionStaging::for_config_hash(&config_hash);

    let marker_key = prepared_range_marker_key(&staging, chunk.chunk_index);
    if let Some(marker) = destination_storage
        .get_json::<PreparedRangeCompletion>(&marker_key)
        .await
        .map_err(|storage_error| {
            JobExecutionFailure::transient(format!("cannot read range marker: {storage_error}"))
        })?
    {
        tracing::info!(
            chunk_index = chunk.chunk_index,
            "prepared range already has a winning marker; no-op"
        );
        return serialize_staged_step_result(StagedChunkSummary {
            chunk_index: marker.chunk_index,
            episodes: marker.episodes,
            frames_indexed: marker.frames,
            episodes_quarantined: 0,
        });
    }

    let plan = read_frozen_prepared_plan(&destination_storage, &staging, request).await?;
    let chunk_start = usize::try_from(chunk.start_position).unwrap_or(usize::MAX);
    let chunk_end = usize::try_from(chunk.end_position_exclusive).unwrap_or(usize::MAX);
    let range_episodes = plan.episodes.get(chunk_start..chunk_end).ok_or_else(|| {
        fail_pipeline_job(
            request,
            format!(
                "range {chunk_start}..{chunk_end} exceeds the plan's {}-episode selection",
                plan.episodes.len()
            ),
        )
    })?;

    // Range-scoped materialization: the source META (needed to open the
    // dataset) plus exactly this range's data and video files — robot-dataset
    // scale forbids whole-acquisition downloads per chunk.
    let range_files: BTreeSet<String> = range_episodes
        .iter()
        .flat_map(|episode| {
            std::iter::once(episode.source_data_file.clone()).chain(
                episode
                    .video_segments
                    .values()
                    .map(|segment| segment.source_file.clone()),
            )
        })
        .collect();
    let workspace =
        ConversionWorkspace::for_request(&scratch_dir, request, &resolved.acquisition_id);
    create_conversion_run_dir(&workspace).await?;
    let report_materialization_progress = |progress: MaterializationProgress| {
        send_serialized_progress(
            reporter.as_ref(),
            ConversionJobProgress::Materializing { progress },
        );
    };
    let selection =
        |source_path: &str| source_path.starts_with("meta/") || range_files.contains(source_path);
    materialize_acquisition_selection(
        &source_storage,
        &resolved.acquisition_id,
        &workspace.sources_dir,
        prepared_spec.max_materialization_files,
        &report_materialization_progress,
        Some(&selection),
    )
    .await
    .map_err(|materialization_error| {
        ConversionPhaseFailure::from_acquisition_error(
            "cannot materialize the range's conversion sources",
            &materialization_error,
        )
        .into_job_failure(request)
    })?;

    let source_dataset = open_prepared_source_dataset(request, reporter, &workspace).await?;
    let export_dir = workspace.chunk_export_dir(chunk.chunk_index);
    recreate_fresh_local_dir(&export_dir).await?;
    let plan_for_export = plan.clone();
    let export_dir_for_write = export_dir.clone();
    let report = tokio::task::spawn_blocking(move || {
        pareto_dataset_ingestion::materialize_packed_subset_range(
            &source_dataset,
            &plan_for_export,
            chunk.chunk_index,
            chunk_start..chunk_end,
            &export_dir_for_write,
        )
    })
    .await
    .map_err(|join_error| {
        JobExecutionFailure::transient(format!(
            "prepared range materialization task did not complete: {join_error}"
        ))
    })?
    .map_err(|range_error| {
        ConversionPhaseFailure::from_materialization_error(
            "cannot materialize the prepared range",
            &range_error,
        )
        .into_job_failure(request)
    })?;

    // The export directory walk touches only this worker's scratch disk.
    let range_output_files =
        collect_local_dataset_files(&export_dir).map_err(JobExecutionFailure::transient)?;
    let (files_published, bytes_published) = publish_local_dataset(
        &destination_storage,
        range_output_files,
        prepared_spec.max_publish_files,
        reporter.as_ref(),
    )
    .await
    .map_err(JobExecutionFailure::transient)?;

    let marker = PreparedRangeCompletion {
        version: PREPARED_RANGE_COMPLETION_VERSION,
        chunk_index: chunk.chunk_index,
        episodes: report.episodes_written,
        frames: report.frames_written,
        files: files_published,
        bytes: bytes_published,
    };
    // The marker is the range's LAST write; a lost create race adopts the
    // winner (identical final-key artifacts either way).
    let _ = destination_storage
        .put_json_if_absent(&marker_key, &marker)
        .await
        .map_err(|storage_error| {
            JobExecutionFailure::transient(format!("cannot seal range marker: {storage_error}"))
        })?;
    let chunk_scratch_dir = workspace.chunk_scratch_dir(chunk.chunk_index);
    let sources_dir = workspace.sources_dir.clone();
    let _ = tokio::task::spawn_blocking(move || {
        cleanup_sealed_range_scratch(&chunk_scratch_dir, &sources_dir, &range_files);
    })
    .await;
    serialize_staged_step_result(StagedChunkSummary {
        chunk_index: chunk.chunk_index,
        episodes: report.episodes_written,
        frames_indexed: report.frames_written,
        episodes_quarantined: 0,
    })
}

/// Verifies every range marker at its EXACT key, writes the assembled meta
/// (info totals, the SOURCE task table verbatim, pareto sidecars with
/// provenance last), publishes it, and seals the conversion manifest.
// One linear stage sequence; splitting it would scatter the ordering
// contract, same as the external media steps.
#[allow(clippy::too_many_lines)]
async fn prepared_finalize_step(
    request: &JobExecutionRequest,
    reporter: &Arc<dyn JobProgressReporter>,
    worker_execution: WorkerExecutionConfig,
    resolved: &ResolvedConversionJobSpec,
    prepared_spec: &PreparedLerobotSubsetSpec,
) -> PipelineRunOutcome {
    let scratch_dir = cpu_scratch_dir(request, worker_execution)?;
    let (source_storage, destination_storage) = conversion_storages(request, resolved)?;
    let config_hash = conversion_config_hash(&resolved.acquisition_id, &resolved.converter);
    let staging = ConversionStaging::for_config_hash(&config_hash);

    if let Some(existing_manifest) =
        read_existing_conversion_manifest(&destination_storage, request).await?
    {
        return serialize_conversion_manifest(existing_manifest);
    }
    let plan = read_frozen_prepared_plan(&destination_storage, &staging, request).await?;
    let total_episodes = u64::try_from(plan.episodes.len()).map_err(|_| {
        JobExecutionFailure::business_terminal(
            "conversion plan episode count exceeds u64 range".to_owned(),
        )
    })?;
    let expected_ranges =
        pareto_index::partition_episode_chunks(total_episodes, conversion_chunk_episodes());

    let mut episodes_converted: u64 = 0;
    let mut frames_converted: u64 = 0;
    let mut files_published: usize = 0;
    let mut bytes_published: u64 = 0;
    for expected_range in &expected_ranges {
        let marker_key = prepared_range_marker_key(&staging, expected_range.chunk_index);
        let marker = destination_storage
            .get_json::<PreparedRangeCompletion>(&marker_key)
            .await
            .map_err(|storage_error| {
                JobExecutionFailure::transient(format!("cannot read range marker: {storage_error}"))
            })?
            .ok_or_else(|| {
                fail_pipeline_job(
                    request,
                    format!(
                        "range {} has no completion marker after conversion",
                        expected_range.chunk_index
                    ),
                )
            })?;
        episodes_converted += u64::from(marker.episodes);
        frames_converted += marker.frames;
        files_published += marker.files;
        bytes_published += marker.bytes;
    }
    if episodes_converted != total_episodes {
        return Err(fail_pipeline_job(
            request,
            format!(
                "range markers cover {episodes_converted} episodes but the plan selects \
                 {total_episodes}"
            ),
        ));
    }

    // Assemble the finalize meta locally from the SOURCE meta files only.
    let workspace =
        ConversionWorkspace::for_request(&scratch_dir, request, &resolved.acquisition_id);
    create_conversion_run_dir(&workspace).await?;
    // Fresh on every attempt: a retried finalize on the same worker must not
    // meet its own previous partial meta assembly.
    recreate_fresh_local_dir(&workspace.finalize_dataset_dir()).await?;
    let report_materialization_progress = |progress: MaterializationProgress| {
        send_serialized_progress(
            reporter.as_ref(),
            ConversionJobProgress::Materializing { progress },
        );
    };
    let meta_only = |source_path: &str| source_path.starts_with("meta/");
    materialize_acquisition_selection(
        &source_storage,
        &resolved.acquisition_id,
        &workspace.sources_dir,
        prepared_spec.max_materialization_files,
        &report_materialization_progress,
        Some(&meta_only),
    )
    .await
    .map_err(|materialization_error| {
        ConversionPhaseFailure::from_acquisition_error(
            "cannot materialize the source meta for finalization",
            &materialization_error,
        )
        .into_job_failure(request)
    })?;
    let source_dataset = open_prepared_source_dataset(request, reporter, &workspace).await?;
    let meta_dir = workspace.finalize_dataset_dir();
    let source_task_count = source_dataset
        .info()
        .total_tasks
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| {
            fail_pipeline_job(
                request,
                "source info.json has no readable total_tasks".to_owned(),
            )
        })?;
    let plan_for_meta = plan.clone();
    let meta_dir_for_write = meta_dir.clone();
    let source_root = workspace.sources_dir.clone();
    tokio::task::spawn_blocking(move || -> Result<(), DatasetIngestionError> {
        pareto_lerobot::write_packed_subset_info_json(
            &source_dataset,
            plan_for_meta.episodes.len(),
            plan_for_meta.total_frames,
            source_task_count,
            &plan_for_meta.retained_cameras,
            &meta_dir_for_write,
        )?;
        // The SOURCE task table verbatim: the ranges preserved source task
        // indices, so the table must too.
        let tasks_destination = meta_dir_for_write.join("meta").join("tasks.parquet");
        std::fs::copy(
            source_root.join("meta").join("tasks.parquet"),
            &tasks_destination,
        )
        .map_err(|copy_error| DatasetIngestionError::Io {
            path: tasks_destination.clone(),
            source: copy_error,
        })?;
        pareto_dataset_ingestion::finalize_packed_subset_meta(&plan_for_meta, &meta_dir_for_write)
    })
    .await
    .map_err(|join_error| {
        JobExecutionFailure::transient(format!(
            "prepared finalize meta task did not complete: {join_error}"
        ))
    })?
    .map_err(|meta_error| {
        ConversionPhaseFailure::from_materialization_error(
            "cannot assemble the finalize meta",
            &meta_error,
        )
        .into_job_failure(request)
    })?;

    // The assembled-meta walk touches only this worker's scratch disk.
    let meta_files =
        collect_local_dataset_files(&meta_dir).map_err(JobExecutionFailure::transient)?;
    let (meta_files_published, meta_bytes_published) = publish_local_dataset(
        &destination_storage,
        meta_files,
        prepared_spec.max_publish_files,
        reporter.as_ref(),
    )
    .await
    .map_err(JobExecutionFailure::transient)?;

    let conversion_summary = serde_json::json!({
        "source_repository": plan.source_dataset.repository,
        "source_revision": plan.source_dataset.revision,
        "source_adapter": plan.source_dataset.adapter,
        "selection_policy": plan.selection_policy,
        "total_episodes": plan.episodes.len(),
        "total_frames": frames_converted,
        "ranges": expected_ranges.len(),
    });
    let manifest = ConversionManifest {
        version: CONVERSION_MANIFEST_VERSION,
        job_id: request.job_id.clone(),
        dataset_id: request.dataset.dataset_id.as_str().to_owned(),
        acquisition_id: resolved.acquisition_id.clone(),
        converter: resolved.converter.clone(),
        total_files: files_published + meta_files_published,
        total_bytes: bytes_published + meta_bytes_published,
        conversion_summary,
    };
    finish_conversion_job(
        &destination_storage,
        request,
        reporter.as_ref(),
        &workspace.run_dir,
        manifest,
    )
    .await
}

async fn read_frozen_prepared_plan(
    destination_storage: &Storage,
    staging: &ConversionStaging,
    request: &JobExecutionRequest,
) -> Result<PackedSubsetPlan, JobExecutionFailure> {
    destination_storage
        .get_json::<PackedSubsetPlan>(&staging.plan_key())
        .await
        .map_err(|storage_error| {
            JobExecutionFailure::transient(format!("cannot read conversion plan: {storage_error}"))
        })?
        .ok_or_else(|| {
            fail_pipeline_job(
                request,
                "no frozen conversion plan; the plan step must run first".to_owned(),
            )
        })
}

/// Opens the locally materialized prepared source with open-progress
/// reporting.
async fn open_prepared_source_dataset(
    request: &JobExecutionRequest,
    reporter: &Arc<dyn JobProgressReporter>,
    workspace: &ConversionWorkspace,
) -> Result<Dataset, JobExecutionFailure> {
    let source_dataset_source = DatasetSource::Local(workspace.sources_dir.clone());
    let progress_reporter = Arc::clone(reporter);
    Dataset::open_source_with_progress(&source_dataset_source, move |dataset_open_progress| {
        report_prepared_dataset_open_progress(
            progress_reporter.as_ref(),
            PreparedDatasetOpenStage::PlanningSourceDataset,
            dataset_open_progress,
        );
    })
    .await
    .map_err(|dataset_error| fail_pipeline_job(request, dataset_error.to_string()))
}

/// Destructures the media-GPU worker resources or classifies the misroute.
fn gpu_media_resources(
    request: &JobExecutionRequest,
    worker_execution: WorkerExecutionConfig,
) -> Result<GpuMediaResources, JobExecutionFailure> {
    let WorkerExecutionConfig::GpuMedia {
        work_dir,
        converter_command,
        gpu_endpoint,
        gpu_scratch_dir,
        max_materialization_files,
        max_publish_files,
    } = worker_execution
    else {
        // Task-queue isolation makes this unreachable; a misrouted delivery
        // is an infrastructure problem, not a business outcome.
        return Err(JobExecutionFailure::transient(format!(
            "external media conversion step for {} reached a worker without media-GPU resources",
            request.job_id
        )));
    };
    if max_materialization_files == 0 || max_publish_files == 0 {
        return Err(fail_pipeline_job(
            request,
            "conversion worker concurrency must be positive".to_owned(),
        ));
    }
    Ok(GpuMediaResources {
        work_dir,
        converter_command,
        gpu_endpoint,
        gpu_scratch_dir,
        max_materialization_files,
        max_publish_files,
    })
}

struct GpuMediaResources {
    work_dir: PathBuf,
    converter_command: PathBuf,
    gpu_endpoint: String,
    gpu_scratch_dir: PathBuf,
    max_materialization_files: usize,
    max_publish_files: usize,
}

/// Opens the conversion's source and destination object stores.
fn conversion_storages(
    request: &JobExecutionRequest,
    resolved: &ResolvedConversionJobSpec,
) -> Result<(Storage, Storage), JobExecutionFailure> {
    let source_storage = Storage::open(&resolved.acquisition_source_root, &gcs_auth_from_env())
        .map_err(|storage_error| {
            fail_pipeline_job(
                request,
                format!("cannot open acquisition source: {storage_error}"),
            )
        })?;
    let destination_storage =
        Storage::open(&resolved.dataset_destination_root, &gcs_auth_from_env()).map_err(
            |storage_error| {
                fail_pipeline_job(
                    request,
                    format!("cannot open conversion destination: {storage_error}"),
                )
            },
        )?;
    Ok((source_storage, destination_storage))
}

async fn create_conversion_run_dir(
    workspace: &ConversionWorkspace,
) -> Result<(), JobExecutionFailure> {
    tokio::fs::create_dir_all(&workspace.run_dir)
        .await
        .map_err(|io_error| {
            JobExecutionFailure::transient(format!(
                "cannot create conversion run directory: {io_error}"
            ))
        })
}

/// Recreates `directory` empty. Local scratch products are rebuilt from
/// durable state on every attempt, so a fresh directory is always correct —
/// and a leftover from a previous attempt trips the exporter's
/// non-empty-destination refusal.
async fn recreate_fresh_local_dir(directory: &Path) -> Result<(), JobExecutionFailure> {
    match tokio::fs::remove_dir_all(directory).await {
        Ok(()) => {}
        Err(io_error) if io_error.kind() == std::io::ErrorKind::NotFound => {}
        Err(io_error) => {
            return Err(JobExecutionFailure::transient(format!(
                "cannot clear local scratch directory {}: {io_error}",
                directory.display()
            )));
        }
    }
    tokio::fs::create_dir_all(directory)
        .await
        .map_err(|io_error| {
            JobExecutionFailure::transient(format!(
                "cannot create local scratch directory {}: {io_error}",
                directory.display()
            ))
        })
}

/// Best-effort disposal of one SEALED range's local scratch: its export
/// directory and its materialized range sources. Sources are shared via
/// size-checked reuse, but a sealed range never needs them again, and the
/// worker scratch disk cannot hold a whole multi-TB dataset's accumulation
/// (COORDINATE: `CPU_SCRATCH_DISK_GB` in `crates/fleet/src/batch_payload.rs`).
/// Meta files stay: every later chunk and the finalize step reuse them.
fn cleanup_sealed_range_scratch(
    chunk_scratch_dir: &Path,
    sources_dir: &Path,
    range_files: &BTreeSet<String>,
) {
    if let Err(io_error) = std::fs::remove_dir_all(chunk_scratch_dir)
        && io_error.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(
            directory = %chunk_scratch_dir.display(),
            error = %io_error,
            "cannot remove a sealed range's export scratch"
        );
    }
    for source_path in range_files {
        let local_path = sources_dir.join(source_path);
        if let Err(io_error) = std::fs::remove_file(&local_path)
            && io_error.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!(
                source_path,
                error = %io_error,
                "cannot remove a sealed range's materialized source"
            );
        }
    }
}

/// Freezes (or adopts) the conversion plan and returns the chunk partition
/// the workflow drives.
async fn media_plan_step(
    request: &JobExecutionRequest,
    reporter: &Arc<dyn JobProgressReporter>,
    worker_execution: WorkerExecutionConfig,
    resolved: ResolvedConversionJobSpec,
) -> PipelineRunOutcome {
    let resources = gpu_media_resources(request, worker_execution)?;
    let (source_storage, destination_storage) = conversion_storages(request, &resolved)?;
    let config_hash = conversion_config_hash(&resolved.acquisition_id, &resolved.converter);
    let staging = ConversionStaging::for_config_hash(&config_hash);

    if read_existing_conversion_manifest(&destination_storage, request)
        .await?
        .is_some()
    {
        // Sealed already: the workflow skips the chunks and finalize
        // fast-paths on the manifest.
        return serialize_staged_step_result(StagedPlanSummary {
            build_dir: staging.root.clone(),
            chunks: Vec::new(),
            total_episodes: 0,
            already_complete: true,
        });
    }

    let workspace =
        ConversionWorkspace::for_request(&resources.work_dir, request, &resolved.acquisition_id);
    create_conversion_run_dir(&workspace).await?;
    send_serialized_progress(reporter.as_ref(), ConversionJobProgress::Planning);
    let existing_plan = destination_storage
        .get_json::<ConversionPlan>(&staging.plan_key())
        .await
        .map_err(|storage_error| {
            JobExecutionFailure::transient(format!("cannot read conversion plan: {storage_error}"))
        })?;
    let plan = if let Some(plan) = existing_plan {
        plan
    } else {
        // The fps probe inside materializes ONE candidate mcap at a time —
        // never the whole acquisition, which cannot fit the plan step's
        // start-to-close at full-dataset scale.
        freeze_conversion_plan(
            request,
            &source_storage,
            &destination_storage,
            &resolved,
            &staging,
            &config_hash,
            &resources,
            reporter,
            &workspace,
        )
        .await?
    };

    let total_episodes = u64::try_from(plan.episodes.len()).map_err(|_| {
        JobExecutionFailure::business_terminal(
            "conversion plan episode count exceeds u64 range".to_owned(),
        )
    })?;
    let chunks: Vec<StagedChunkRange> =
        pareto_index::partition_episode_chunks(total_episodes, conversion_chunk_episodes())
            .into_iter()
            .map(|chunk| StagedChunkRange {
                chunk_index: chunk.chunk_index,
                start_position: chunk.start_position,
                end_position_exclusive: chunk.end_position_exclusive,
            })
            .collect();
    serialize_staged_step_result(StagedPlanSummary {
        build_dir: staging.root.clone(),
        chunks,
        total_episodes: u32::try_from(plan.episodes.len()).unwrap_or(u32::MAX),
        already_complete: false,
    })
}

/// Converts one contiguous chunk of the frozen plan. Idempotent: episodes
/// whose completion markers already exist are skipped via EXACT-KEY reads
/// (never a prefix listing), so redelivery converges.
async fn media_chunk_step(
    request: &JobExecutionRequest,
    reporter: &Arc<dyn JobProgressReporter>,
    worker_execution: WorkerExecutionConfig,
    resolved: ResolvedConversionJobSpec,
    chunk: StagedChunkRange,
) -> PipelineRunOutcome {
    let resources = gpu_media_resources(request, worker_execution)?;
    let (source_storage, destination_storage) = conversion_storages(request, &resolved)?;
    let config_hash = conversion_config_hash(&resolved.acquisition_id, &resolved.converter);
    let staging = ConversionStaging::for_config_hash(&config_hash);
    let workspace =
        ConversionWorkspace::for_request(&resources.work_dir, request, &resolved.acquisition_id);
    create_conversion_run_dir(&workspace).await?;

    let plan = destination_storage
        .get_json::<ConversionPlan>(&staging.plan_key())
        .await
        .map_err(|storage_error| {
            JobExecutionFailure::transient(format!("cannot read conversion plan: {storage_error}"))
        })?
        .ok_or_else(|| {
            fail_pipeline_job(
                request,
                "no frozen conversion plan; the plan step must run first".to_owned(),
            )
        })?;
    let chunk_start = usize::try_from(chunk.start_position).unwrap_or(usize::MAX);
    let chunk_end = usize::try_from(chunk.end_position_exclusive).unwrap_or(usize::MAX);
    let chunk_episodes = plan
        .episodes
        .get(chunk_start..chunk_end)
        .ok_or_else(|| {
            fail_pipeline_job(
                request,
                format!(
                    "chunk range {chunk_start}..{chunk_end} exceeds the plan's {}-episode \
                     selection",
                    plan.episodes.len()
                ),
            )
        })?
        .to_vec();

    let completions = fetch_episode_completions(
        &destination_storage,
        &staging,
        &chunk_episodes,
        resources.max_materialization_files,
    )
    .await?;
    let remaining: Vec<PlanEpisode> = completions
        .iter()
        .filter(|(_, completion)| completion.is_none())
        .map(|(episode, _)| episode.clone())
        .collect();
    if !remaining.is_empty() {
        // Range-scoped materialization: exactly the remaining episodes'
        // mcaps, because large acquisitions forbid whole-source downloads per
        // chunk.
        materialize_episode_mcaps(
            request,
            &source_storage,
            &resolved.acquisition_id,
            &workspace.sources_dir,
            resources.max_materialization_files,
            reporter.as_ref(),
            &remaining,
        )
        .await?;
        convert_remaining_episodes(
            request,
            &destination_storage,
            &staging,
            &plan,
            &remaining,
            chunk_episodes.len() - remaining.len(),
            &resolved.converter,
            &resources.converter_command,
            &resources.gpu_endpoint,
            &resources.gpu_scratch_dir,
            &workspace,
            reporter.as_ref(),
        )
        .await?;
    }

    // Re-read the range to summarize AND to prove the chunk is durably done.
    let completions = fetch_episode_completions(
        &destination_storage,
        &staging,
        &chunk_episodes,
        resources.max_materialization_files,
    )
    .await?;
    let summary = summarize_chunk_completions(request, chunk.chunk_index, completions)?;
    serialize_staged_step_result(summary)
}

/// Folds one chunk range's completion markers into its summary; a missing
/// marker after conversion is a durability bug and fails the step.
fn summarize_chunk_completions(
    request: &JobExecutionRequest,
    chunk_index: u32,
    completions: Vec<(PlanEpisode, Option<EpisodeCompletion>)>,
) -> Result<StagedChunkSummary, JobExecutionFailure> {
    let mut episodes_converted: u32 = 0;
    let mut episodes_skipped: u32 = 0;
    let mut frames_converted: u64 = 0;
    for (episode, completion) in completions {
        let Some(completion) = completion else {
            return Err(fail_pipeline_job(
                request,
                format!(
                    "episode {} has no completion marker after conversion",
                    episode.describe()
                ),
            ));
        };
        match completion.outcome {
            EpisodeCompletionOutcome::Converted { frame_count, .. } => {
                episodes_converted += 1;
                frames_converted += frame_count;
            }
            EpisodeCompletionOutcome::Skipped { .. } => episodes_skipped += 1,
        }
    }
    Ok(StagedChunkSummary {
        chunk_index,
        episodes: episodes_converted,
        frames_indexed: frames_converted,
        episodes_quarantined: episodes_skipped,
    })
}

/// Fetches the range's completion markers at their EXACT keys, preserving
/// input order.
async fn fetch_episode_completions(
    destination_storage: &Storage,
    staging: &ConversionStaging,
    episodes: &[PlanEpisode],
    concurrency: usize,
) -> Result<Vec<(PlanEpisode, Option<EpisodeCompletion>)>, JobExecutionFailure> {
    let mut completions_by_episode: BTreeMap<PlanEpisode, Option<EpisodeCompletion>> =
        BTreeMap::new();
    let mut completion_fetches = stream::iter(episodes.to_vec())
        .map(|episode| {
            let marker_key = staging.completion_marker_key(&episode);
            let destination_storage = destination_storage.clone();
            async move {
                let completion = destination_storage
                    .get_json::<EpisodeCompletion>(&marker_key)
                    .await
                    .map_err(|storage_error| {
                        JobExecutionFailure::transient(format!(
                            "cannot read completion marker for {}: {storage_error}",
                            episode.describe()
                        ))
                    })?;
                Ok::<_, JobExecutionFailure>((episode, completion))
            }
        })
        .buffer_unordered(concurrency.max(1));
    while let Some(fetch) = completion_fetches.next().await {
        let (episode, completion) = fetch?;
        completions_by_episode.insert(episode, completion);
    }
    drop(completion_fetches);
    Ok(episodes
        .iter()
        .map(|episode| {
            let completion = completions_by_episode
                .get(episode)
                .cloned()
                .unwrap_or_default();
            (episode.clone(), completion)
        })
        .collect())
}

/// Merges every chunk's fragments and seals the conversion manifest LAST.
/// Convergent: a sealed manifest short-circuits.
async fn media_finalize_step(
    request: &JobExecutionRequest,
    reporter: &Arc<dyn JobProgressReporter>,
    worker_execution: WorkerExecutionConfig,
    resolved: ResolvedConversionJobSpec,
) -> PipelineRunOutcome {
    let resources = gpu_media_resources(request, worker_execution)?;
    let (_source_storage, destination_storage) = conversion_storages(request, &resolved)?;
    let config_hash = conversion_config_hash(&resolved.acquisition_id, &resolved.converter);
    let staging = ConversionStaging::for_config_hash(&config_hash);

    if let Some(existing_manifest) =
        read_existing_conversion_manifest(&destination_storage, request).await?
    {
        return serialize_conversion_manifest(existing_manifest);
    }
    let workspace =
        ConversionWorkspace::for_request(&resources.work_dir, request, &resolved.acquisition_id);
    create_conversion_run_dir(&workspace).await?;
    let plan = destination_storage
        .get_json::<ConversionPlan>(&staging.plan_key())
        .await
        .map_err(|storage_error| {
            JobExecutionFailure::transient(format!("cannot read conversion plan: {storage_error}"))
        })?
        .ok_or_else(|| {
            fail_pipeline_job(
                request,
                "no frozen conversion plan; the plan step must run first".to_owned(),
            )
        })?;

    let finalized = finalize_conversion(
        request,
        &destination_storage,
        &staging,
        &plan,
        &resources.converter_command,
        &workspace,
        resources.max_materialization_files,
        resources.max_publish_files,
        resolved.max_skipped_episodes,
        reporter.as_ref(),
    )
    .await?;
    let manifest = ConversionManifest {
        version: CONVERSION_MANIFEST_VERSION,
        job_id: request.job_id.clone(),
        dataset_id: request.dataset.dataset_id.as_str().to_owned(),
        acquisition_id: resolved.acquisition_id,
        converter: resolved.converter,
        total_files: finalized.total_files,
        total_bytes: finalized.total_bytes,
        conversion_summary: finalized.conversion_summary,
    };
    finish_conversion_job(
        &destination_storage,
        request,
        reporter.as_ref(),
        &workspace.run_dir,
        manifest,
    )
    .await
}

/// Validates the acquisition against the SPEC-carried source identity: the
/// generic spec pins its own repository and revision, so validation needs
/// no per-dataset constants.
fn validate_prepared_source_manifest(
    acquisition_manifest: &AcquisitionManifest,
    subset: &PreparedSubsetSpec,
) -> Result<(), String> {
    if acquisition_manifest.repo_type != HuggingFaceRepoType::Dataset {
        return Err(
            "prepared LeRobot source must be acquired from a dataset repository".to_owned(),
        );
    }
    if acquisition_manifest.repo_id != subset.repository {
        return Err(format!(
            "prepared converter expects repository {}, but acquisition contains {}",
            subset.repository, acquisition_manifest.repo_id
        ));
    }
    if acquisition_manifest.resolved_revision != subset.revision {
        return Err(format!(
            "prepared converter expects pinned revision {}, but acquisition resolved to {}",
            subset.revision, acquisition_manifest.resolved_revision
        ));
    }
    Ok(())
}

fn validate_plan_payloads_were_acquired(
    acquisition_manifest: &AcquisitionManifest,
    plan: &PackedSubsetPlan,
) -> Result<(), String> {
    let acquired_source_files: BTreeSet<&str> = acquisition_manifest
        .objects
        .iter()
        .map(|object| object.source_path.as_str())
        .collect();
    let missing_source_files: Vec<&str> = plan
        .required_packed_source_files()
        .into_iter()
        .filter(|source_file| !acquired_source_files.contains(source_file))
        .collect();
    if missing_source_files.is_empty() {
        return Ok(());
    }
    let examples = missing_source_files
        .iter()
        .take(10)
        .copied()
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "acquisition is missing {} packed payload files selected by the normalization plan; \
         first missing files: {examples}",
        missing_source_files.len()
    ))
}

async fn read_existing_conversion_manifest(
    destination_storage: &Storage,
    request: &JobExecutionRequest,
) -> Result<Option<ConversionManifest>, JobExecutionFailure> {
    let existing_manifest = destination_storage
        .get_json::<ConversionManifest>(CONVERSION_MANIFEST_KEY)
        .await
        .map_err(|storage_error| {
            JobExecutionFailure::transient(format!(
                "cannot read conversion manifest: {storage_error}"
            ))
        })?;
    if let Some(manifest) = &existing_manifest
        && manifest.job_id != request.job_id
    {
        return Err(fail_pipeline_job(
            request,
            format!(
                "conversion destination already belongs to job {}",
                manifest.job_id
            ),
        ));
    }
    Ok(existing_manifest)
}

fn serialize_conversion_manifest(manifest: ConversionManifest) -> PipelineRunOutcome {
    serde_json::to_value(manifest).map_err(|serialize_error| {
        JobExecutionFailure::transient(format!(
            "cannot serialize conversion result: {serialize_error}"
        ))
    })
}

async fn finish_conversion_job(
    destination_storage: &Storage,
    request: &JobExecutionRequest,
    reporter: &dyn JobProgressReporter,
    run_directory: &Path,
    manifest: ConversionManifest,
) -> PipelineRunOutcome {
    match destination_storage
        .put_json_if_absent(CONVERSION_MANIFEST_KEY, &manifest)
        .await
        .map_err(|storage_error| {
            JobExecutionFailure::transient(format!(
                "cannot publish conversion manifest: {storage_error}"
            ))
        })? {
        PutOutcome::Created => {}
        PutOutcome::AlreadyExists => {
            let winner = destination_storage
                .get_json::<ConversionManifest>(CONVERSION_MANIFEST_KEY)
                .await
                .map_err(|storage_error| {
                    JobExecutionFailure::transient(format!(
                        "cannot read winning conversion manifest: {storage_error}"
                    ))
                })?
                .ok_or_else(|| {
                    JobExecutionFailure::transient(
                        "conversion manifest disappeared after create race".to_owned(),
                    )
                })?;
            if winner != manifest {
                return Err(fail_pipeline_job(
                    request,
                    "another job published a different conversion manifest".to_owned(),
                ));
            }
        }
    }
    send_serialized_progress(
        reporter,
        ConversionJobProgress::Finished {
            manifest_key: CONVERSION_MANIFEST_KEY.to_owned(),
            total_files: manifest.total_files,
            total_bytes: manifest.total_bytes,
            conversion_summary: manifest.conversion_summary.clone(),
        },
    );
    // The whole-conversion manifest is now durable. Run-scoped scratch can be
    // discarded; external media's durable episode fragments remain in object storage.
    let _ = tokio::fs::remove_dir_all(run_directory).await;
    serialize_conversion_manifest(manifest)
}

/// Failure of a conversion phase, keeping the transient/business split at the
/// helper boundary so `?` composes.
enum ConversionPhaseFailure {
    Transient(String),
    Business(String),
}

impl ConversionPhaseFailure {
    fn into_job_failure(self, request: &JobExecutionRequest) -> JobExecutionFailure {
        match self {
            Self::Transient(message) => JobExecutionFailure::transient(message),
            Self::Business(message) => fail_pipeline_job(request, message),
        }
    }

    /// Classifies one acquisition-layer failure (manifest read or source
    /// materialization) with the same split the acquisition executor applies:
    /// storage and filesystem trouble is infrastructure a redelivered attempt
    /// retries against durable state; everything else — a missing manifest, a
    /// short or absent acquired object — is a real defect in the conversion's
    /// inputs and fails now.
    fn from_acquisition_error(context: &str, acquisition_error: &AcquisitionError) -> Self {
        let message = format!("{context}: {acquisition_error}");
        match acquisition_error {
            AcquisitionError::Storage(_) | AcquisitionError::Io { .. } => Self::Transient(message),
            _ => Self::Business(message),
        }
    }

    /// Classifies one dataset-materialization failure (a range export or the
    /// finalize meta assembly) by the stale-worker rule: a
    /// worker's LOCAL environment — scratch filesystem trouble, another
    /// attempt's leftover export state — must never issue a business verdict
    /// on the job, because redelivery on a healthy worker can succeed.
    /// Data-shape defects in the plan or source stay terminal.
    fn from_materialization_error(
        context: &str,
        materialization_error: &DatasetIngestionError,
    ) -> Self {
        let message = format!("{context}: {materialization_error}");
        let is_local_environment = match materialization_error {
            DatasetIngestionError::Io { .. } => true,
            DatasetIngestionError::Lerobot(lerobot_error) => matches!(
                lerobot_error,
                LerobotError::Io { .. }
                    | LerobotError::ExportDestination { .. }
                    | LerobotError::Source { .. }
            ),
            _ => false,
        };
        if is_local_environment {
            Self::Transient(message)
        } else {
            Self::Business(message)
        }
    }
}

/// Materializes exactly `episodes`' mcaps into the shared sources dir —
/// never the whole acquisition, which cannot fit a staged step's
/// start-to-close at full-dataset scale.
#[allow(clippy::too_many_arguments)]
async fn materialize_episode_mcaps(
    request: &JobExecutionRequest,
    source_storage: &Storage,
    acquisition_id: &str,
    sources_dir: &Path,
    max_materialization_files: usize,
    reporter: &dyn JobProgressReporter,
    episodes: &[PlanEpisode],
) -> Result<(), JobExecutionFailure> {
    let episode_mcap_paths: BTreeSet<String> =
        episodes.iter().map(PlanEpisode::mcap_source_path).collect();
    let report_materialization_progress = |progress: MaterializationProgress| {
        send_serialized_progress(reporter, ConversionJobProgress::Materializing { progress });
    };
    let selection = |source_path: &str| episode_mcap_paths.contains(source_path);
    materialize_acquisition_selection(
        source_storage,
        acquisition_id,
        sources_dir,
        max_materialization_files,
        &report_materialization_progress,
        Some(&selection),
    )
    .await
    .map(|_summary| ())
    .map_err(|materialization_error| {
        ConversionPhaseFailure::from_acquisition_error(
            "cannot materialize the episodes' mcaps",
            &materialization_error,
        )
        .into_job_failure(request)
    })
}

/// Derives the ordered episode list from the acquisition's immutable manifest.
fn plan_episodes_from_acquisition(
    manifest: &AcquisitionManifest,
) -> Result<Vec<PlanEpisode>, String> {
    let mut episodes = Vec::new();
    for object in &manifest.objects {
        let segments: Vec<&str> = object.source_path.split('/').collect();
        if let ["data", "train", task, episode_dir, "episode.mcap"] = segments.as_slice() {
            episodes.push(PlanEpisode {
                task: (*task).to_owned(),
                episode_dir: (*episode_dir).to_owned(),
            });
        }
    }
    if episodes.is_empty() {
        return Err(format!(
            "acquisition {} contains no data/train/<task>/<episode>/episode.mcap objects",
            manifest.acquisition_id
        ));
    }
    Ok(episodes)
}

/// How many candidates the fps probe walks before giving up. Every probed
/// candidate costs one mcap download.
const MAX_FPS_PROBE_CANDIDATES: usize = 32;

/// How many SUCCESSFUL probes the plan collects before choosing the nominal
/// fps. One sample is a coin flip on a mixed-rate corpus: external media-130k tasks were
/// recorded at both 30fps and 60fps, and a nominal above the majority rate
/// mass-skips every slower episode ("derived fps is neither the nominal nor
/// ~2x it").
const FPS_PROBE_TARGET_SAMPLES: usize = 8;

/// Chooses the plan's nominal fps from probed samples: the rate that CONFORMS
/// the most probes wins, where a probe conforms when it equals the nominal or
/// ~2x it (the converter's downsample path), and ties break to the LOWER rate
/// — a 2x episode downsamples cleanly, but a half-rate episode cannot be
/// conformed at all.
fn select_plan_fps(sampled_fps: &[u32]) -> Option<u32> {
    let conforms = |sample: u32, nominal: u32| {
        sample == nominal || sample.abs_diff(nominal.saturating_mul(2)) <= 1
    };
    sampled_fps
        .iter()
        .copied()
        .map(|nominal| {
            let conformed = sampled_fps
                .iter()
                .filter(|&&sample| conforms(sample, nominal))
                .count();
            (conformed, nominal)
        })
        // Max conformed count; ties prefer the lower nominal.
        .max_by(|(count_a, fps_a), (count_b, fps_b)| count_a.cmp(count_b).then(fps_b.cmp(fps_a)))
        .map(|(_, nominal)| nominal)
}

/// Probes a SPREAD of plan candidates ONE at a time: materialize just that
/// episode's mcap and ask the converter for its station + fps. Plan order
/// clusters by task (alphabetical), so a prefix walk samples a handful of
/// tasks and a mixed-rate corpus becomes a coin flip — evenly-spaced
/// candidates sample across tasks instead. Collects up to
/// [`FPS_PROBE_TARGET_SAMPLES`] successful probes (bounded by
/// [`MAX_FPS_PROBE_CANDIDATES`] attempts) and returns them with the first
/// successful probe's identity. Whole-acquisition materialization cannot fit
/// the plan step's start-to-close at full-dataset scale.
async fn probe_spread_fps_samples(
    request: &JobExecutionRequest,
    source_storage: &Storage,
    resolved: &ResolvedConversionJobSpec,
    resources: &GpuMediaResources,
    reporter: &Arc<dyn JobProgressReporter>,
    workspace: &ConversionWorkspace,
    episodes: &[PlanEpisode],
) -> Result<(Vec<u32>, FpsProbeOutput), JobExecutionFailure> {
    let probe_output_file = workspace.run_dir.join("fps-probe.json");
    let candidate_stride = (episodes.len() / MAX_FPS_PROBE_CANDIDATES).max(1);
    let mut sampled_fps: Vec<u32> = Vec::new();
    let mut first_probe: Option<FpsProbeOutput> = None;
    for probe_candidate in episodes
        .iter()
        .step_by(candidate_stride)
        .take(MAX_FPS_PROBE_CANDIDATES)
    {
        if sampled_fps.len() >= FPS_PROBE_TARGET_SAMPLES {
            break;
        }
        materialize_episode_mcaps(
            request,
            source_storage,
            &resolved.acquisition_id,
            &workspace.sources_dir,
            resources.max_materialization_files,
            reporter.as_ref(),
            std::slice::from_ref(probe_candidate),
        )
        .await?;
        let candidates_file = workspace.run_dir.join("plan-episodes.json");
        write_episodes_file(&candidates_file, std::slice::from_ref(probe_candidate))
            .await
            .map_err(JobExecutionFailure::transient)?;
        match run_converter_probe_fps(
            &resources.converter_command,
            &workspace.sources_dir,
            &candidates_file,
            &probe_output_file,
        )
        .await
        .map_err(|probe_error| fail_pipeline_job(request, probe_error))?
        {
            FpsProbeOutcome::Found(found) => {
                sampled_fps.push(found.fps);
                if first_probe.is_none() {
                    first_probe = Some(found);
                }
            }
            FpsProbeOutcome::NoFpsCapableStationInCandidates { .. } => {}
        }
    }
    let probe = first_probe.ok_or_else(|| {
        fail_pipeline_job(
            request,
            format!(
                "no recognized-station episode among {} spread plan candidates; cannot derive \
                 the plan fps",
                MAX_FPS_PROBE_CANDIDATES.min(episodes.len())
            ),
        )
    })?;
    Ok((sampled_fps, probe))
}

#[allow(clippy::too_many_arguments)]
async fn freeze_conversion_plan(
    request: &JobExecutionRequest,
    source_storage: &Storage,
    destination_storage: &Storage,
    resolved: &ResolvedConversionJobSpec,
    staging: &ConversionStaging,
    config_hash: &str,
    resources: &GpuMediaResources,
    reporter: &Arc<dyn JobProgressReporter>,
    workspace: &ConversionWorkspace,
) -> Result<ConversionPlan, JobExecutionFailure> {
    let acquisition_manifest = read_acquisition_manifest(source_storage, &resolved.acquisition_id)
        .await
        .map_err(|manifest_error| {
            ConversionPhaseFailure::from_acquisition_error(
                "cannot read acquisition manifest",
                &manifest_error,
            )
            .into_job_failure(request)
        })?;
    let episodes = plan_episodes_from_acquisition(&acquisition_manifest)
        .map_err(|plan_error| fail_pipeline_job(request, plan_error))?;

    // Probe a SPREAD of candidates ONE at a time: materialize just that
    // episode's mcap and ask the converter for its station + fps. Plan order
    // clusters by task (alphabetical), so a prefix walk samples a handful of
    // tasks and a mixed-rate corpus becomes a coin flip — evenly-spaced
    // candidates sample across tasks instead. Collect up to
    // [`FPS_PROBE_TARGET_SAMPLES`] successful probes, then let
    // [`select_plan_fps`] pick the nominal that conforms the most episodes.
    // (Whole-acquisition materialization cannot fit the plan step's
    // start-to-close at full-dataset scale.)
    let (sampled_fps, probe) = probe_spread_fps_samples(
        request,
        source_storage,
        resolved,
        resources,
        reporter,
        workspace,
        &episodes,
    )
    .await?;
    let plan_fps = select_plan_fps(&sampled_fps)
        .expect("select_plan_fps is Some whenever at least one probe succeeded");
    if plan_fps != probe.fps {
        tracing::info!(
            plan_fps,
            first_probe_fps = probe.fps,
            samples = ?sampled_fps,
            "mixed-rate corpus: plan fps chosen by conformance majority, not the first probe"
        );
    }

    let plan = ConversionPlan {
        version: CONVERSION_PLAN_VERSION,
        acquisition_id: resolved.acquisition_id.clone(),
        resolved_revision: acquisition_manifest.resolved_revision,
        config_hash: config_hash.to_owned(),
        fps: plan_fps,
        probe_episode: format!("{}/{}", probe.probe_task, probe.probe_episode_dir),
        episodes,
    };
    match destination_storage
        .put_json_if_absent(&staging.plan_key(), &plan)
        .await
        .map_err(|storage_error| {
            JobExecutionFailure::transient(format!(
                "cannot freeze conversion plan: {storage_error}"
            ))
        })? {
        PutOutcome::Created => Ok(plan),
        // Another worker froze the plan first; adopt the winner verbatim.
        PutOutcome::AlreadyExists => destination_storage
            .get_json::<ConversionPlan>(&staging.plan_key())
            .await
            .map_err(|storage_error| {
                JobExecutionFailure::transient(format!(
                    "cannot read winning conversion plan: {storage_error}"
                ))
            })?
            .ok_or_else(|| {
                JobExecutionFailure::transient(
                    "conversion plan disappeared after create race".to_owned(),
                )
            }),
    }
}

/// Startup budget for the co-located gpu-decode sidecar (model + NVENC
/// context loading on a cold elastic VM).
const GPU_SIDECAR_STARTUP_BUDGET: Duration = Duration::from_mins(5);
const GPU_SIDECAR_HEALTH_POLL_INTERVAL: Duration = Duration::from_secs(5);

/// Polls `{gpu_endpoint}/health` until it reports `transcode_ready: true`.
///
/// # Errors
///
/// Returns a TRANSIENT [`JobExecutionFailure`] when the budget elapses first
/// — never business-terminal, because a slow sidecar is an infrastructure
/// condition redelivery can outwait.
async fn wait_for_gpu_sidecar_transcode_ready(
    gpu_endpoint: &str,
    budget: Duration,
) -> Result<(), JobExecutionFailure> {
    wait_for_gpu_sidecar_transcode_ready_with_poll_interval(
        gpu_endpoint,
        budget,
        GPU_SIDECAR_HEALTH_POLL_INTERVAL,
    )
    .await
}

async fn wait_for_gpu_sidecar_transcode_ready_with_poll_interval(
    gpu_endpoint: &str,
    budget: Duration,
    poll_interval: Duration,
) -> Result<(), JobExecutionFailure> {
    #[derive(serde::Deserialize)]
    struct GpuSidecarHealth {
        #[serde(default)]
        transcode_ready: bool,
    }

    let health_url = format!("{}/health", gpu_endpoint.trim_end_matches('/'));
    let http_client = reqwest::Client::new();
    let deadline = tokio::time::Instant::now() + budget;
    loop {
        let health = http_client
            .get(&health_url)
            .timeout(poll_interval)
            .send()
            .await;
        match health {
            Ok(response) if response.status().is_success() => {
                match response.json::<GpuSidecarHealth>().await {
                    Ok(health_body) if health_body.transcode_ready => return Ok(()),
                    Ok(_) => {
                        tracing::info!(health_url, "gpu sidecar up but transcode not ready yet");
                    }
                    Err(decode_error) => {
                        tracing::warn!(health_url, %decode_error, "undecodable gpu sidecar health");
                    }
                }
            }
            Ok(response) => {
                tracing::info!(health_url, status = %response.status(), "gpu sidecar not healthy yet");
            }
            Err(request_error) => {
                tracing::info!(health_url, %request_error, "gpu sidecar not reachable yet");
            }
        }
        if tokio::time::Instant::now() + poll_interval > deadline {
            return Err(JobExecutionFailure::transient(format!(
                "gpu-decode sidecar at {health_url} did not report transcode_ready within {budget:?}"
            )));
        }
        tokio::time::sleep(poll_interval).await;
    }
}

/// Runs the fragment converter while concurrently uploading each fragment the
/// moment it is sealed, so a preemption loses at most the episodes in flight.
#[allow(clippy::too_many_arguments)]
async fn convert_remaining_episodes(
    request: &JobExecutionRequest,
    destination_storage: &Storage,
    staging: &ConversionStaging,
    plan: &ConversionPlan,
    remaining: &[PlanEpisode],
    completed_before: usize,
    converter: &DatasetConverterSpec,
    converter_command: &Path,
    gpu_endpoint: &str,
    gpu_scratch_dir: &Path,
    workspace: &ConversionWorkspace,
    reporter: &dyn JobProgressReporter,
) -> Result<(), JobExecutionFailure> {
    // On a fresh elastic VM the gpu-decode sidecar may still be loading when
    // the first delivery arrives. The converter subprocess hard-fails on an
    // unready sidecar — which would surface as a BUSINESS-TERMINAL job
    // failure — so wait for readiness here, where exhaustion stays TRANSIENT
    // (the delivery retries against a warmer sidecar).
    wait_for_gpu_sidecar_transcode_ready(gpu_endpoint, GPU_SIDECAR_STARTUP_BUDGET).await?;

    let attempt_id = format!("{}-{}", request.run_id, request.attempt_number);
    let fragments_dir = workspace.fragments_dir();
    let episodes_file = workspace.run_dir.join("episodes-remaining.json");
    write_episodes_file(&episodes_file, remaining)
        .await
        .map_err(JobExecutionFailure::transient)?;

    send_serialized_progress(
        reporter,
        ConversionJobProgress::Converting {
            sealed_episodes: completed_before,
            total_episodes: plan.episodes.len(),
        },
    );
    let mut converter_child = spawn_fragment_converter(
        converter_command,
        &workspace.sources_dir,
        &fragments_dir,
        &episodes_file,
        plan.fps,
        gpu_endpoint,
        gpu_scratch_dir,
        converter,
    )
    .map_err(|spawn_error| fail_pipeline_job(request, spawn_error))?;

    let mut uploaded: BTreeSet<PlanEpisode> = BTreeSet::new();
    loop {
        sweep_and_upload_sealed_fragments(
            request,
            destination_storage,
            staging,
            &attempt_id,
            &fragments_dir,
            remaining,
            &mut uploaded,
            completed_before,
            plan.episodes.len(),
            reporter,
        )
        .await?;

        let exit_status = converter_child.try_wait().map_err(|io_error| {
            JobExecutionFailure::transient(format!("cannot poll the GPU converter: {io_error}"))
        })?;
        match exit_status {
            None => tokio::time::sleep(FRAGMENT_UPLOAD_SWEEP_INTERVAL).await,
            Some(status) if status.success() => break,
            Some(status) => {
                return Err(fail_pipeline_job(
                    request,
                    format!("GPU converter exited with status {status}"),
                ));
            }
        }
    }
    // Final sweep: everything the converter sealed must now be durable.
    sweep_and_upload_sealed_fragments(
        request,
        destination_storage,
        staging,
        &attempt_id,
        &fragments_dir,
        remaining,
        &mut uploaded,
        completed_before,
        plan.episodes.len(),
        reporter,
    )
    .await?;
    if uploaded.len() != remaining.len() {
        // The converter exits zero only after sealing every requested episode,
        // so a shortfall here means an upload sweep silently lost fragments.
        return Err(JobExecutionFailure::transient(format!(
            "only {} of {} converted episodes were uploaded",
            uploaded.len(),
            remaining.len()
        )));
    }
    Ok(())
}

/// Uploads every locally sealed, not-yet-uploaded fragment to its immutable
/// attempt prefix, then publishes the episode's completion marker last.
#[allow(clippy::too_many_arguments)]
async fn sweep_and_upload_sealed_fragments(
    request: &JobExecutionRequest,
    destination_storage: &Storage,
    staging: &ConversionStaging,
    attempt_id: &str,
    fragments_dir: &Path,
    remaining: &[PlanEpisode],
    uploaded: &mut BTreeSet<PlanEpisode>,
    completed_before: usize,
    total_episodes: usize,
    reporter: &dyn JobProgressReporter,
) -> Result<(), JobExecutionFailure> {
    for episode in remaining {
        if uploaded.contains(episode) {
            continue;
        }
        let episode_fragment_dir = fragments_dir.join(&episode.task).join(&episode.episode_dir);
        let marker_path = episode_fragment_dir.join(LOCAL_FRAGMENT_MARKER_NAME);
        let marker_bytes = match tokio::fs::read(&marker_path).await {
            Ok(bytes) => bytes,
            Err(io_error) if io_error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(io_error) => {
                return Err(JobExecutionFailure::transient(format!(
                    "cannot read local fragment seal {}: {io_error}",
                    marker_path.display()
                )));
            }
        };
        let seal: LocalFragmentSeal =
            serde_json::from_slice(&marker_bytes).map_err(|parse_error| {
                fail_pipeline_job(
                    request,
                    format!(
                        "cannot parse local fragment seal {}: {parse_error}",
                        marker_path.display()
                    ),
                )
            })?;
        upload_sealed_fragment(
            destination_storage,
            staging,
            attempt_id,
            episode,
            &episode_fragment_dir,
            seal,
        )
        .await
        .map_err(|failure| failure.into_job_failure(request))?;
        uploaded.insert(episode.clone());
        send_serialized_progress(
            reporter,
            ConversionJobProgress::Converting {
                sealed_episodes: completed_before + uploaded.len(),
                total_episodes,
            },
        );
    }
    Ok(())
}

async fn upload_sealed_fragment(
    destination_storage: &Storage,
    staging: &ConversionStaging,
    attempt_id: &str,
    episode: &PlanEpisode,
    fragment_dir: &Path,
    seal: LocalFragmentSeal,
) -> Result<(), ConversionPhaseFailure> {
    let outcome = match seal {
        LocalFragmentSeal::Converted { frame_count } => {
            // The fragment walk touches only this worker's scratch disk.
            let files = collect_local_dataset_files(fragment_dir)
                .map_err(ConversionPhaseFailure::Transient)?;
            let mut uploaded_files = Vec::new();
            for file in files {
                if file.storage_key == LOCAL_FRAGMENT_MARKER_NAME {
                    continue;
                }
                destination_storage
                    .put_file_if_absent(
                        &staging.attempt_file_key(episode, attempt_id, &file.storage_key),
                        &file.path,
                    )
                    .await
                    .map_err(|storage_error| {
                        ConversionPhaseFailure::Transient(format!(
                            "cannot upload fragment file {} for {}: {storage_error}",
                            file.storage_key,
                            episode.describe()
                        ))
                    })?;
                uploaded_files.push(FragmentFile {
                    path: file.storage_key,
                    size_bytes: file.size_bytes,
                });
            }
            EpisodeCompletionOutcome::Converted {
                frame_count,
                files: uploaded_files,
            }
        }
        LocalFragmentSeal::Skipped { reason } => EpisodeCompletionOutcome::Skipped { reason },
    };
    let completion = EpisodeCompletion {
        version: EPISODE_COMPLETION_VERSION,
        attempt: attempt_id.to_owned(),
        outcome,
    };
    // Create-if-absent: exactly one attempt wins an episode; a delayed zombie
    // attempt cannot overwrite the winner, its prefix just becomes garbage.
    destination_storage
        .put_json_if_absent(&staging.completion_marker_key(episode), &completion)
        .await
        .map(|_outcome| ())
        .map_err(|storage_error| {
            ConversionPhaseFailure::Transient(format!(
                "cannot publish completion marker for {}: {storage_error}",
                episode.describe()
            ))
        })
}

#[derive(Debug)]
struct FinalizedConversion {
    total_files: usize,
    total_bytes: u64,
    conversion_summary: serde_json::Value,
}

/// CPU-and-metadata finalize: download the small fragment parquet/meta files,
/// merge them in frozen plan order, publish the merged bookkeeping, and move
/// every MP4 with server-side copies. No video byte crosses this process.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn finalize_conversion(
    request: &JobExecutionRequest,
    destination_storage: &Storage,
    staging: &ConversionStaging,
    plan: &ConversionPlan,
    converter_command: &Path,
    workspace: &ConversionWorkspace,
    max_download_files: usize,
    max_publish_files: usize,
    max_skipped_episodes: Option<u32>,
    reporter: &dyn JobProgressReporter,
) -> Result<FinalizedConversion, JobExecutionFailure> {
    // Every plan episode must be durably resolved before the merge is defined.
    let mut completions_by_episode: BTreeMap<PlanEpisode, EpisodeCompletion> = BTreeMap::new();
    let mut completion_fetches = stream::iter(plan.episodes.clone())
        .map(|episode| {
            let marker_key = staging.completion_marker_key(&episode);
            let destination_storage = destination_storage.clone();
            async move {
                let completion = destination_storage
                    .get_json::<EpisodeCompletion>(&marker_key)
                    .await
                    .map_err(|storage_error| {
                        JobExecutionFailure::transient(format!(
                            "cannot read completion marker for {}: {storage_error}",
                            episode.describe()
                        ))
                    })?;
                Ok::<_, JobExecutionFailure>((episode, completion))
            }
        })
        .buffer_unordered(max_download_files);
    while let Some(fetch) = completion_fetches.next().await {
        let (episode, completion) = fetch?;
        let completion = completion.ok_or_else(|| {
            fail_pipeline_job(
                request,
                format!(
                    "episode {} has no completion marker after conversion",
                    episode.describe()
                ),
            )
        })?;
        completions_by_episode.insert(episode, completion);
    }
    drop(completion_fetches);

    let mut converted: Vec<(PlanEpisode, EpisodeCompletion)> = Vec::new();
    let mut skipped: Vec<(PlanEpisode, String)> = Vec::new();
    for episode in &plan.episodes {
        let completion = completions_by_episode
            .get(episode)
            .expect("every plan episode was fetched above")
            .clone();
        match &completion.outcome {
            EpisodeCompletionOutcome::Converted { .. } => {
                converted.push((episode.clone(), completion));
            }
            EpisodeCompletionOutcome::Skipped { reason } => {
                skipped.push((episode.clone(), reason.clone()));
            }
        }
    }
    if converted.is_empty() {
        return Err(fail_pipeline_job(
            request,
            "no episodes were converted; dataset not created".to_owned(),
        ));
    }
    let skip_budget = max_skipped_episodes.map_or_else(
        || conversion_skip_budget(plan.episodes.len()),
        |accepted| accepted as usize,
    );
    if skipped.len() > skip_budget {
        return Err(fail_pipeline_job(
            request,
            format!(
                "{} of {} episodes were skipped (budget {skip_budget}): mass skipping means a \
                 systemic converter problem, not data edges — an operator who has inspected \
                 the skip reasons can accept them via max_skipped_episodes",
                skipped.len(),
                plan.episodes.len()
            ),
        ));
    }
    send_serialized_progress(
        reporter,
        ConversionJobProgress::Finalizing {
            converted_episodes: converted.len(),
            skipped_episodes: skipped.len(),
        },
    );

    // Download only the non-video fragment files the merge reads.
    let finalize_fragments_dir = workspace.finalize_fragments_dir();
    let mut pending_downloads = Vec::new();
    for (episode, completion) in &converted {
        let EpisodeCompletionOutcome::Converted { files, .. } = &completion.outcome else {
            continue;
        };
        for file in files {
            if file.path.starts_with("videos/") {
                continue;
            }
            pending_downloads.push((
                staging.attempt_file_key(episode, &completion.attempt, &file.path),
                finalize_fragments_dir
                    .join(&episode.task)
                    .join(&episode.episode_dir)
                    .join(&file.path),
            ));
        }
    }
    let mut downloads = stream::iter(pending_downloads)
        .map(|(source_key, local_path)| {
            let destination_storage = destination_storage.clone();
            async move {
                let outcome = destination_storage
                    .get_to_file(&source_key, &local_path)
                    .await
                    .map_err(|storage_error| {
                        format!("cannot download fragment file {source_key}: {storage_error}")
                    })?;
                if outcome == pareto_storage::FetchOutcome::NotFound {
                    return Err(format!(
                        "fragment file {source_key} named by its completion marker is missing"
                    ));
                }
                Ok(())
            }
        })
        .buffer_unordered(max_download_files);
    while let Some(download) = downloads.next().await {
        download.map_err(JobExecutionFailure::transient)?;
    }
    drop(downloads);

    // Merge in frozen plan order; videos become a relocation map.
    let converted_episodes: Vec<PlanEpisode> = converted
        .iter()
        .map(|(episode, _)| episode.clone())
        .collect();
    let merge_episodes_file = workspace.run_dir.join("episodes-converted.json");
    write_episodes_file(&merge_episodes_file, &converted_episodes)
        .await
        .map_err(JobExecutionFailure::transient)?;
    let finalize_dataset_dir = workspace.finalize_dataset_dir();
    let video_map_file = workspace.run_dir.join("video-map.json");
    run_fragment_merge(
        converter_command,
        &finalize_fragments_dir,
        &merge_episodes_file,
        &finalize_dataset_dir,
        &video_map_file,
    )
    .await
    .map_err(|merge_error| fail_pipeline_job(request, merge_error))?;

    // Publish the merged bookkeeping files. The walk touches only this
    // worker's scratch disk.
    let merged_files = collect_local_dataset_files(&finalize_dataset_dir)
        .map_err(JobExecutionFailure::transient)?;
    if merged_files.is_empty() {
        return Err(fail_pipeline_job(
            request,
            "fragment merge produced an empty dataset directory".to_owned(),
        ));
    }
    let (published_files, published_bytes) = publish_local_dataset(
        destination_storage,
        merged_files,
        max_publish_files,
        reporter,
    )
    .await
    .map_err(JobExecutionFailure::transient)?;

    // Server-side-copy every MP4 from its winning attempt prefix.
    let video_map_bytes = tokio::fs::read(&video_map_file).await.map_err(|io_error| {
        JobExecutionFailure::transient(format!("cannot read video relocation map: {io_error}"))
    })?;
    let video_map: VideoRelocationMap =
        serde_json::from_slice(&video_map_bytes).map_err(|parse_error| {
            fail_pipeline_job(
                request,
                format!("cannot parse video relocation map: {parse_error}"),
            )
        })?;
    if video_map.version != 1 {
        return Err(fail_pipeline_job(
            request,
            format!(
                "video relocation map has unsupported version {}",
                video_map.version
            ),
        ));
    }
    let attempt_by_episode: BTreeMap<PlanEpisode, &EpisodeCompletion> = converted
        .iter()
        .map(|(episode, completion)| (episode.clone(), completion))
        .collect();
    let mut pending_copies = Vec::new();
    for entry in &video_map.relocations {
        let (episode, completion) =
            resolve_relocation_episode(entry, &finalize_fragments_dir, &attempt_by_episode)
                .map_err(|resolve_error| fail_pipeline_job(request, resolve_error))?;
        let EpisodeCompletionOutcome::Converted { files, .. } = &completion.outcome else {
            unreachable!("only converted episodes reach the merge");
        };
        let video_bytes = files
            .iter()
            .find(|file| file.path == entry.fragment_path)
            .map(|file| file.size_bytes)
            .ok_or_else(|| {
                fail_pipeline_job(
                    request,
                    format!(
                        "relocation source {} for {} is not in its completion marker",
                        entry.fragment_path,
                        episode.describe()
                    ),
                )
            })?;
        pending_copies.push((
            staging.attempt_file_key(&episode, &completion.attempt, &entry.fragment_path),
            entry.final_path.clone(),
            video_bytes,
        ));
    }
    let total_videos = pending_copies.len();
    let mut relocated_files = 0_usize;
    let mut relocated_bytes = 0_u64;
    let mut copies = stream::iter(pending_copies)
        .map(|(source_key, final_key, size_bytes)| {
            let destination_storage = destination_storage.clone();
            async move {
                destination_storage
                    .copy_if_absent(&source_key, &final_key)
                    .await
                    .map_err(|storage_error| {
                        format!(
                            "cannot relocate video {source_key} -> {final_key}: {storage_error}"
                        )
                    })?;
                Ok::<u64, String>(size_bytes)
            }
        })
        .buffer_unordered(max_publish_files);
    while let Some(copy_result) = copies.next().await {
        relocated_bytes =
            relocated_bytes.saturating_add(copy_result.map_err(JobExecutionFailure::transient)?);
        relocated_files += 1;
        if relocated_files == total_videos || relocated_files.is_multiple_of(50) {
            send_serialized_progress(
                reporter,
                ConversionJobProgress::RelocatingVideos {
                    relocated_files,
                    total_files: total_videos,
                },
            );
        }
    }
    drop(copies);

    let mut converted_per_task: BTreeMap<String, u64> = BTreeMap::new();
    let mut total_frames = 0_u64;
    for (episode, completion) in &converted {
        let EpisodeCompletionOutcome::Converted { frame_count, .. } = &completion.outcome else {
            unreachable!("only converted episodes are counted");
        };
        *converted_per_task.entry(episode.task.clone()).or_default() += 1;
        total_frames += frame_count;
    }
    let conversion_summary = serde_json::json!({
        "config_hash": plan.config_hash,
        "fps": plan.fps,
        "total_episodes": converted.len(),
        "total_frames": total_frames,
        "converted_per_task": converted_per_task,
        "skipped": skipped
            .iter()
            .map(|(episode, reason)| format!("{} ({reason})", episode.describe()))
            .collect::<Vec<_>>(),
    });
    Ok(FinalizedConversion {
        total_files: published_files + total_videos,
        total_bytes: published_bytes.saturating_add(relocated_bytes),
        conversion_summary,
    })
}

/// Maps a merge relocation entry back to the plan episode whose winning
/// attempt prefix holds the source bytes.
fn resolve_relocation_episode<'completions>(
    entry: &VideoRelocationEntry,
    finalize_fragments_dir: &Path,
    attempt_by_episode: &BTreeMap<PlanEpisode, &'completions EpisodeCompletion>,
) -> Result<(PlanEpisode, &'completions EpisodeCompletion), String> {
    let fragment_root = PathBuf::from(&entry.fragment_root);
    let relative = fragment_root
        .strip_prefix(finalize_fragments_dir)
        .map_err(|_| {
            format!(
                "relocation fragment root {} is outside the finalize directory",
                entry.fragment_root
            )
        })?;
    let components: Vec<String> = relative
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect();
    let [task, episode_dir] = components.as_slice() else {
        return Err(format!(
            "relocation fragment root {} is not <task>/<episode_dir>",
            entry.fragment_root
        ));
    };
    let episode = PlanEpisode {
        task: task.clone(),
        episode_dir: episode_dir.clone(),
    };
    let completion = attempt_by_episode.get(&episode).copied().ok_or_else(|| {
        format!(
            "relocation names unknown converted episode {}",
            episode.describe()
        )
    })?;
    Ok((episode, completion))
}

async fn write_episodes_file(path: &Path, episodes: &[PlanEpisode]) -> Result<(), String> {
    let document = EpisodesFile {
        version: EPISODES_FILE_VERSION,
        episodes,
    };
    let rendered = serde_json::to_vec_pretty(&document)
        .map_err(|serialize_error| format!("cannot serialize episodes file: {serialize_error}"))?;
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|io_error| format!("cannot create {}: {io_error}", parent.display()))?;
    }
    tokio::fs::write(path, rendered)
        .await
        .map_err(|io_error| format!("cannot write {}: {io_error}", path.display()))
}

async fn run_converter_probe_fps(
    converter_command: &Path,
    input_dir: &Path,
    episodes_file: &Path,
    output_file: &Path,
) -> Result<FpsProbeOutcome, String> {
    let exit_status = tokio::process::Command::new(converter_command)
        .arg("probe-fps")
        .arg("--input-dir")
        .arg(input_dir)
        .arg("--episodes-file")
        .arg(episodes_file)
        .arg("--output")
        .arg(output_file)
        .kill_on_drop(true)
        .status()
        .await
        .map_err(|io_error| {
            format!(
                "cannot start fps probe {}: {io_error}",
                converter_command.display()
            )
        })?;
    if !exit_status.success() {
        return Err(format!("fps probe exited with status {exit_status}"));
    }
    let probe_bytes = std::fs::read(output_file).map_err(|io_error| {
        format!(
            "cannot read fps probe output {}: {io_error}",
            output_file.display()
        )
    })?;
    let probe: FpsProbeOutcome = serde_json::from_slice(&probe_bytes).map_err(|parse_error| {
        format!(
            "cannot parse fps probe output {}: {parse_error}",
            output_file.display()
        )
    })?;
    if let FpsProbeOutcome::Found(found) = &probe
        && (found.version != 1 || found.fps == 0)
    {
        return Err(format!(
            "fps probe output {} is invalid (version {}, fps {})",
            output_file.display(),
            found.version,
            found.fps
        ));
    }
    Ok(probe)
}

#[allow(clippy::too_many_arguments)]
fn spawn_fragment_converter(
    converter_command: &Path,
    input_dir: &Path,
    fragments_dir: &Path,
    episodes_file: &Path,
    fps: u32,
    gpu_endpoint: &str,
    gpu_scratch_dir: &Path,
    converter: &DatasetConverterSpec,
) -> Result<tokio::process::Child, String> {
    let DatasetConverterSpec::MediaConverter(converter_spec) = converter else {
        return Err("GPU fragment execution requires the media converter".to_owned());
    };
    let mut command = tokio::process::Command::new(converter_command);
    command
        .arg("convert")
        .arg("--input-dir")
        .arg(input_dir)
        .arg("--fragments-dir")
        .arg(fragments_dir)
        .arg("--episodes-file")
        .arg(episodes_file)
        .arg("--fps")
        .arg(fps.to_string())
        .arg("--gpu-endpoint")
        .arg(gpu_endpoint)
        .arg("--gpu-scratch-dir")
        .arg(gpu_scratch_dir);
    append_converter_arguments(&mut command, converter_spec);
    command.kill_on_drop(true).spawn().map_err(|io_error| {
        format!(
            "cannot start GPU converter {}: {io_error}",
            converter_command.display()
        )
    })
}

async fn run_fragment_merge(
    converter_command: &Path,
    fragments_dir: &Path,
    episodes_file: &Path,
    output_dir: &Path,
    video_map_output: &Path,
) -> Result<(), String> {
    let exit_status = tokio::process::Command::new(converter_command)
        .arg("merge-fragments")
        .arg("--fragments-dir")
        .arg(fragments_dir)
        .arg("--episodes-file")
        .arg(episodes_file)
        .arg("--output-dir")
        .arg(output_dir)
        .arg("--video-map-output")
        .arg(video_map_output)
        .kill_on_drop(true)
        .status()
        .await
        .map_err(|io_error| {
            format!(
                "cannot start fragment merge {}: {io_error}",
                converter_command.display()
            )
        })?;
    if !exit_status.success() {
        return Err(format!("fragment merge exited with status {exit_status}"));
    }
    Ok(())
}

fn append_converter_arguments(command: &mut tokio::process::Command, spec: &MediaConverterSpec) {
    command
        .arg("--lerobot-repo-id")
        .arg(&spec.lerobot_repo_id)
        .arg("--robot-type")
        .arg(&spec.robot_type)
        .arg("--image-height")
        .arg(spec.image_height.to_string())
        .arg("--image-width")
        .arg(spec.image_width.to_string())
        .arg("--workers")
        .arg(spec.worker_count.to_string())
        .arg("--gpu-constant-quality")
        .arg(spec.gpu_constant_quality.to_string())
        .arg("--gpu-preset")
        .arg(&spec.gpu_preset)
        .arg("--gpu-batch-size")
        .arg(spec.gpu_batch_size.to_string());
    if let Some(gpu_count) = spec.gpu_count {
        command.arg("--gpu-count").arg(gpu_count.to_string());
    }
}

fn send_serialized_progress<T: Serialize>(reporter: &dyn JobProgressReporter, progress: T) {
    if let Ok(serialized_progress) = serde_json::to_value(progress) {
        reporter.record_progress(serialized_progress);
    }
}

fn report_prepared_dataset_open_progress(
    reporter: &dyn JobProgressReporter,
    stage: PreparedDatasetOpenStage,
    progress: DatasetOpenProgress,
) {
    send_serialized_progress(
        reporter,
        ConversionJobProgress::DatasetOpening {
            stage,
            progress: progress.into(),
        },
    );
}

fn collect_local_dataset_files(dataset_root: &Path) -> Result<Vec<LocalDatasetFile>, String> {
    let mut pending_directories = vec![dataset_root.to_owned()];
    let mut files = Vec::new();
    while let Some(directory) = pending_directories.pop() {
        let entries = std::fs::read_dir(&directory).map_err(|io_error| {
            format!(
                "cannot read converted dataset directory {}: {io_error}",
                directory.display()
            )
        })?;
        for entry_result in entries {
            let entry = entry_result
                .map_err(|io_error| format!("cannot read converted dataset entry: {io_error}"))?;
            let file_type = entry.file_type().map_err(|io_error| {
                format!(
                    "cannot inspect converted dataset entry {}: {io_error}",
                    entry.path().display()
                )
            })?;
            if file_type.is_dir() {
                pending_directories.push(entry.path());
            } else if file_type.is_file() {
                let path = entry.path();
                let relative_path = path.strip_prefix(dataset_root).map_err(|strip_error| {
                    format!(
                        "cannot relativize converted file {}: {strip_error}",
                        path.display()
                    )
                })?;
                let storage_key = relative_path_to_storage_key(relative_path)?;
                let size_bytes = entry
                    .metadata()
                    .map_err(|io_error| {
                        format!(
                            "cannot inspect converted file {}: {io_error}",
                            path.display()
                        )
                    })?
                    .len();
                files.push(LocalDatasetFile {
                    path,
                    storage_key,
                    size_bytes,
                });
            } else {
                return Err(format!(
                    "converted dataset contains unsupported non-file entry {}",
                    entry.path().display()
                ));
            }
        }
    }
    files.sort_by(|left, right| left.storage_key.cmp(&right.storage_key));
    Ok(files)
}

fn relative_path_to_storage_key(relative_path: &Path) -> Result<String, String> {
    let components: Result<Vec<&str>, String> = relative_path
        .components()
        .map(|component| {
            component.as_os_str().to_str().ok_or_else(|| {
                format!(
                    "converted dataset path is not UTF-8: {}",
                    relative_path.display()
                )
            })
        })
        .collect();
    Ok(components?.join("/"))
}

async fn publish_local_dataset(
    destination_storage: &Storage,
    files: Vec<LocalDatasetFile>,
    max_publish_files: usize,
    reporter: &dyn JobProgressReporter,
) -> Result<(usize, u64), String> {
    let total_files = files.len();
    let mut published_files = 0_usize;
    let mut published_bytes = 0_u64;
    let mut uploads = stream::iter(files)
        .map(|file| {
            let destination_storage = destination_storage.clone();
            async move {
                destination_storage
                    .put_file_if_absent(&file.storage_key, &file.path)
                    .await
                    .map_err(|storage_error| {
                        format!(
                            "cannot publish converted file {}: {storage_error}",
                            file.storage_key
                        )
                    })?;
                Ok::<u64, String>(file.size_bytes)
            }
        })
        .buffer_unordered(max_publish_files);
    while let Some(upload_result) = uploads.next().await {
        published_bytes = published_bytes.saturating_add(upload_result?);
        published_files += 1;
        if published_files == total_files || published_files.is_multiple_of(100) {
            send_serialized_progress(
                reporter,
                ConversionJobProgress::Publishing {
                    published_files,
                    total_files,
                    published_bytes,
                },
            );
        }
    }
    Ok((published_files, published_bytes))
}

#[cfg(test)]
mod tests {
    use pareto_lerobot::ExportDestinationProblem;
    use tempfile::tempdir;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    /// The fps probe reports "none of these candidates is `RealSense`" on
    /// the success side; both output shapes must parse.
    #[test]
    fn fps_probe_outcome_parses_both_result_shapes() {
        let found: FpsProbeOutcome = serde_json::from_value(serde_json::json!({
            "version": 1,
            "fps": 30,
            "probe_task": "stack_cups",
            "probe_episode_dir": "episode-0001",
        }))
        .expect("found shape parses");
        assert!(matches!(
            found,
            FpsProbeOutcome::Found(FpsProbeOutput { fps: 30, .. })
        ));

        let no_capable_station: FpsProbeOutcome = serde_json::from_value(serde_json::json!({
            "version": 1,
            "no_fps_capable_station_in_candidates": true,
        }))
        .expect("no-candidate shape parses");
        assert!(matches!(
            no_capable_station,
            FpsProbeOutcome::NoFpsCapableStationInCandidates { .. }
        ));
    }

    /// COORDINATE guard: the Rust-side mcap path must mirror the acquisition
    /// layout `plan_episodes_from_acquisition` parses and the converter's
    /// `EpisodeRef.episode_mcap_relpath`.
    #[test]
    fn plan_episode_mcap_path_round_trips_through_the_manifest_pattern() {
        let episode = PlanEpisode {
            task: "stack_cups".to_owned(),
            episode_dir: "episode-0001".to_owned(),
        };
        let source_path = episode.mcap_source_path();
        assert_eq!(
            source_path,
            "data/train/stack_cups/episode-0001/episode.mcap"
        );
        let segments: Vec<&str> = source_path.split('/').collect();
        assert!(matches!(
            segments.as_slice(),
            ["data", "train", _, _, "episode.mcap"]
        ));
    }

    /// Guard for the stale-worker rule: failures caused by a worker's LOCAL
    /// environment must classify Transient, never terminal.
    #[test]
    fn local_environment_materialization_failures_are_transient() {
        let stale_export_leftovers =
            DatasetIngestionError::Lerobot(LerobotError::ExportDestination {
                dest: std::path::PathBuf::from("/scratch/chunks/00042/dataset"),
                problem: ExportDestinationProblem::NotEmpty,
            });
        let scratch_filesystem_trouble = DatasetIngestionError::Io {
            path: std::path::PathBuf::from("/scratch/finalize/dataset/meta/info.json"),
            source: std::io::Error::from(std::io::ErrorKind::NotFound),
        };
        for local_environment_error in [stale_export_leftovers, scratch_filesystem_trouble] {
            assert!(
                matches!(
                    ConversionPhaseFailure::from_materialization_error(
                        "test",
                        &local_environment_error
                    ),
                    ConversionPhaseFailure::Transient(_)
                ),
                "local-environment error must be transient: {local_environment_error}"
            );
        }
    }

    #[test]
    fn data_shape_materialization_failures_stay_terminal() {
        let invalid_plan = DatasetIngestionError::InvalidPlan {
            detail: "unsupported schema".to_owned(),
        };
        let inconsistent_source =
            DatasetIngestionError::Lerobot(LerobotError::InconsistentMetadata {
                detail: "info.json root is not an object".to_owned(),
            });
        for data_shape_error in [invalid_plan, inconsistent_source] {
            assert!(
                matches!(
                    ConversionPhaseFailure::from_materialization_error("test", &data_shape_error),
                    ConversionPhaseFailure::Business(_)
                ),
                "data-shape error must stay terminal: {data_shape_error}"
            );
        }
    }

    /// A sidecar health endpoint that reports `transcode_ready: false` for the
    /// first `not_ready_responses` polls, then ready forever after. The
    /// returned server must stay in scope: dropping it stops the endpoint.
    async fn spawn_gpu_sidecar_health_stub(not_ready_responses: u64) -> MockServer {
        let mock_server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"transcode_ready": false})),
            )
            .up_to_n_times(not_ready_responses)
            .with_priority(1)
            .mount(&mock_server)
            .await;
        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"transcode_ready": true})),
            )
            .mount(&mock_server)
            .await;
        mock_server
    }

    #[tokio::test]
    async fn sidecar_preflight_waits_through_a_slow_start_until_transcode_ready() {
        let sidecar = spawn_gpu_sidecar_health_stub(1).await;

        wait_for_gpu_sidecar_transcode_ready_with_poll_interval(
            &sidecar.uri(),
            Duration::from_secs(1),
            Duration::from_millis(5),
        )
        .await
        .expect("preflight must succeed once the sidecar reports ready");
    }

    #[tokio::test]
    async fn sidecar_preflight_budget_exhaustion_is_transient_not_business_terminal() {
        // An unbound localhost port: connection refused on every poll.
        let failure =
            wait_for_gpu_sidecar_transcode_ready("http://127.0.0.1:9", Duration::from_millis(200))
                .await
                .expect_err("an unreachable sidecar must exhaust the budget");
        assert_eq!(failure.retry, pareto_jobs::FailureRetry::Transient);
        assert!(failure.message.contains("transcode_ready"));
    }

    #[test]
    fn conversion_source_storage_blips_are_transient_not_business_terminal() {
        // The exact wedged-RPC shape the storage layer surfaces on a GCS blip;
        // the prepared executor hits this reading the acquisition manifest.
        let wedged_manifest_read =
            AcquisitionError::Storage(pareto_storage::StorageError::OperationDeadlineExceeded {
                operation: "get",
                key: "raw/hugging-face/manifest.json".to_owned(),
                deadline_secs: 120,
            });

        let failure = ConversionPhaseFailure::from_acquisition_error(
            "cannot read acquisition manifest",
            &wedged_manifest_read,
        )
        .into_job_failure(&conversion_request());

        assert_eq!(failure.retry, pareto_jobs::FailureRetry::Transient);
        assert!(failure.message.contains("cannot read acquisition manifest"));
        assert!(failure.message.contains("deadline"));
    }

    #[test]
    fn conversion_source_data_defects_stay_business_terminal() {
        let missing_manifest = AcquisitionError::ManifestNotFound {
            acquisition_id: "missing_acquisition".to_owned(),
        };

        let failure = ConversionPhaseFailure::from_acquisition_error(
            "cannot read acquisition manifest",
            &missing_manifest,
        )
        .into_job_failure(&conversion_request());

        assert_eq!(failure.retry, pareto_jobs::FailureRetry::BusinessTerminal);
        assert!(failure.message.contains("missing_acquisition"));
    }

    #[test]
    fn acquisition_job_result_stays_compact_and_preserves_manifest_summary() {
        let source_paths: Vec<String> = (0..10_000)
            .map(|file_index| format!("data/file_{file_index:05}.parquet"))
            .collect();
        let source_path_references: Vec<&str> = source_paths.iter().map(String::as_str).collect();
        let mut manifest = acquisition_manifest_with_files(&source_path_references);
        for (object_index, object) in manifest.objects.iter_mut().enumerate() {
            object.size_bytes = u64::try_from(object_index + 1).expect("object index fits u64");
        }
        manifest.total_bytes = manifest
            .objects
            .iter()
            .map(|object| object.size_bytes)
            .sum();
        let result_json = serialize_acquisition_job_result(&manifest).expect("acquisition result");
        let serialized_result =
            serde_json::to_vec(&result_json).expect("serialize acquisition result");

        // Temporal rejects payloads around 2 MB; keep a wide safety margin.
        assert!(serialized_result.len() < 1_000_000);
        assert_eq!(result_json["acquisition_id"], manifest.acquisition_id);
        assert_eq!(result_json["repo_id"], manifest.repo_id);
        assert_eq!(result_json["resolved_revision"], manifest.resolved_revision);
        assert_eq!(result_json["total_files"], manifest.objects.len());
        assert_eq!(result_json["total_bytes"], manifest.total_bytes);
        assert_eq!(
            result_json["manifest_key"],
            acquisition_manifest_key(&manifest.acquisition_id)
        );
        assert!(result_json.get("objects").is_none());
    }

    #[test]
    fn converted_dataset_files_are_recursive_sorted_and_storage_relative() {
        let dataset_directory = tempdir().expect("dataset tempdir");
        std::fs::create_dir_all(dataset_directory.path().join("meta/nested"))
            .expect("nested directory");
        std::fs::write(dataset_directory.path().join("z.json"), b"z").expect("top-level file");
        std::fs::write(dataset_directory.path().join("meta/nested/a.json"), b"abc")
            .expect("nested file");

        let files = collect_local_dataset_files(dataset_directory.path()).expect("collect files");

        assert_eq!(
            files
                .iter()
                .map(|file| file.storage_key.as_str())
                .collect::<Vec<_>>(),
            vec!["meta/nested/a.json", "z.json"]
        );
        assert_eq!(files.iter().map(|file| file.size_bytes).sum::<u64>(), 4);
    }

    #[test]
    fn plan_episodes_follow_the_acquisition_manifest_order() {
        let manifest = acquisition_manifest_with_files(&[
            "README.md",
            "data/train/task_a/episode_0001/episode.mcap",
            "data/train/task_b/episode_0002/episode.mcap",
            "data/train/task_a/episode_0001/notes.txt",
        ]);

        let episodes = plan_episodes_from_acquisition(&manifest).expect("plan episodes");

        assert_eq!(
            episodes,
            vec![
                PlanEpisode {
                    task: "task_a".to_owned(),
                    episode_dir: "episode_0001".to_owned()
                },
                PlanEpisode {
                    task: "task_b".to_owned(),
                    episode_dir: "episode_0002".to_owned()
                },
            ]
        );
    }

    #[test]
    fn acquisitions_without_episode_objects_cannot_be_planned() {
        let manifest = acquisition_manifest_with_files(&["README.md"]);
        let error = plan_episodes_from_acquisition(&manifest).expect_err("no episodes");
        assert!(error.contains("no data/train"));
    }

    #[test]
    fn plan_fps_conforms_the_most_episodes_on_mixed_rate_corpora() {
        // Uniform corpora keep their rate.
        assert_eq!(select_plan_fps(&[60, 60, 60]), Some(60));
        assert_eq!(select_plan_fps(&[30]), Some(30));
        // Mixed 30/60: nominal 30 conforms BOTH (60 downsamples 2x→30);
        // nominal 60 would mass-skip every 30fps episode. Majority direction
        // must not matter — 60-heavy samples still pick 30.
        assert_eq!(select_plan_fps(&[60, 30, 30]), Some(30));
        assert_eq!(select_plan_fps(&[60, 60, 30]), Some(30));
        // 60/120 mix conforms fully at nominal 60.
        assert_eq!(select_plan_fps(&[60, 120, 60]), Some(60));
        // Unrelatable rates tie on conformance; the LOWER rate wins.
        assert_eq!(select_plan_fps(&[44, 30]), Some(30));
        // No samples, no plan fps.
        assert_eq!(select_plan_fps(&[]), None);
    }

    #[test]
    fn prepared_source_identity_requires_the_spec_pinned_revision() {
        let spec = prepared_subset_spec_fixture();
        let mut manifest = prepared_manifest_with_files(&["meta/info.json"]);
        validate_prepared_source_manifest(&manifest, &spec).expect("matching pinned source");

        manifest.resolved_revision = "different-commit".to_owned();
        let error = validate_prepared_source_manifest(&manifest, &spec)
            .expect_err("a different source revision must not be normalized");
        assert!(error.contains(&spec.revision));
    }

    #[test]
    fn prepared_plan_rejects_payload_files_absent_from_the_acquisition() {
        let spec = prepared_subset_spec_fixture();
        let manifest =
            prepared_manifest_with_files(&["meta/info.json", "data/chunk-000/file-000.parquet"]);
        let plan = PackedSubsetPlan {
            schema_version: pareto_dataset_ingestion::PACKED_SUBSET_PLAN_SCHEMA_VERSION,
            source_dataset: pareto_dataset_ingestion::SourceDatasetRevision {
                repository: spec.repository.clone(),
                revision: spec.revision.clone(),
                adapter: pareto_dataset_ingestion::DatasetAdapter::GenericLerobotV3,
            },
            selection_policy: "test".to_owned(),
            retained_cameras: vec!["top".to_owned()],
            primary_camera: "top".to_owned(),
            episodes: Vec::new(),
            total_frames: 0,
            source_data_files_to_rewrite: BTreeSet::from([
                "data/chunk-000/file-000.parquet".to_owned()
            ]),
            source_video_files_to_copy: BTreeMap::from([(
                "top".to_owned(),
                BTreeSet::from(["videos/top/chunk-000/file-000.mp4".to_owned()]),
            )]),
        };

        let error = validate_plan_payloads_were_acquired(&manifest, &plan)
            .expect_err("the missing packed video must be reported");
        assert!(error.contains("videos/top/chunk-000/file-000.mp4"));
    }

    #[test]
    fn config_hash_is_stable_and_spec_sensitive() {
        let converter = DatasetConverterSpec::MediaConverter(media_converter_spec(28));
        let first = conversion_config_hash("robot_dataset_acquisition", &converter);
        let second = conversion_config_hash("robot_dataset_acquisition", &converter);
        assert_eq!(first, second);

        let requality = DatasetConverterSpec::MediaConverter(media_converter_spec(24));
        assert_ne!(
            first,
            conversion_config_hash("robot_dataset_acquisition", &requality)
        );
        assert_ne!(
            first,
            conversion_config_hash("other_acquisition", &converter)
        );
    }

    #[test]
    fn staging_keys_are_deterministic_and_attempt_scoped() {
        let staging = ConversionStaging::for_config_hash("abcd1234");
        let episode = PlanEpisode {
            task: "fold".to_owned(),
            episode_dir: "episode_0001".to_owned(),
        };
        assert_eq!(staging.plan_key(), "_conversion/abcd1234/plan.json");
        assert_eq!(
            staging.completion_marker_key(&episode),
            "_conversion/abcd1234/episodes/fold/episode_0001/complete.json"
        );
        assert_eq!(
            staging.attempt_file_key(&episode, "run-1", "videos/top/chunk-000/file-000.mp4"),
            "_conversion/abcd1234/episodes/fold/episode_0001/run-1/videos/top/chunk-000/file-000.mp4"
        );
    }

    #[test]
    fn episode_completion_markers_round_trip_their_status() {
        let converted = EpisodeCompletion {
            version: EPISODE_COMPLETION_VERSION,
            attempt: "run-1".to_owned(),
            outcome: EpisodeCompletionOutcome::Converted {
                frame_count: 42,
                files: vec![FragmentFile {
                    path: "meta/info.json".to_owned(),
                    size_bytes: 10,
                }],
            },
        };
        let serialized = serde_json::to_value(&converted).expect("serialize marker");
        assert_eq!(serialized["status"], "converted");
        let round_tripped: EpisodeCompletion =
            serde_json::from_value(serialized).expect("parse marker");
        assert!(matches!(
            round_tripped.outcome,
            EpisodeCompletionOutcome::Converted {
                frame_count: 42,
                ..
            }
        ));

        let seal: LocalFragmentSeal = serde_json::from_str(
            r#"{"version":1,"status":"skipped","task":"fold","episode_dir":"e1","reason":"zed"}"#,
        )
        .expect("parse local seal");
        assert!(matches!(seal, LocalFragmentSeal::Skipped { reason } if reason == "zed"));
    }

    struct NullReporter;

    impl JobProgressReporter for NullReporter {
        fn record_progress(&self, _progress: serde_json::Value) {}
    }

    fn conversion_request() -> JobExecutionRequest {
        JobExecutionRequest {
            dataset: pareto_api_types::ScopedDatasetId::parse(
                pareto_api_types::DataScope::Public,
                "robot-dataset",
            )
            .expect("valid dataset"),
            job_id: "conversion-test".to_owned(),
            run_id: "run1".to_owned(),
            kind: pareto_jobs::JobKind::Conversion,
            spec: serde_json::json!({}),
            actor: "test".to_owned(),
            attempt_number: std::num::NonZeroU32::new(1).expect("nonzero"),
            prior_progress: None,
        }
    }

    fn local_storage(root: &Path) -> Storage {
        let storage_root =
            pareto_storage::parse_storage_root(root.to_str().expect("utf-8 storage root"))
                .expect("storage root");
        Storage::open(&storage_root, &pareto_storage::GcsAuth::Default).expect("open storage")
    }

    fn seal_local_fragment(fragment_dir: &Path, video_bytes: &[u8], frame_count: u64) {
        std::fs::create_dir_all(fragment_dir.join("meta")).expect("fragment meta dir");
        std::fs::write(fragment_dir.join("meta/info.json"), b"{\"fps\":30}").expect("info");
        let video_path = fragment_dir.join("videos/observation.images.top/chunk-000/file-000.mp4");
        std::fs::create_dir_all(video_path.parent().expect("video parent")).expect("video dir");
        std::fs::write(&video_path, video_bytes).expect("video");
        std::fs::write(
            fragment_dir.join(LOCAL_FRAGMENT_MARKER_NAME),
            serde_json::to_vec(&serde_json::json!({
                "version": 1,
                "status": "converted",
                "task": "task_a",
                "episode_dir": "episode_0001",
                "frame_count": frame_count,
                "fps": 30,
            }))
            .expect("seal json"),
        )
        .expect("seal");
    }

    fn write_executable_script(path: &Path, body: &str) {
        std::fs::write(path, body).expect("script");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
                .expect("script permissions");
        }
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn sealed_fragments_upload_to_attempt_prefixes_and_the_first_marker_wins() {
        let storage_dir = tempdir().expect("storage tempdir");
        let scratch_dir = tempdir().expect("scratch tempdir");
        let storage = local_storage(storage_dir.path());
        let staging = ConversionStaging::for_config_hash("hash01");
        let episodes = vec![
            PlanEpisode {
                task: "task_a".to_owned(),
                episode_dir: "episode_0001".to_owned(),
            },
            PlanEpisode {
                task: "task_b".to_owned(),
                episode_dir: "episode_0002".to_owned(),
            },
        ];
        let request = conversion_request();

        // The live attempt seals one converted and one skipped fragment.
        let fragments_dir = scratch_dir.path().join("live/fragments");
        seal_local_fragment(
            &fragments_dir.join("task_a/episode_0001"),
            b"winner-bytes",
            5,
        );
        let skipped_dir = fragments_dir.join("task_b/episode_0002");
        std::fs::create_dir_all(&skipped_dir).expect("skipped dir");
        std::fs::write(
            skipped_dir.join(LOCAL_FRAGMENT_MARKER_NAME),
            br#"{"version":1,"status":"skipped","task":"task_b","episode_dir":"episode_0002","reason":"non-RealSense station (zed_x)"}"#,
        )
        .expect("skipped seal");

        let mut uploaded = BTreeSet::new();
        sweep_and_upload_sealed_fragments(
            &request,
            &storage,
            &staging,
            "run1-1",
            &fragments_dir,
            &episodes,
            &mut uploaded,
            0,
            episodes.len(),
            &NullReporter,
        )
        .await
        .expect("sweep uploads sealed fragments");
        assert_eq!(uploaded.len(), 2);

        let completions = fetch_episode_completions(&storage, &staging, &episodes, 4)
            .await
            .expect("fetch markers at their exact keys");
        assert!(
            completions
                .iter()
                .all(|(_, completion)| completion.is_some()),
            "both episodes must be durably resolved"
        );

        let converted_marker: EpisodeCompletion = storage
            .get_json(&staging.completion_marker_key(&episodes[0]))
            .await
            .expect("read marker")
            .expect("marker present");
        assert_eq!(converted_marker.attempt, "run1-1");
        let EpisodeCompletionOutcome::Converted { frame_count, files } = &converted_marker.outcome
        else {
            panic!("expected converted marker");
        };
        assert_eq!(*frame_count, 5);
        assert!(
            files
                .iter()
                .all(|file| file.path != LOCAL_FRAGMENT_MARKER_NAME),
            "the local seal must not be published as an artifact file"
        );

        // A delayed zombie attempt re-seals the same episode with different
        // bytes: its files land under its own immutable prefix, but the
        // completion marker (and therefore the finalize) still names the winner.
        let zombie_fragments_dir = scratch_dir.path().join("zombie/fragments");
        seal_local_fragment(
            &zombie_fragments_dir.join("task_a/episode_0001"),
            b"zombie-bytes",
            5,
        );
        let mut zombie_uploaded = BTreeSet::new();
        sweep_and_upload_sealed_fragments(
            &request,
            &storage,
            &staging,
            "run0-9",
            &zombie_fragments_dir,
            &episodes[..1],
            &mut zombie_uploaded,
            0,
            episodes.len(),
            &NullReporter,
        )
        .await
        .expect("zombie sweep is safe");

        let marker_after_zombie: EpisodeCompletion = storage
            .get_json(&staging.completion_marker_key(&episodes[0]))
            .await
            .expect("read marker")
            .expect("marker present");
        assert_eq!(
            marker_after_zombie.attempt, "run1-1",
            "create-if-absent markers must be immutable"
        );
        let winning_video = storage
            .get_bytes(&staging.attempt_file_key(
                &episodes[0],
                "run1-1",
                "videos/observation.images.top/chunk-000/file-000.mp4",
            ))
            .await
            .expect("read winning video")
            .expect("winning video present");
        assert_eq!(winning_video, b"winner-bytes");
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn finalize_merges_in_plan_order_and_relocates_videos_server_side() {
        let storage_dir = tempdir().expect("storage tempdir");
        let scratch_dir = tempdir().expect("scratch tempdir");
        let storage = local_storage(storage_dir.path());
        let staging = ConversionStaging::for_config_hash("hash02");
        let request = conversion_request();
        let episodes = vec![
            PlanEpisode {
                task: "task_a".to_owned(),
                episode_dir: "episode_0001".to_owned(),
            },
            PlanEpisode {
                task: "task_b".to_owned(),
                episode_dir: "episode_0002".to_owned(),
            },
        ];
        let plan = ConversionPlan {
            version: CONVERSION_PLAN_VERSION,
            acquisition_id: "robot_dataset_acquisition".to_owned(),
            resolved_revision: "0123456789abcdef0123456789abcdef01234567".to_owned(),
            config_hash: "hash02".to_owned(),
            fps: 30,
            probe_episode: "task_a/episode_0001".to_owned(),
            episodes: episodes.clone(),
        };

        // Stage the winning fragment + markers exactly as a sweep would.
        let fragments_dir = scratch_dir.path().join("fragments");
        seal_local_fragment(&fragments_dir.join("task_a/episode_0001"), b"mp4-bytes", 7);
        let mut uploaded = BTreeSet::new();
        sweep_and_upload_sealed_fragments(
            &request,
            &storage,
            &staging,
            "run1-1",
            &fragments_dir,
            &episodes[..1],
            &mut uploaded,
            0,
            2,
            &NullReporter,
        )
        .await
        .expect("stage fragment");
        storage
            .put_json_if_absent(
                &staging.completion_marker_key(&episodes[1]),
                &EpisodeCompletion {
                    version: EPISODE_COMPLETION_VERSION,
                    attempt: "run1-1".to_owned(),
                    outcome: EpisodeCompletionOutcome::Skipped {
                        reason: "non-RealSense station (zed_x)".to_owned(),
                    },
                },
            )
            .await
            .expect("skipped marker");

        // Stub converter: merge-fragments writes one merged file and maps the
        // fragment's MP4 to its final location.
        let converter_path = scratch_dir.path().join("stub-converter.sh");
        write_executable_script(
            &converter_path,
            concat!(
                "#!/bin/sh\nset -e\n",
                "[ \"$1\" = merge-fragments ] || exit 9\n",
                "FRAGMENTS=\"$3\"; OUT=\"$7\"; MAP=\"$9\"\n",
                "mkdir -p \"$OUT/meta\"\n",
                "printf '{\"total_episodes\":1}' > \"$OUT/meta/info.json\"\n",
                "printf '{\"version\":1,\"relocations\":[{\"fragment_root\":\"%s/task_a/episode_0001\",",
                "\"fragment_path\":\"videos/observation.images.top/chunk-000/file-000.mp4\",",
                "\"final_path\":\"videos/observation.images.top/chunk-000/file-000.mp4\"}]}' \"$FRAGMENTS\" > \"$MAP\"\n",
            ),
        );

        let work_dir = scratch_dir.path().join("work");
        let workspace =
            ConversionWorkspace::for_request(&work_dir, &request, "robot_dataset_acquisition");
        tokio::fs::create_dir_all(&workspace.run_dir)
            .await
            .expect("run dir");

        let finalized = finalize_conversion(
            &request,
            &storage,
            &staging,
            &plan,
            &converter_path,
            &workspace,
            4,
            4,
            None,
            &NullReporter,
        )
        .await
        .expect("finalize");

        // Videos moved server-side from the winning attempt prefix.
        let final_video = storage
            .get_bytes("videos/observation.images.top/chunk-000/file-000.mp4")
            .await
            .expect("read final video")
            .expect("final video present");
        assert_eq!(final_video, b"mp4-bytes");
        let merged_meta = storage
            .get_bytes("meta/info.json")
            .await
            .expect("read merged meta")
            .expect("merged meta present");
        assert_eq!(merged_meta, br#"{"total_episodes":1}"#);

        assert_eq!(finalized.total_files, 2, "one merged file + one video");
        assert_eq!(
            finalized.conversion_summary["converted_per_task"]["task_a"],
            1
        );
        assert_eq!(finalized.conversion_summary["total_frames"], 7);
        assert_eq!(
            finalized.conversion_summary["skipped"][0],
            "task_b/episode_0002 (non-RealSense station (zed_x))"
        );

        // No video bytes were downloaded for the merge.
        let downloaded_video = workspace
            .finalize_fragments_dir()
            .join("task_a/episode_0001/videos");
        assert!(
            !downloaded_video.exists(),
            "finalize must not materialize video bytes locally"
        );
    }

    #[tokio::test]
    async fn a_missing_completion_marker_fails_finalize_with_the_episode_name() {
        let storage_dir = tempdir().expect("storage tempdir");
        let scratch_dir = tempdir().expect("scratch tempdir");
        let storage = local_storage(storage_dir.path());
        let staging = ConversionStaging::for_config_hash("hash03");
        let request = conversion_request();
        let plan = ConversionPlan {
            version: CONVERSION_PLAN_VERSION,
            acquisition_id: "robot_dataset_acquisition".to_owned(),
            resolved_revision: "0123456789abcdef0123456789abcdef01234567".to_owned(),
            config_hash: "hash03".to_owned(),
            fps: 30,
            probe_episode: "task_a/episode_0001".to_owned(),
            episodes: vec![PlanEpisode {
                task: "task_a".to_owned(),
                episode_dir: "episode_0001".to_owned(),
            }],
        };
        let workspace = ConversionWorkspace::for_request(
            &scratch_dir.path().join("work"),
            &request,
            "robot_dataset_acquisition",
        );

        let failure = finalize_conversion(
            &request,
            &storage,
            &staging,
            &plan,
            Path::new("/nonexistent-converter"),
            &workspace,
            4,
            4,
            None,
            &NullReporter,
        )
        .await
        .expect_err("finalize must fail without markers");
        assert!(
            failure.message.contains("task_a/episode_0001"),
            "failure must name the unresolved episode: {}",
            failure.message
        );
    }

    fn media_converter_spec(gpu_constant_quality: u32) -> MediaConverterSpec {
        MediaConverterSpec {
            lerobot_repo_id: "organization/converted-robot-dataset".to_owned(),
            robot_type: "yam_bimanual".to_owned(),
            image_height: 480,
            image_width: 640,
            worker_count: 8,
            gpu_count: None,
            gpu_constant_quality,
            gpu_preset: "P1".to_owned(),
            gpu_batch_size: 64,
        }
    }

    fn acquisition_manifest_with_files(source_paths: &[&str]) -> AcquisitionManifest {
        let object_root_key = "raw/hugging-face/organization/robot-dataset/revisions/0123456789abcdef0123456789abcdef01234567";
        let objects: Vec<pareto_acquisition::AcquiredObject> = source_paths
            .iter()
            .map(|source_path| pareto_acquisition::AcquiredObject {
                source_path: (*source_path).to_owned(),
                storage_key: format!("{object_root_key}/{source_path}"),
                size_bytes: 1,
            })
            .collect();
        AcquisitionManifest {
            version: pareto_acquisition::ACQUISITION_MANIFEST_VERSION,
            acquisition_id: "robot_dataset_acquisition".to_owned(),
            repo_id: "organization/robot-dataset".to_owned(),
            repo_type: pareto_acquisition::HuggingFaceRepoType::Dataset,
            requested_revision: "main".to_owned(),
            resolved_revision: "0123456789abcdef0123456789abcdef01234567".to_owned(),
            storage_root: "test".to_owned(),
            object_root_key: object_root_key.to_owned(),
            total_bytes: objects.iter().map(|object| object.size_bytes).sum(),
            objects,
        }
    }

    fn prepared_subset_spec_fixture() -> PreparedSubsetSpec {
        PreparedSubsetSpec {
            repository: "example-org/robot-dataset".to_owned(),
            revision: "example-revision".to_owned(),
            episodes: pareto_dataset_ingestion::PreparedEpisodeSelection::All,
            cameras: pareto_dataset_ingestion::PreparedCameraSelection::AllRgb,
            primary_camera: None,
        }
    }

    fn prepared_manifest_with_files(source_paths: &[&str]) -> AcquisitionManifest {
        let spec = prepared_subset_spec_fixture();
        let mut manifest = acquisition_manifest_with_files(source_paths);
        manifest.repo_id = spec.repository;
        manifest.requested_revision = spec.revision.clone();
        manifest.resolved_revision = spec.revision;
        manifest
    }
}

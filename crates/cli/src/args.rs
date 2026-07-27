//! Clap derive types for the `pareto` binary.

// Doc comments here are clap help strings, rendered verbatim by `--help`;
// rustdoc backticks would leak into the terminal output.
#![allow(clippy::doc_markdown)]

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

use crate::episodes_spec::{EpisodesSpec, parse_episodes_spec};

/// Semantic search and analytics over robot-episode datasets: index, search,
/// export, annotate, analyze, serve.
#[derive(Debug, Parser)]
#[command(name = "pareto", version, about)]
pub(crate) struct ParetoCli {
    /// Raise log verbosity to debug (and list evidence frames in search output)
    #[arg(short, long, global = true)]
    pub(crate) verbose: bool,

    /// Pareto server URL; when set, verbs proxy through the server HTTP API
    /// instead of touching the filesystem directly [env: PARETO_SERVER_URL]
    #[arg(long, global = true, value_name = "URL")]
    pub(crate) server: Option<String>,

    /// WorkOS organization id for proxied server operations
    /// [env: PARETO_ORGANIZATION_ID]
    #[arg(long, global = true, value_name = "WORKOS_ORG_ID")]
    pub(crate) organization: Option<String>,

    #[command(subcommand)]
    pub(crate) command: ParetoCommand,
}

#[derive(Debug, Subcommand)]
pub(crate) enum ParetoCommand {
    /// Acquire exact source files into durable GCS storage through a queued job
    Acquire(AcquireArgs),
    /// Convert a completed acquisition through a capability-isolated job
    Convert(ConvertArgs),
    /// Build a search index for a dataset (sample frames, embed, store)
    Index(IndexArgs),
    /// Finalize the chunked index build at an explicit build directory
    /// (verify chunk markers, merge tables, build ANN + ordering, seal) and
    /// publish it
    Finalize(FinalizeArgs),
    /// Garbage-collect dead build directories under a dataset's index root
    /// (operator-run only; the pipeline never deletes — resubmission converges
    /// on the content-addressed build directory instead)
    Gc(GcArgs),
    /// Materialize a derived artifact in an existing index without re-embedding
    Backfill(BackfillArgs),
    /// Search an indexed dataset and print ranked episodes
    Search(SearchArgs),
    /// Export selected episodes as a new dataset
    Export(ExportArgs),
    /// Build a Rerun recording (.rrd) for one episode (open with `rerun <file>`)
    Rerun(RerunArgs),
    /// Run the HTTP API server (and optional web UI)
    Serve(ServeArgs),
    /// Run a background worker consuming queued ingest, export, and backfill
    /// jobs from the Postgres control plane
    Worker(WorkerArgs),
    /// Observe and manually scale the elastic Batch worker fleet (Google
    /// Batch Spot capacity for the gpu-media and cpu classes)
    Fleet(FleetArgs),
    #[command(about = "Print the HTTP API contract (OpenAPI 3.1 JSON) to stdout")]
    Openapi,
    /// Describe this CLI's machine interface (versions, verbs, provider)
    Capabilities(CapabilitiesArgs),
    /// List datasets registered on the server (requires --server)
    Datasets(DatasetsArgs),
    /// Attach an already-built index to the server catalog without re-indexing
    /// (requires --server)
    Attach(AttachArgs),
    /// Re-run the index build for a dataset already registered on the server,
    /// by its id (requires --server)
    Reindex(ReindexArgs),
    /// Attach a namespaced key/value annotation to an episode
    Annotate(AnnotateArgs),
    /// List episode annotations
    Annotations(AnnotationsArgs),
    /// Remove an annotation by id
    AnnotationRm(AnnotationRmArgs),
    /// Find the episodes most similar to one episode (pooled-vector cosine)
    Similar(SimilarArgs),
    /// Find groups of near-duplicate episodes
    Dupes(DupesArgs),
    /// Measure how well text probes are covered by a dataset's episodes
    Coverage(CoverageArgs),
    /// Rate how consistent a dataset is and list its least-consistent episodes
    Consistency(ConsistencyArgs),
    /// Match rollout episodes against training data and report coverage gaps
    Triage(TriageArgs),
}

#[derive(Debug, Args)]
pub(crate) struct AcquireArgs {
    #[command(subcommand)]
    pub(crate) operation: AcquireOperationArgs,
}

#[derive(Debug, Subcommand)]
pub(crate) enum AcquireOperationArgs {
    /// Bulk-download exact Hugging Face files and publish an immutable manifest
    HuggingFace(HuggingFaceAcquireArgs),
    /// Stream a completed acquisition into a converter worker's local scratch
    Materialize(MaterializeAcquisitionArgs),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum HuggingFaceRepoTypeArg {
    Model,
    Dataset,
    Space,
}

impl HuggingFaceRepoTypeArg {
    pub(crate) fn to_api_dto(self) -> pareto_api_types::HuggingFaceRepoTypeDto {
        match self {
            Self::Model => pareto_api_types::HuggingFaceRepoTypeDto::Model,
            Self::Dataset => pareto_api_types::HuggingFaceRepoTypeDto::Dataset,
            Self::Space => pareto_api_types::HuggingFaceRepoTypeDto::Space,
        }
    }
}

#[derive(Debug, Args)]
pub(crate) struct HuggingFaceAcquireArgs {
    /// Dataset identity used for job admission; defaults to acquisition id
    #[arg(long)]
    pub(crate) dataset: Option<String>,

    /// Stable acquisition id used for durable checkpoint and manifest keys
    #[arg(long)]
    pub(crate) acquisition_id: String,

    /// Hugging Face repository id, for example organization/robot-dataset
    pub(crate) repo_id: String,

    /// Repository namespace
    #[arg(long, value_enum, default_value_t = HuggingFaceRepoTypeArg::Dataset)]
    pub(crate) repo_type: HuggingFaceRepoTypeArg,

    /// Branch, tag, or full commit; resolved once and pinned on the first batch
    #[arg(long)]
    pub(crate) revision: Option<String>,

    /// JSON file containing an array of exact repository-relative file paths
    #[arg(long)]
    pub(crate) files_from: PathBuf,

    /// Durable GCS root for immutable raw objects and the acquisition manifest
    #[arg(long)]
    pub(crate) destination: PathBuf,

    /// Exact files passed to each hf download invocation
    #[arg(long, default_value_t = 128)]
    pub(crate) batch_size: usize,

    /// Concurrent file downloads inside each hf invocation
    #[arg(long, default_value_t = 32)]
    pub(crate) max_download_workers: usize,

    /// Concurrent GCS uploads after each hf download batch
    #[arg(long, default_value_t = 8)]
    pub(crate) max_upload_workers: usize,

    /// Enable hf-xet's high-performance mode (intended for high-memory hosts)
    #[arg(long)]
    pub(crate) xet_high_performance: bool,

    /// Print a job_submitted JSON envelope on stdout
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct MaterializeAcquisitionArgs {
    /// Stable acquisition id whose completed manifest should be materialized
    pub(crate) acquisition_id: String,

    /// Durable storage root containing acquisitions/ and raw/
    #[arg(long)]
    pub(crate) source: PathBuf,

    /// Local NVMe directory exposed to the converter
    #[arg(long)]
    pub(crate) output_dir: PathBuf,

    /// Concurrent object streams from durable storage
    #[arg(long, default_value_t = 16)]
    pub(crate) max_concurrent_files: usize,

    /// Print a materialization_summary JSON envelope on stdout
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct ConvertArgs {
    #[command(subcommand)]
    pub(crate) converter: ConverterArgs,
}

#[derive(Debug, Subcommand)]
pub(crate) enum ConverterArgs {
    /// Convert externally produced RealSense MCAP episodes to LeRobot with mandatory GPU media
    MediaConverter(MediaConverterConversionArgs),
    /// Select and normalize a prepared packed LeRobot v3 source on CPU
    /// (generic: the spec names the source repository/revision and knobs)
    Prepared(PreparedLerobotConversionArgs),
}

#[derive(Debug, Args)]
pub(crate) struct MediaConverterConversionArgs {
    /// Dataset identity used for live-job admission
    #[arg(long)]
    pub(crate) dataset: String,

    /// Completed acquisition id to materialize
    #[arg(long)]
    pub(crate) acquisition_id: String,

    /// Durable root holding acquisition manifests and immutable raw objects
    #[arg(long)]
    pub(crate) acquisition_source: String,

    /// Empty durable GCS prefix where the LeRobot dataset is published
    #[arg(long)]
    pub(crate) destination: String,

    #[arg(long, default_value = "example-org/robot-dataset")]
    pub(crate) lerobot_repo_id: String,

    #[arg(long, default_value = "yam_bimanual")]
    pub(crate) robot_type: String,

    #[arg(long, default_value_t = 480)]
    pub(crate) image_height: u32,

    #[arg(long, default_value_t = 640)]
    pub(crate) image_width: u32,

    #[arg(long, default_value_t = 8)]
    pub(crate) workers: u32,

    /// GPUs assigned by the worker; omitted uses every exposed GPU
    #[arg(long)]
    pub(crate) gpu_count: Option<u32>,

    #[arg(long, default_value_t = 28)]
    pub(crate) gpu_constant_quality: u32,

    #[arg(long, default_value = "P1")]
    pub(crate) gpu_preset: String,

    #[arg(long, default_value_t = 64)]
    pub(crate) gpu_batch_size: u32,

    /// Print a job_submitted JSON envelope on stdout
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct PreparedLerobotConversionArgs {
    /// Dataset identity used for live-job admission
    #[arg(long)]
    pub(crate) dataset: String,

    /// Completed acquisition id containing source metadata and packed payloads
    #[arg(long)]
    pub(crate) acquisition_id: String,

    /// Durable root holding acquisition manifests and immutable raw objects
    #[arg(long)]
    pub(crate) acquisition_source: String,

    /// Empty durable GCS prefix where the normalized LeRobot dataset is published
    #[arg(long)]
    pub(crate) destination: String,

    /// Hugging Face repository id of the packed source
    #[arg(long)]
    pub(crate) repository: String,

    /// Immutable source revision (commit hash) the plan pins
    #[arg(long)]
    pub(crate) revision: String,

    /// Keep only episodes of these tasks (repeatable); omitted keeps every
    /// episode. Mutually exclusive with --max-episodes-per-task
    #[arg(long)]
    pub(crate) task: Vec<String>,

    /// Keep at most N episodes per task family, in source order
    #[arg(long, conflicts_with = "task")]
    pub(crate) max_episodes_per_task: Option<u32>,

    /// Which camera views the normalized dataset keeps
    #[arg(long, value_enum, default_value_t = PreparedCamerasArg::AllRgb)]
    pub(crate) cameras: PreparedCamerasArg,

    /// Default display view; omitted uses the source's first RGB camera
    #[arg(long)]
    pub(crate) primary_camera: Option<String>,

    /// Concurrent acquired files reconstructed on the CPU worker
    #[arg(long, default_value_t = 16)]
    pub(crate) max_materialization_files: u32,

    /// Concurrent normalized files published to durable storage
    #[arg(long, default_value_t = 8)]
    pub(crate) max_publish_files: u32,

    /// Print a job_submitted JSON envelope on stdout
    #[arg(long)]
    pub(crate) json: bool,
}

/// Camera views a prepared conversion keeps (wire mirror of
/// `PreparedCamerasRequest`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum PreparedCamerasArg {
    /// Every classified RGB camera.
    AllRgb,
    /// Every camera view, RGB and depth alike.
    AllViews,
}

/// How `pareto index --max-episodes` chooses which episodes to sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum SampleStrategyArg {
    /// The first N episodes in native order.
    First,
    /// N episodes evenly spaced across the whole dataset (deterministic even
    /// stride).
    Uniform,
    /// N episodes allocated across tasks proportionally to task size, then
    /// even-strided within each task (the default; reduces to uniform for a
    /// single-task dataset).
    StratifiedByTask,
    /// Like stratified-by-task, but strides each task's episodes in
    /// episode-length order, preserving the length distribution (including
    /// short/long outliers) in the sample.
    StratifiedByTaskAndLength,
}

impl SampleStrategyArg {
    /// Maps the CLI value onto the indexing library's strategy enum (direct
    /// mode).
    pub(crate) fn to_index_strategy(self) -> pareto_index::EpisodeSampleStrategy {
        match self {
            Self::First => pareto_index::EpisodeSampleStrategy::First,
            Self::Uniform => pareto_index::EpisodeSampleStrategy::Uniform,
            Self::StratifiedByTask => pareto_index::EpisodeSampleStrategy::StratifiedByTask,
            Self::StratifiedByTaskAndLength => {
                pareto_index::EpisodeSampleStrategy::StratifiedByTaskAndLength
            }
        }
    }

    /// Maps the CLI value onto the shared API request enum sent to the server's
    /// register endpoint (proxy mode). Serde serializes it to the kebab-case
    /// wire value, so there is no hand-written string mirror.
    pub(crate) fn to_api_dto(self) -> pareto_api_types::EpisodeSampleStrategyDto {
        match self {
            Self::First => pareto_api_types::EpisodeSampleStrategyDto::First,
            Self::Uniform => pareto_api_types::EpisodeSampleStrategyDto::Uniform,
            Self::StratifiedByTask => pareto_api_types::EpisodeSampleStrategyDto::StratifiedByTask,
            Self::StratifiedByTaskAndLength => {
                pareto_api_types::EpisodeSampleStrategyDto::StratifiedByTaskAndLength
            }
        }
    }
}

/// `pareto finalize`: finalize the chunked build at an explicit build
/// directory (which holds a frozen `plan.json` plus one completion marker per
/// chunk at exact keys — nothing is discovered by listing) into one complete,
/// published index. Idempotent and convergent; safe to re-run.
#[derive(Debug, Args)]
pub(crate) struct FinalizeArgs {
    /// Dataset the build belongs to: a local path or an object-store URI
    /// (gs://bucket/prefix). Used to resolve the index root.
    pub(crate) dataset_path: PathBuf,

    /// Directory the index lives in [default: {dataset}/.pareto-index]
    #[arg(long)]
    pub(crate) index_dir: Option<PathBuf>,

    /// The `builds/{id}` directory to finalize, relative to the index root
    #[arg(long)]
    pub(crate) build_dir: String,

    /// Finalize and write the complete manifest but do NOT flip `active.json`
    /// (leave publication to a separate step)
    #[arg(long)]
    pub(crate) no_publish: bool,

    /// Emit a machine-readable JSON envelope instead of human text
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
// Independent on/off flags are clap idiom, not a state machine in disguise;
// mutually exclusive pairs (overwrite/resume) are enforced by clap conflicts.
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct IndexArgs {
    /// Dataset to index: a local path or an object-store URI (gs://bucket/prefix)
    pub(crate) dataset_path: PathBuf,

    /// Preferred dataset id when registering through --server (slugified);
    /// defaults to the path's last segment, which is wrong for conversion
    /// destinations ending in a generic /lerobot segment
    #[arg(long)]
    pub(crate) name: Option<String>,

    /// Directory the index is written into [default: {dataset}/.pareto-index]
    #[arg(long)]
    pub(crate) index_dir: Option<PathBuf>,

    /// Frames sampled per second of episode video
    #[arg(long, default_value_t = 1.0)]
    pub(crate) fps: f64,

    /// Maximum width/height of sampled frames in pixels (never upscaled)
    #[arg(long, default_value_t = 512)]
    pub(crate) max_dim: u32,

    /// Comma-separated preview quality ladder (each even height in pixels); a
    /// rung is emitted per distinct height <= the source (never upscaling)
    #[arg(long, value_delimiter = ',', default_values_t = [480u32, 720, 1080])]
    pub(crate) preview_heights: Vec<u32>,

    /// h264 CRF for preview clips (0..=51, lower = higher quality)
    #[arg(long, default_value_t = 20)]
    pub(crate) preview_crf: u32,

    /// Comma-separated camera keys to index [default: every camera]
    #[arg(long, value_delimiter = ',')]
    pub(crate) cameras: Option<Vec<String>>,

    /// Episodes to index, e.g. "0,3,7-9" [default: every episode]
    #[arg(long, value_parser = parse_episodes_spec)]
    pub(crate) episodes: Option<EpisodesSpec>,

    /// Cap indexing to a representative sample of at most N episodes; large
    /// datasets index only a subset [default: every selected episode]
    #[arg(long)]
    pub(crate) max_episodes: Option<u32>,

    /// How --max-episodes picks the sampled episodes (ignored without it)
    #[arg(long, value_enum, default_value_t = SampleStrategyArg::StratifiedByTask)]
    pub(crate) sample: SampleStrategyArg,

    /// Index at most N episodes PER task/instruction (length-strided within each
    /// task), keeping every task — maximizes task diversity. Takes precedence
    /// over --max-episodes/--sample when set [default: unset]
    #[arg(long)]
    pub(crate) max_episodes_per_task: Option<u32>,

    /// Maximum concurrent embedding batches in flight (must be >= 1)
    /// [default: 8] [env: PARETO_EMBED_CONCURRENCY]
    #[arg(long)]
    pub(crate) embed_concurrency: Option<u32>,

    /// Maximum (episode, camera) pairs in the ffmpeg media stage at once
    /// (must be >= 1) [default: half the cores, at least 2]
    /// [env: PARETO_MEDIA_CONCURRENCY]
    #[arg(long)]
    pub(crate) media_concurrency: Option<u32>,

    /// Delete and rebuild an existing index in the index directory. An
    /// INTERRUPTED build needs no flag: re-running resumes it off its
    /// durable chunk markers
    #[arg(long)]
    pub(crate) overwrite: bool,

    /// After publishing the searchable index, backfill one Rerun recording
    /// (.rrd) per episode via the external rrd-export tool. For an existing
    /// index, prefer `pareto backfill rrd` (see PARETO_RRD_EXPORT_CMD)
    /// [env: PARETO_RRD_EXPORT]
    #[arg(long)]
    pub(crate) rrd_export: bool,

    /// Print an index_report JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

/// `pareto gc`: plan (and with --apply execute) the deletion of build
/// directories that are not the active build, not referenced by the active
/// build's chunk markers, and not younger than the age floor.
#[derive(Debug, Args)]
pub(crate) struct GcArgs {
    /// Dataset the index belongs to: a local path or an object-store URI
    /// (gs://bucket/prefix). Used to resolve the index root.
    pub(crate) dataset_path: PathBuf,

    /// Directory the index lives in [default: {dataset}/.pareto-index]
    #[arg(long)]
    pub(crate) index_dir: Option<PathBuf>,

    /// Age floor in days: a build directory with any observed write newer
    /// than this is kept. A FRESH in-flight build keeps writing probe-visible
    /// objects; a RESUMED one may not (plan/markers are create-if-absent), so
    /// confirm no resubmitted job is running before --apply. 0 disables the
    /// age guard entirely, including for directories whose age cannot be
    /// observed
    #[arg(long, default_value_t = 7)]
    pub(crate) min_age_days: u32,

    /// Execute the deletions; without this flag the command only prints the
    /// plan
    #[arg(long)]
    pub(crate) apply: bool,

    /// Emit a machine-readable JSON envelope instead of human text
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct BackfillArgs {
    #[command(subcommand)]
    pub(crate) operation: BackfillOperationArgs,
}

/// Derived artifact to materialize in an existing index.
#[derive(Debug, Subcommand)]
pub(crate) enum BackfillOperationArgs {
    /// Run the full canonical elaboration set in priority order, parallelizing
    /// where safe (idempotent; already-satisfied artifacts complete as no-ops)
    All(BackfillAllArgs),
    /// Encode missing downscaled preview renditions from source videos
    Previews(BackfillPreviewsArgs),
    /// Generate per-episode Rerun recording (.rrd) sidecars
    Rrd(BackfillTargetArgs),
    /// Recompute the episode-ordering (clustering) sidecar over the active
    /// build (repair/refresh after a cluster-service fix or tuning change)
    EpisodeOrdering(BackfillTargetArgs),
}

#[derive(Debug, Args)]
pub(crate) struct BackfillTargetArgs {
    /// Dataset path (direct mode) or server dataset id (with --server)
    #[arg(value_name = "DATASET")]
    pub(crate) dataset_path: PathBuf,

    /// Index root directory or URI [default: {dataset}/.pareto-index]; direct mode only
    #[arg(long)]
    pub(crate) index_dir: Option<PathBuf>,

    /// Fresh identity label for re-running a backfill whose identical spec
    /// already succeeded (durable job ids dedupe on the spec and never
    /// re-execute a succeeded id); server mode only
    #[arg(long, value_name = "LABEL")]
    pub(crate) run_label: Option<String>,

    /// Print a backfill JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct BackfillPreviewsArgs {
    #[command(flatten)]
    pub(crate) target: BackfillTargetArgs,

    /// Comma-separated preview quality ladder (each even height in pixels);
    /// only rungs below each source's native height are encoded
    #[arg(long, value_delimiter = ',', default_values_t = [480u32, 720, 1080])]
    pub(crate) preview_heights: Vec<u32>,

    /// h264 CRF for generated preview clips (0..=51, lower = higher quality)
    #[arg(long, default_value_t = 20)]
    pub(crate) preview_crf: u32,

    /// Scope the backfill to ONE episode by index [default: every episode]
    #[arg(long = "episode", value_name = "EPISODE_INDEX")]
    pub(crate) episode_index: Option<u32>,

    /// Scope the backfill to an INCLUSIVE episode-index range like "0-249",
    /// the fan-out grain for large datasets: a bounded number of range jobs
    /// (each batching its metadata commits) instead of one job per episode
    #[arg(
        long = "episode-range",
        value_name = "START-END",
        value_parser = parse_episode_index_range,
        conflicts_with = "episode_index"
    )]
    pub(crate) episode_range: Option<(u32, u32)>,
}

/// Parses an inclusive `"START-END"` episode-index range argument.
fn parse_episode_index_range(raw_range: &str) -> Result<(u32, u32), String> {
    let (raw_start, raw_end) = raw_range
        .split_once('-')
        .ok_or_else(|| format!("expected an inclusive range like \"0-249\", got {raw_range:?}"))?;
    let start_episode_index: u32 = raw_start
        .trim()
        .parse()
        .map_err(|_| format!("range start {raw_start:?} is not an episode index"))?;
    let end_episode_index: u32 = raw_end
        .trim()
        .parse()
        .map_err(|_| format!("range end {raw_end:?} is not an episode index"))?;
    if start_episode_index > end_episode_index {
        return Err(format!(
            "range start {start_episode_index} exceeds end {end_episode_index}"
        ));
    }
    Ok((start_episode_index, end_episode_index))
}

#[derive(Debug, Args)]
pub(crate) struct BackfillAllArgs {
    #[command(flatten)]
    pub(crate) target: BackfillTargetArgs,

    /// Comma-separated preview quality ladder for the previews elaboration
    #[arg(long, value_delimiter = ',', default_values_t = [480u32, 720, 1080])]
    pub(crate) preview_heights: Vec<u32>,

    /// h264 CRF for generated preview clips (0..=51, lower = higher quality)
    #[arg(long, default_value_t = 20)]
    pub(crate) preview_crf: u32,
}

/// What `pareto search` ranks: individual episodes, or whole datasets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum SearchGroup {
    /// Rank individual episodes (the default).
    Episodes,
    /// Rank whole datasets by how well their best episodes match the query.
    Datasets,
}

#[derive(Debug, Args)]
pub(crate) struct SearchArgs {
    /// Natural-language query text
    pub(crate) query: String,

    /// Dataset path (direct mode) or server dataset id (with --server). Repeat
    /// to search several datasets at once (requires --server)
    #[arg(long)]
    pub(crate) dataset: Vec<String>,

    /// Search every indexed dataset on the server at once (requires --server).
    /// Mutually exclusive with --dataset
    #[arg(long, conflicts_with = "dataset")]
    pub(crate) all: bool,

    /// Rank episodes, or whole datasets by their best episodes
    #[arg(long, value_enum, default_value_t = SearchGroup::Episodes)]
    pub(crate) group: SearchGroup,

    /// Index directory [default: {dataset}/.pareto-index]
    #[arg(long)]
    pub(crate) index_dir: Option<PathBuf>,

    /// Maximum number of episodes returned (with --group datasets: datasets)
    #[arg(long, default_value_t = 20)]
    pub(crate) limit: usize,

    /// Evidence frames listed per episode
    #[arg(long, default_value_t = 5)]
    pub(crate) frames_per_episode: usize,

    /// Evidence episodes listed per dataset (with --group datasets)
    #[arg(long, default_value_t = 3)]
    pub(crate) episodes_per_dataset: usize,

    /// Override the server's candidate-frame budget. Direct local searches
    /// require this because no server is available to provide the policy.
    #[arg(long)]
    pub(crate) candidates: Option<usize>,

    /// Restrict hits to one camera key (e.g. "observation.images.up")
    #[arg(long)]
    pub(crate) camera: Option<String>,

    /// Case-insensitive substring filter on the episode task text
    #[arg(long)]
    pub(crate) task_contains: Option<String>,

    /// Restrict hits to these episodes, e.g. "0,3,7-9" (has no effect with
    /// --group datasets, which ranks whole datasets)
    #[arg(long, value_parser = parse_episodes_spec)]
    pub(crate) episodes: Option<EpisodesSpec>,

    /// Only return episodes whose match score is at least this (cosine, e.g.
    /// 0.1). Omit to return the top episodes regardless of absolute score
    #[arg(long)]
    pub(crate) min_score: Option<f32>,

    /// Print a search_results JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct ExportArgs {
    /// Dataset path (direct mode) or server dataset id (with --server)
    pub(crate) dataset: String,

    /// Episodes to export, e.g. "0,3,7-9", or @selection-manifest.json in server mode
    #[arg(value_parser = parse_export_episode_selection)]
    pub(crate) episode_selection: ExportEpisodeSelection,

    /// Destination directory for the new dataset
    pub(crate) dest_path: PathBuf,

    /// Height of re-encoded export videos in pixels (must be even)
    #[arg(long, default_value_t = 480)]
    pub(crate) height: u32,

    /// Print an export_report JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ExportEpisodeSelection {
    Inline(EpisodesSpec),
    ManifestFile(PathBuf),
}

fn parse_export_episode_selection(
    unvalidated_selection: &str,
) -> anyhow::Result<ExportEpisodeSelection> {
    match unvalidated_selection.strip_prefix('@') {
        Some(manifest_path) if manifest_path.trim().is_empty() => {
            anyhow::bail!("selection manifest path after `@` must not be empty")
        }
        Some(manifest_path) => Ok(ExportEpisodeSelection::ManifestFile(PathBuf::from(
            manifest_path,
        ))),
        None => parse_episodes_spec(unvalidated_selection).map(ExportEpisodeSelection::Inline),
    }
}

#[derive(Debug, Args)]
pub(crate) struct RerunArgs {
    /// Dataset path (direct mode) or server dataset id (with --server)
    pub(crate) dataset: String,

    /// Episode index to visualize
    #[arg(long)]
    pub(crate) episode: u32,

    /// Output .rrd path [default: ./{dataset}-ep{N}.rrd]
    #[arg(long)]
    pub(crate) out: Option<PathBuf>,

    /// Index directory holding the precomputed .rrd sidecars
    /// [default: {dataset}/.pareto-index]
    #[arg(long)]
    pub(crate) index_dir: Option<PathBuf>,

    /// Print a rerun_export JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct ServeArgs {
    /// TCP port the HTTP server listens on
    #[arg(long, default_value_t = 4800)]
    pub(crate) port: u16,

    /// Data-root URI holding registered datasets' index data: a local path,
    /// file://, or gs://bucket/prefix
    #[arg(long, default_value = "./.pareto")]
    pub(crate) data_dir: String,

    /// Postgres URL of the required control plane; falls back to
    /// PARETO_DATABASE_URL then DATABASE_URL
    #[arg(long)]
    pub(crate) database_url: Option<String>,
}

#[derive(Debug, Args)]
pub(crate) struct WorkerArgs {
    /// Capability-isolated queue this process consumes
    #[arg(long, value_enum, default_value_t = WorkerClassArg::Cpu)]
    pub(crate) class: WorkerClassArg,

    /// Data-root URI shared with the API server: a local path, file://, or
    /// gs://bucket/prefix
    #[arg(long, default_value = "./.pareto")]
    pub(crate) data_dir: String,

    /// Postgres URL of the control plane; falls back to PARETO_DATABASE_URL
    /// then DATABASE_URL
    #[arg(long)]
    pub(crate) database_url: Option<String>,

    /// Worker name used in logs
    /// [default: pareto-worker-{hostname}-{pid}-{start-nanos}]
    #[arg(long)]
    pub(crate) worker_name: Option<String>,

    /// Maximum jobs executed concurrently by this process
    /// [default: class-dependent — gpu-embedding/cpu: half the cores (min 2),
    /// gpu-media: 1; capped at --max-jobs when that is set]
    #[arg(long)]
    pub(crate) activity_slots: Option<usize>,

    /// Initiate graceful shutdown once this many jobs have started on this
    /// process; in-flight jobs finish, then the worker exits 0 (elastic
    /// one-shot workers) [default: unlimited]
    #[arg(long)]
    pub(crate) max_jobs: Option<std::num::NonZeroU32>,

    /// Initiate graceful shutdown after running no job for this long, in
    /// humantime syntax (e.g. 30m, 2h); the worker exits 0 (elastic scale-in)
    /// [default: run forever]
    #[arg(long, value_parser = humantime::parse_duration)]
    pub(crate) idle_timeout: Option<std::time::Duration>,

    /// Serve Prometheus worker metrics (workflow/activity outcomes, failures,
    /// latencies, slot usage) on this address at /metrics, e.g. 0.0.0.0:9464
    /// [default: disabled]
    #[arg(long, env = "PARETO_WORKER_METRICS_ADDR")]
    pub(crate) metrics_addr: Option<std::net::SocketAddr>,

    /// Local scratch for exact-file acquisition checkpoints and reconstruction
    #[arg(long, default_value = "/var/tmp/pareto-acquisition")]
    pub(crate) acquisition_scratch_dir: PathBuf,

    /// Official Hugging Face CLI executable used by acquisition workers
    #[arg(long, default_value = pareto_acquisition::DEFAULT_HUGGING_FACE_COMMAND)]
    pub(crate) hugging_face_command: String,

    /// Stable local work root for materialized sources and converted datasets
    #[arg(long, default_value = "/var/tmp/pareto-conversion")]
    pub(crate) conversion_work_dir: PathBuf,

    /// Mandatory-GPU dataset converter executable
    #[arg(long, default_value = "pareto-media-converter")]
    pub(crate) converter_command: PathBuf,

    /// GPU media sidecar base URL
    #[arg(long, default_value = "http://127.0.0.1:8010")]
    pub(crate) gpu_endpoint: String,

    /// Scratch path mounted identically into converter and GPU sidecar
    #[arg(long, default_value = "/var/tmp/pareto-gpu-conversion")]
    pub(crate) gpu_scratch_dir: PathBuf,

    /// Concurrent durable objects materialized before conversion
    #[arg(long, default_value_t = 16)]
    pub(crate) max_materialization_files: usize,

    /// Concurrent converted dataset files published to durable storage
    #[arg(long, default_value_t = 8)]
    pub(crate) max_publish_files: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum WorkerClassArg {
    /// Warm worker co-located with the embedding stack: index builds.
    GpuEmbedding,
    /// Preemptible media-GPU worker: video conversion + preview transcodes.
    GpuMedia,
    /// Preemptible CPU-only worker: acquisition, prepared-LeRobot conversion,
    /// export, and other backfills.
    Cpu,
}

#[derive(Debug, Args)]
pub(crate) struct FleetArgs {
    #[command(subcommand)]
    pub(crate) operation: FleetOperationArgs,
}

#[derive(Debug, Subcommand)]
pub(crate) enum FleetOperationArgs {
    /// Show Temporal queue backlog and live Batch capacity per elastic class
    Status(FleetStatusArgs),
    /// Submit one Google Batch job adding N bounded Spot workers of a class
    Scale(Box<FleetScaleArgs>),
    /// Rotate a class onto fresh workers (e.g. a new image tag): submit like
    /// `scale`, wait until the new Batch job is RUNNING, then report older
    /// fleets still alive (they idle-exit on their own; nothing is cancelled)
    Rotate(Box<FleetScaleArgs>),
}

/// Only the two preemptible classes are elastically scalable; the warm
/// gpu-embedding worker stays on its dedicated VM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ElasticWorkerClassArg {
    GpuMedia,
    Cpu,
}

/// GPU family for the gpu-media class. `l4` is the default (G2/L4, Batch installs
/// the driver); `g4` targets RTX PRO 6000 Blackwell (needs a pre-baked GRID
/// image + hyperdisk).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum GpuFamilyArg {
    L4,
    G4,
}

#[derive(Debug, Args)]
pub(crate) struct FleetStatusArgs {
    /// GCP project hosting the Batch fleet
    #[arg(long, env = "PARETO_GCP_PROJECT")]
    pub(crate) project: String,

    /// Region whose Batch jobs to list
    #[arg(long, default_value = "us-west1")]
    pub(crate) region: String,

    /// Print a fleet_status JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct FleetScaleArgs {
    /// Elastic worker class to add capacity for
    #[arg(value_enum)]
    pub(crate) class: ElasticWorkerClassArg,

    /// Number of bounded worker tasks submitted as one Batch job
    pub(crate) count: std::num::NonZeroU32,

    /// GCP project hosting the Batch fleet
    #[arg(long, env = "PARETO_GCP_PROJECT")]
    pub(crate) project: String,

    /// Region for the Spot VMs
    #[arg(long, default_value = "us-west1")]
    pub(crate) region: String,

    /// Pipeline worker image reference (immutable tag or digest)
    #[arg(long, env = "PIPELINE_IMAGE")]
    pub(crate) image: String,

    /// GPU decode sidecar image; required for the gpu-media class
    #[arg(long, env = "GPU_DECODE_IMAGE")]
    pub(crate) gpu_decode_image: Option<String>,

    /// GPU family for the gpu-media class: l4 (G2/L4, Batch installs drivers) or
    /// g4 (RTX PRO 6000 Blackwell — needs --g4-boot-image + hyperdisk)
    #[arg(long, value_enum, default_value_t = GpuFamilyArg::L4)]
    pub(crate) gpu_family: GpuFamilyArg,

    /// Pre-baked G4 base image (GRID driver) used when --gpu-family g4; an image
    /// family reference always picks the latest baked image
    #[arg(long, env = "PARETO_G4_BOOT_IMAGE")]
    pub(crate) g4_boot_image: Option<String>,

    /// Service account email the Batch tasks run as
    #[arg(long, env = "PARETO_FLEET_SERVICE_ACCOUNT")]
    pub(crate) service_account: Option<String>,

    /// Data-root URI the workers read/write
    #[arg(long, env = "PARETO_DATA_DIR")]
    pub(crate) data_dir: Option<String>,

    /// Temporal gRPC endpoint the workers connect to
    #[arg(long, env = "TEMPORAL_ADDRESS")]
    pub(crate) temporal_address: Option<String>,

    /// Temporal namespace the workers poll
    #[arg(long, env = "TEMPORAL_NAMESPACE")]
    pub(crate) temporal_namespace: Option<String>,

    /// Optional clustering endpoint supplied to CPU workers
    #[arg(long, env = "PARETO_CLUSTER_URL")]
    pub(crate) cluster_url: Option<String>,

    /// Overrides the class's default machine type
    #[arg(long)]
    pub(crate) machine_type: Option<String>,

    /// Provision STANDARD (non-preemptible) VMs instead of Spot — the escape
    /// hatch when the region's Spot pool is exhausted and the work can't wait
    #[arg(long)]
    pub(crate) standard_provisioning: bool,

    /// Provision via DWS flex-start instead of Spot: the job queues until DWS
    /// grants capacity, then runs uninterrupted for up to 7 days — the escape
    /// hatch when the region's Spot pool is exhausted but the work can wait
    #[arg(long, conflicts_with = "standard_provisioning")]
    pub(crate) flex_start_provisioning: bool,

    /// Worker --max-jobs passthrough [default: unlimited]
    #[arg(long)]
    pub(crate) max_jobs: Option<std::num::NonZeroU32>,

    /// Worker --idle-timeout passthrough: workers exit 0 after running no job
    /// for this long (the fleet's scale-in mechanism)
    #[arg(long, value_parser = humantime::parse_duration, default_value = "30m", conflicts_with = "warm")]
    pub(crate) idle_timeout: std::time::Duration,

    /// Keep the worker(s) polling indefinitely instead of idle-exiting —
    /// standing warm capacity that skips the ~10min VM provisioning latency.
    /// Self-heals across Spot preemptions; recycles weekly (re-warm when
    /// `fleet status` shows no live job)
    #[arg(long, conflicts_with = "max_jobs")]
    pub(crate) warm: bool,

    /// Batch job id override [default: pareto-<class>-<epoch-seconds>]
    #[arg(long)]
    pub(crate) name: Option<String>,

    #[command(flatten)]
    pub(crate) output: FleetScaleOutputArgs,
}

#[derive(Debug, Args)]
pub(crate) struct FleetScaleOutputArgs {
    /// Print the rendered Batch Job JSON and exit without submitting
    #[arg(long)]
    pub(crate) dry_run: bool,

    /// Print the verb's JSON envelope (fleet_scale / fleet_rotate) on stdout
    /// (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct CapabilitiesArgs {
    /// Print a capabilities JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct DatasetsArgs {
    /// Print a datasets JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct AttachArgs {
    /// Dataset root whose index already exists: a local path or an object-store
    /// URI (gs://bucket/prefix)
    pub(crate) dataset_path: PathBuf,

    /// Print an index_report JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct ReindexArgs {
    /// Server dataset id to re-index (as printed by `pareto datasets`)
    pub(crate) dataset: String,

    /// Frames sampled per second of episode video
    #[arg(long, default_value_t = 1.0)]
    pub(crate) fps: f64,

    /// Maximum width/height of sampled frames in pixels (never upscaled)
    #[arg(long, default_value_t = 512)]
    pub(crate) max_dim: u32,

    /// Comma-separated preview quality ladder (each even height in pixels)
    #[arg(long, value_delimiter = ',', default_values_t = [480u32, 720, 1080])]
    pub(crate) preview_heights: Vec<u32>,

    /// h264 CRF for preview clips (0..=51, lower = higher quality)
    #[arg(long, default_value_t = 20)]
    pub(crate) preview_crf: u32,

    /// Comma-separated camera keys to index [default: every camera]
    #[arg(long, value_delimiter = ',')]
    pub(crate) cameras: Option<Vec<String>>,

    /// Episodes to index, e.g. "0,3,7-9" [default: every episode]
    #[arg(long, value_parser = parse_episodes_spec)]
    pub(crate) episodes: Option<EpisodesSpec>,

    /// Cap indexing to a representative sample of at most N episodes
    #[arg(long)]
    pub(crate) max_episodes: Option<u32>,

    /// How --max-episodes picks the sampled episodes (ignored without it)
    #[arg(long, value_enum, default_value_t = SampleStrategyArg::StratifiedByTask)]
    pub(crate) sample: SampleStrategyArg,

    /// Index at most N episodes PER task/instruction. Takes precedence over
    /// --max-episodes/--sample when set [default: unset]
    #[arg(long)]
    pub(crate) max_episodes_per_task: Option<u32>,

    /// Maximum concurrent embedding batches in flight (must be >= 1)
    #[arg(long)]
    pub(crate) embed_concurrency: Option<u32>,

    /// Maximum (episode, camera) pairs in the ffmpeg media stage at once
    #[arg(long)]
    pub(crate) media_concurrency: Option<u32>,

    /// Print an index_report JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct AnnotateArgs {
    /// Dataset path (direct mode) or server dataset id (with --server)
    pub(crate) dataset: String,

    /// Episode the annotation is attached to
    #[arg(long)]
    pub(crate) episode: u32,

    /// Namespaced key, e.g. "quality/gripper-occluded"
    #[arg(long)]
    pub(crate) key: String,

    /// Scalar value: parsed as a JSON string/number/bool, else a plain string
    #[arg(long)]
    pub(crate) value: String,

    /// Optional free-form human note
    #[arg(long)]
    pub(crate) note: Option<String>,

    /// Index directory [default: {dataset}/.pareto-index]
    #[arg(long)]
    pub(crate) index_dir: Option<PathBuf>,

    /// Print an annotation JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct AnnotationsArgs {
    /// Dataset path (direct mode) or server dataset id (with --server)
    pub(crate) dataset: String,

    /// Only annotations of this episode
    #[arg(long)]
    pub(crate) episode: Option<u32>,

    /// Only annotations whose key starts with this prefix, e.g. "quality/"
    #[arg(long)]
    pub(crate) key_prefix: Option<String>,

    /// Index directory [default: {dataset}/.pareto-index]
    #[arg(long)]
    pub(crate) index_dir: Option<PathBuf>,

    /// Print an annotations JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct AnnotationRmArgs {
    /// Dataset path (direct mode) or server dataset id (with --server)
    pub(crate) dataset: String,

    /// Annotation id to remove (as printed by annotate/annotations)
    pub(crate) annotation_id: String,

    /// Index directory [default: {dataset}/.pareto-index]
    #[arg(long)]
    pub(crate) index_dir: Option<PathBuf>,

    /// Print an annotation_removal JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct SimilarArgs {
    /// Dataset path (direct mode) or server dataset id (with --server)
    pub(crate) dataset: String,

    /// Query episode index
    #[arg(long)]
    pub(crate) episode: u32,

    /// Compare within one camera's vectors instead of the all-cameras pool
    #[arg(long)]
    pub(crate) camera: Option<String>,

    /// Search a second dataset instead of the query episode's own dataset
    #[arg(long)]
    pub(crate) against: Option<String>,

    /// Maximum neighbors returned
    #[arg(long, default_value_t = 10)]
    pub(crate) limit: usize,

    /// Index directory [default: {dataset}/.pareto-index]
    #[arg(long)]
    pub(crate) index_dir: Option<PathBuf>,

    /// Print a similar_episodes JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct DupesArgs {
    /// Dataset path (direct mode) or server dataset id (with --server)
    pub(crate) dataset: String,

    /// Cosine similarity at or above which episodes count as duplicates
    #[arg(long, default_value_t = 0.97)]
    pub(crate) threshold: f64,

    /// Index directory [default: {dataset}/.pareto-index]
    #[arg(long)]
    pub(crate) index_dir: Option<PathBuf>,

    /// Print a duplicate_groups JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
#[command(group(clap::ArgGroup::new("probe_source").required(true)))]
pub(crate) struct CoverageArgs {
    /// Dataset path (direct mode) or server dataset id (with --server)
    pub(crate) dataset: String,

    /// Comma-separated probe texts, e.g. "a red block,a gripper"
    #[arg(long, group = "probe_source")]
    pub(crate) probes: Option<String>,

    /// File of probe texts, one per line (blank lines skipped)
    #[arg(long, group = "probe_source")]
    pub(crate) probes_file: Option<PathBuf>,

    /// An episode is covered when its score reaches this fraction of the
    /// best episode's score for the same probe, in (0, 1]
    #[arg(long, default_value_t = 0.6)]
    pub(crate) relative_threshold: f64,

    /// Index directory [default: {dataset}/.pareto-index]
    #[arg(long)]
    pub(crate) index_dir: Option<PathBuf>,

    /// Print a probe_coverage JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct ConsistencyArgs {
    /// Dataset path (direct mode) or server dataset id (with --server)
    pub(crate) dataset: String,

    /// How many least-consistent episodes to return
    #[arg(long, default_value_t = 20)]
    pub(crate) outlier_limit: usize,

    /// IQR multiplier for the trajectory-metric outlier fences
    #[arg(long, default_value_t = 1.5)]
    pub(crate) iqr_k: f64,

    /// Recompute the report even if a fresh cached sidecar exists, and rewrite
    /// the sidecar (direct mode; the server manages its own cache)
    #[arg(long)]
    pub(crate) refresh: bool,

    /// Index directory [default: {dataset}/.pareto-index]
    #[arg(long)]
    pub(crate) index_dir: Option<PathBuf>,

    /// Print a consistency_report JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, Args)]
pub(crate) struct TriageArgs {
    /// Rollout dataset: path (direct mode) or server dataset id (with --server)
    #[arg(long)]
    pub(crate) rollouts: String,

    /// Training dataset: path (direct mode) or server dataset id (with --server)
    #[arg(long)]
    pub(crate) training: String,

    /// Rollout episodes to triage, e.g. "0,3,7-9" [default: every episode]
    #[arg(long, value_parser = parse_episodes_spec)]
    pub(crate) episodes: Option<EpisodesSpec>,

    /// Rollouts index directory [default: {rollouts}/.pareto-index]
    #[arg(long)]
    pub(crate) rollouts_index_dir: Option<PathBuf>,

    /// Training index directory [default: {training}/.pareto-index]
    #[arg(long)]
    pub(crate) training_index_dir: Option<PathBuf>,

    /// A rollout episode is covered when its best training match reaches this
    /// cosine similarity
    #[arg(long, default_value_t = 0.5)]
    pub(crate) threshold: f64,

    /// Nearest training episodes reported per rollout episode
    #[arg(long, default_value_t = 3)]
    pub(crate) limit_neighbors: usize,

    /// Print a triage_report JSON envelope on stdout (machine interface)
    #[arg(long)]
    pub(crate) json: bool,
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    fn parse(arguments: &[&str]) -> ParetoCli {
        ParetoCli::try_parse_from(arguments).unwrap_or_else(|parse_error| {
            panic!("arguments {arguments:?} must parse: {parse_error}")
        })
    }

    #[test]
    fn prepared_conversion_command_parses_the_generic_selection_spec() {
        let prepared_cli = parse(&[
            "pareto",
            "convert",
            "prepared",
            "--dataset",
            "robot-dataset-full",
            "--acquisition-id",
            "behavior-source",
            "--acquisition-source",
            "gs://source/robot-dataset",
            "--destination",
            "gs://datasets/robot-dataset",
            "--repository",
            "example-org/robot-dataset",
            "--revision",
            "example-revision",
        ]);
        let ParetoCommand::Convert(ConvertArgs {
            converter: ConverterArgs::Prepared(prepared_args),
        }) = prepared_cli.command
        else {
            panic!("expected the prepared converter subcommand");
        };
        assert_eq!(prepared_args.repository, "example-org/robot-dataset");
        assert_eq!(prepared_args.revision, "example-revision");
        assert!(prepared_args.task.is_empty(), "default keeps every episode");
        assert!(prepared_args.max_episodes_per_task.is_none());
        assert_eq!(prepared_args.max_materialization_files, 16);
        assert_eq!(prepared_args.max_publish_files, 8);
    }

    #[test]
    fn worker_lifecycle_bounds_parse_and_default_to_run_forever() {
        let unbounded_cli = parse(&["pareto", "worker"]);
        let ParetoCommand::Worker(unbounded_args) = unbounded_cli.command else {
            panic!("expected the worker subcommand");
        };
        assert!(unbounded_args.max_jobs.is_none());
        assert!(unbounded_args.idle_timeout.is_none());

        let bounded_cli = parse(&[
            "pareto",
            "worker",
            "--max-jobs",
            "3",
            "--idle-timeout",
            "30m",
        ]);
        let ParetoCommand::Worker(bounded_args) = bounded_cli.command else {
            panic!("expected the worker subcommand");
        };
        assert_eq!(bounded_args.max_jobs, std::num::NonZeroU32::new(3));
        assert_eq!(
            bounded_args.idle_timeout,
            Some(std::time::Duration::from_mins(30))
        );

        assert!(
            ParetoCli::try_parse_from(["pareto", "worker", "--max-jobs", "0"]).is_err(),
            "a zero-job worker is a configuration error, not a no-op"
        );
        assert!(
            ParetoCli::try_parse_from(["pareto", "worker", "--idle-timeout", "later"]).is_err(),
            "idle timeout must be a humantime duration"
        );
    }

    #[test]
    fn fleet_scale_provisioning_switches_default_to_spot_and_exclude_each_other() {
        let default_cli = parse(&[
            "pareto",
            "fleet",
            "scale",
            "cpu",
            "2",
            "--project",
            "p",
            "--image",
            "registry/pipeline:tag",
        ]);
        let ParetoCommand::Fleet(FleetArgs {
            operation: FleetOperationArgs::Scale(default_scale_args),
        }) = default_cli.command
        else {
            panic!("expected the fleet scale subcommand");
        };
        assert!(!default_scale_args.standard_provisioning);
        assert!(!default_scale_args.flex_start_provisioning);

        let flex_start_cli = parse(&[
            "pareto",
            "fleet",
            "scale",
            "cpu",
            "2",
            "--project",
            "p",
            "--image",
            "registry/pipeline:tag",
            "--flex-start-provisioning",
        ]);
        let ParetoCommand::Fleet(FleetArgs {
            operation: FleetOperationArgs::Scale(flex_start_scale_args),
        }) = flex_start_cli.command
        else {
            panic!("expected the fleet scale subcommand");
        };
        assert!(flex_start_scale_args.flex_start_provisioning);

        assert!(
            ParetoCli::try_parse_from([
                "pareto",
                "fleet",
                "scale",
                "cpu",
                "2",
                "--project",
                "p",
                "--image",
                "registry/pipeline:tag",
                "--standard-provisioning",
                "--flex-start-provisioning",
            ])
            .is_err(),
            "a Batch InstancePolicy carries exactly one provisioning model"
        );
    }

    #[test]
    fn fleet_rotate_reuses_the_scale_argument_surface() {
        let rotate_cli = parse(&[
            "pareto",
            "fleet",
            "rotate",
            "gpu-media",
            "6",
            "--project",
            "p",
            "--image",
            "registry/pipeline:new-tag",
            "--gpu-decode-image",
            "registry/gpu-decode:new-tag",
            "--gpu-family",
            "g4",
            "--region",
            "us-central1",
            "--idle-timeout",
            "45m",
        ]);
        let ParetoCommand::Fleet(FleetArgs {
            operation: FleetOperationArgs::Rotate(rotate_args),
        }) = rotate_cli.command
        else {
            panic!("expected the fleet rotate subcommand");
        };
        assert_eq!(rotate_args.class, ElasticWorkerClassArg::GpuMedia);
        assert_eq!(rotate_args.count.get(), 6);
        assert_eq!(rotate_args.image, "registry/pipeline:new-tag");
        assert_eq!(rotate_args.gpu_family, GpuFamilyArg::G4);
        assert_eq!(rotate_args.region, "us-central1");
        assert_eq!(rotate_args.idle_timeout, std::time::Duration::from_mins(45));
        assert!(!rotate_args.output.dry_run);
        assert!(!rotate_args.output.json);
    }

    #[test]
    fn index_parses_with_documented_defaults() {
        let cli = parse(&["pareto", "index", "/data/ds"]);
        assert!(!cli.verbose);
        assert!(cli.server.is_none());
        let ParetoCommand::Index(index_args) = cli.command else {
            panic!("expected the index subcommand");
        };
        assert_eq!(index_args.dataset_path, PathBuf::from("/data/ds"));
        assert!(index_args.index_dir.is_none());
        assert!((index_args.fps - 1.0).abs() < f64::EPSILON);
        assert_eq!(index_args.max_dim, 512);
        assert_eq!(index_args.preview_heights, vec![480, 720, 1080]);
        assert_eq!(index_args.preview_crf, 20);
        assert!(index_args.cameras.is_none());
        assert!(index_args.episodes.is_none());
        assert!(index_args.max_episodes.is_none());
        assert!(index_args.max_episodes_per_task.is_none());
        assert_eq!(index_args.sample, SampleStrategyArg::StratifiedByTask);
        assert!(index_args.embed_concurrency.is_none());
        assert!(!index_args.overwrite);
        assert!(!index_args.rrd_export);
        assert!(!index_args.json);
    }

    #[test]
    fn acquire_parses_hugging_face_and_materialize_operations() {
        let hugging_face_cli = parse(&[
            "pareto",
            "acquire",
            "hugging-face",
            "organization/robot-dataset",
            "--acquisition-id",
            "robot_dataset_acquisition",
            "--files-from",
            "dataset-files.json",
            "--destination",
            "gs://datasets/raw",
        ]);
        let ParetoCommand::Acquire(AcquireArgs {
            operation: AcquireOperationArgs::HuggingFace(hugging_face_args),
        }) = hugging_face_cli.command
        else {
            panic!("expected the Hugging Face acquisition operation");
        };
        assert_eq!(hugging_face_args.repo_id, "organization/robot-dataset");
        assert_eq!(hugging_face_args.batch_size, 128);
        assert_eq!(hugging_face_args.max_download_workers, 32);
        assert_eq!(hugging_face_args.max_upload_workers, 8);

        let materialize_cli = parse(&[
            "pareto",
            "acquire",
            "materialize",
            "robot_dataset_acquisition",
            "--source",
            "gs://datasets/raw",
            "--output-dir",
            "/nvme/robot-dataset",
        ]);
        let ParetoCommand::Acquire(AcquireArgs {
            operation: AcquireOperationArgs::Materialize(materialize_args),
        }) = materialize_cli.command
        else {
            panic!("expected the materialize acquisition operation");
        };
        assert_eq!(materialize_args.acquisition_id, "robot_dataset_acquisition");
        assert_eq!(materialize_args.max_concurrent_files, 16);
    }

    #[test]
    fn index_parses_every_flag() {
        let cli = parse(&[
            "pareto",
            "index",
            "/data/ds",
            "--index-dir",
            "/tmp/idx",
            "--fps",
            "0.5",
            "--max-dim",
            "256",
            "--preview-heights",
            "240,480",
            "--preview-crf",
            "18",
            "--cameras",
            "observation.images.up,observation.images.side",
            "--episodes",
            "0,3,7-9",
            "--max-episodes",
            "4",
            "--sample",
            "uniform",
            "--embed-concurrency",
            "16",
            "--overwrite",
            "--rrd-export",
            "--json",
        ]);
        let ParetoCommand::Index(index_args) = cli.command else {
            panic!("expected the index subcommand");
        };
        assert_eq!(index_args.index_dir, Some(PathBuf::from("/tmp/idx")));
        assert!((index_args.fps - 0.5).abs() < f64::EPSILON);
        assert_eq!(index_args.max_dim, 256);
        assert_eq!(index_args.preview_heights, vec![240, 480]);
        assert_eq!(index_args.preview_crf, 18);
        assert_eq!(
            index_args.cameras,
            Some(vec![
                "observation.images.up".to_string(),
                "observation.images.side".to_string(),
            ])
        );
        assert_eq!(
            index_args.episodes.expect("episodes must parse").0,
            vec![0, 3, 7, 8, 9]
        );
        assert_eq!(index_args.max_episodes, Some(4));
        assert_eq!(index_args.sample, SampleStrategyArg::Uniform);
        assert_eq!(index_args.embed_concurrency, Some(16));
        assert!(index_args.overwrite);
        assert!(index_args.rrd_export);
        assert!(index_args.json);
    }

    #[test]
    fn index_rejects_an_unknown_sample_strategy() {
        assert!(
            ParetoCli::try_parse_from(["pareto", "index", "/d", "--sample", "random"]).is_err(),
            "an unknown --sample value must be rejected"
        );
    }

    #[test]
    fn backfill_previews_parses_ladder_and_quality_settings() {
        let cli = parse(&["pareto", "backfill", "previews", "/data/ds"]);
        let ParetoCommand::Backfill(BackfillArgs {
            operation: BackfillOperationArgs::Previews(args),
        }) = cli.command
        else {
            panic!("expected the backfill previews subcommand");
        };
        assert_eq!(args.target.dataset_path, PathBuf::from("/data/ds"));
        assert_eq!(args.preview_heights, vec![480, 720, 1080]);
        assert_eq!(args.preview_crf, 20);
        assert!(args.episode_index.is_none());
        assert!(args.target.index_dir.is_none());
        assert!(!args.target.json);

        let cli = parse(&[
            "pareto",
            "backfill",
            "previews",
            "/data/ds",
            "--index-dir",
            "gs://bucket/indexes/ds",
            "--preview-heights",
            "240,480",
            "--preview-crf",
            "18",
            "--episode",
            "7",
            "--json",
        ]);
        let ParetoCommand::Backfill(BackfillArgs {
            operation: BackfillOperationArgs::Previews(args),
        }) = cli.command
        else {
            panic!("expected the backfill previews subcommand");
        };
        assert_eq!(
            args.target.index_dir,
            Some(PathBuf::from("gs://bucket/indexes/ds"))
        );
        assert_eq!(args.preview_heights, vec![240, 480]);
        assert_eq!(args.preview_crf, 18);
        assert_eq!(args.episode_index, Some(7));
        assert!(args.target.json);
    }

    #[test]
    fn backfill_requires_an_artifact_and_dataset() {
        assert!(ParetoCli::try_parse_from(["pareto", "backfill"]).is_err());
        assert!(ParetoCli::try_parse_from(["pareto", "backfill", "preview-frames"]).is_err());
    }

    #[test]
    fn backfill_previews_parses_an_inclusive_episode_range() {
        let cli = parse(&[
            "pareto",
            "backfill",
            "previews",
            "/data/ds",
            "--episode-range",
            "250-499",
        ]);
        let ParetoCommand::Backfill(BackfillArgs {
            operation: BackfillOperationArgs::Previews(args),
        }) = cli.command
        else {
            panic!("expected the backfill previews subcommand");
        };
        assert_eq!(args.episode_range, Some((250, 499)));
        assert!(args.episode_index.is_none());

        // A single-episode range is valid; a reversed or malformed one is not,
        // and the two scope flags exclude each other.
        assert_eq!(parse_episode_index_range("7-7"), Ok((7, 7)));
        assert!(parse_episode_index_range("9-3").is_err());
        assert!(parse_episode_index_range("250").is_err());
        assert!(parse_episode_index_range("a-b").is_err());
        assert!(
            ParetoCli::try_parse_from([
                "pareto",
                "backfill",
                "previews",
                "/data/ds",
                "--episode",
                "7",
                "--episode-range",
                "0-9",
            ])
            .is_err(),
            "--episode and --episode-range must be mutually exclusive"
        );
    }

    #[test]
    fn backfill_previews_parses_an_optional_run_label() {
        let cli = parse(&[
            "pareto",
            "backfill",
            "previews",
            "/data/ds",
            "--run-label",
            "recompaction-2026-07",
        ]);
        let ParetoCommand::Backfill(BackfillArgs {
            operation: BackfillOperationArgs::Previews(args),
        }) = cli.command
        else {
            panic!("expected the backfill previews subcommand");
        };
        assert_eq!(
            args.target.run_label.as_deref(),
            Some("recompaction-2026-07")
        );

        let unlabeled = parse(&["pareto", "backfill", "previews", "/data/ds"]);
        let ParetoCommand::Backfill(BackfillArgs {
            operation: BackfillOperationArgs::Previews(args),
        }) = unlabeled.command
        else {
            panic!("expected the backfill previews subcommand");
        };
        assert!(args.target.run_label.is_none());
    }

    #[test]
    fn gc_defaults_to_a_dry_run_with_a_seven_day_age_floor() {
        let cli = parse(&["pareto", "gc", "/data/ds"]);
        let ParetoCommand::Gc(args) = cli.command else {
            panic!("expected the gc subcommand");
        };
        assert_eq!(args.dataset_path, PathBuf::from("/data/ds"));
        assert_eq!(args.min_age_days, 7);
        assert!(!args.apply);
        assert!(!args.json);

        let cli = parse(&[
            "pareto",
            "gc",
            "/data/ds",
            "--index-dir",
            "gs://bucket/indexes/ds",
            "--min-age-days",
            "0",
            "--apply",
            "--json",
        ]);
        let ParetoCommand::Gc(args) = cli.command else {
            panic!("expected the gc subcommand");
        };
        assert_eq!(
            args.index_dir,
            Some(PathBuf::from("gs://bucket/indexes/ds"))
        );
        assert_eq!(args.min_age_days, 0);
        assert!(args.apply);
        assert!(args.json);
    }

    #[test]
    fn search_parses_the_dataset_group_and_episodes_per_dataset() {
        let cli = parse(&[
            "pareto",
            "search",
            "pick tasks",
            "--group",
            "datasets",
            "--episodes-per-dataset",
            "5",
        ]);
        let ParetoCommand::Search(search_args) = cli.command else {
            panic!("expected the search subcommand");
        };
        assert_eq!(search_args.group, SearchGroup::Datasets);
        assert_eq!(search_args.episodes_per_dataset, 5);

        // The default group stays episodes and an invalid group is rejected.
        let default_cli = parse(&["pareto", "search", "pick tasks"]);
        let ParetoCommand::Search(default_args) = default_cli.command else {
            panic!("expected the search subcommand");
        };
        assert_eq!(default_args.group, SearchGroup::Episodes);
        assert!(
            ParetoCli::try_parse_from(["pareto", "search", "q", "--group", "clusters"]).is_err(),
            "an unknown --group value must be rejected"
        );
    }

    #[test]
    fn search_parses_every_flag() {
        let cli = parse(&[
            "pareto",
            "search",
            "a cat",
            "--dataset",
            "/data/ds",
            "--index-dir",
            "/tmp/idx",
            "--limit",
            "5",
            "--frames-per-episode",
            "3",
            "--candidates",
            "50",
            "--camera",
            "observation.images.up",
            "--task-contains",
            "lego",
            "--episodes",
            "0,2",
            "--json",
        ]);
        let ParetoCommand::Search(search_args) = cli.command else {
            panic!("expected the search subcommand");
        };
        assert_eq!(search_args.dataset, vec!["/data/ds".to_owned()]);
        assert_eq!(search_args.index_dir, Some(PathBuf::from("/tmp/idx")));
        assert_eq!(search_args.limit, 5);
        assert_eq!(search_args.frames_per_episode, 3);
        assert_eq!(search_args.candidates, Some(50));
        assert_eq!(search_args.camera.as_deref(), Some("observation.images.up"));
        assert_eq!(search_args.task_contains.as_deref(), Some("lego"));
        assert_eq!(
            search_args.episodes.expect("episodes must parse").0,
            vec![0, 2]
        );
        assert!(search_args.json);
    }

    #[test]
    fn search_allows_no_dataset_and_repeated_and_all_flags() {
        // No --dataset now parses (proxy all-scope, or a direct-mode error at
        // run time); the requirement moved from parse time to run time.
        let cli = parse(&["pareto", "search", "a cat"]);
        let ParetoCommand::Search(search_args) = cli.command else {
            panic!("expected the search subcommand");
        };
        assert!(search_args.dataset.is_empty());
        assert!(!search_args.all);

        // --dataset repeats into a list, and --all is accepted.
        let cli = parse(&[
            "pareto",
            "search",
            "a cat",
            "--dataset",
            "alpha",
            "--dataset",
            "beta",
        ]);
        let ParetoCommand::Search(search_args) = cli.command else {
            panic!("expected the search subcommand");
        };
        assert_eq!(
            search_args.dataset,
            vec!["alpha".to_owned(), "beta".to_owned()]
        );

        let cli = parse(&["pareto", "search", "a cat", "--all"]);
        let ParetoCommand::Search(search_args) = cli.command else {
            panic!("expected the search subcommand");
        };
        assert!(search_args.all);
    }

    #[test]
    fn search_all_conflicts_with_dataset() {
        // --all searches every dataset; naming an explicit --dataset alongside
        // it is contradictory and must be rejected consistently (proxy mode used
        // to let --all silently win while direct mode errored).
        assert!(
            ParetoCli::try_parse_from(["pareto", "search", "q", "--all", "--dataset", "alpha",])
                .is_err(),
            "--all and --dataset must be mutually exclusive"
        );
    }

    #[test]
    fn export_parses_positionals_and_default_height() {
        let cli = parse(&["pareto", "export", "/data/ds", "0,3,7-9", "/out/subset"]);
        let ParetoCommand::Export(export_args) = cli.command else {
            panic!("expected the export subcommand");
        };
        assert_eq!(export_args.dataset, "/data/ds");
        assert_eq!(
            export_args.episode_selection,
            ExportEpisodeSelection::Inline(EpisodesSpec(vec![0, 3, 7, 8, 9]))
        );
        assert_eq!(export_args.dest_path, PathBuf::from("/out/subset"));
        assert_eq!(export_args.height, 480);
        assert!(!export_args.json);
    }

    #[test]
    fn export_parses_a_custom_height() {
        let cli = parse(&["pareto", "export", "/d", "0", "/o", "--height", "240"]);
        let ParetoCommand::Export(export_args) = cli.command else {
            panic!("expected the export subcommand");
        };
        assert_eq!(export_args.height, 240);
    }

    #[test]
    fn export_parses_a_manifest_in_the_existing_selection_position() {
        let cli = parse(&[
            "pareto",
            "export",
            "customer-dataset",
            "@pareto-selection-customer-dataset.json",
            "/out/subset",
        ]);
        let ParetoCommand::Export(export_args) = cli.command else {
            panic!("expected the export subcommand");
        };
        assert_eq!(
            export_args.episode_selection,
            ExportEpisodeSelection::ManifestFile(PathBuf::from(
                "pareto-selection-customer-dataset.json"
            ))
        );
    }

    #[test]
    fn rerun_parses_with_documented_defaults() {
        let cli = parse(&["pareto", "rerun", "/data/ds", "--episode", "3"]);
        let ParetoCommand::Rerun(rerun_args) = cli.command else {
            panic!("expected the rerun subcommand");
        };
        assert_eq!(rerun_args.dataset, "/data/ds");
        assert_eq!(rerun_args.episode, 3);
        assert!(rerun_args.out.is_none());
        assert!(rerun_args.index_dir.is_none());
        assert!(!rerun_args.json);
    }

    #[test]
    fn rerun_parses_every_flag() {
        let cli = parse(&[
            "pareto",
            "rerun",
            "robot-dataset",
            "--episode",
            "0",
            "--out",
            "/tmp/ep0.rrd",
            "--index-dir",
            "/tmp/idx",
            "--json",
        ]);
        let ParetoCommand::Rerun(rerun_args) = cli.command else {
            panic!("expected the rerun subcommand");
        };
        assert_eq!(rerun_args.out, Some(PathBuf::from("/tmp/ep0.rrd")));
        assert_eq!(rerun_args.index_dir, Some(PathBuf::from("/tmp/idx")));
        assert!(rerun_args.json);
    }

    #[test]
    fn serve_parses_with_documented_defaults() {
        let cli = parse(&["pareto", "serve"]);
        let ParetoCommand::Serve(serve_args) = cli.command else {
            panic!("expected the serve subcommand");
        };
        assert_eq!(serve_args.port, 4800);
        assert_eq!(serve_args.data_dir, "./.pareto");
        assert!(serve_args.database_url.is_none());
    }

    #[test]
    fn serve_parses_every_flag() {
        let cli = parse(&[
            "pareto",
            "serve",
            "--port",
            "8080",
            "--data-dir",
            "/srv/pareto",
            "--database-url",
            "postgres://localhost/pareto",
        ]);
        let ParetoCommand::Serve(serve_args) = cli.command else {
            panic!("expected the serve subcommand");
        };
        assert_eq!(serve_args.port, 8080);
        assert_eq!(serve_args.data_dir, "/srv/pareto");
        assert_eq!(
            serve_args.database_url.as_deref(),
            Some("postgres://localhost/pareto")
        );
    }

    #[test]
    fn openapi_parses() {
        let cli = parse(&["pareto", "openapi"]);
        assert!(matches!(cli.command, ParetoCommand::Openapi));
    }

    #[test]
    fn verbose_is_accepted_globally_before_or_after_the_subcommand() {
        assert!(parse(&["pareto", "-v", "openapi"]).verbose);
        assert!(parse(&["pareto", "index", "/data/ds", "--verbose"]).verbose);
    }

    #[test]
    fn server_is_accepted_globally_before_or_after_the_subcommand() {
        let before = parse(&["pareto", "--server", "http://h:1", "datasets"]);
        assert_eq!(before.server.as_deref(), Some("http://h:1"));
        let after = parse(&["pareto", "datasets", "--server", "http://h:1"]);
        assert_eq!(after.server.as_deref(), Some("http://h:1"));
    }

    #[test]
    fn organization_is_accepted_globally_before_or_after_the_subcommand() {
        let before = parse(&["pareto", "--organization", "org_robotics", "datasets"]);
        assert_eq!(before.organization.as_deref(), Some("org_robotics"));
        let after = parse(&["pareto", "datasets", "--organization", "org_robotics"]);
        assert_eq!(after.organization.as_deref(), Some("org_robotics"));
    }

    #[test]
    fn invalid_episode_specs_are_rejected_at_parse_time() {
        for bad_spec in ["9-7", "", "1,,2", "a"] {
            assert!(
                ParetoCli::try_parse_from(["pareto", "index", "/d", "--episodes", bad_spec])
                    .is_err(),
                "spec {bad_spec:?} must be rejected"
            );
        }
        assert!(ParetoCli::try_parse_from(["pareto", "export", "/d", "7-", "/o"]).is_err());
    }

    #[test]
    fn capabilities_and_datasets_parse() {
        let cli = parse(&["pareto", "capabilities", "--json"]);
        let ParetoCommand::Capabilities(capabilities_args) = cli.command else {
            panic!("expected the capabilities subcommand");
        };
        assert!(capabilities_args.json);
        assert!(matches!(
            parse(&["pareto", "datasets"]).command,
            ParetoCommand::Datasets(_)
        ));
    }

    #[test]
    fn attach_parses_the_dataset_path() {
        let cli = parse(&["pareto", "attach", "/data/ds", "--json"]);
        let ParetoCommand::Attach(attach_args) = cli.command else {
            panic!("expected the attach subcommand");
        };
        assert_eq!(attach_args.dataset_path, PathBuf::from("/data/ds"));
        assert!(attach_args.json);
    }

    #[test]
    fn reindex_parses_the_dataset_id_and_indexing_knobs() {
        let cli = parse(&["pareto", "reindex", "warehouse-picks"]);
        let ParetoCommand::Reindex(reindex_args) = cli.command else {
            panic!("expected the reindex subcommand");
        };
        assert_eq!(reindex_args.dataset, "warehouse-picks");
        assert!((reindex_args.fps - 1.0).abs() < f64::EPSILON);
        assert_eq!(reindex_args.max_dim, 512);
        assert_eq!(reindex_args.preview_heights, vec![480, 720, 1080]);
        assert_eq!(reindex_args.sample, SampleStrategyArg::StratifiedByTask);
        assert!(reindex_args.max_episodes.is_none());
        assert!(!reindex_args.json);

        let cli = parse(&[
            "pareto",
            "reindex",
            "warehouse-picks",
            "--fps",
            "0.5",
            "--max-episodes",
            "50",
            "--sample",
            "uniform",
            "--cameras",
            "observation.images.up",
            "--json",
        ]);
        let ParetoCommand::Reindex(reindex_args) = cli.command else {
            panic!("expected the reindex subcommand");
        };
        assert!((reindex_args.fps - 0.5).abs() < f64::EPSILON);
        assert_eq!(reindex_args.max_episodes, Some(50));
        assert_eq!(reindex_args.sample, SampleStrategyArg::Uniform);
        assert_eq!(
            reindex_args.cameras,
            Some(vec!["observation.images.up".to_owned()])
        );
        assert!(reindex_args.json);
    }

    #[test]
    fn annotate_parses_the_documented_shape() {
        let cli = parse(&[
            "pareto",
            "annotate",
            "/data/ds",
            "--episode",
            "3",
            "--key",
            "quality/blur",
            "--value",
            "0.7",
            "--note",
            "left camera only",
        ]);
        let ParetoCommand::Annotate(annotate_args) = cli.command else {
            panic!("expected the annotate subcommand");
        };
        assert_eq!(annotate_args.dataset, "/data/ds");
        assert_eq!(annotate_args.episode, 3);
        assert_eq!(annotate_args.key, "quality/blur");
        assert_eq!(annotate_args.value, "0.7");
        assert_eq!(annotate_args.note.as_deref(), Some("left camera only"));
        assert!(!annotate_args.json);
    }

    #[test]
    fn annotations_and_annotation_rm_parse() {
        let cli = parse(&[
            "pareto",
            "annotations",
            "/data/ds",
            "--episode",
            "3",
            "--key-prefix",
            "quality/",
            "--json",
        ]);
        let ParetoCommand::Annotations(annotations_args) = cli.command else {
            panic!("expected the annotations subcommand");
        };
        assert_eq!(annotations_args.episode, Some(3));
        assert_eq!(annotations_args.key_prefix.as_deref(), Some("quality/"));
        assert!(annotations_args.json);

        let cli = parse(&["pareto", "annotation-rm", "/data/ds", "annotation-123"]);
        let ParetoCommand::AnnotationRm(annotation_rm_args) = cli.command else {
            panic!("expected the annotation-rm subcommand");
        };
        assert_eq!(annotation_rm_args.annotation_id, "annotation-123");
    }

    #[test]
    fn similar_parses_with_documented_defaults_and_every_flag() {
        let cli = parse(&["pareto", "similar", "/data/ds", "--episode", "7"]);
        let ParetoCommand::Similar(similar_args) = cli.command else {
            panic!("expected the similar subcommand");
        };
        assert_eq!(similar_args.episode, 7);
        assert_eq!(similar_args.limit, 10);
        assert!(similar_args.camera.is_none());
        assert!(similar_args.against.is_none());

        let cli = parse(&[
            "pareto",
            "similar",
            "/data/ds",
            "--episode",
            "7",
            "--camera",
            "observation.images.up",
            "--against",
            "/data/other",
            "--limit",
            "3",
            "--json",
        ]);
        let ParetoCommand::Similar(similar_args) = cli.command else {
            panic!("expected the similar subcommand");
        };
        assert_eq!(
            similar_args.camera.as_deref(),
            Some("observation.images.up")
        );
        assert_eq!(similar_args.against.as_deref(), Some("/data/other"));
        assert_eq!(similar_args.limit, 3);
        assert!(similar_args.json);
    }

    #[test]
    fn dupes_parses_default_threshold() {
        let cli = parse(&["pareto", "dupes", "/data/ds"]);
        let ParetoCommand::Dupes(dupes_args) = cli.command else {
            panic!("expected the dupes subcommand");
        };
        assert!((dupes_args.threshold - 0.97).abs() < f64::EPSILON);
    }

    #[test]
    fn coverage_requires_exactly_one_probe_source() {
        assert!(ParetoCli::try_parse_from(["pareto", "coverage", "/d"]).is_err());
        assert!(
            ParetoCli::try_parse_from([
                "pareto",
                "coverage",
                "/d",
                "--probes",
                "a",
                "--probes-file",
                "/p.txt",
            ])
            .is_err()
        );
        let cli = parse(&["pareto", "coverage", "/d", "--probes", "a,b"]);
        let ParetoCommand::Coverage(coverage_args) = cli.command else {
            panic!("expected the coverage subcommand");
        };
        assert_eq!(coverage_args.probes.as_deref(), Some("a,b"));
        assert!((coverage_args.relative_threshold - 0.6).abs() < f64::EPSILON);
    }

    #[test]
    fn consistency_parses_with_documented_defaults_and_every_flag() {
        let cli = parse(&["pareto", "consistency", "/data/ds"]);
        let ParetoCommand::Consistency(consistency_args) = cli.command else {
            panic!("expected the consistency subcommand");
        };
        assert_eq!(consistency_args.dataset, "/data/ds");
        assert_eq!(consistency_args.outlier_limit, 20);
        assert!((consistency_args.iqr_k - 1.5).abs() < f64::EPSILON);
        assert!(consistency_args.index_dir.is_none());
        assert!(!consistency_args.json);

        let cli = parse(&[
            "pareto",
            "consistency",
            "/data/ds",
            "--outlier-limit",
            "5",
            "--iqr-k",
            "2.0",
            "--index-dir",
            "/tmp/idx",
            "--json",
        ]);
        let ParetoCommand::Consistency(consistency_args) = cli.command else {
            panic!("expected the consistency subcommand");
        };
        assert_eq!(consistency_args.outlier_limit, 5);
        assert!((consistency_args.iqr_k - 2.0).abs() < f64::EPSILON);
        assert_eq!(consistency_args.index_dir, Some(PathBuf::from("/tmp/idx")));
        assert!(consistency_args.json);
    }

    #[test]
    fn triage_parses_with_documented_defaults() {
        let cli = parse(&[
            "pareto",
            "triage",
            "--rollouts",
            "/data/rollouts",
            "--training",
            "/data/training",
        ]);
        let ParetoCommand::Triage(triage_args) = cli.command else {
            panic!("expected the triage subcommand");
        };
        assert_eq!(triage_args.rollouts, "/data/rollouts");
        assert_eq!(triage_args.training, "/data/training");
        assert!(triage_args.episodes.is_none());
        assert!((triage_args.threshold - 0.5).abs() < f64::EPSILON);
        assert_eq!(triage_args.limit_neighbors, 3);
        assert!(triage_args.rollouts_index_dir.is_none());
        assert!(triage_args.training_index_dir.is_none());
    }

    #[test]
    fn triage_parses_per_dataset_index_dir_overrides() {
        let cli = parse(&[
            "pareto",
            "triage",
            "--rollouts",
            "/data/rollouts",
            "--training",
            "/data/training",
            "--rollouts-index-dir",
            "/tmp/rollouts-idx",
            "--training-index-dir",
            "/tmp/training-idx",
        ]);
        let ParetoCommand::Triage(triage_args) = cli.command else {
            panic!("expected the triage subcommand");
        };
        assert_eq!(
            triage_args.rollouts_index_dir,
            Some(PathBuf::from("/tmp/rollouts-idx"))
        );
        assert_eq!(
            triage_args.training_index_dir,
            Some(PathBuf::from("/tmp/training-idx"))
        );
    }
}

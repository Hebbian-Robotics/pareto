//! The CLI's machine interface: the JSON envelope and every `--json` payload
//! shape, defined ONCE and built from either data source (direct library
//! calls or the server proxy). Proxy-only extras (`thumb_url`,
//! `preview_urls`, `dataset_id`, `export_id`) are `Option` fields that stay
//! `None` in direct mode; everything else is identical in both modes.
//!
//! Changing any shape here is a contract change: bump [`SCHEMA_VERSION`]
//! deliberately and update the golden files under `tests/golden/`.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Version of the `{schema_version, kind, data}` envelope and of every payload
/// shape in this module.
pub(crate) const SCHEMA_VERSION: u32 = 2;

/// The index directory format this CLI reads and writes
/// (`manifest.json` `version`; see `pareto_index::IndexManifest`).
pub(crate) const INDEX_FORMAT_VERSION: u32 = 1;

/// Discriminator of every `--json` payload; serialized as the envelope's
/// `kind` field in `snake_case`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub(crate) enum EnvelopeKind {
    MaterializationSummary,
    JobSubmitted,
    Capabilities,
    Datasets,
    DatasetAttached,
    SearchResults,
    DatasetSearchResults,
    IndexReport,
    Backfill,
    BackfillBatch,
    ExportReport,
    RerunExport,
    Annotation,
    Annotations,
    AnnotationRemoval,
    SimilarEpisodes,
    DuplicateGroups,
    ProbeCoverage,
    ConsistencyReport,
    TriageReport,
    FleetStatus,
    FleetScale,
    FleetRotate,
}

impl EnvelopeKind {
    pub(crate) fn as_snake_case(self) -> &'static str {
        self.into()
    }
}

/// Durable job accepted by a server-side capability queue.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct JobSubmittedData {
    pub(crate) job_id: String,
    pub(crate) job_kind: String,
    pub(crate) dataset: String,
}

/// Payload of `pareto fleet status --json`.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct FleetStatusData {
    pub(crate) classes: Vec<FleetClassStatusData>,
}

/// One elastic class's queue backlog + live Batch capacity.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct FleetClassStatusData {
    pub(crate) class: String,
    /// Job executions waiting on the class queue (approximate).
    pub(crate) activity_backlog: u64,
    /// Age of the oldest waiting job execution, in seconds.
    pub(crate) activity_backlog_age_seconds: u64,
    pub(crate) tasks_add_rate: f32,
    pub(crate) tasks_dispatch_rate: f32,
    /// Workers currently polling the class queue for jobs.
    pub(crate) live_pollers: usize,
    /// Pending orchestration steps (includes finalizations stranded by an
    /// elastic scale-to-zero; they self-heal on the next scale-out).
    pub(crate) pending_workflow_steps: u64,
    pub(crate) batch_jobs: Vec<FleetBatchJobData>,
}

/// One live fleet Batch job.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct FleetBatchJobData {
    pub(crate) job_id: String,
    pub(crate) state: String,
    /// Task counts by state (`RUNNING`, `SUCCEEDED`, …).
    pub(crate) task_counts: std::collections::BTreeMap<String, i64>,
    pub(crate) create_time: String,
}

/// Payload of `pareto fleet scale --json`.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct FleetScaleData {
    pub(crate) job_id: String,
    pub(crate) class: String,
    pub(crate) task_count: u32,
    pub(crate) region: String,
    pub(crate) state: String,
}

/// Payload of `pareto fleet rotate --json`, printed once the new fleet's
/// Batch job has been observed RUNNING.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct FleetRotateData {
    pub(crate) class: String,
    pub(crate) task_count: u32,
    pub(crate) region: String,
    /// The freshly rotated-in fleet job (state is RUNNING by construction).
    pub(crate) new_job: FleetBatchJobData,
    /// Older live fleets of the class; their workers may still poll the queue
    /// with a stale image. Rotation never cancels them — they idle-exit.
    pub(crate) stale_jobs: Vec<FleetBatchJobData>,
}

/// The one JSON object a `--json` invocation prints on stdout.
#[derive(Debug, Serialize)]
struct Envelope<'kind, Payload: Serialize> {
    schema_version: u32,
    kind: &'kind str,
    data: Payload,
}

/// Renders the envelope for `data` as a single JSON line.
///
/// # Errors
///
/// Returns an error when `data` cannot be serialized (never happens for the
/// payload types in this module; kept fallible so callers surface it cleanly).
pub(crate) fn envelope_json(
    kind: EnvelopeKind,
    data: &impl Serialize,
) -> Result<String, serde_json::Error> {
    serde_json::to_string(&Envelope {
        schema_version: SCHEMA_VERSION,
        kind: kind.as_snake_case(),
        data,
    })
}

/// Payload of `pareto capabilities --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CapabilitiesData {
    /// `CARGO_PKG_VERSION` of the CLI binary.
    pub(crate) cli_version: String,
    /// Version of the `--json` envelope contract ([`SCHEMA_VERSION`]).
    pub(crate) json_contract: u32,
    /// Index directory format the CLI reads/writes ([`INDEX_FORMAT_VERSION`]).
    pub(crate) index_format_version: u32,
    /// Every subcommand name, in declaration order.
    pub(crate) verbs: Vec<String>,
    /// Embedding provider the current environment would select
    /// (`mock` | `siglip`), resolved without constructing a provider.
    pub(crate) embedding_provider_default: String,
    /// Resolved server URL (`--server` flag wins over `PARETO_SERVER_URL`).
    pub(crate) server_url: Option<String>,
    /// Whether the server answered a 1-second `GET /api/datasets` probe;
    /// only probed (`Some`) when `server_url` is set.
    pub(crate) server_reachable: Option<bool>,
    /// Whether writes require the legacy CLI operator credential: from the server's `GET /api/access`
    /// in proxy mode, or from the local `PARETO_ADMIN_TOKEN` in direct mode.
    pub(crate) writes_require_admin: bool,
}

/// One dataset row of `pareto datasets` (server registry data).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct DatasetSummaryData {
    pub(crate) id: String,
    /// Registry status: `unindexed` | `indexing` | `indexed` | `failed`
    /// (unknown future statuses pass through verbatim).
    pub(crate) status: String,
    pub(crate) total_episodes: Option<u32>,
    pub(crate) total_frames_indexed: Option<u64>,
}

/// Payload of `pareto datasets --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct DatasetsData {
    pub(crate) datasets: Vec<DatasetSummaryData>,
}

/// Payload of `pareto attach --json` (server catalog attach; proxy mode only).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AttachData {
    /// Server registry id the attached dataset root resolved to.
    pub(crate) dataset_id: String,
    /// Registry status after attaching (`indexed`).
    pub(crate) status: String,
}

/// One frame-level evidence hit of `pareto search`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FrameHitData {
    pub(crate) frame_id: String,
    pub(crate) episode_index: u32,
    pub(crate) camera: String,
    pub(crate) t_sec: f32,
    pub(crate) frame_index: i64,
    pub(crate) score: f32,
    /// Absolute filesystem path of the frame's JPEG thumbnail — readable
    /// directly by agents to SEE the frame.
    pub(crate) thumb_path: String,
    /// Server asset URL; proxy mode only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) thumb_url: Option<String>,
}

/// One ranked episode of `pareto search`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct EpisodeHitData {
    /// Id of the dataset this episode came from (its path in direct mode, its
    /// registry id in proxy mode). Disambiguates episodes when a proxy search
    /// spans several datasets.
    pub(crate) dataset: String,
    pub(crate) episode_index: u32,
    pub(crate) score: f32,
    pub(crate) tasks: Vec<String>,
    pub(crate) length_frames: u64,
    pub(crate) duration_secs: f64,
    pub(crate) cameras: Vec<String>,
    pub(crate) frames: Vec<FrameHitData>,
    /// Camera key -> absolute preview clip path; direct mode only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) preview_paths: Option<BTreeMap<String, String>>,
    /// Camera key -> server preview URL; proxy mode only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) preview_urls: Option<BTreeMap<String, String>>,
}

/// Payload of `pareto search --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SearchResultsData {
    pub(crate) query: String,
    pub(crate) total_frame_hits: u64,
    pub(crate) episodes: Vec<EpisodeHitData>,
}

impl EpisodeHitData {
    /// Builds one episode payload from a library hit, resolving every asset
    /// path against `assets_dir` (direct mode). Shared by episode search and
    /// dataset search so both modes emit identical episode shapes.
    pub(crate) fn from_library_hit(
        episode_hit: pareto_search::EpisodeHit,
        assets_dir: &Path,
    ) -> Self {
        Self {
            dataset: episode_hit.dataset,
            episode_index: episode_hit.episode_index,
            score: episode_hit.score,
            tasks: episode_hit.tasks,
            length_frames: episode_hit.length_frames,
            duration_secs: episode_hit.duration_secs,
            cameras: episode_hit.cameras,
            frames: episode_hit
                .frames
                .into_iter()
                .map(|frame_hit| FrameHitData {
                    frame_id: frame_hit.frame_id,
                    episode_index: frame_hit.episode_index,
                    camera: frame_hit.camera,
                    t_sec: frame_hit.t_sec,
                    frame_index: frame_hit.frame_index,
                    score: frame_hit.score,
                    thumb_path: assets_dir
                        .join(&frame_hit.thumb_rel_path)
                        .display()
                        .to_string(),
                    thumb_url: None,
                })
                .collect(),
            preview_paths: Some(
                episode_hit
                    .preview_rel_paths
                    .into_iter()
                    .map(|(camera, preview_rel_path)| {
                        (
                            camera,
                            assets_dir.join(preview_rel_path).display().to_string(),
                        )
                    })
                    .collect(),
            ),
            preview_urls: None,
        }
    }
}

impl SearchResultsData {
    /// Builds the payload from library results, resolving every asset path
    /// against `assets_dir` (direct mode).
    pub(crate) fn from_library_results(
        results: pareto_search::SearchResults,
        assets_dir: &Path,
    ) -> Self {
        Self {
            query: results.query,
            total_frame_hits: results.total_frame_hits as u64,
            episodes: results
                .episodes
                .into_iter()
                .map(|episode_hit| EpisodeHitData::from_library_hit(episode_hit, assets_dir))
                .collect(),
        }
    }
}

/// One ranked dataset of `pareto search --group datasets`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct DatasetHitData {
    pub(crate) dataset: String,
    pub(crate) score: f32,
    pub(crate) matching_episode_count: u64,
    /// Evidence episodes, best first.
    pub(crate) episodes: Vec<EpisodeHitData>,
}

/// Payload of `pareto search --group datasets --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct DatasetSearchResultsData {
    pub(crate) query: String,
    pub(crate) total_dataset_hits: u64,
    pub(crate) datasets: Vec<DatasetHitData>,
}

impl DatasetSearchResultsData {
    /// Builds the payload from library results, resolving every evidence
    /// episode's asset paths against `assets_dir` (direct mode, which searches
    /// exactly one dataset so all evidence shares one assets directory).
    pub(crate) fn from_library_results(
        results: pareto_search::DatasetSearchResults,
        assets_dir: &Path,
    ) -> Self {
        Self {
            query: results.query,
            total_dataset_hits: results.total_dataset_hits as u64,
            datasets: results
                .datasets
                .into_iter()
                .map(|dataset_hit| DatasetHitData {
                    dataset: dataset_hit.dataset,
                    score: dataset_hit.score,
                    matching_episode_count: dataset_hit.matching_episode_count as u64,
                    episodes: dataset_hit
                        .episodes
                        .into_iter()
                        .map(|episode_hit| {
                            EpisodeHitData::from_library_hit(episode_hit, assets_dir)
                        })
                        .collect(),
                })
                .collect(),
        }
    }
}

/// Payload of `pareto index --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct IndexReportData {
    /// Server registry id; proxy mode only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) dataset_id: Option<String>,
    /// Index directory written; direct mode only (the server owns its dirs).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) index_dir: Option<String>,
    pub(crate) episodes: u32,
    pub(crate) frames_indexed: u64,
    /// Preview clips written; direct mode only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) previews_written: Option<u64>,
    /// Post-publication Rerun recording sidecars written; direct mode only,
    /// and only when the compatibility export flag was enabled (best-effort,
    /// may fall short of `episodes`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) rrd_written: Option<u64>,
    /// Wall-clock build duration; direct mode only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) elapsed_secs: Option<f64>,
}

/// Payload of `pareto backfill <artifact> --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct BackfillData {
    /// Dataset path in direct mode or registry id in proxy mode.
    pub(crate) dataset: String,
    /// Durable server job id; absent when the operation ran directly.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) job_id: Option<String>,
    /// Artifact-specific typed outcome from the shared executor.
    pub(crate) result: pareto_index::BackfillOutcome,
}

/// One elaboration's result within a `pareto backfill all` batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct BackfillBatchElaboration {
    /// Canonical elaboration name (`snake_case`).
    pub(crate) elaboration: String,
    /// Durable server job id; present in proxy mode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) job_id: Option<String>,
    /// Artifact-specific typed outcome from the shared executor.
    pub(crate) result: pareto_index::BackfillOutcome,
}

/// Payload of `pareto backfill all --json`: every canonical elaboration's
/// outcome, in registry priority order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct BackfillBatchData {
    /// Dataset path in direct mode or registry id in proxy mode.
    pub(crate) dataset: String,
    /// One entry per canonical elaboration, in priority order.
    pub(crate) elaborations: Vec<BackfillBatchElaboration>,
}

/// Payload of `pareto export --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ExportReportData {
    pub(crate) episodes_written: u32,
    pub(crate) frames_written: u64,
    pub(crate) dest_path: String,
    /// Server export-job id; proxy mode only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) export_id: Option<String>,
}

/// Payload of `pareto rerun --json`.
///
/// The recording is a PRECOMPUTED ingest sidecar in both modes (read from the
/// index directory directly, or downloaded from the server), so the payload is
/// just the fetch outcome; the recording's contents (cameras, dims) are
/// whatever ingest produced.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct RerunExportData {
    pub(crate) dataset: String,
    pub(crate) episode_index: u32,
    pub(crate) out_path: String,
    pub(crate) bytes_written: u64,
}

/// One annotation; payload of `pareto annotate --json` and row of
/// `pareto annotations --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AnnotationData {
    pub(crate) id: String,
    pub(crate) created_unix_secs: u64,
    pub(crate) actor: String,
    /// Namespaced key (`namespace/key`); kept a plain string here because
    /// proxy responses are trusted to have been validated server-side.
    pub(crate) key: String,
    /// JSON scalar (string | number | bool).
    pub(crate) value: serde_json::Value,
    pub(crate) episode_index: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) note: Option<String>,
}

impl From<pareto_index::Annotation> for AnnotationData {
    fn from(annotation: pareto_index::Annotation) -> Self {
        Self {
            id: annotation.id,
            created_unix_secs: annotation.created_unix_secs,
            actor: annotation.actor,
            key: annotation.key.as_str().to_owned(),
            value: annotation.value,
            episode_index: annotation.episode_index,
            note: annotation.note,
        }
    }
}

/// Payload of `pareto annotations --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AnnotationsData {
    pub(crate) annotations: Vec<AnnotationData>,
}

/// Success-side outcome of `pareto annotation-rm` (mirrors
/// `pareto_index::AnnotationRemoval`): removing an id that does not exist is
/// a reportable outcome, not an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AnnotationRemovalOutcome {
    /// Tolerate the library's `PascalCase` default serialization too.
    #[serde(alias = "Removed")]
    Removed,
    #[serde(alias = "NotFound")]
    NotFound,
}

impl From<pareto_index::AnnotationRemoval> for AnnotationRemovalOutcome {
    fn from(removal: pareto_index::AnnotationRemoval) -> Self {
        match removal {
            pareto_index::AnnotationRemoval::Removed => Self::Removed,
            pareto_index::AnnotationRemoval::NotFound => Self::NotFound,
        }
    }
}

/// Payload of `pareto annotation-rm --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AnnotationRemovalData {
    pub(crate) id: String,
    pub(crate) outcome: AnnotationRemovalOutcome,
}

/// One neighbor episode (mirrors `pareto_analytics::EpisodeNeighbor`; the
/// mirror exists so proxy responses deserialize into the same shape).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct EpisodeNeighborData {
    pub(crate) episode_index: u32,
    /// Matched row's camera key, or `*` for the all-cameras pooled row.
    pub(crate) camera: String,
    /// Cosine similarity in `[-1, 1]`.
    pub(crate) score: f32,
}

impl From<pareto_analytics::EpisodeNeighbor> for EpisodeNeighborData {
    fn from(neighbor: pareto_analytics::EpisodeNeighbor) -> Self {
        Self {
            episode_index: neighbor.episode_index,
            camera: neighbor.camera,
            score: neighbor.score,
        }
    }
}

/// Payload of `pareto similar --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SimilarEpisodesData {
    pub(crate) dataset: String,
    pub(crate) episode_index: u32,
    pub(crate) camera: Option<String>,
    pub(crate) against: Option<String>,
    pub(crate) neighbors: Vec<EpisodeNeighborData>,
}

/// One duplicate group (mirrors `pareto_analytics::DuplicateGroup`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct DuplicateGroupData {
    pub(crate) episode_indices: Vec<u32>,
    pub(crate) mean_pairwise_similarity: f32,
}

impl From<pareto_analytics::DuplicateGroup> for DuplicateGroupData {
    fn from(group: pareto_analytics::DuplicateGroup) -> Self {
        Self {
            episode_indices: group.episode_indices.into_vec(),
            mean_pairwise_similarity: group.mean_pairwise_similarity,
        }
    }
}

/// Payload of `pareto dupes --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct DuplicateGroupsData {
    pub(crate) dataset: String,
    pub(crate) threshold: f64,
    pub(crate) groups: Vec<DuplicateGroupData>,
}

/// One `(episode, score)` pair of a coverage list, as a self-describing
/// object (matching the server wire shape) rather than a positional tuple.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct EpisodeScoreData {
    pub(crate) episode_index: u32,
    pub(crate) score: f32,
}

/// Coverage of one probe (mirrors `pareto_analytics::ProbeCoverage`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ProbeCoverageEntryData {
    pub(crate) probe: String,
    pub(crate) episodes_covered: usize,
    pub(crate) coverage_ratio: f32,
    pub(crate) mean_top_score: f32,
    /// Best-scoring episodes, best first.
    pub(crate) top_episodes: Vec<EpisodeScoreData>,
    /// WORST-scoring episodes, worst first — the gap signal.
    pub(crate) thinnest_episodes: Vec<EpisodeScoreData>,
}

impl From<pareto_analytics::ProbeCoverage> for ProbeCoverageEntryData {
    fn from(coverage: pareto_analytics::ProbeCoverage) -> Self {
        let into_episode_scores = |pairs: Vec<(u32, f32)>| {
            pairs
                .into_iter()
                .map(|(episode_index, score)| EpisodeScoreData {
                    episode_index,
                    score,
                })
                .collect()
        };
        Self {
            probe: coverage.probe,
            episodes_covered: coverage.episodes_covered,
            coverage_ratio: coverage.coverage_ratio,
            mean_top_score: coverage.mean_top_score,
            top_episodes: into_episode_scores(coverage.top_episodes),
            thinnest_episodes: into_episode_scores(coverage.thinnest_episodes),
        }
    }
}

/// Payload of `pareto coverage --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ProbeCoverageData {
    pub(crate) dataset: String,
    pub(crate) relative_threshold: f64,
    pub(crate) probes: Vec<ProbeCoverageEntryData>,
}

/// One least-consistent episode (mirrors `pareto_analytics::EpisodeConsistency`
/// plus proxy-only preview URLs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct EpisodeConsistencyData {
    pub(crate) episode_index: u32,
    /// `1 - cosine(episode pooled vector, dataset centroid)`; higher = more
    /// visually off.
    pub(crate) visual_deviation: f32,
    /// Which action metrics were IQR outliers for this episode.
    pub(crate) trajectory_flags: Vec<pareto_analytics::ConsistencyMetric>,
    /// Which START/END agreement signals were outliers (subset of `start_pose`,
    /// `end_pose`, `visual_start`, `visual_end`).
    pub(crate) endpoint_flags: Vec<pareto_analytics::ConsistencyMetric>,
    /// Blend used for ranking (higher = more inconsistent).
    pub(crate) combined_outlier_score: f32,
    /// Camera key -> server preview URL; proxy mode only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) preview_urls: Option<BTreeMap<String, String>>,
}

impl From<pareto_analytics::EpisodeConsistency> for EpisodeConsistencyData {
    fn from(episode: pareto_analytics::EpisodeConsistency) -> Self {
        Self {
            episode_index: episode.episode_index,
            visual_deviation: episode.visual_deviation,
            trajectory_flags: episode.trajectory_flags,
            endpoint_flags: episode.endpoint_flags,
            combined_outlier_score: episode.combined_outlier_score,
            preview_urls: None,
        }
    }
}

/// Payload of `pareto consistency --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ConsistencyReportData {
    pub(crate) dataset: String,
    pub(crate) outlier_limit: usize,
    pub(crate) iqr_k: f64,
    pub(crate) episode_count: usize,
    pub(crate) visual_consistency: f32,
    pub(crate) trajectory_consistency: f32,
    pub(crate) endpoint_consistency: f32,
    pub(crate) overall_consistency: f32,
    pub(crate) trajectory_available: bool,
    pub(crate) endpoint_available: bool,
    /// Ranked most-inconsistent first.
    pub(crate) least_consistent: Vec<EpisodeConsistencyData>,
}

impl ConsistencyReportData {
    /// Builds the payload from a library report (direct mode), echoing the CLI
    /// parameters and dropping the proxy-only preview URLs.
    pub(crate) fn from_report(
        report: pareto_analytics::ConsistencyReport,
        dataset: String,
        outlier_limit: usize,
        iqr_k: f64,
    ) -> Self {
        Self {
            dataset,
            outlier_limit,
            iqr_k,
            episode_count: report.episode_count,
            visual_consistency: report.visual_consistency,
            trajectory_consistency: report.trajectory_consistency,
            endpoint_consistency: report.endpoint_consistency,
            overall_consistency: report.overall_consistency,
            trajectory_available: report.trajectory_available,
            endpoint_available: report.endpoint_available,
            least_consistent: report
                .least_consistent
                .into_iter()
                .map(EpisodeConsistencyData::from)
                .collect(),
        }
    }
}

/// One triaged rollout episode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TriageEpisodeData {
    pub(crate) episode_index: u32,
    /// Best training-match cosine; `None` when the training set returned no
    /// neighbors at all.
    pub(crate) best_score: Option<f32>,
    /// `best_score >= threshold`.
    pub(crate) covered: bool,
    /// Nearest training episodes, best first.
    pub(crate) neighbors: Vec<EpisodeNeighborData>,
}

/// One uncovered rollout episode (gap-report row).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TriageUncoveredData {
    pub(crate) episode_index: u32,
    pub(crate) best_score: Option<f32>,
}

/// Payload of `pareto triage --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TriageReportData {
    pub(crate) rollouts: String,
    pub(crate) training: String,
    pub(crate) threshold: f64,
    pub(crate) limit_neighbors: usize,
    /// Every triaged rollout episode, ascending episode index.
    pub(crate) episodes: Vec<TriageEpisodeData>,
    /// Episodes whose best match fell below the threshold, WORST first.
    pub(crate) uncovered: Vec<TriageUncoveredData>,
    /// Requested episodes absent from the rollout index (tolerated, listed).
    pub(crate) skipped_episodes: Vec<u32>,
}

/// Builds the triage report from per-episode neighbor lookups. Pure so the
/// threshold edge cases are unit-testable; episode order in the report is
/// ascending, the uncovered list is worst-first (`None` scores first).
pub(crate) fn build_triage_report(
    rollouts: String,
    training: String,
    threshold: f64,
    limit_neighbors: usize,
    mut neighbors_by_episode: Vec<(u32, Vec<EpisodeNeighborData>)>,
    mut skipped_episodes: Vec<u32>,
) -> TriageReportData {
    neighbors_by_episode.sort_by_key(|(episode_index, _)| *episode_index);
    skipped_episodes.sort_unstable();

    let episodes: Vec<TriageEpisodeData> = neighbors_by_episode
        .into_iter()
        .map(|(episode_index, neighbors)| {
            let best_score = neighbors.first().map(|neighbor| neighbor.score);
            // The comparison happens in f64 so the CLI-facing threshold is
            // applied exactly as given; `>=` makes "exactly at threshold"
            // covered.
            let covered = best_score.is_some_and(|score| f64::from(score) >= threshold);
            TriageEpisodeData {
                episode_index,
                best_score,
                covered,
                neighbors,
            }
        })
        .collect();

    let mut uncovered: Vec<TriageUncoveredData> = episodes
        .iter()
        .filter(|episode| !episode.covered)
        .map(|episode| TriageUncoveredData {
            episode_index: episode.episode_index,
            best_score: episode.best_score,
        })
        .collect();
    // Worst first: episodes with no match at all lead, then ascending score.
    uncovered.sort_by(|left, right| match (left.best_score, right.best_score) {
        (None, None) => left.episode_index.cmp(&right.episode_index),
        (None, Some(_)) => std::cmp::Ordering::Less,
        (Some(_), None) => std::cmp::Ordering::Greater,
        (Some(left_score), Some(right_score)) => left_score
            .total_cmp(&right_score)
            .then(left.episode_index.cmp(&right.episode_index)),
    });

    TriageReportData {
        rollouts,
        training,
        threshold,
        limit_neighbors,
        episodes,
        uncovered,
        skipped_episodes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn neighbor(episode_index: u32, score: f32) -> EpisodeNeighborData {
        EpisodeNeighborData {
            episode_index,
            camera: "*".to_owned(),
            score,
        }
    }

    #[test]
    fn envelope_has_exactly_the_documented_three_fields() {
        let rendered = envelope_json(
            EnvelopeKind::AnnotationRemoval,
            &AnnotationRemovalData {
                id: "annotation-123".to_owned(),
                outcome: AnnotationRemovalOutcome::Removed,
            },
        )
        .expect("payload serializes");
        let parsed: serde_json::Value = serde_json::from_str(&rendered).expect("valid JSON");
        let envelope_object = parsed.as_object().expect("envelope is an object");
        assert_eq!(envelope_object.len(), 3);
        assert_eq!(parsed["schema_version"], serde_json::json!(2));
        assert_eq!(parsed["kind"], serde_json::json!("annotation_removal"));
        assert_eq!(
            parsed["data"],
            serde_json::json!({ "id": "annotation-123", "outcome": "removed" })
        );
    }

    #[test]
    fn every_kind_serializes_snake_case() {
        let kinds_and_names = [
            (
                EnvelopeKind::MaterializationSummary,
                "materialization_summary",
            ),
            (EnvelopeKind::Capabilities, "capabilities"),
            (EnvelopeKind::Datasets, "datasets"),
            (EnvelopeKind::SearchResults, "search_results"),
            (EnvelopeKind::DatasetSearchResults, "dataset_search_results"),
            (EnvelopeKind::IndexReport, "index_report"),
            (EnvelopeKind::Backfill, "backfill"),
            (EnvelopeKind::BackfillBatch, "backfill_batch"),
            (EnvelopeKind::ExportReport, "export_report"),
            (EnvelopeKind::RerunExport, "rerun_export"),
            (EnvelopeKind::Annotation, "annotation"),
            (EnvelopeKind::Annotations, "annotations"),
            (EnvelopeKind::AnnotationRemoval, "annotation_removal"),
            (EnvelopeKind::SimilarEpisodes, "similar_episodes"),
            (EnvelopeKind::DuplicateGroups, "duplicate_groups"),
            (EnvelopeKind::ProbeCoverage, "probe_coverage"),
            (EnvelopeKind::ConsistencyReport, "consistency_report"),
            (EnvelopeKind::TriageReport, "triage_report"),
            (EnvelopeKind::FleetStatus, "fleet_status"),
            (EnvelopeKind::FleetScale, "fleet_scale"),
            (EnvelopeKind::FleetRotate, "fleet_rotate"),
        ];
        for (kind, expected_name) in kinds_and_names {
            assert_eq!(kind.as_snake_case(), expected_name);
        }
    }

    #[test]
    fn direct_mode_search_payload_carries_absolute_thumb_paths_and_no_urls() {
        let results = pareto_search::SearchResults {
            query: "a cat".to_owned(),
            total_frame_hits: 1,
            episodes: vec![pareto_search::EpisodeHit {
                dataset: "ds-a".to_owned(),
                episode_index: 3,
                score: 0.5,
                tasks: vec!["pick".to_owned()],
                length_frames: 240,
                duration_secs: 8.0,
                cameras: vec!["observation.images.up".to_owned()],
                frames: vec![pareto_search::FrameHit {
                    frame_id: "ep00003-observation-images-up-00000".to_owned(),
                    episode_index: 3,
                    camera: "observation.images.up".to_owned(),
                    t_sec: 0.0,
                    frame_index: 0,
                    score: 0.5,
                    thumb_rel_path: "thumbs/x.jpg".to_owned(),
                }],
                preview_rel_paths: std::collections::BTreeMap::from([(
                    "observation.images.up".to_owned(),
                    "previews/x.mp4".to_owned(),
                )]),
            }],
        };
        let data = SearchResultsData::from_library_results(results, Path::new("/idx/assets"));
        assert_eq!(
            data.episodes[0].dataset, "ds-a",
            "the library hit's dataset must carry through to the payload"
        );
        let frame = &data.episodes[0].frames[0];
        assert_eq!(frame.thumb_path, "/idx/assets/thumbs/x.jpg");
        assert!(frame.thumb_url.is_none());
        let preview_paths = data.episodes[0]
            .preview_paths
            .as_ref()
            .expect("direct mode sets preview paths");
        assert_eq!(
            preview_paths["observation.images.up"],
            "/idx/assets/previews/x.mp4"
        );
        assert!(data.episodes[0].preview_urls.is_none());
        // Proxy-only extras must vanish from the serialized form, keeping the
        // direct-mode envelope free of nulls.
        let serialized = serde_json::to_value(&data).expect("serializes");
        assert!(
            serialized["episodes"][0]["frames"][0]
                .get("thumb_url")
                .is_none()
        );
        assert!(serialized["episodes"][0].get("preview_urls").is_none());
    }

    #[test]
    fn dataset_search_envelope_has_the_documented_shape() {
        let results = pareto_search::DatasetSearchResults {
            query: "pick tasks".to_owned(),
            total_dataset_hits: 2,
            datasets: vec![pareto_search::DatasetHit {
                dataset: "ds-a".to_owned(),
                score: 0.81,
                matching_episode_count: 4,
                episodes: vec![pareto_search::EpisodeHit {
                    dataset: "ds-a".to_owned(),
                    episode_index: 0,
                    score: 0.9,
                    tasks: vec!["pick".to_owned()],
                    length_frames: 240,
                    duration_secs: 8.0,
                    cameras: vec!["observation.images.up".to_owned()],
                    frames: vec![pareto_search::FrameHit {
                        frame_id: "ep00000-observation-images-up-00000".to_owned(),
                        episode_index: 0,
                        camera: "observation.images.up".to_owned(),
                        t_sec: 0.0,
                        frame_index: 0,
                        score: 0.9,
                        thumb_rel_path: "thumbs/x.jpg".to_owned(),
                    }],
                    preview_rel_paths: std::collections::BTreeMap::new(),
                }],
            }],
        };
        let data =
            DatasetSearchResultsData::from_library_results(results, Path::new("/idx/assets"));
        assert_eq!(data.total_dataset_hits, 2);
        assert_eq!(data.datasets[0].dataset, "ds-a");
        assert_eq!(data.datasets[0].matching_episode_count, 4);
        assert_eq!(data.datasets[0].episodes[0].episode_index, 0);
        assert_eq!(
            data.datasets[0].episodes[0].frames[0].thumb_path,
            "/idx/assets/thumbs/x.jpg"
        );

        let rendered =
            envelope_json(EnvelopeKind::DatasetSearchResults, &data).expect("payload serializes");
        let parsed: serde_json::Value = serde_json::from_str(&rendered).expect("valid JSON");
        assert_eq!(parsed["kind"], serde_json::json!("dataset_search_results"));
        assert_eq!(parsed["data"]["datasets"][0]["dataset"], "ds-a");
        assert_eq!(parsed["data"]["datasets"][0]["matching_episode_count"], 4);
    }

    #[test]
    fn triage_report_covers_exactly_at_the_threshold() {
        let report = build_triage_report(
            "/r".to_owned(),
            "/t".to_owned(),
            0.5,
            3,
            vec![
                (0, vec![neighbor(10, 0.5)]),                    // exactly at: covered
                (1, vec![neighbor(11, 0.499_999_94)]),           // just below: uncovered
                (2, vec![neighbor(12, 0.9), neighbor(13, 0.1)]), // best first
            ],
            Vec::new(),
        );
        assert!(report.episodes[0].covered, "score == threshold is covered");
        assert!(!report.episodes[1].covered);
        assert!(report.episodes[2].covered);
        assert_eq!(report.uncovered.len(), 1);
        assert_eq!(report.uncovered[0].episode_index, 1);
    }

    #[test]
    fn triage_uncovered_list_is_sorted_worst_first_with_no_match_leading() {
        let report = build_triage_report(
            "/r".to_owned(),
            "/t".to_owned(),
            0.9,
            3,
            vec![
                (0, vec![neighbor(10, 0.8)]),
                (1, Vec::new()), // no neighbors at all: worst possible
                (2, vec![neighbor(11, 0.2)]),
                (3, vec![neighbor(12, 0.95)]), // covered, not listed
            ],
            vec![7],
        );
        let uncovered_episodes: Vec<u32> = report
            .uncovered
            .iter()
            .map(|entry| entry.episode_index)
            .collect();
        assert_eq!(uncovered_episodes, vec![1, 2, 0]);
        assert_eq!(report.uncovered[0].best_score, None);
        assert_eq!(report.skipped_episodes, vec![7]);
        assert!(!report.episodes[1].covered, "no neighbors is never covered");
    }
}

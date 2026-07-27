//! Dataset consistency: how alike a dataset's episodes are across two axes —
//! VISUAL (pooled-embedding spread around the dataset centroid) and TRAJECTORY
//! (per-episode action-metric spread) — plus the least-consistent (outlier)
//! episodes.
//!
//! The visual axis reads the materialized pooled episode vectors (like every
//! other analytics verb). The trajectory axis reads each episode's per-frame
//! `action` (or `observation.state`) vectors straight from the dataset's data
//! parquet and derives a few motion metrics; episodes whose metrics fall
//! outside the dataset's IQR fences are flagged. A dataset with neither feature
//! — or with too few episodes carrying actual trajectory metrics to run the
//! IQR test — reports `trajectory_available = false` and falls back to the
//! visual axis alone.

use std::collections::BTreeMap;
use std::path::PathBuf;

use arrow_array::Array;
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use pareto_consistency_analysis::{
    MOTIONLESS_STEP_EPSILON, measure_episode_trajectory, vector_difference_l2_norm,
    vector_second_difference_l2_norm,
};
use pareto_index::{EpisodeSeries, OpenedIndex, unit_cosine};
use pareto_lerobot::{Dataset, LerobotError, frame_count_duration_secs};

use crate::episode_selection::EpisodeSelection;
use crate::error::AnalyticsError;
use crate::pooled::{
    PooledEpisodeVector, decode_vector_row, load_pooled_episode_vectors, renormalized_mean,
    require_f32_column, require_int64_column, require_string_column, require_vector_column,
};
use crate::variance_heatmap::{
    ActionVarianceHeatmap, HEATMAP_MAX_ACTION_DIMS, HEATMAP_TIMESTEPS, action_variance_heatmap,
    resample_to_normalized_time,
};

/// The per-frame vector columns the trajectory axis can read, in preference
/// order: `action` describes the commanded motion directly, so it is the first
/// choice; `observation.state` is the fallback when a dataset omits `action`.
const ACTION_FEATURE: &str = "action";
const STATE_FEATURE: &str = "observation.state";

/// A consistency signal that can flag an episode. The finite domain is shared
/// by report scoring and per-episode localization, so adding a metric requires
/// exhaustive compiler-checked handling rather than synchronized strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConsistencyMetric {
    Duration,
    Jerk,
    PeakVelocity,
    MotionlessFraction,
    FinalPose,
    StartPose,
    EndPose,
    VisualStart,
    VisualEnd,
}

impl ConsistencyMetric {
    const TRAJECTORY_COUNT: usize = 5;
    const ENDPOINT_COUNT: usize = 4;

    const fn is_endpoint(self) -> bool {
        matches!(
            self,
            Self::StartPose | Self::EndPose | Self::VisualStart | Self::VisualEnd
        )
    }
}

impl std::fmt::Display for ConsistencyMetric {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let metric_name = match self {
            Self::Duration => "duration",
            Self::Jerk => "jerk",
            Self::PeakVelocity => "peak_velocity",
            Self::MotionlessFraction => "motionless_fraction",
            Self::FinalPose => "final_pose",
            Self::StartPose => "start_pose",
            Self::EndPose => "end_pose",
            Self::VisualStart => "visual_start",
            Self::VisualEnd => "visual_end",
        };
        formatter.write_str(metric_name)
    }
}

impl std::str::FromStr for ConsistencyMetric {
    type Err = AnalyticsError;

    fn from_str(metric_name: &str) -> Result<Self, Self::Err> {
        match metric_name {
            "duration" => Ok(Self::Duration),
            "jerk" => Ok(Self::Jerk),
            "peak_velocity" => Ok(Self::PeakVelocity),
            "motionless_fraction" => Ok(Self::MotionlessFraction),
            "final_pose" => Ok(Self::FinalPose),
            "start_pose" => Ok(Self::StartPose),
            "end_pose" => Ok(Self::EndPose),
            "visual_start" => Ok(Self::VisualStart),
            "visual_end" => Ok(Self::VisualEnd),
            _ => Err(AnalyticsError::InvalidArgument {
                detail: format!("unknown consistency metric {metric_name:?}"),
            }),
        }
    }
}

/// Half-width (seconds) of the start/end window a flagged endpoint signal
/// localizes to: a start flag highlights the first `~0.5s` of the timeline and
/// an end flag the last `~0.5s` (see [`append_endpoint_segments`]).
const ENDPOINT_SEGMENT_SEC: f32 = 0.5;

/// Localization tuning for [`episode_consistency_detail`]. A contiguous
/// low-motion span shorter than this (seconds) is too brief to be worth
/// highlighting.
const MIN_MOTIONLESS_SPAN_SEC: f32 = 0.4;
/// A per-step jerk above `mean + JERK_SPIKE_SIGMA * std` (over the episode's own
/// jerk distribution) is a spike worth localizing.
const JERK_SPIKE_SIGMA: f64 = 2.0;
/// Half-width (seconds) of the window centered on the peak-velocity step.
const PEAK_VELOCITY_WINDOW_SEC: f32 = 0.5;
/// The peak velocity is only surfaced when it exceeds this multiple of the
/// episode's mean velocity (otherwise the motion is roughly uniform).
const PEAK_VELOCITY_FLAG_FACTOR: f64 = 3.0;
/// Length (seconds) of the end-of-episode window inspected for an unsettled
/// final pose.
const FINAL_POSE_WINDOW_SEC: f32 = 0.5;
/// The final pose is flagged as unsettled when the mean velocity over the final
/// window exceeds this multiple of the episode's overall mean velocity (the arm
/// was still moving when the episode ended).
const FINAL_POSE_UNSETTLED_FACTOR: f64 = 2.0;

/// Fewest episodes needed before IQR fences are computed for a metric. Below
/// this, quartiles are too unstable to call anything an outlier, so no
/// trajectory flags are raised. Also the fewest episodes with actual measured
/// trajectory metrics before the trajectory axis is reported AVAILABLE at all
/// (below it, the axis would report a misleading `1.0`).
const MIN_EPISODES_FOR_IQR: usize = 4;

/// Inclusive `outlier_limit` range accepted by [`dataset_consistency`]. The
/// single source of truth for the bound: the HTTP handler mirrors it, but the
/// core owns it so a direct CLI call rejects the same values a `--server` call
/// does.
const MIN_OUTLIER_LIMIT: usize = 1;
const MAX_OUTLIER_LIMIT: usize = 200;

/// `least_consistent` omits an episode whose `combined_outlier_score` is at or
/// below this: a perfectly consistent dataset scores every episode `0.0` here,
/// so the list comes back empty (and the UI's "no outliers" state is
/// reachable) rather than listing non-outliers.
const LEAST_CONSISTENT_SCORE_EPSILON: f32 = 1e-6;

/// A pooled vector within this cosine distance of the centroid is on
/// distribution: `least_consistent` keeps an episode below the score epsilon
/// only if its visual deviation clears this floor (or it carries a trajectory
/// flag), so trivial deviations never surface as outliers.
const VISUAL_OUTLIER_DEVIATION_FLOOR: f32 = 1e-3;

/// Minimum spread, as a fraction of a metric's magnitude, below which the
/// metric is treated as effectively constant and left UNFLAGGED. Without this
/// floor a near-constant metric (e.g. `duration` when every episode shares a
/// frame count) collapses the IQR fence to a point and flags trivial
/// floating-point jitter as outliers, spuriously depressing
/// `trajectory_consistency`. Measured on the full RANGE (max - min), not the
/// IQR, so a constant bulk WITH a genuine far outlier (IQR ~0 but range large)
/// still flags that outlier.
const MIN_METRIC_SPREAD_RELATIVE: f32 = 1e-3;

/// Tuning for [`dataset_consistency`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConsistencyParams {
    /// How many least-consistent episodes to return, ranked most-inconsistent
    /// first.
    pub outlier_limit: usize,
    /// IQR multiplier `k` for the trajectory-metric fences
    /// `[Q1 - k*IQR, Q3 + k*IQR]` (Tukey's rule uses `1.5`).
    pub iqr_k: f32,
}

impl Default for ConsistencyParams {
    fn default() -> Self {
        Self {
            outlier_limit: 20,
            iqr_k: 1.5,
        }
    }
}

/// One episode's consistency evidence within a [`ConsistencyReport`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EpisodeConsistency {
    pub episode_index: u32,
    /// `1 - cosine(episode pooled vector, dataset centroid)`; higher means the
    /// episode looks less like the dataset as a whole.
    pub visual_deviation: f32,
    /// Which action metrics were IQR outliers for this episode (a subset of
    /// `duration`, `jerk`, `peak_velocity`, `motionless_fraction`,
    /// `final_pose`); empty when trajectory data is unavailable or the episode
    /// is within every fence.
    pub trajectory_flags: Vec<ConsistencyMetric>,
    /// Which START/END agreement signals were outliers for this episode (a
    /// subset of `start_pose`, `end_pose`, `visual_start`, `visual_end`) — the
    /// episode's first/last joint pose or camera view disagrees with the dataset
    /// norm. Empty when the endpoint axis is unavailable or the episode agrees.
    pub endpoint_flags: Vec<ConsistencyMetric>,
    /// Blend used for ranking: the mean of the available axes'
    /// contributions — `normalized_visual_deviation`,
    /// `trajectory_flag_count / metric_count` (when trajectory data is
    /// available), and `endpoint_flag_count / endpoint_flag_count` (when the
    /// endpoint axis is available).
    pub combined_outlier_score: f32,
}

/// One episode's VISUAL endpoint deviation: how far its pooled first / last
/// sampled frame looks from the dataset's centroid-of-firsts / centroid-of-
/// lasts (`1 - cosine`, the visual-axis convention). Reported for EVERY episode
/// that has sampled frames (not just outliers), so the endpoint contact sheet
/// can rank all episodes by how unusual their start/end frame is. Derived from
/// the frames table alone, so it is available on an index-only (dataset-free)
/// deployment.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EpisodeEndpointDeviation {
    pub episode_index: u32,
    /// `1 - cosine(first frame, centroid of firsts)`; higher = the episode's
    /// START frame is more unusual for the dataset.
    pub visual_start_deviation: f32,
    /// `1 - cosine(last frame, centroid of lasts)`; higher = the episode's END
    /// frame is more unusual for the dataset.
    pub visual_end_deviation: f32,
}

impl EpisodeEndpointDeviation {
    /// The scalar the contact sheet ranks by: the larger of the start / end
    /// deviations, so an episode with an unusual start OR end sorts high.
    #[must_use]
    pub fn magnitude(&self) -> f32 {
        self.visual_start_deviation.max(self.visual_end_deviation)
    }
}

/// How consistent a dataset is across its episodes, on the visual and
/// trajectory axes, plus the least-consistent episodes.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ConsistencyReport {
    /// Episodes considered (the index's pooled all-cameras rows).
    pub episode_count: usize,
    /// `0..1`, higher = more consistent: the mean cosine of each episode's
    /// pooled vector to the dataset centroid, clamped to `[0, 1]`.
    pub visual_consistency: f32,
    /// `0..1`, higher = more consistent: `1 - (episodes flagged on any
    /// trajectory metric / episode_count)`. Mirrors `visual_consistency` when
    /// trajectory data is unavailable.
    pub trajectory_consistency: f32,
    /// `0..1`, higher = more consistent: `1 - (episodes whose start OR end
    /// pose / camera view disagrees with the dataset norm / episode_count)`.
    /// Mirrors `visual_consistency` when the endpoint axis is unavailable.
    pub endpoint_consistency: f32,
    /// Mean of the two available axes; equals `visual_consistency` when
    /// trajectory data is unavailable. The endpoint axis is reported on its own
    /// (`endpoint_consistency`) rather than folded in here, so `overall` keeps
    /// its established visual+trajectory meaning.
    pub overall_consistency: f32,
    /// `false` when the dataset declares neither an `action` nor an
    /// `observation.state` feature, OR when fewer than
    /// [`MIN_EPISODES_FOR_IQR`] episodes actually yielded trajectory metrics
    /// (too few to run the IQR test — reporting a `1.0` trajectory axis there
    /// would be misleading, so the report leans on the visual axis alone).
    pub trajectory_available: bool,
    /// `false` when neither endpoint channel could run: no `observation.state`
    /// joint poses AND fewer than [`MIN_EPISODES_FOR_IQR`] episodes carrying
    /// per-frame embeddings to fence start/end agreement over.
    pub endpoint_available: bool,
    /// The genuine outliers, ranked most-inconsistent first, up to
    /// `outlier_limit` episodes. Empty for a perfectly consistent dataset: an
    /// episode is included only if it is flagged on a trajectory or endpoint
    /// signal, its `combined_outlier_score` clears a small epsilon, or its
    /// `visual_deviation` clears a small floor.
    pub least_consistent: Vec<EpisodeConsistency>,
    /// Per-episode VISUAL endpoint deviation for EVERY episode with sampled
    /// frames (aligned to no particular order), so the endpoint contact sheet
    /// can rank all episodes by how unusual their start/end frame is — not just
    /// the `least_consistent` outliers. Empty when the frames table yielded no
    /// endpoint vectors. Defaulted on deserialize so a pre-v4 sidecar still
    /// parses (it just carries no deviations until recomputed).
    #[serde(default)]
    pub endpoint_deviations: Vec<EpisodeEndpointDeviation>,
    /// Per-task-group action variance over normalized time — WHERE, along the
    /// timeline, a task's demonstrations diverge. Computed at ingest from the
    /// raw per-frame trajectories (so `None` on an index-only recompute with no
    /// dataset, or when the dataset declares no action / state feature).
    /// Defaulted on deserialize so a pre-v5 sidecar still parses.
    #[serde(default)]
    pub variance_heatmap: Option<ActionVarianceHeatmap>,
}

/// One time span within an episode where a flagged trajectory metric is
/// anomalous, so the viewer can highlight WHERE the problem is.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ConsistencySegment {
    /// The metric this span localizes (`duration`, `jerk`, `peak_velocity`,
    /// `motionless_fraction`, `final_pose`, or an endpoint signal —
    /// `start_pose`, `end_pose`, `visual_start`, `visual_end`).
    pub metric: ConsistencyMetric,
    /// Episode-relative start of the span (seconds, 0 = episode start).
    pub start_sec: f32,
    /// Episode-relative end of the span (seconds).
    pub end_sec: f32,
    /// Short human-readable description of what makes the span anomalous.
    pub detail: String,
}

/// Per-episode consistency localization: which trajectory metrics are anomalous
/// within THIS episode and WHERE in time, computed from the episode's own
/// downsampled series (or raw per-frame vectors) — no dataset distribution
/// needed, so it works on a dataset-free deployment.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct EpisodeConsistencyDetail {
    pub episode_index: u32,
    /// The metrics that produced at least one localized segment, in first-seen
    /// order (a subset of `motionless_fraction`, `jerk`, `peak_velocity`,
    /// `final_pose`, and the endpoint signals `start_pose`, `visual_start`,
    /// `end_pose`, `visual_end`).
    pub flags: Vec<ConsistencyMetric>,
    /// Every localized anomaly span, grouped by metric in the order
    /// `motionless_fraction`, `jerk`, `peak_velocity`, `final_pose`, then the
    /// endpoint segments (start signals at the head of the timeline, end signals
    /// at the tail).
    pub segments: Vec<ConsistencySegment>,
    /// The episode's total duration in seconds.
    pub duration_secs: f32,
}

/// Rates how consistent `dataset`'s episodes are across the visual and
/// trajectory axes and surfaces the least-consistent episodes.
///
/// VISUAL: the pooled episode vectors are materialized lazily
/// ([`pareto_index::ensure_episode_embeddings`]) and loaded; the dataset
/// centroid is their re-normalized mean, and each episode's visual deviation is
/// `1 - cosine(vector, centroid)`.
///
/// TRAJECTORY: each episode's per-frame `action` vectors (falling back to
/// `observation.state`) are read from the dataset's data parquet and reduced to
/// `duration_secs`, mean jerk, peak velocity, motionless fraction, and final
/// pose. Episodes outside the dataset's `[Q1 - k*IQR, Q3 + k*IQR]` fence on any
/// scalar metric — or whose final-pose distance from the mean final pose is an
/// IQR outlier — are flagged. `dataset` is OPTIONAL: passing `None` (a
/// deployment that hosts only the index, not the raw dataset files) — like a
/// dataset with neither feature, or fewer than [`MIN_EPISODES_FOR_IQR`]
/// episodes carrying actual trajectory metrics — skips this axis gracefully
/// (`trajectory_available = false`) and leans on the visual axis alone.
///
/// The parquet reads and metric math run on a blocking worker (like the other
/// compute-heavy verbs).
///
/// # Errors
///
/// Returns [`AnalyticsError::InvalidArgument`] when `iqr_k` is not a finite
/// positive value or `outlier_limit` is outside `1..=200`,
/// [`AnalyticsError::EpisodeEmbeddingsUnavailable`] when the index holds no
/// pooled vectors, and [`AnalyticsError::Internal`] on index, parquet,
/// decoding, or background-task failures.
pub async fn dataset_consistency(
    index: &OpenedIndex,
    dataset: Option<&Dataset>,
    params: &ConsistencyParams,
) -> Result<ConsistencyReport, AnalyticsError> {
    dataset_consistency_in_selection(index, dataset, params, &EpisodeSelection::All).await
}

/// Rates consistency after restricting the population to `selection`.
///
/// Unlike [`dataset_consistency_cached`], this never reads or writes the
/// whole-dataset sidecar: task-scoped scores depend on a request-specific
/// population and must be recomputed against that population's centroids and
/// IQR fences.
///
/// # Errors
///
/// Returns the same validation, index, dataset, and background-computation
/// errors as [`dataset_consistency`].
pub async fn dataset_consistency_in_selection(
    index: &OpenedIndex,
    dataset: Option<&Dataset>,
    params: &ConsistencyParams,
    selection: &EpisodeSelection,
) -> Result<ConsistencyReport, AnalyticsError> {
    if !params.iqr_k.is_finite() || params.iqr_k <= 0.0 {
        return Err(AnalyticsError::InvalidArgument {
            detail: format!(
                "iqr_k must be a finite positive value, got {iqr_k}",
                iqr_k = params.iqr_k
            ),
        });
    }
    if !(MIN_OUTLIER_LIMIT..=MAX_OUTLIER_LIMIT).contains(&params.outlier_limit) {
        return Err(AnalyticsError::InvalidArgument {
            detail: format!(
                "outlier_limit must be between {MIN_OUTLIER_LIMIT} and {MAX_OUTLIER_LIMIT}, got {}",
                params.outlier_limit
            ),
        });
    }

    let mut pooled_vectors = load_pooled_episode_vectors(index).await?;
    pooled_vectors.retain(|pooled| selection.includes(pooled.episode_index));
    let embedding_dimension = index.manifest().embedding_dimension;
    // VISUAL endpoint channel: the pooled first/last SAMPLED frame embedding per
    // episode, read from the frames table (an index-only read, so it works on a
    // stateless pod even when the raw dataset is unavailable). Done here on the
    // async runtime; the owned result crosses into `spawn_blocking` below.
    let mut visual_endpoints = load_episode_visual_endpoints(index, embedding_dimension).await?;
    visual_endpoints.retain(|episode_index, _endpoints| selection.includes(*episode_index));
    // Resolve the trajectory read PLAN while `&Dataset` is still in hand: the
    // per-frame column, the fps, and the pooled episodes grouped by their
    // data-parquet path (a v3 file packs MANY episodes, so grouping lets each
    // file be scanned exactly once). `&Dataset` is neither `'static` nor `Send`,
    // so only these OWNED inputs — not the dataset — cross into `spawn_blocking`
    // below, where the BLOCKING parquet reads and the CPU-heavy report assembly
    // both run off the async worker. A `None` dataset (index-only deployment)
    // yields no plan, so the trajectory axis reports as unavailable.
    let trajectory_read_plan = match dataset {
        Some(dataset) => plan_trajectory_read(dataset, &pooled_vectors).await?,
        None => None,
    };
    // Each pooled episode's task-group key (its tasks joined with `'\n'`, the
    // sampling/frames-table convention), read from the denormalized episode
    // metadata so the heatmap can group by task without the raw dataset. Owned,
    // so it crosses into `spawn_blocking` with the rest.
    let task_group_keys: BTreeMap<u32, String> = pooled_vectors
        .iter()
        .filter_map(|pooled| {
            index
                .episode_meta(pooled.episode_index)
                .map(|episode_meta| (pooled.episode_index, episode_meta.tasks.join("\n")))
        })
        .collect();
    let params = *params;

    tokio::task::spawn_blocking(move || -> Result<ConsistencyReport, AnalyticsError> {
        let trajectory_metrics = match trajectory_read_plan {
            Some(plan) => Some(execute_trajectory_read(&plan)?),
            None => None,
        };
        let mut report = build_task_scoped_consistency_report(
            &pooled_vectors,
            embedding_dimension,
            trajectory_metrics.as_deref(),
            &visual_endpoints,
            &task_group_keys,
            &params,
        );
        report.variance_heatmap = build_variance_heatmap(
            &pooled_vectors,
            trajectory_metrics.as_deref(),
            &task_group_keys,
        );
        Ok(report)
    })
    .await
    .map_err(AnalyticsError::from_join_error)?
}

/// Assembles the action-variance heatmap from the measured trajectories (aligned
/// to `pooled_vectors`) and each episode's task-group key: pairs every episode
/// that yielded a resampled action series with its task, then computes the
/// per-group, per-normalized-timestep variance. `None` when no trajectories were
/// read (index-only, or no action/state feature).
fn build_variance_heatmap(
    pooled_vectors: &[PooledEpisodeVector],
    trajectory_metrics: Option<&[Option<EpisodeTrajectoryMetrics>]>,
    task_group_keys: &BTreeMap<u32, String>,
) -> Option<ActionVarianceHeatmap> {
    let trajectory_metrics = trajectory_metrics?;
    let episode_series: Vec<(&str, &[Vec<f32>])> = pooled_vectors
        .iter()
        .zip(trajectory_metrics.iter())
        .filter_map(|(pooled, metrics)| {
            let metrics = metrics.as_ref()?;
            if metrics.resampled_action.is_empty() {
                return None;
            }
            let task_key = task_group_keys
                .get(&pooled.episode_index)
                .map_or("", String::as_str);
            Some((task_key, metrics.resampled_action.as_slice()))
        })
        .collect();
    action_variance_heatmap(&episode_series)
}

/// Schema/logic version of the consistency report stored in the
/// `consistency.json` sidecar. BUMP THIS whenever the report's shape or its
/// scoring logic changes, so a sidecar written by an older binary is treated as
/// stale and recomputed rather than served verbatim. Version `3` makes metric
/// values a closed enum shared by scoring and localization; version `4` adds
/// the per-episode `endpoint_deviations` for the endpoint contact sheet;
/// version `5` adds the per-task-group `variance_heatmap`; version `6` scores
/// every axis TASK-SCOPED (each episode is measured against other episodes of
/// the same task, not the whole dataset), so a multi-task dataset no longer
/// flags a smaller task's episodes as outliers merely for being a different task.
const CONSISTENCY_REPORT_VERSION: u32 = 6;

/// The `consistency.json` index sidecar: a [`ConsistencyReport`] plus the
/// markers it was computed against, so a stale cache (dataset/index rebuilt, or
/// a binary that changed the report schema/logic) is detectable and a request
/// with different params is not served the wrong list.
#[derive(serde::Serialize, serde::Deserialize)]
struct CachedConsistencyReport {
    /// The index build timestamp the report was computed against; a rebuild
    /// bumps it, marking the cache stale.
    index_created_at_unix_secs: u64,
    /// The embedding model the index was built with; a re-embed under a new
    /// model marks the cache stale.
    embedding_model_id: String,
    /// The [`CONSISTENCY_REPORT_VERSION`] of the binary that wrote this sidecar.
    /// A sidecar whose version differs from the current const is stale (the
    /// report schema/logic changed), even when the index markers still match.
    /// Sidecars without a version are invalid and recomputed.
    report_version: u32,
    /// The params the report was computed with (the least-consistent list and
    /// IQR flagging depend on them).
    outlier_limit: usize,
    iqr_k: f32,
    report: ConsistencyReport,
}

impl CachedConsistencyReport {
    /// Whether this cached report is still FRESH for the index: the dataset/
    /// index has not changed (build timestamp and embedding model) AND the
    /// report was written by a binary at the current [`CONSISTENCY_REPORT_VERSION`]
    /// (so a schema/logic change never serves an old sidecar verbatim).
    fn markers_match(&self, manifest: &pareto_index::IndexManifest) -> bool {
        self.index_created_at_unix_secs == manifest.created_at_unix_secs
            && self.embedding_model_id == manifest.embedding_model_id
            && self.report_version == CONSISTENCY_REPORT_VERSION
    }

    /// Whether this report was computed with `params` (an exact-bits `iqr_k`
    /// compare, so no float slop lets a mismatched list through).
    fn params_match(&self, params: &ConsistencyParams) -> bool {
        self.outlier_limit == params.outlier_limit && self.iqr_k.to_bits() == params.iqr_k.to_bits()
    }
}

/// Rates dataset consistency, preferring the cached `consistency.json` index
/// sidecar when it is FRESH for `params` and only recomputing otherwise — so a
/// stateless `gs://` pod reads a small JSON instead of rescanning every parquet
/// plus the pooled table per request. Consistency scores do not change unless
/// the dataset changes, so the cache is written at ingestion time.
///
/// Staleness is judged against the manifest's build timestamp and embedding
/// model id (both change on a rebuild) plus the request params. When `refresh`
/// is set, or the sidecar is absent or stale, the report is recomputed and the
/// sidecar (best-effort) rewritten. A request whose params merely differ from a
/// fresh sidecar recomputes WITHOUT rewriting, so a one-off custom query never
/// thrashes the build-time cache.
///
/// # Errors
///
/// Propagates the errors of [`dataset_consistency`]; a sidecar read/parse or
/// write failure is downgraded to a warning (the freshly computed report is
/// still returned).
pub async fn dataset_consistency_cached(
    index: &OpenedIndex,
    dataset: Option<&Dataset>,
    params: &ConsistencyParams,
    refresh: bool,
) -> Result<ConsistencyReport, AnalyticsError> {
    if !refresh
        && let Some(cached) = read_cached_consistency(index).await
        && cached.markers_match(index.manifest())
    {
        if cached.params_match(params) {
            return Ok(cached.report);
        }
        // Markers fresh but params differ: recompute for this request
        // without rewriting the build-time sidecar (avoids cache thrash).
        return dataset_consistency(index, dataset, params).await;
    }
    let report = dataset_consistency(index, dataset, params).await?;
    write_cached_consistency(index, params, &report).await;
    Ok(report)
}

/// Precomputes and writes the `consistency.json` sidecar with the DEFAULT params
/// at build/ingestion time, so the serve path reads a cached JSON. Best-effort:
/// a write failure is logged, not returned.
///
/// # Errors
///
/// Propagates the errors of [`dataset_consistency`].
pub async fn refresh_consistency_sidecar(
    index: &OpenedIndex,
    dataset: &Dataset,
) -> Result<(), AnalyticsError> {
    dataset_consistency_cached(index, Some(dataset), &ConsistencyParams::default(), true)
        .await
        .map(|_report| ())
}

/// Reads and parses the cached sidecar, or `None` when absent or unreadable (a
/// corrupt sidecar is logged so it is visibly recomputed).
async fn read_cached_consistency(index: &OpenedIndex) -> Option<CachedConsistencyReport> {
    let bytes = match index.consistency_report_bytes().await {
        Ok(bytes) => bytes?,
        Err(read_error) => {
            tracing::warn!(%read_error, "reading the consistency sidecar failed; recomputing");
            return None;
        }
    };
    match serde_json::from_slice::<CachedConsistencyReport>(&bytes) {
        Ok(cached) => Some(cached),
        Err(parse_error) => {
            tracing::warn!(%parse_error, "the consistency sidecar is unparseable; recomputing");
            None
        }
    }
}

/// Serializes and writes the sidecar (best-effort; a failure is logged, never
/// returned, so a read-only pod still serves the computed report).
async fn write_cached_consistency(
    index: &OpenedIndex,
    params: &ConsistencyParams,
    report: &ConsistencyReport,
) {
    let cached = CachedConsistencyReport {
        index_created_at_unix_secs: index.manifest().created_at_unix_secs,
        embedding_model_id: index.manifest().embedding_model_id.clone(),
        report_version: CONSISTENCY_REPORT_VERSION,
        outlier_limit: params.outlier_limit,
        iqr_k: params.iqr_k,
        report: report.clone(),
    };
    match serde_json::to_vec(&cached) {
        Ok(bytes) => {
            if let Err(write_error) = index.write_consistency_report_bytes(bytes).await {
                tracing::warn!(
                    %write_error,
                    "writing the consistency sidecar failed; serving the freshly computed report"
                );
            }
        }
        Err(serialize_error) => {
            tracing::warn!(%serialize_error, "serializing the consistency sidecar failed");
        }
    }
}

/// One episode's pooled first/last SAMPLED frame embeddings (the visual
/// endpoint channel). Each is the mean of that endpoint's per-camera frame
/// vectors RE-normalized to unit length (the pooling contract), so the
/// `1 - cosine` deviation from the dataset centroid stays comparable to the
/// pooled-episode visual axis.
struct EpisodeVisualEndpoints {
    first: Vec<f32>,
    last: Vec<f32>,
}

/// The earliest/latest sampled frame vector for one (episode, camera), tracked
/// by episode-relative `t_sec` during the single frames-table scan.
struct CameraFrameExtremes {
    earliest_t_sec: f32,
    earliest_vector: Vec<f32>,
    latest_t_sec: f32,
    latest_vector: Vec<f32>,
}

/// Reads the pooled first/last SAMPLED frame embedding for every episode from
/// the frames table (`episode_index`, `camera`, `t_sec`, `vector`), pooling the
/// per-camera endpoint vectors with the same mean+renormalize convention the
/// pooled episode vectors use.
///
/// A single streamed scan tracks, per (episode, camera), the earliest and
/// latest frame by `t_sec`, decoding a vector only when it becomes a new
/// extreme. Episodes with no sampled frames simply do not appear in the map, so
/// the visual endpoint channel degrades gracefully (e.g. an empty frames table).
///
/// # Errors
///
/// Returns [`AnalyticsError::Internal`] when the frames table cannot be opened,
/// queried, or decoded.
async fn load_episode_visual_endpoints(
    index: &OpenedIndex,
    embedding_dimension: usize,
) -> Result<BTreeMap<u32, EpisodeVisualEndpoints>, AnalyticsError> {
    let mut batches = index
        .table()
        .query()
        .select(Select::Columns(vec![
            "episode_index".to_owned(),
            "camera".to_owned(),
            "t_sec".to_owned(),
            "vector".to_owned(),
        ]))
        .execute()
        .await?;

    let mut extremes_by_episode_camera: BTreeMap<(u32, String), CameraFrameExtremes> =
        BTreeMap::new();
    while let Some(batch) = batches.try_next().await? {
        let episode_indices = require_int64_column(&batch, "episode_index")?;
        let cameras = require_string_column(&batch, "camera")?;
        let timestamps = require_f32_column(&batch, "t_sec")?;
        let vectors = require_vector_column(&batch, "vector")?;
        for row in 0..batch.num_rows() {
            let Ok(episode_index) = u32::try_from(episode_indices.value(row)) else {
                continue;
            };
            if vectors.is_null(row) {
                continue;
            }
            let t_sec = timestamps.value(row);
            let key = (episode_index, cameras.value(row).to_owned());
            match extremes_by_episode_camera.get_mut(&key) {
                None => {
                    let vector = decode_vector_row(vectors, row)?;
                    extremes_by_episode_camera.insert(
                        key,
                        CameraFrameExtremes {
                            earliest_t_sec: t_sec,
                            earliest_vector: vector.clone(),
                            latest_t_sec: t_sec,
                            latest_vector: vector,
                        },
                    );
                }
                Some(extremes) => {
                    if t_sec < extremes.earliest_t_sec {
                        extremes.earliest_t_sec = t_sec;
                        extremes.earliest_vector = decode_vector_row(vectors, row)?;
                    }
                    if t_sec > extremes.latest_t_sec {
                        extremes.latest_t_sec = t_sec;
                        extremes.latest_vector = decode_vector_row(vectors, row)?;
                    }
                }
            }
        }
    }

    // Pool each episode's per-camera endpoint vectors (mean + renormalize).
    let mut firsts_by_episode: BTreeMap<u32, Vec<Vec<f32>>> = BTreeMap::new();
    let mut lasts_by_episode: BTreeMap<u32, Vec<Vec<f32>>> = BTreeMap::new();
    for ((episode_index, _camera), extremes) in extremes_by_episode_camera {
        firsts_by_episode
            .entry(episode_index)
            .or_default()
            .push(extremes.earliest_vector);
        lasts_by_episode
            .entry(episode_index)
            .or_default()
            .push(extremes.latest_vector);
    }
    let mut visual_endpoints: BTreeMap<u32, EpisodeVisualEndpoints> = BTreeMap::new();
    for (episode_index, first_vectors) in firsts_by_episode {
        let last_vectors = lasts_by_episode.remove(&episode_index).unwrap_or_default();
        let first_slices: Vec<&[f32]> = first_vectors.iter().map(Vec::as_slice).collect();
        let last_slices: Vec<&[f32]> = last_vectors.iter().map(Vec::as_slice).collect();
        visual_endpoints.insert(
            episode_index,
            EpisodeVisualEndpoints {
                first: renormalized_mean(&first_slices, embedding_dimension),
                last: renormalized_mean(&last_slices, embedding_dimension),
            },
        );
    }
    Ok(visual_endpoints)
}

/// Localizes WHERE, within one episode, its trajectory metrics are anomalous,
/// returning per-metric time segments the viewer can highlight.
///
/// The per-frame vectors are read from the index's downsampled series when
/// present (DATASET-FREE — a stateless `gs://` pod), falling back to the raw
/// dataset's per-frame vectors when `dataset_opt` is available and the series is
/// absent. The metric math reuses the same first/second-difference helpers as
/// [`dataset_consistency`] (single source).
///
/// Most flags are INTRINSIC to the episode (they do not depend on the dataset
/// distribution): a low-motion span, a jerk spike above the episode's own noise
/// floor, a peak-velocity window well above the episode's mean, or an unsettled
/// final pose. `duration` is reported as [`EpisodeConsistencyDetail::duration_secs`]
/// rather than a segment (it has no within-episode location).
///
/// The `endpoint_flags` (a subset of `start_pose`, `end_pose`, `visual_start`,
/// `visual_end`) are the exception: they are a CROSS-episode determination the
/// caller supplies from a [`ConsistencyReport`] (this dataset-free function
/// cannot judge agreement from one episode), and each localizes to the head or
/// tail of the timeline so the viewer can highlight the offending start/end.
///
/// # Errors
///
/// Returns [`AnalyticsError::InvalidArgument`] when `params.iqr_k` is not a
/// finite positive value, [`AnalyticsError::EpisodeSeriesUnavailable`] when the
/// episode has no series in the index and no raw dataset to fall back to, and
/// [`AnalyticsError::Internal`] on index-storage or raw-dataset read failures.
pub async fn episode_consistency_detail(
    index: &OpenedIndex,
    dataset_opt: Option<&Dataset>,
    episode_index: u32,
    endpoint_flags: &[ConsistencyMetric],
    params: &ConsistencyParams,
) -> Result<EpisodeConsistencyDetail, AnalyticsError> {
    if !params.iqr_k.is_finite() || params.iqr_k <= 0.0 {
        return Err(AnalyticsError::InvalidArgument {
            detail: format!(
                "iqr_k must be a finite positive value, got {iqr_k}",
                iqr_k = params.iqr_k
            ),
        });
    }
    if let Some(metric) = endpoint_flags
        .iter()
        .copied()
        .find(|metric| !metric.is_endpoint())
    {
        return Err(AnalyticsError::InvalidArgument {
            detail: format!("{metric} is not an endpoint consistency metric"),
        });
    }

    let trajectory = load_episode_trajectory(index, dataset_opt, episode_index).await?;
    let endpoint_flags = endpoint_flags.to_vec();
    // The localization is pure CPU over the episode's own series; offload it to a
    // blocking worker (like `dataset_consistency`) so it never ties up the async
    // runtime thread.
    let segments = tokio::task::spawn_blocking(move || {
        localize_episode_trajectory(
            &trajectory.steps,
            &trajectory.timestamps_sec,
            trajectory.duration_secs,
            &endpoint_flags,
        )
    })
    .await
    .map_err(AnalyticsError::from_join_error)?;
    let flags = distinct_metrics_in_order(&segments);
    Ok(EpisodeConsistencyDetail {
        episode_index,
        flags,
        segments,
        duration_secs: trajectory.duration_secs,
    })
}

/// One episode's per-frame trajectory prepared for localization: the chosen
/// column's frame vectors, their episode-relative timestamps, and the episode
/// duration.
struct EpisodeTrajectory {
    steps: Vec<Vec<f32>>,
    timestamps_sec: Vec<f32>,
    duration_secs: f32,
}

/// Loads one episode's trajectory for localization, preferring the index's
/// downsampled series (dataset-free) and falling back to the raw dataset.
async fn load_episode_trajectory(
    index: &OpenedIndex,
    dataset_opt: Option<&Dataset>,
    episode_index: u32,
) -> Result<EpisodeTrajectory, AnalyticsError> {
    if let Some(series) = index.episode_series(episode_index).await? {
        return Ok(trajectory_from_series(index, episode_index, series));
    }
    if let Some(dataset) = dataset_opt {
        return trajectory_from_dataset(index, dataset, episode_index).await;
    }
    Err(AnalyticsError::EpisodeSeriesUnavailable { episode_index })
}

/// Builds the localization trajectory from an index series, preferring the
/// `action` channel (commanded motion) over `observation.state`.
fn trajectory_from_series(
    index: &OpenedIndex,
    episode_index: u32,
    series: EpisodeSeries,
) -> EpisodeTrajectory {
    let EpisodeSeries {
        action_dims,
        timestamps_sec,
        state,
        action,
        ..
    } = series;
    let steps = if action_dims > 0 { action } else { state };
    let duration_secs = authoritative_duration_secs(index, episode_index)
        .unwrap_or_else(|| timestamps_sec.last().copied().unwrap_or(0.0));
    EpisodeTrajectory {
        steps,
        timestamps_sec,
        duration_secs,
    }
}

/// Builds the localization trajectory by reading the raw dataset's per-frame
/// vectors through the shared reader (the fallback when the index has no
/// series). The download of an object-store data file is awaited; the parquet
/// decode of a single episode is CPU-bound inline work.
async fn trajectory_from_dataset(
    index: &OpenedIndex,
    dataset: &Dataset,
    episode_index: u32,
) -> Result<EpisodeTrajectory, AnalyticsError> {
    let Some(column) = select_trajectory_column(dataset) else {
        // A dataset with no action/state feature: nothing to localize, but the
        // duration is still known.
        return Ok(EpisodeTrajectory {
            steps: Vec::new(),
            timestamps_sec: Vec::new(),
            duration_secs: authoritative_duration_secs(index, episode_index).unwrap_or(0.0),
        });
    };
    let episode_columns = dataset
        .read_episode_vector_columns(episode_index, &[column])
        .await
        .map_err(|read_error| match read_error {
            LerobotError::EpisodeNotFound { .. } => {
                AnalyticsError::EpisodeSeriesUnavailable { episode_index }
            }
            other => AnalyticsError::internal(
                anyhow::Error::new(other).context("reading the episode trajectory"),
            ),
        })?;
    let steps = episode_columns.column(column).unwrap_or_default().to_vec();
    let fps = dataset.fps();
    let timestamps_sec = (0..steps.len())
        .map(|frame_index| frame_seconds(frame_index, fps))
        .collect();
    let duration_secs = authoritative_duration_secs(index, episode_index).unwrap_or_else(|| {
        // f64 -> f32 rounding is the intended output precision for a duration.
        #[allow(clippy::cast_possible_truncation)]
        {
            frame_count_duration_secs(steps.len() as u64, fps) as f32
        }
    });
    Ok(EpisodeTrajectory {
        steps,
        timestamps_sec,
        duration_secs,
    })
}

/// The episode's exact duration from the index's metadata sidecar
/// (`length_frames / dataset_fps`), or `None` when the sidecar is absent so the
/// caller falls back to the series/raw frame count.
fn authoritative_duration_secs(index: &OpenedIndex, episode_index: u32) -> Option<f32> {
    let episode_meta = index.episode_meta(episode_index)?;
    let dataset_fps = index.episode_meta_dataset_fps()?;
    if !dataset_fps.is_finite() || dataset_fps <= 0.0 {
        return None;
    }
    // Frame counts fit an f64 mantissa; the f64 -> f32 rounding is the intended
    // output precision.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    Some((episode_meta.length_frames as f64 / dataset_fps) as f32)
}

/// Episode-relative timestamp of `frame_index` at `fps`; a degenerate fps
/// collapses to `0.0`.
fn frame_seconds(frame_index: usize, fps: f64) -> f32 {
    if !fps.is_finite() || fps <= 0.0 {
        return 0.0;
    }
    // Frame indices within one episode fit an f64 mantissa comfortably.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    {
        (frame_index as f64 / fps) as f32
    }
}

/// The distinct metric names across `segments`, in first-seen order.
fn distinct_metrics_in_order(segments: &[ConsistencySegment]) -> Vec<ConsistencyMetric> {
    let mut flags: Vec<ConsistencyMetric> = Vec::new();
    for segment in segments {
        if !flags.contains(&segment.metric) {
            flags.push(segment.metric);
        }
    }
    flags
}

/// Localizes every anomalous metric within one episode's trajectory to time
/// segments, in the order `motionless_fraction`, `jerk`, `peak_velocity`,
/// `final_pose`, then the caller-supplied endpoint segments (start signals at
/// the head, end signals at the tail). Pure, so the localization is
/// unit-testable without an index or dataset.
fn localize_episode_trajectory(
    steps: &[Vec<f32>],
    timestamps_sec: &[f32],
    duration_secs: f32,
    endpoint_flags: &[ConsistencyMetric],
) -> Vec<ConsistencySegment> {
    let mut segments = Vec::new();
    // The motion localization needs at least two frames (one velocity) and
    // aligned timestamps; the endpoint segments below need only the duration, so
    // they are still emitted for a serieless episode.
    if steps.len() >= 2 && timestamps_sec.len() == steps.len() {
        let frame_count = steps.len();
        let velocities: Vec<f64> = (0..frame_count - 1)
            .map(|frame_index| {
                vector_difference_l2_norm(&steps[frame_index + 1], &steps[frame_index])
            })
            .collect();
        // A corrupt (NaN/inf) frame poisons the velocities around it; a mean over
        // only the finite ones keeps the peak/final-pose thresholds usable instead
        // of collapsing every comparison to false.
        let mean_velocity = finite_mean_f64(&velocities);

        append_motionless_segments(&velocities, timestamps_sec, &mut segments);
        if frame_count >= 3 {
            let jerks: Vec<f64> = (0..frame_count - 2)
                .map(|frame_index| {
                    vector_second_difference_l2_norm(
                        &steps[frame_index],
                        &steps[frame_index + 1],
                        &steps[frame_index + 2],
                    )
                })
                .collect();
            append_jerk_segments(&jerks, timestamps_sec, &mut segments);
        }
        append_peak_velocity_segment(
            &velocities,
            mean_velocity,
            timestamps_sec,
            duration_secs,
            &mut segments,
        );
        append_final_pose_segment(
            &velocities,
            mean_velocity,
            timestamps_sec,
            duration_secs,
            &mut segments,
        );
    }
    append_endpoint_segments(endpoint_flags, duration_secs, &mut segments);
    segments
}

/// Appends a short head/tail span for each caller-supplied endpoint flag: a
/// START signal (`start_pose`, `visual_start`) highlights the first
/// [`ENDPOINT_SEGMENT_SEC`] of the timeline, an END signal (`end_pose`,
/// `visual_end`) the last [`ENDPOINT_SEGMENT_SEC`]. A zero-duration episode is
/// left untouched (there is no timeline to place a span on). Non-endpoint
/// variants are rejected at the public boundary.
fn append_endpoint_segments(
    endpoint_flags: &[ConsistencyMetric],
    duration_secs: f32,
    segments: &mut Vec<ConsistencySegment>,
) {
    if !duration_secs.is_finite() || duration_secs <= 0.0 {
        return;
    }
    let head_end_sec = ENDPOINT_SEGMENT_SEC.min(duration_secs);
    let tail_start_sec = (duration_secs - ENDPOINT_SEGMENT_SEC).max(0.0);
    for flag in endpoint_flags {
        let (start_sec, end_sec, detail) = match flag {
            ConsistencyMetric::StartPose => (
                0.0,
                head_end_sec,
                "start joint pose differs from the dataset norm",
            ),
            ConsistencyMetric::VisualStart => (
                0.0,
                head_end_sec,
                "start camera view differs from the dataset norm",
            ),
            ConsistencyMetric::EndPose => (
                tail_start_sec,
                duration_secs,
                "end joint pose differs from the dataset norm",
            ),
            ConsistencyMetric::VisualEnd => (
                tail_start_sec,
                duration_secs,
                "end camera view differs from the dataset norm",
            ),
            ConsistencyMetric::Duration
            | ConsistencyMetric::Jerk
            | ConsistencyMetric::PeakVelocity
            | ConsistencyMetric::MotionlessFraction
            | ConsistencyMetric::FinalPose => continue,
        };
        segments.push(ConsistencySegment {
            metric: *flag,
            start_sec,
            end_sec,
            detail: detail.to_owned(),
        });
    }
}

/// Appends a segment for each contiguous low-motion run at least
/// [`MIN_MOTIONLESS_SPAN_SEC`] long. Velocity index `i` covers the interval
/// `[timestamps[i], timestamps[i + 1]]`.
fn append_motionless_segments(
    velocities: &[f64],
    timestamps_sec: &[f32],
    segments: &mut Vec<ConsistencySegment>,
) {
    let mut velocity_index = 0;
    while velocity_index < velocities.len() {
        // A non-finite velocity (a NaN/inf from a corrupt frame) is treated as
        // "not motionless" and ALWAYS advances the index. Without the `is_finite`
        // guard a NaN satisfies neither `>= EPS` (skip) nor `< EPS` (run), so the
        // index would never advance and the scan would spin forever.
        if !velocities[velocity_index].is_finite()
            || velocities[velocity_index] >= MOTIONLESS_STEP_EPSILON
        {
            velocity_index += 1;
            continue;
        }
        let run_start = velocity_index;
        while velocity_index < velocities.len()
            && velocities[velocity_index] < MOTIONLESS_STEP_EPSILON
        {
            velocity_index += 1;
        }
        // The run covers frames [run_start, velocity_index]; velocity_index is a
        // valid timestamp index (<= velocities.len() == frame_count - 1).
        let start_sec = timestamps_sec[run_start];
        let end_sec = timestamps_sec[velocity_index];
        let span_secs = end_sec - start_sec;
        if span_secs >= MIN_MOTIONLESS_SPAN_SEC {
            segments.push(ConsistencySegment {
                metric: ConsistencyMetric::MotionlessFraction,
                start_sec,
                end_sec,
                detail: format!("motionless for {span_secs:.1}s"),
            });
        }
    }
}

/// Appends a segment for each contiguous run of jerk spikes above the episode's
/// own `mean + JERK_SPIKE_SIGMA * std`. Jerk index `i` centers on frame
/// `i + 1`.
fn append_jerk_segments(
    jerks: &[f64],
    timestamps_sec: &[f32],
    segments: &mut Vec<ConsistencySegment>,
) {
    // Mean/std over only the FINITE jerks: a single NaN/inf jerk would otherwise
    // poison both into NaN, making `spike_threshold` NaN so every comparison is
    // false — and the scan below would never advance the index.
    let finite_jerks: Vec<f64> = jerks
        .iter()
        .copied()
        .filter(|jerk| jerk.is_finite())
        .collect();
    let mean_jerk = mean_f64(&finite_jerks);
    let jerk_std = std_f64(&finite_jerks, mean_jerk);
    if jerk_std <= 0.0 {
        // Uniform jerk: no spike stands out.
        return;
    }
    let spike_threshold = mean_jerk + JERK_SPIKE_SIGMA * jerk_std;
    let last_timestamp_index = timestamps_sec.len() - 1;
    let mut jerk_index = 0;
    while jerk_index < jerks.len() {
        // A non-finite jerk is "not a spike" and ALWAYS advances the index, so a
        // corrupt row cannot spin the scan forever.
        if !jerks[jerk_index].is_finite() || jerks[jerk_index] <= spike_threshold {
            jerk_index += 1;
            continue;
        }
        let run_start = jerk_index;
        let mut peak_jerk = jerks[jerk_index];
        while jerk_index < jerks.len()
            && jerks[jerk_index].is_finite()
            && jerks[jerk_index] > spike_threshold
        {
            peak_jerk = peak_jerk.max(jerks[jerk_index]);
            jerk_index += 1;
        }
        // The run's last jerk index is jerk_index - 1, whose second difference
        // reaches frame (jerk_index - 1) + 2 = jerk_index + 1.
        let start_sec = timestamps_sec[run_start];
        let end_sec = timestamps_sec[(jerk_index + 1).min(last_timestamp_index)];
        segments.push(ConsistencySegment {
            metric: ConsistencyMetric::Jerk,
            start_sec,
            end_sec,
            detail: format!("jerk spike (peak {peak_jerk:.2})"),
        });
    }
}

/// Appends a window around the peak-velocity step when it stands well above the
/// episode's mean velocity.
fn append_peak_velocity_segment(
    velocities: &[f64],
    mean_velocity: f64,
    timestamps_sec: &[f32],
    duration_secs: f32,
    segments: &mut Vec<ConsistencySegment>,
) {
    let Some((peak_index, &peak_velocity)) = velocities
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
    else {
        return;
    };
    // `max_by(total_cmp)` sorts a NaN as the greatest, so guard `is_finite`
    // before flagging a non-finite peak from a corrupt frame.
    if !peak_velocity.is_finite()
        || peak_velocity <= 0.0
        || peak_velocity <= PEAK_VELOCITY_FLAG_FACTOR * mean_velocity
    {
        return;
    }
    let peak_time_sec = timestamps_sec[peak_index + 1];
    let start_sec = (peak_time_sec - PEAK_VELOCITY_WINDOW_SEC).max(0.0);
    let end_sec = (peak_time_sec + PEAK_VELOCITY_WINDOW_SEC).min(duration_secs.max(peak_time_sec));
    segments.push(ConsistencySegment {
        metric: ConsistencyMetric::PeakVelocity,
        start_sec,
        end_sec,
        detail: format!("peak speed {peak_velocity:.2}"),
    });
}

/// Appends an end-of-episode window when the arm is still moving noticeably
/// there (an unsettled final pose).
fn append_final_pose_segment(
    velocities: &[f64],
    mean_velocity: f64,
    timestamps_sec: &[f32],
    duration_secs: f32,
    segments: &mut Vec<ConsistencySegment>,
) {
    if mean_velocity <= 0.0 || duration_secs <= 0.0 {
        return;
    }
    let window_start_sec = (duration_secs - FINAL_POSE_WINDOW_SEC).max(0.0);
    let final_window_velocities: Vec<f64> = velocities
        .iter()
        .enumerate()
        .filter(|(velocity_index, _)| timestamps_sec[velocity_index + 1] >= window_start_sec)
        .map(|(_, velocity)| *velocity)
        .collect();
    if final_window_velocities.is_empty() {
        return;
    }
    // Finite-only mean so a corrupt frame in the final window neither hides a
    // genuinely unsettled pose nor flags a spurious one.
    let final_mean_velocity = finite_mean_f64(&final_window_velocities);
    if final_mean_velocity > FINAL_POSE_UNSETTLED_FACTOR * mean_velocity {
        segments.push(ConsistencySegment {
            metric: ConsistencyMetric::FinalPose,
            start_sec: window_start_sec,
            end_sec: duration_secs,
            detail: "arm still moving at episode end".to_owned(),
        });
    }
}

/// Mean of `values` in f64; `0.0` for an empty slice.
fn mean_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    // Sample counts are tiny relative to f64 precision.
    #[allow(clippy::cast_precision_loss)]
    {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

/// Mean of the FINITE entries of `values` (non-finite entries ignored); `0.0`
/// when none are finite. Used by the localization thresholds so one corrupt
/// (NaN/inf) frame cannot poison a mean into NaN and defeat every comparison.
fn finite_mean_f64(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut finite_count = 0_usize;
    for &value in values {
        if value.is_finite() {
            sum += value;
            finite_count += 1;
        }
    }
    if finite_count == 0 {
        return 0.0;
    }
    // Sample counts are tiny relative to f64 precision.
    #[allow(clippy::cast_precision_loss)]
    {
        sum / finite_count as f64
    }
}

/// Population standard deviation of `values` about `mean`; `0.0` for fewer than
/// two values.
fn std_f64(values: &[f64], mean: f64) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    // Sample counts are tiny relative to f64 precision.
    #[allow(clippy::cast_precision_loss)]
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / values.len() as f64;
    variance.sqrt()
}

/// Pulls one scalar metric out of an episode's reduced trajectory metrics
/// (used to iterate the scalar metrics uniformly for IQR flagging).
type ScalarMetricExtractor = fn(&EpisodeTrajectoryMetrics) -> f32;

/// One episode's reduced trajectory metrics. `mean_jerk` and `peak_velocity`
/// are per-frame RELATIVE motion magnitudes (L2 norms of the first/second
/// finite differences of the action vector), not physical velocity/jerk units;
/// they are only ever compared across episodes of the same dataset.
#[derive(Debug, Clone, PartialEq)]
struct EpisodeTrajectoryMetrics {
    duration_secs: f32,
    mean_jerk: f32,
    peak_velocity: f32,
    motionless_fraction: f32,
    /// The last per-frame action (metric-column) vector — the settled-at-end
    /// commanded pose (empty when the episode had no rows).
    final_pose: Vec<f32>,
    /// The JOINT-state vector at the FIRST frame (`observation.state`), for the
    /// start-pose endpoint channel. Empty when the dataset declares no state
    /// feature or the episode had no rows.
    start_pose: Vec<f32>,
    /// The JOINT-state vector at the LAST frame (`observation.state`), for the
    /// end-pose endpoint channel. Empty when the dataset declares no state
    /// feature or the episode had no rows.
    end_pose: Vec<f32>,
    /// The episode's MOTION-column series resampled onto the shared
    /// normalized-time grid (`[timestep][dim]`) for the action-variance heatmap.
    /// Empty when the episode had no rows.
    resampled_action: Vec<Vec<f32>>,
}

/// Whether `dataset` declares a per-frame feature named `name`.
fn dataset_has_feature(dataset: &Dataset, name: &str) -> bool {
    dataset
        .info()
        .features
        .iter()
        .any(|(feature_name, _)| feature_name == name)
}

/// The per-frame column the trajectory axis reads: `action` when present, else
/// `observation.state`, else `None`.
fn select_trajectory_column(dataset: &Dataset) -> Option<&'static str> {
    if dataset_has_feature(dataset, ACTION_FEATURE) {
        Some(ACTION_FEATURE)
    } else if dataset_has_feature(dataset, STATE_FEATURE) {
        Some(STATE_FEATURE)
    } else {
        None
    }
}

/// The per-frame column the JOINT-state endpoint channel reads for start/end
/// poses: `observation.state` when the dataset declares it, else `None` (the
/// joint endpoint channel is then unavailable). The user's "start and end
/// positions ... in the joint state" is the robot's state vector, so this is the
/// state column specifically — distinct from [`select_trajectory_column`]'s
/// action-preferred motion column. On an action-less dataset the two coincide.
fn select_pose_column(dataset: &Dataset) -> Option<&'static str> {
    dataset_has_feature(dataset, STATE_FEATURE).then_some(STATE_FEATURE)
}

/// The resolved inputs the trajectory read needs, gathered while `&Dataset` is
/// still in hand so the whole blocking read can move into `spawn_blocking`
/// (which cannot borrow `&Dataset`). Episodes are grouped by their data-parquet
/// path because a v3 data file packs MANY episodes' rows, so each file is
/// scanned exactly once.
struct TrajectoryReadPlan {
    /// The per-frame MOTION column to read (`action`, else `observation.state`).
    metric_column: &'static str,
    /// The per-frame JOINT-state column for start/end poses
    /// (`observation.state`), or `None` when the dataset declares no state
    /// feature (the joint endpoint channel is then unavailable).
    pose_column: Option<&'static str>,
    /// Frames-per-second, for the duration metric.
    fps: f64,
    /// Pooled episodes grouped by their (owned) resolved data-parquet path.
    episodes_by_file: BTreeMap<PathBuf, Vec<u32>>,
    /// The pooled episode order; the executed metrics are returned aligned to
    /// it so `build_consistency_report` can zip them against `pooled_vectors`.
    pooled_order: Vec<u32>,
}

/// Resolves the trajectory read [`TrajectoryReadPlan`] from the dataset and the
/// pooled episode order: the per-frame column, the fps, and the pooled episodes
/// grouped by their data-parquet path. `None` when the dataset declares no
/// trajectory feature.
///
/// An episode present in the index but absent from the raw dataset (the index
/// outlived a dataset edit) is skipped here, so it reduces to `None` metrics in
/// the executed output rather than erroring.
///
/// # Errors
///
/// Returns [`AnalyticsError::Internal`] when an episode's data-path template
/// cannot be rendered.
async fn plan_trajectory_read(
    dataset: &Dataset,
    pooled_vectors: &[PooledEpisodeVector],
) -> Result<Option<TrajectoryReadPlan>, AnalyticsError> {
    let Some(metric_column) = select_trajectory_column(dataset) else {
        return Ok(None);
    };
    let pose_column = select_pose_column(dataset);
    // Materialize every packed data file with bounded download concurrency
    // before resolving paths one by one (each resolve below then hits the
    // warm cache).
    let pooled_episode_indices: Vec<u32> = pooled_vectors
        .iter()
        .map(|pooled| pooled.episode_index)
        .collect();
    dataset
        .prefetch_episode_data(&pooled_episode_indices)
        .await
        .map_err(|prefetch_error| {
            AnalyticsError::internal(
                anyhow::Error::new(prefetch_error).context("prefetching episode data parquets"),
            )
        })?;
    let mut episodes_by_file: BTreeMap<PathBuf, Vec<u32>> = BTreeMap::new();
    for pooled in pooled_vectors {
        match dataset
            .episode_data_parquet_path(pooled.episode_index)
            .await
        {
            Ok(data_parquet_path) => episodes_by_file
                .entry(data_parquet_path)
                .or_default()
                .push(pooled.episode_index),
            // Present in the index but absent from the raw dataset: skip it; it
            // reduces to `None` metrics, not an error.
            Err(LerobotError::EpisodeNotFound { .. }) => {}
            Err(other) => {
                return Err(AnalyticsError::internal(
                    anyhow::Error::new(other).context("resolving an episode parquet path"),
                ));
            }
        }
    }
    Ok(Some(TrajectoryReadPlan {
        metric_column,
        pose_column,
        fps: dataset.fps(),
        episodes_by_file,
        pooled_order: pooled_vectors
            .iter()
            .map(|pooled| pooled.episode_index)
            .collect(),
    }))
}

/// Executes a [`TrajectoryReadPlan`], scanning each data parquet exactly ONCE
/// for all of its episodes (via
/// [`pareto_lerobot::read_episodes_vector_columns_from_file`]) and reducing each
/// episode to metrics, returned aligned to `pooled_order`. An episode with no
/// rows reduces to `None`.
///
/// BLOCKING: reads parquet synchronously (runs on a `spawn_blocking` worker).
///
/// # Errors
///
/// Returns [`AnalyticsError::Internal`] when a data parquet cannot be read.
fn execute_trajectory_read(
    plan: &TrajectoryReadPlan,
) -> Result<Vec<Option<EpisodeTrajectoryMetrics>>, AnalyticsError> {
    // Read the motion column plus the joint-state pose column (when distinct) in
    // ONE pass per file, so the endpoint poses cost no extra scan.
    let columns_to_read: Vec<&str> = match plan.pose_column {
        Some(pose_column) if pose_column != plan.metric_column => {
            vec![plan.metric_column, pose_column]
        }
        _ => vec![plan.metric_column],
    };
    let mut metrics_by_episode: BTreeMap<u32, EpisodeTrajectoryMetrics> = BTreeMap::new();
    for (data_parquet_path, episode_indices) in &plan.episodes_by_file {
        let columns_by_episode = pareto_lerobot::read_episodes_vector_columns_from_file(
            data_parquet_path,
            episode_indices,
            &columns_to_read,
        )
        .map_err(|read_error| {
            AnalyticsError::internal(
                anyhow::Error::new(read_error).context("reading trajectory parquet data"),
            )
        })?;
        for (episode_index, columns) in columns_by_episode {
            let steps = columns.column(plan.metric_column).unwrap_or_default();
            if !steps.is_empty() {
                let pose_steps = plan
                    .pose_column
                    .and_then(|pose_column| columns.column(pose_column))
                    .unwrap_or_default();
                metrics_by_episode.insert(
                    episode_index,
                    measure_trajectory(steps, pose_steps, plan.fps),
                );
            }
        }
    }
    Ok(plan
        .pooled_order
        .iter()
        .map(|episode_index| metrics_by_episode.remove(episode_index))
        .collect())
}

/// Reduces one episode's per-frame vectors to trajectory metrics. `steps` is the
/// motion column (`action`/`observation.state`); `pose_steps` is the joint-state
/// column (`observation.state`), used only for the start/end endpoint poses
/// (empty when the dataset declares no state feature).
fn measure_trajectory(
    steps: &[Vec<f32>],
    pose_steps: &[Vec<f32>],
    fps: f64,
) -> EpisodeTrajectoryMetrics {
    let duration_secs = frame_count_duration_secs(steps.len() as u64, fps);
    let measured_trajectory = measure_episode_trajectory(steps, pose_steps, duration_secs);
    EpisodeTrajectoryMetrics {
        duration_secs: measured_trajectory.duration_secs,
        mean_jerk: measured_trajectory.mean_jerk,
        peak_velocity: measured_trajectory.peak_velocity,
        motionless_fraction: measured_trajectory.motionless_fraction,
        final_pose: measured_trajectory.final_pose,
        start_pose: measured_trajectory.start_pose,
        end_pose: measured_trajectory.end_pose,
        resampled_action: resample_to_normalized_time(
            steps,
            HEATMAP_TIMESTEPS,
            HEATMAP_MAX_ACTION_DIMS,
        ),
    }
}

/// Assembles a consistency report where each episode is scored against OTHER
/// episodes of the SAME task, not the whole dataset.
///
/// A multi-task dataset's tasks look different from one another (a "fold" vs a
/// "stack" demonstration), so a single dataset-wide centroid and IQR fence would
/// flag every episode of the smaller task as an outlier purely for being a
/// different task, and would inflate the deviation of the whole minority task.
/// Partitioning by task-group key keeps each episode's visual deviation, IQR
/// flags, and endpoint agreement measured within its own task.
///
/// Each task group is scored by the population-wide [`build_consistency_report`]
/// (the tested primitive), then the per-task reports are merged
/// ([`merge_task_scoped_reports`]). A dataset with a single task (or episodes
/// carrying no task metadata, which share one empty-key group) is scored exactly
/// as before — no partition, no merge — so a task-scoped call on single-task data
/// matches the historical output bit-for-bit.
///
/// Episodes with no task metadata group together under the empty-string key,
/// matching the [`build_variance_heatmap`] convention.
fn build_task_scoped_consistency_report(
    pooled_vectors: &[PooledEpisodeVector],
    embedding_dimension: usize,
    trajectory_metrics: Option<&[Option<EpisodeTrajectoryMetrics>]>,
    visual_endpoints: &BTreeMap<u32, EpisodeVisualEndpoints>,
    task_group_keys: &BTreeMap<u32, String>,
    params: &ConsistencyParams,
) -> ConsistencyReport {
    // Group each episode's POSITION in pooled order by its task key, so the
    // aligned trajectory metrics can be sub-sliced by the same positions.
    let mut positions_by_task: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (position, pooled) in pooled_vectors.iter().enumerate() {
        let task_key = task_group_keys
            .get(&pooled.episode_index)
            .map_or("", String::as_str);
        positions_by_task
            .entry(task_key)
            .or_default()
            .push(position);
    }

    // One task (or none) is just the whole-population report — no merge, so the
    // output is identical to a pre-task-scoping build for single-task datasets
    // and for the per-task selection path (which already restricts to one task).
    if positions_by_task.len() <= 1 {
        return build_consistency_report(
            pooled_vectors,
            embedding_dimension,
            trajectory_metrics,
            visual_endpoints,
            params,
        );
    }

    let per_task_reports: Vec<ConsistencyReport> = positions_by_task
        .values()
        .map(|positions| {
            let group_vectors: Vec<PooledEpisodeVector> = positions
                .iter()
                .map(|&position| pooled_vectors[position].clone())
                .collect();
            let group_metrics: Option<Vec<Option<EpisodeTrajectoryMetrics>>> = trajectory_metrics
                .map(|metrics| {
                    positions
                        .iter()
                        .map(|&position| metrics[position].clone())
                        .collect()
                });
            // The whole `visual_endpoints` map is passed through: its lookups are
            // keyed by episode index off THIS group's `group_vectors`, so only the
            // group's endpoints are collected and the endpoint centroid is
            // per-task (see `collect_visual_endpoints`).
            build_consistency_report(
                &group_vectors,
                embedding_dimension,
                group_metrics.as_deref(),
                visual_endpoints,
                params,
            )
        })
        .collect();

    merge_task_scoped_reports(per_task_reports, params.outlier_limit)
}

/// Merges the per-task [`ConsistencyReport`]s of a task-scoped build into one
/// dataset report.
///
/// Aggregate axis scores are episode-count-weighted means of the per-task scores
/// (each per-task score is already a mean over that task's episodes, so the
/// weighted mean equals the mean over all episodes measured within their own
/// task). An axis is `available` when it was available for ANY task. The
/// `least_consistent` list is the re-ranked union of the per-task outliers — each
/// episode's `combined_outlier_score` is RELATIVE TO ITS TASK, so the ranking
/// surfaces the most anomalous episode within its own task — truncated to
/// `outlier_limit`. Per-task `endpoint_deviations` concatenate (each measured
/// against its task's endpoint centroid). `variance_heatmap` is left `None` (the
/// caller fills it from the already task-grouped [`build_variance_heatmap`]).
fn merge_task_scoped_reports(
    reports: Vec<ConsistencyReport>,
    outlier_limit: usize,
) -> ConsistencyReport {
    let total_episode_count: usize = reports.iter().map(|report| report.episode_count).sum();
    // Episode counts are tiny relative to f32 precision.
    #[allow(clippy::cast_precision_loss)]
    let weighted_mean = |select: &dyn Fn(&ConsistencyReport) -> f32| -> f32 {
        if total_episode_count == 0 {
            return 0.0;
        }
        let sum: f32 = reports
            .iter()
            .map(|report| select(report) * report.episode_count as f32)
            .sum();
        sum / total_episode_count as f32
    };

    let visual_consistency = weighted_mean(&|report| report.visual_consistency);
    let trajectory_consistency = weighted_mean(&|report| report.trajectory_consistency);
    let endpoint_consistency = weighted_mean(&|report| report.endpoint_consistency);
    let trajectory_available = reports.iter().any(|report| report.trajectory_available);
    let endpoint_available = reports.iter().any(|report| report.endpoint_available);
    // Recomputed from the merged axes with the single-report formula, so
    // `overall` keeps its visual+trajectory meaning across the merge.
    let overall_consistency = if trajectory_available {
        f32::midpoint(visual_consistency, trajectory_consistency)
    } else {
        visual_consistency
    };

    let mut least_consistent: Vec<EpisodeConsistency> = reports
        .iter()
        .flat_map(|report| report.least_consistent.iter().cloned())
        .collect();
    // Most-inconsistent first; ties resolve to the lower episode index so the
    // merged ranking is deterministic (matching `build_consistency_report`).
    least_consistent.sort_by(|left, right| {
        right
            .combined_outlier_score
            .total_cmp(&left.combined_outlier_score)
            .then(left.episode_index.cmp(&right.episode_index))
    });
    least_consistent.truncate(outlier_limit);

    let endpoint_deviations: Vec<EpisodeEndpointDeviation> = reports
        .iter()
        .flat_map(|report| report.endpoint_deviations.iter().copied())
        .collect();

    ConsistencyReport {
        episode_count: total_episode_count,
        visual_consistency,
        trajectory_consistency,
        endpoint_consistency,
        overall_consistency,
        trajectory_available,
        endpoint_available,
        least_consistent,
        endpoint_deviations,
        variance_heatmap: None,
    }
}

/// Assembles the full report from the loaded pooled vectors, the optional
/// per-episode trajectory metrics (aligned to pooled order), and the per-episode
/// visual endpoint vectors (keyed by episode index). Pure so the scoring, IQR
/// flagging, and ranking are unit-testable without an index.
fn build_consistency_report(
    pooled_vectors: &[PooledEpisodeVector],
    embedding_dimension: usize,
    trajectory_metrics: Option<&[Option<EpisodeTrajectoryMetrics>]>,
    visual_endpoints: &BTreeMap<u32, EpisodeVisualEndpoints>,
    params: &ConsistencyParams,
) -> ConsistencyReport {
    let episode_count = pooled_vectors.len();
    let vector_slices: Vec<&[f32]> = pooled_vectors
        .iter()
        .map(|pooled| pooled.vector.as_slice())
        .collect();
    let centroid = renormalized_mean(&vector_slices, embedding_dimension);

    let visual_deviations: Vec<f32> = pooled_vectors
        .iter()
        .map(|pooled| 1.0 - unit_cosine(&pooled.vector, &centroid))
        .collect();
    let visual_consistency = clamp_unit(mean_f32(
        &visual_deviations
            .iter()
            .map(|deviation| 1.0 - deviation)
            .collect::<Vec<_>>(),
    ));
    let max_visual_deviation = visual_deviations
        .iter()
        .copied()
        .fold(0.0_f32, f32::max)
        .max(0.0);

    let TrajectoryAxis {
        per_episode_flags,
        available: trajectory_available,
        consistency: trajectory_consistency,
    } = compute_trajectory_axis(
        trajectory_metrics,
        episode_count,
        visual_consistency,
        params.iqr_k,
    );
    let overall_consistency = if trajectory_available {
        f32::midpoint(visual_consistency, trajectory_consistency)
    } else {
        visual_consistency
    };

    let EndpointAxis {
        flags_by_episode: endpoint_flags_by_episode,
        available: endpoint_available,
        consistency: endpoint_consistency,
    } = compute_endpoint_axis(
        pooled_vectors,
        embedding_dimension,
        trajectory_metrics,
        visual_endpoints,
        visual_consistency,
        params.iqr_k,
    );

    let mut episode_records: Vec<EpisodeConsistency> = pooled_vectors
        .iter()
        .enumerate()
        .map(|(position, pooled)| {
            let visual_deviation = visual_deviations[position];
            let normalized_visual_deviation = if max_visual_deviation > 0.0 {
                visual_deviation / max_visual_deviation
            } else {
                0.0
            };
            let trajectory_flags = per_episode_flags[position].clone();
            let endpoint_flags = endpoint_flags_by_episode[position].clone();
            let combined_outlier_score = combined_outlier_score(
                normalized_visual_deviation,
                trajectory_available.then_some(trajectory_flags.len()),
                endpoint_available.then_some(endpoint_flags.len()),
            );
            EpisodeConsistency {
                episode_index: pooled.episode_index,
                visual_deviation,
                trajectory_flags,
                endpoint_flags,
                combined_outlier_score,
            }
        })
        .collect();

    // Keep only genuine outliers, so a consistent dataset returns an empty
    // list (and the UI's "no outliers" state is reachable) instead of a full
    // ranking of non-outliers.
    episode_records.retain(is_genuine_outlier);

    // Most-inconsistent first; ties resolve to the lower episode index so the
    // ranking is deterministic.
    episode_records.sort_by(|left, right| {
        right
            .combined_outlier_score
            .total_cmp(&left.combined_outlier_score)
            .then(left.episode_index.cmp(&right.episode_index))
    });
    episode_records.truncate(params.outlier_limit);

    let endpoint_deviations =
        visual_endpoint_deviations(pooled_vectors, visual_endpoints, embedding_dimension);

    ConsistencyReport {
        episode_count,
        visual_consistency,
        trajectory_consistency,
        endpoint_consistency,
        overall_consistency,
        trajectory_available,
        endpoint_available,
        least_consistent: episode_records,
        endpoint_deviations,
        // Filled by `dataset_consistency` (it holds the per-frame trajectories
        // and episode task metadata the heatmap needs); the pure statistical
        // report leaves it `None`.
        variance_heatmap: None,
    }
}

/// The trajectory axis result: the per-episode motion-metric flags (indexed by
/// pooled order) plus the axis availability and consistency score.
struct TrajectoryAxis {
    per_episode_flags: Vec<Vec<ConsistencyMetric>>,
    available: bool,
    consistency: f32,
}

/// Reduces the measured trajectory metrics to per-episode IQR flags, the axis
/// availability (enough measured episodes to fence), and the consistency score
/// (`1 - flagged_fraction`, mirroring the visual score when unavailable so a
/// declared-but-empty axis never reports a misleading `1.0`).
fn compute_trajectory_axis(
    trajectory_metrics: Option<&[Option<EpisodeTrajectoryMetrics>]>,
    episode_count: usize,
    visual_consistency: f32,
    iqr_k: f32,
) -> TrajectoryAxis {
    // The trajectory axis needs enough episodes with ACTUAL measured metrics to
    // run the IQR test. A dataset that merely DECLARES an action/state feature
    // but yields too few measured episodes (an index that outlived a dataset
    // edit, or empty parquet rows) would otherwise report a misleading `1.0`.
    let measured_episode_count = trajectory_metrics.map_or(0, |metrics| {
        metrics.iter().filter(|metrics| metrics.is_some()).count()
    });
    let available = measured_episode_count >= MIN_EPISODES_FOR_IQR;
    let per_episode_flags = trajectory_metrics.filter(|_| available).map_or_else(
        || vec![Vec::new(); episode_count],
        |metrics| flag_trajectory_outliers(metrics, iqr_k),
    );
    let flagged_episode_count = per_episode_flags
        .iter()
        .filter(|flags| !flags.is_empty())
        .count();
    let consistency = if available {
        // Episode counts are tiny relative to f32 precision.
        #[allow(clippy::cast_precision_loss)]
        let flagged_fraction = if episode_count == 0 {
            0.0
        } else {
            flagged_episode_count as f32 / episode_count as f32
        };
        1.0 - flagged_fraction
    } else {
        visual_consistency
    };
    TrajectoryAxis {
        per_episode_flags,
        available,
        consistency,
    }
}

/// The endpoint axis result: the per-episode START/END agreement flags (indexed
/// by pooled order) plus the axis availability and consistency score.
struct EndpointAxis {
    flags_by_episode: Vec<Vec<ConsistencyMetric>>,
    available: bool,
    consistency: f32,
}

/// Runs both endpoint channels — the JOINT-state channel
/// (`start_pose`/`end_pose`, from the state column's first/last frame) and the
/// VISUAL channel (`visual_start`/`visual_end`, from the pooled first/last
/// sampled frame) — folding their IQR-fenced flags into one per-episode list and
/// deriving the axis availability and consistency (`1 - flagged_fraction`,
/// mirroring the visual score when unavailable so a UI fallback never reads a
/// misleading `1.0`).
fn compute_endpoint_axis(
    pooled_vectors: &[PooledEpisodeVector],
    embedding_dimension: usize,
    trajectory_metrics: Option<&[Option<EpisodeTrajectoryMetrics>]>,
    visual_endpoints: &BTreeMap<u32, EpisodeVisualEndpoints>,
    visual_consistency: f32,
    iqr_k: f32,
) -> EndpointAxis {
    let episode_count = pooled_vectors.len();
    let mut flags_by_episode: Vec<Vec<ConsistencyMetric>> = vec![Vec::new(); episode_count];
    let (joint_start_available, joint_end_available) =
        flag_joint_endpoint_outliers(trajectory_metrics, iqr_k, &mut flags_by_episode);
    let (visual_start_available, visual_end_available) = flag_visual_endpoint_outliers(
        pooled_vectors,
        visual_endpoints,
        embedding_dimension,
        iqr_k,
        &mut flags_by_episode,
    );
    let available = joint_start_available
        || joint_end_available
        || visual_start_available
        || visual_end_available;
    let flagged_endpoint_count = flags_by_episode
        .iter()
        .filter(|flags| !flags.is_empty())
        .count();
    let consistency = if available {
        // Episode counts are tiny relative to f32 precision.
        #[allow(clippy::cast_precision_loss)]
        let flagged_fraction = if episode_count == 0 {
            0.0
        } else {
            flagged_endpoint_count as f32 / episode_count as f32
        };
        1.0 - flagged_fraction
    } else {
        visual_consistency
    };
    EndpointAxis {
        flags_by_episode,
        available,
        consistency,
    }
}

/// Blends the available axes into one ranking score: the mean of
/// `normalized_visual_deviation` and, when its axis is available, the trajectory-
/// and endpoint-flag fractions. Visual-only yields the normalized visual
/// deviation; visual+trajectory yields their mean — preserving the historical
/// `0.5*v + 0.5*t` blend. The divisor is a per-report constant, so adding an
/// axis rescales every episode's score uniformly and never reorders the ranking.
fn combined_outlier_score(
    normalized_visual_deviation: f32,
    trajectory_flag_count: Option<usize>,
    endpoint_flag_count: Option<usize>,
) -> f32 {
    let mut score_sum = normalized_visual_deviation;
    let mut axis_count = 1.0_f32;
    if let Some(count) = trajectory_flag_count {
        // Flag counts are tiny relative to f32 precision.
        #[allow(clippy::cast_precision_loss)]
        {
            score_sum += count as f32 / ConsistencyMetric::TRAJECTORY_COUNT as f32;
        }
        axis_count += 1.0;
    }
    if let Some(count) = endpoint_flag_count {
        // Flag counts are tiny relative to f32 precision.
        #[allow(clippy::cast_precision_loss)]
        {
            score_sum += count as f32 / ConsistencyMetric::ENDPOINT_COUNT as f32;
        }
        axis_count += 1.0;
    }
    score_sum / axis_count
}

/// Whether an episode is a genuine outlier worth surfacing in
/// `least_consistent`: it is flagged on a trajectory or endpoint signal, its
/// blended outlier score clears [`LEAST_CONSISTENT_SCORE_EPSILON`], or its
/// visual deviation clears [`VISUAL_OUTLIER_DEVIATION_FLOOR`]. A perfectly
/// consistent episode satisfies none of these.
fn is_genuine_outlier(record: &EpisodeConsistency) -> bool {
    !record.trajectory_flags.is_empty()
        || !record.endpoint_flags.is_empty()
        || record.combined_outlier_score > LEAST_CONSISTENT_SCORE_EPSILON
        || record.visual_deviation > VISUAL_OUTLIER_DEVIATION_FLOOR
}

/// For each episode (aligned to `trajectory_metrics` order), the names of the
/// trajectory metrics on which it is an IQR outlier. Episodes with no metrics
/// (absent from the dataset) get no flags.
fn flag_trajectory_outliers(
    trajectory_metrics: &[Option<EpisodeTrajectoryMetrics>],
    iqr_k: f32,
) -> Vec<Vec<ConsistencyMetric>> {
    let mut flags_by_episode: Vec<Vec<ConsistencyMetric>> =
        vec![Vec::new(); trajectory_metrics.len()];

    let scalar_metrics: [(ConsistencyMetric, ScalarMetricExtractor); 4] = [
        (ConsistencyMetric::Duration, |metrics| metrics.duration_secs),
        (ConsistencyMetric::Jerk, |metrics| metrics.mean_jerk),
        (ConsistencyMetric::PeakVelocity, |metrics| {
            metrics.peak_velocity
        }),
        (ConsistencyMetric::MotionlessFraction, |metrics| {
            metrics.motionless_fraction
        }),
    ];
    for (flag_name, extract_metric) in scalar_metrics {
        let values: Vec<(usize, f32)> = trajectory_metrics
            .iter()
            .enumerate()
            .filter_map(|(position, metrics)| {
                metrics
                    .as_ref()
                    .map(|metrics| (position, extract_metric(metrics)))
            })
            .collect();
        flag_iqr_outliers(&values, iqr_k, flag_name, &mut flags_by_episode);
    }

    // Final pose: distance of each episode's last action vector from the mean
    // final pose, IQR-flagged (shared pose-distance path with the endpoint
    // start/end poses).
    let final_poses = collect_poses(trajectory_metrics, |metrics| metrics.final_pose.as_slice());
    flag_pose_distance_outliers(
        &final_poses,
        iqr_k,
        ConsistencyMetric::FinalPose,
        &mut flags_by_episode,
    );

    flags_by_episode
}

/// Collects the non-empty poses one `extract` picks out of the measured
/// episodes, tagged with their position in `trajectory_metrics` (which equals
/// the pooled order the flag vectors are indexed by).
fn collect_poses(
    trajectory_metrics: &[Option<EpisodeTrajectoryMetrics>],
    extract: impl Fn(&EpisodeTrajectoryMetrics) -> &[f32],
) -> Vec<(usize, &[f32])> {
    trajectory_metrics
        .iter()
        .enumerate()
        .filter_map(|(position, metrics)| {
            metrics.as_ref().and_then(|metrics| {
                let pose = extract(metrics);
                (!pose.is_empty()).then_some((position, pose))
            })
        })
        .collect()
}

/// Flags `start_pose`/`end_pose` on episodes whose first/last JOINT-state pose
/// is an IQR outlier by distance from the dataset mean start/end pose. Returns
/// whether the start and end channels each had enough measured poses to fence.
fn flag_joint_endpoint_outliers(
    trajectory_metrics: Option<&[Option<EpisodeTrajectoryMetrics>]>,
    iqr_k: f32,
    flags_by_episode: &mut [Vec<ConsistencyMetric>],
) -> (bool, bool) {
    let Some(metrics) = trajectory_metrics else {
        return (false, false);
    };
    let start_poses = collect_poses(metrics, |metrics| metrics.start_pose.as_slice());
    let end_poses = collect_poses(metrics, |metrics| metrics.end_pose.as_slice());
    let start_available = start_poses.len() >= MIN_EPISODES_FOR_IQR;
    let end_available = end_poses.len() >= MIN_EPISODES_FOR_IQR;
    flag_pose_distance_outliers(
        &start_poses,
        iqr_k,
        ConsistencyMetric::StartPose,
        flags_by_episode,
    );
    flag_pose_distance_outliers(
        &end_poses,
        iqr_k,
        ConsistencyMetric::EndPose,
        flags_by_episode,
    );
    (start_available, end_available)
}

/// Flags `visual_start`/`visual_end` on episodes whose pooled first/last frame
/// embedding is an IQR outlier by `1 - cosine` from the dataset centroid-of-
/// firsts / centroid-of-lasts. Returns whether each channel had enough episodes
/// to fence.
fn flag_visual_endpoint_outliers(
    pooled_vectors: &[PooledEpisodeVector],
    visual_endpoints: &BTreeMap<u32, EpisodeVisualEndpoints>,
    embedding_dimension: usize,
    iqr_k: f32,
    flags_by_episode: &mut [Vec<ConsistencyMetric>],
) -> (bool, bool) {
    let firsts = collect_visual_endpoints(pooled_vectors, visual_endpoints, |endpoints| {
        endpoints.first.as_slice()
    });
    let lasts = collect_visual_endpoints(pooled_vectors, visual_endpoints, |endpoints| {
        endpoints.last.as_slice()
    });
    let start_available = firsts.len() >= MIN_EPISODES_FOR_IQR;
    let end_available = lasts.len() >= MIN_EPISODES_FOR_IQR;
    flag_centroid_deviation_outliers(
        &firsts,
        embedding_dimension,
        iqr_k,
        ConsistencyMetric::VisualStart,
        flags_by_episode,
    );
    flag_centroid_deviation_outliers(
        &lasts,
        embedding_dimension,
        iqr_k,
        ConsistencyMetric::VisualEnd,
        flags_by_episode,
    );
    (start_available, end_available)
}

/// Per-episode VISUAL endpoint deviation for EVERY episode that has a first
/// and/or last sampled frame — the `1 - cosine` of its pooled first/last frame
/// from the dataset's centroid-of-firsts / centroid-of-lasts. Uses the SAME
/// centroids the `visual_start`/`visual_end` IQR flags fence against
/// ([`flag_centroid_deviation_outliers`]), so a contact-sheet rank and an
/// outlier flag agree. Unlike the flags, this reports ALL episodes (the contact
/// sheet ranks the whole dataset, not just outliers).
fn visual_endpoint_deviations(
    pooled_vectors: &[PooledEpisodeVector],
    visual_endpoints: &BTreeMap<u32, EpisodeVisualEndpoints>,
    embedding_dimension: usize,
) -> Vec<EpisodeEndpointDeviation> {
    let firsts = collect_visual_endpoints(pooled_vectors, visual_endpoints, |endpoints| {
        endpoints.first.as_slice()
    });
    let lasts = collect_visual_endpoints(pooled_vectors, visual_endpoints, |endpoints| {
        endpoints.last.as_slice()
    });
    if firsts.is_empty() && lasts.is_empty() {
        return Vec::new();
    }
    let mut start_deviation = vec![0.0_f32; pooled_vectors.len()];
    let mut end_deviation = vec![0.0_f32; pooled_vectors.len()];
    let mut has_endpoint = vec![false; pooled_vectors.len()];
    fill_centroid_deviations(
        &firsts,
        embedding_dimension,
        &mut start_deviation,
        &mut has_endpoint,
    );
    fill_centroid_deviations(
        &lasts,
        embedding_dimension,
        &mut end_deviation,
        &mut has_endpoint,
    );
    pooled_vectors
        .iter()
        .enumerate()
        .filter_map(|(position, pooled)| {
            has_endpoint[position].then_some(EpisodeEndpointDeviation {
                episode_index: pooled.episode_index,
                visual_start_deviation: start_deviation[position],
                visual_end_deviation: end_deviation[position],
            })
        })
        .collect()
}

/// Writes each tagged vector's `1 - cosine` from the group's renormalized-mean
/// centroid into `deviation[position]` and marks `has_endpoint[position]` — the
/// non-flagging companion of [`flag_centroid_deviation_outliers`].
fn fill_centroid_deviations(
    vectors: &[(usize, &[f32])],
    embedding_dimension: usize,
    deviation: &mut [f32],
    has_endpoint: &mut [bool],
) {
    if vectors.is_empty() {
        return;
    }
    let slices: Vec<&[f32]> = vectors.iter().map(|(_, vector)| *vector).collect();
    let centroid = renormalized_mean(&slices, embedding_dimension);
    for (position, vector) in vectors {
        deviation[*position] = 1.0 - unit_cosine(vector, &centroid);
        has_endpoint[*position] = true;
    }
}

/// Collects the non-empty visual endpoint vectors one `extract` picks out, each
/// tagged with its episode's POSITION in `pooled_vectors` (the pooled order the
/// flag vectors are indexed by).
fn collect_visual_endpoints<'endpoints>(
    pooled_vectors: &[PooledEpisodeVector],
    visual_endpoints: &'endpoints BTreeMap<u32, EpisodeVisualEndpoints>,
    extract: impl Fn(&EpisodeVisualEndpoints) -> &[f32],
) -> Vec<(usize, &'endpoints [f32])> {
    pooled_vectors
        .iter()
        .enumerate()
        .filter_map(|(position, pooled)| {
            visual_endpoints
                .get(&pooled.episode_index)
                .and_then(|endpoints| {
                    let vector = extract(endpoints);
                    (!vector.is_empty()).then_some((position, vector))
                })
        })
        .collect()
}

/// IQR-flags episodes whose pose is an outlier by Euclidean distance from the
/// component-wise (finite) mean pose. Shared by the trajectory `final_pose`
/// signal and the joint `start_pose`/`end_pose` endpoint signals.
fn flag_pose_distance_outliers(
    poses: &[(usize, &[f32])],
    iqr_k: f32,
    flag_name: ConsistencyMetric,
    flags_by_episode: &mut [Vec<ConsistencyMetric>],
) {
    let Some(mean_pose) = mean_pose(poses) else {
        return;
    };
    let distances: Vec<(usize, f32)> = poses
        .iter()
        .map(|(position, pose)| {
            // Distances are small; f64 -> f32 rounding is the intended precision.
            #[allow(clippy::cast_possible_truncation)]
            let distance = vector_difference_l2_norm(pose, &mean_pose) as f32;
            (*position, distance)
        })
        .collect();
    flag_iqr_outliers(&distances, iqr_k, flag_name, flags_by_episode);
}

/// IQR-flags episodes whose unit vector is an outlier by `1 - cosine` from the
/// group's renormalized-mean centroid (the visual-axis deviation convention).
fn flag_centroid_deviation_outliers(
    vectors: &[(usize, &[f32])],
    embedding_dimension: usize,
    iqr_k: f32,
    flag_name: ConsistencyMetric,
    flags_by_episode: &mut [Vec<ConsistencyMetric>],
) {
    if vectors.is_empty() {
        return;
    }
    let slices: Vec<&[f32]> = vectors.iter().map(|(_, vector)| *vector).collect();
    let centroid = renormalized_mean(&slices, embedding_dimension);
    let deviations: Vec<(usize, f32)> = vectors
        .iter()
        .map(|(position, vector)| (*position, 1.0 - unit_cosine(vector, &centroid)))
        .collect();
    flag_iqr_outliers(&deviations, iqr_k, flag_name, flags_by_episode);
}

/// Appends `flag_name` to every episode whose value falls outside the IQR
/// fence `[Q1 - k*IQR, Q3 + k*IQR]`. A distribution smaller than
/// [`MIN_EPISODES_FOR_IQR`] is left unflagged.
///
/// A non-finite value (a NaN/inf metric derived from a corrupt action row) is
/// flagged EXPLICITLY and excluded from the quartile input: left in, it would
/// sort as the maximum under `total_cmp` yet never trip the fence (all
/// comparisons against NaN are false), so the corrupt episode would silently
/// escape flagging while distorting Q3 on small N.
fn flag_iqr_outliers(
    values: &[(usize, f32)],
    iqr_k: f32,
    flag_name: ConsistencyMetric,
    flags_by_episode: &mut [Vec<ConsistencyMetric>],
) {
    let mut finite_values: Vec<(usize, f32)> = Vec::with_capacity(values.len());
    for &(position, value) in values {
        if value.is_finite() {
            finite_values.push((position, value));
        } else {
            flags_by_episode[position].push(flag_name);
        }
    }
    let Some((lower_fence, upper_fence)) = iqr_fence(&finite_values, iqr_k) else {
        return;
    };
    for &(position, value) in &finite_values {
        if value < lower_fence || value > upper_fence {
            flags_by_episode[position].push(flag_name);
        }
    }
}

/// The IQR fence `[Q1 - k*IQR, Q3 + k*IQR]` of `values` (assumed finite), or
/// `None` when there are too few episodes for a stable estimate OR the metric
/// is effectively constant.
///
/// The near-constant guard uses the full RANGE (max - min) rather than the IQR
/// so a metric whose bulk shares one value but has a genuine far outlier (IQR
/// ~0, range large) still flags that outlier, while trivial floating-point
/// jitter across an otherwise-constant metric raises nothing (see
/// [`MIN_METRIC_SPREAD_RELATIVE`]).
fn iqr_fence(values: &[(usize, f32)], iqr_k: f32) -> Option<(f32, f32)> {
    if values.len() < MIN_EPISODES_FOR_IQR {
        return None;
    }
    let mut sorted: Vec<f32> = values.iter().map(|(_, value)| *value).collect();
    sorted.sort_by(f32::total_cmp);
    let minimum = sorted[0];
    let maximum = sorted[sorted.len() - 1];
    let value_range = maximum - minimum;
    let magnitude = minimum.abs().max(maximum.abs());
    if value_range <= MIN_METRIC_SPREAD_RELATIVE * magnitude {
        return None;
    }
    let first_quartile = percentile(&sorted, 0.25);
    let third_quartile = percentile(&sorted, 0.75);
    let interquartile_range = third_quartile - first_quartile;
    Some((
        first_quartile - iqr_k * interquartile_range,
        third_quartile + iqr_k * interquartile_range,
    ))
}

/// Linear-interpolation percentile of an ascending-sorted, non-empty slice
/// (`fraction` in `[0, 1]`).
fn percentile(sorted_values: &[f32], fraction: f32) -> f32 {
    debug_assert!(!sorted_values.is_empty());
    if sorted_values.len() == 1 {
        return sorted_values[0];
    }
    // The rank index cannot exceed the slice length for fraction in [0, 1].
    #[allow(clippy::cast_precision_loss)]
    let rank = fraction * (sorted_values.len() as f32 - 1.0);
    let lower_index = rank.floor();
    let upper_index = rank.ceil();
    // Both indices are within bounds by construction.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (lower, upper) = (lower_index as usize, upper_index as usize);
    let interpolation_weight = rank - lower_index;
    sorted_values[lower] * (1.0 - interpolation_weight)
        + sorted_values[upper] * interpolation_weight
}

/// Component-wise mean of `poses` (over their common length), averaging only the
/// FINITE contributors per component so one corrupt (NaN/inf) pose cannot poison
/// the whole mean into NaN. `None` when there are no poses. Shared by the
/// `final_pose`, `start_pose`, and `end_pose` signals.
fn mean_pose(poses: &[(usize, &[f32])]) -> Option<Vec<f32>> {
    let common_length = poses
        .iter()
        .map(|(_, pose)| pose.len())
        .min()
        .filter(|length| *length > 0)?;
    let mut component_sums = vec![0.0_f64; common_length];
    let mut component_counts = vec![0_u64; common_length];
    for (_, pose) in poses {
        for ((component_sum, component_count), component) in component_sums
            .iter_mut()
            .zip(component_counts.iter_mut())
            .zip(*pose)
        {
            if component.is_finite() {
                *component_sum += f64::from(*component);
                *component_count += 1;
            }
        }
    }
    // Pose counts are tiny relative to f32/f64 precision.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    Some(
        component_sums
            .into_iter()
            .zip(component_counts)
            .map(|(component_sum, component_count)| {
                if component_count == 0 {
                    0.0
                } else {
                    (component_sum / component_count as f64) as f32
                }
            })
            .collect(),
    )
}

/// Mean of `values` in f64, rounded to f32; `0.0` for an empty slice.
fn mean_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let sum: f64 = values.iter().map(|value| f64::from(*value)).sum();
    // Episode counts are tiny relative to f64 precision.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    {
        (sum / values.len() as f64) as f32
    }
}

/// Clamps a score to the reported `[0, 1]` range.
fn clamp_unit(value: f32) -> f32 {
    value.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pooled(episode_index: u32, vector: Vec<f32>) -> PooledEpisodeVector {
        PooledEpisodeVector {
            episode_index,
            vector,
        }
    }

    fn unit(components: &[f32]) -> Vec<f32> {
        let norm: f32 = components
            .iter()
            .map(|component| component * component)
            .sum::<f32>()
            .sqrt();
        components
            .iter()
            .map(|component| component / norm)
            .collect()
    }

    /// The pure report-builder tests supply no frames table, so the visual
    /// endpoint channel is absent.
    fn no_visual_endpoints() -> BTreeMap<u32, EpisodeVisualEndpoints> {
        BTreeMap::new()
    }

    /// One episode's visual endpoints from explicit first/last unit vectors.
    fn visual_endpoints(first: Vec<f32>, last: Vec<f32>) -> EpisodeVisualEndpoints {
        EpisodeVisualEndpoints { first, last }
    }

    #[test]
    fn a_tight_cluster_scores_high_visual_consistency() {
        let pooled_vectors = vec![
            pooled(0, unit(&[1.0, 0.00, 0.0])),
            pooled(1, unit(&[1.0, 0.01, 0.0])),
            pooled(2, unit(&[1.0, 0.02, 0.0])),
            pooled(3, unit(&[1.0, 0.015, 0.0])),
        ];
        let report = build_consistency_report(
            &pooled_vectors,
            3,
            None,
            &no_visual_endpoints(),
            &ConsistencyParams::default(),
        );
        assert_eq!(report.episode_count, 4);
        assert!(
            report.visual_consistency > 0.99,
            "a tight cluster is highly consistent: {}",
            report.visual_consistency
        );
        assert!(!report.trajectory_available);
        // Overall equals the visual axis when trajectory data is unavailable.
        assert!((report.overall_consistency - report.visual_consistency).abs() < 1e-6);
    }

    #[test]
    fn an_off_centroid_episode_tops_the_least_consistent_ranking() {
        let pooled_vectors = vec![
            pooled(0, unit(&[1.0, 0.0, 0.0])),
            pooled(1, unit(&[1.0, 0.0, 0.0])),
            pooled(2, unit(&[1.0, 0.0, 0.0])),
            // The injected outlier points in a different direction entirely.
            pooled(3, unit(&[0.0, 1.0, 0.0])),
        ];
        let report = build_consistency_report(
            &pooled_vectors,
            3,
            None,
            &no_visual_endpoints(),
            &ConsistencyParams::default(),
        );
        assert_eq!(
            report.least_consistent[0].episode_index, 3,
            "the off-centroid episode must rank most-inconsistent"
        );
        assert!(
            report.least_consistent[0].visual_deviation
                > report.least_consistent[1].visual_deviation,
            "the outlier's visual deviation must exceed the cluster's"
        );
        // The tight cluster members are far more consistent than the outlier.
        assert!(report.visual_consistency < 1.0);
    }

    #[test]
    fn endpoint_deviations_rank_every_episode_by_visual_endpoint_distance() {
        // Three episodes share a start/end view; a fourth's LAST frame points
        // elsewhere, so it must carry the largest end deviation while all report
        // an entry (the contact sheet ranks the whole dataset, not just outliers).
        let pooled_vectors = vec![
            pooled(0, unit(&[1.0, 0.0, 0.0])),
            pooled(1, unit(&[1.0, 0.0, 0.0])),
            pooled(2, unit(&[1.0, 0.0, 0.0])),
            pooled(3, unit(&[1.0, 0.0, 0.0])),
        ];
        let mut endpoints = BTreeMap::new();
        for episode_index in 0..3 {
            endpoints.insert(
                episode_index,
                visual_endpoints(unit(&[1.0, 0.0, 0.0]), unit(&[0.0, 1.0, 0.0])),
            );
        }
        // Episode 3's last frame disagrees with the centroid-of-lasts.
        endpoints.insert(
            3,
            visual_endpoints(unit(&[1.0, 0.0, 0.0]), unit(&[0.0, 0.0, 1.0])),
        );

        let report = build_consistency_report(
            &pooled_vectors,
            3,
            None,
            &endpoints,
            &ConsistencyParams::default(),
        );

        assert_eq!(
            report.endpoint_deviations.len(),
            4,
            "every episode with endpoints is ranked, not just outliers"
        );
        let deviation_of = |episode_index: u32| {
            report
                .endpoint_deviations
                .iter()
                .find(|deviation| deviation.episode_index == episode_index)
                .expect("episode present")
        };
        // The agreeing episodes' start frames are identical → ~0 start deviation.
        assert!(deviation_of(0).visual_start_deviation < 1e-4);
        // The odd-one-out has the largest end deviation of all four.
        let worst_end = report
            .endpoint_deviations
            .iter()
            .max_by(|left, right| {
                left.visual_end_deviation
                    .total_cmp(&right.visual_end_deviation)
            })
            .expect("non-empty");
        assert_eq!(worst_end.episode_index, 3);
        assert!(deviation_of(3).magnitude() > deviation_of(0).magnitude());
    }

    #[test]
    fn outlier_limit_truncates_the_ranking() {
        #[allow(clippy::cast_precision_loss)]
        let pooled_vectors: Vec<PooledEpisodeVector> = (0..10)
            .map(|episode_index| {
                pooled(
                    episode_index,
                    unit(&[1.0, 0.01 * episode_index as f32, 0.0]),
                )
            })
            .collect();
        let params = ConsistencyParams {
            outlier_limit: 3,
            iqr_k: 1.5,
        };
        let report =
            build_consistency_report(&pooled_vectors, 3, None, &no_visual_endpoints(), &params);
        assert_eq!(report.least_consistent.len(), 3);
    }

    /// Builds `Some` metrics for an episode from explicit scalar values (final
    /// pose defaults to a shared vector so it never flags on its own).
    fn trajectory(
        duration_secs: f32,
        mean_jerk: f32,
        peak_velocity: f32,
        motionless_fraction: f32,
    ) -> Option<EpisodeTrajectoryMetrics> {
        Some(EpisodeTrajectoryMetrics {
            duration_secs,
            mean_jerk,
            peak_velocity,
            motionless_fraction,
            final_pose: vec![0.0, 0.0],
            // The scalar-metric tests leave the joint endpoint channel absent.
            start_pose: Vec::new(),
            end_pose: Vec::new(),
            resampled_action: Vec::new(),
        })
    }

    /// Like [`trajectory`] but with explicit start/end joint poses, for the
    /// endpoint-channel tests.
    fn trajectory_with_poses(
        start_pose: Vec<f32>,
        end_pose: Vec<f32>,
    ) -> Option<EpisodeTrajectoryMetrics> {
        Some(EpisodeTrajectoryMetrics {
            duration_secs: 5.0,
            mean_jerk: 0.1,
            peak_velocity: 0.2,
            motionless_fraction: 0.1,
            final_pose: vec![0.0, 0.0],
            start_pose,
            end_pose,
            resampled_action: Vec::new(),
        })
    }

    #[test]
    fn a_jerky_long_episode_is_flagged_as_a_trajectory_outlier() {
        // Seven calm episodes plus one that is both far longer and far jerkier.
        let mut metrics: Vec<Option<EpisodeTrajectoryMetrics>> =
            (0..7).map(|_| trajectory(5.0, 0.1, 0.2, 0.1)).collect();
        metrics.push(trajectory(60.0, 9.0, 0.2, 0.1));

        let flags = flag_trajectory_outliers(&metrics, 1.5);
        assert!(
            flags[7].contains(&ConsistencyMetric::Duration),
            "the long episode must be flagged on duration: {:?}",
            flags[7]
        );
        assert!(
            flags[7].contains(&ConsistencyMetric::Jerk),
            "the jerky episode must be flagged on jerk: {:?}",
            flags[7]
        );
        // The calm episodes stay within the fence.
        assert!(flags[0].is_empty(), "calm episodes must not be flagged");
    }

    #[test]
    fn trajectory_axis_lowers_consistency_and_ranks_the_outlier_first() {
        // Identical pooled vectors -> the visual axis is perfectly consistent,
        // so any drop must come from the trajectory axis.
        let pooled_vectors: Vec<PooledEpisodeVector> = (0..8)
            .map(|episode_index| pooled(episode_index, unit(&[1.0, 0.0, 0.0])))
            .collect();
        let mut trajectory_metrics: Vec<Option<EpisodeTrajectoryMetrics>> =
            (0..7).map(|_| trajectory(5.0, 0.1, 0.2, 0.1)).collect();
        trajectory_metrics.push(trajectory(60.0, 9.0, 5.0, 0.9));

        let report = build_consistency_report(
            &pooled_vectors,
            3,
            Some(&trajectory_metrics),
            &no_visual_endpoints(),
            &ConsistencyParams::default(),
        );
        assert!(report.trajectory_available);
        assert!(
            report.visual_consistency > 0.999,
            "identical vectors are visually consistent"
        );
        // Exactly one of eight episodes is flagged.
        assert!((report.trajectory_consistency - 7.0 / 8.0).abs() < 1e-6);
        assert!(report.overall_consistency < report.visual_consistency);
        assert_eq!(
            report.least_consistent[0].episode_index, 7,
            "the trajectory outlier must rank first"
        );
        assert!(!report.least_consistent[0].trajectory_flags.is_empty());
    }

    #[test]
    fn percentile_interpolates_between_ranks() {
        let sorted = [0.0_f32, 10.0, 20.0, 30.0, 40.0];
        assert!((percentile(&sorted, 0.0) - 0.0).abs() < 1e-6);
        assert!((percentile(&sorted, 1.0) - 40.0).abs() < 1e-6);
        assert!((percentile(&sorted, 0.5) - 20.0).abs() < 1e-6);
        assert!((percentile(&sorted, 0.25) - 10.0).abs() < 1e-6);
    }

    #[test]
    fn too_few_measured_trajectory_episodes_report_the_axis_unavailable() {
        // Five episodes declare a trajectory feature but only THREE (below
        // MIN_EPISODES_FOR_IQR) carry actual metrics: the axis must be
        // unavailable rather than reporting a misleading 1.0.
        let pooled_vectors: Vec<PooledEpisodeVector> = (0..5)
            .map(|index| pooled(index, unit(&[1.0, 0.0, 0.0])))
            .collect();
        let trajectory_metrics: Vec<Option<EpisodeTrajectoryMetrics>> = vec![
            trajectory(5.0, 0.1, 0.2, 0.1),
            trajectory(5.0, 0.1, 0.2, 0.1),
            trajectory(5.0, 0.1, 0.2, 0.1),
            None,
            None,
        ];
        let report = build_consistency_report(
            &pooled_vectors,
            3,
            Some(&trajectory_metrics),
            &no_visual_endpoints(),
            &ConsistencyParams::default(),
        );
        assert!(
            !report.trajectory_available,
            "3 measured episodes is below MIN_EPISODES_FOR_IQR (4)"
        );
        assert!(
            (report.trajectory_consistency - report.visual_consistency).abs() < 1e-6,
            "an unavailable trajectory axis mirrors the visual score, not 1.0"
        );
        assert!(
            (report.overall_consistency - report.visual_consistency).abs() < 1e-6,
            "overall equals the visual axis when the trajectory axis is unavailable"
        );
    }

    #[test]
    fn a_consistent_dataset_reports_no_least_consistent_outliers() {
        // Identical pooled vectors, no trajectory axis: nothing deviates, so the
        // least-consistent list is empty (the UI's "no outliers" state).
        let pooled_vectors: Vec<PooledEpisodeVector> = (0..6)
            .map(|index| pooled(index, unit(&[1.0, 0.0, 0.0])))
            .collect();
        let report = build_consistency_report(
            &pooled_vectors,
            3,
            None,
            &no_visual_endpoints(),
            &ConsistencyParams::default(),
        );
        assert!(report.visual_consistency > 0.999);
        assert!(
            report.least_consistent.is_empty(),
            "a perfectly consistent dataset surfaces no outliers: {:?}",
            report.least_consistent
        );
    }

    #[test]
    fn injecting_one_jerky_episode_makes_it_the_only_least_consistent() {
        // Identical pooled vectors -> the visual axis contributes nothing; only
        // the single trajectory outlier is a genuine outlier.
        let pooled_vectors: Vec<PooledEpisodeVector> = (0..8)
            .map(|index| pooled(index, unit(&[1.0, 0.0, 0.0])))
            .collect();
        let mut trajectory_metrics: Vec<Option<EpisodeTrajectoryMetrics>> =
            (0..7).map(|_| trajectory(5.0, 0.1, 0.2, 0.1)).collect();
        trajectory_metrics.push(trajectory(60.0, 9.0, 5.0, 0.9));

        let report = build_consistency_report(
            &pooled_vectors,
            3,
            Some(&trajectory_metrics),
            &no_visual_endpoints(),
            &ConsistencyParams::default(),
        );
        assert_eq!(
            report.least_consistent.len(),
            1,
            "only the injected outlier is a genuine outlier: {:?}",
            report.least_consistent
        );
        assert_eq!(report.least_consistent[0].episode_index, 7);
        assert!(!report.least_consistent[0].trajectory_flags.is_empty());
    }

    #[test]
    fn a_non_finite_metric_flags_the_corrupt_episode() {
        // A NaN-derived metric must surface the corrupt episode rather than
        // sorting as the max and silently escaping the IQR fence.
        let mut metrics: Vec<Option<EpisodeTrajectoryMetrics>> =
            (0..7).map(|_| trajectory(5.0, 0.1, 0.2, 0.1)).collect();
        metrics.push(Some(EpisodeTrajectoryMetrics {
            duration_secs: 5.0,
            mean_jerk: f32::NAN,
            peak_velocity: 0.2,
            motionless_fraction: 0.1,
            final_pose: vec![0.0, 0.0],
            start_pose: Vec::new(),
            end_pose: Vec::new(),
            resampled_action: Vec::new(),
        }));

        let flags = flag_trajectory_outliers(&metrics, 1.5);
        assert!(
            flags[7].contains(&ConsistencyMetric::Jerk),
            "a non-finite jerk must flag the corrupt episode: {:?}",
            flags[7]
        );
        assert!(flags[0].is_empty(), "the calm episodes stay unflagged");
    }

    #[test]
    fn a_near_constant_metric_raises_no_flags() {
        // Every episode shares a duration bar negligible float jitter; the
        // collapsed IQR fence must not flag the jitter as an outlier.
        let mut metrics: Vec<Option<EpisodeTrajectoryMetrics>> =
            (0..8).map(|_| trajectory(5.0, 0.1, 0.2, 0.1)).collect();
        metrics[3] = Some(EpisodeTrajectoryMetrics {
            duration_secs: 5.000_001,
            mean_jerk: 0.1,
            peak_velocity: 0.2,
            motionless_fraction: 0.1,
            final_pose: vec![0.0, 0.0],
            start_pose: Vec::new(),
            end_pose: Vec::new(),
            resampled_action: Vec::new(),
        });

        let flags = flag_trajectory_outliers(&metrics, 1.5);
        assert!(
            flags.iter().all(Vec::is_empty),
            "a near-constant metric must raise no flags: {flags:?}"
        );
    }

    /// One 1-D frame value at `value`.
    #[allow(clippy::cast_precision_loss)]
    fn frame(value: i32) -> Vec<f32> {
        vec![value as f32]
    }

    /// Timestamps at `fps` for `frame_count` frames.
    #[allow(clippy::cast_precision_loss)]
    fn timestamps_at(frame_count: usize, fps: f32) -> Vec<f32> {
        (0..frame_count).map(|frame| frame as f32 / fps).collect()
    }

    #[test]
    fn localizes_a_motionless_span_to_its_time_window() {
        // Frames 0..4 ramp (moving), frames 4..14 hold at value 4 (motionless),
        // at 10 Hz -> the still stretch spans t = 0.4s .. 1.4s.
        let mut steps: Vec<Vec<f32>> = (0..5).map(frame).collect();
        steps.extend(std::iter::repeat_n(frame(4), 10));
        let timestamps = timestamps_at(steps.len(), 10.0);
        let duration = *timestamps.last().unwrap();

        let segments = localize_episode_trajectory(&steps, &timestamps, duration, &[]);
        let motionless = segments
            .iter()
            .find(|segment| segment.metric == ConsistencyMetric::MotionlessFraction)
            .expect("a motionless span must be localized");
        assert!(
            (motionless.start_sec - 0.4).abs() < 1e-4,
            "motionless span should start at 0.4s, got {}",
            motionless.start_sec
        );
        assert!(
            (motionless.end_sec - 1.4).abs() < 1e-4,
            "motionless span should end at 1.4s, got {}",
            motionless.end_sec
        );
    }

    #[test]
    fn localizes_a_jerk_spike_to_its_time_window() {
        // A constant-velocity ramp (zero jerk everywhere) with a single bump at
        // frame 12: the second-difference spike lands around t = 1.2s at 10 Hz.
        let mut steps: Vec<Vec<f32>> = (0..24).map(frame).collect();
        steps[12] = frame(13);
        let timestamps = timestamps_at(steps.len(), 10.0);
        let duration = *timestamps.last().unwrap();

        let segments = localize_episode_trajectory(&steps, &timestamps, duration, &[]);
        let jerk = segments
            .iter()
            .find(|segment| segment.metric == ConsistencyMetric::Jerk)
            .expect("a jerk spike must be localized");
        assert!(
            jerk.start_sec <= 1.2 && jerk.end_sec >= 1.2,
            "jerk span [{}, {}] should cover the bump at 1.2s",
            jerk.start_sec,
            jerk.end_sec
        );
        // A ramp with one bump has no long still stretch to flag.
        assert!(
            !segments
                .iter()
                .any(|segment| segment.metric == ConsistencyMetric::MotionlessFraction),
            "a steadily moving episode has no motionless span: {segments:?}"
        );
    }

    #[test]
    fn a_uniform_trajectory_raises_no_localized_segments() {
        // Constant velocity, no stops, no spikes: nothing to highlight.
        let steps: Vec<Vec<f32>> = (0..30).map(frame).collect();
        let timestamps = timestamps_at(steps.len(), 10.0);
        let duration = *timestamps.last().unwrap();
        let segments = localize_episode_trajectory(&steps, &timestamps, duration, &[]);
        assert!(
            segments.is_empty(),
            "a uniform ramp should localize nothing: {segments:?}"
        );
    }

    #[test]
    fn a_non_finite_velocity_terminates_and_yields_sane_segments() {
        // A NaN frame dropped into an otherwise steady ramp makes the velocities
        // and jerks around it non-finite. Before the guards, the motionless and
        // jerk scanners spun forever on the NaN (it satisfies neither the skip
        // nor the run condition, so the index never advanced). The scan must now
        // terminate and every localized span must stay finite and ordered.
        let mut steps: Vec<Vec<f32>> = (0..30).map(frame).collect();
        steps[15] = vec![f32::NAN];
        let timestamps = timestamps_at(steps.len(), 10.0);
        let duration = *timestamps.last().unwrap();

        // Reaching this assertion at all proves the loops terminated.
        let segments = localize_episode_trajectory(&steps, &timestamps, duration, &[]);
        for segment in &segments {
            assert!(
                segment.start_sec.is_finite() && segment.end_sec.is_finite(),
                "a localized span must have finite bounds: {segment:?}"
            );
            assert!(
                segment.end_sec >= segment.start_sec,
                "a localized span must be ordered: {segment:?}"
            );
            assert!(
                segment.start_sec >= 0.0 && segment.end_sec <= duration + 1e-3,
                "a localized span must lie within [0, duration]: {segment:?}"
            );
        }
    }

    #[test]
    fn a_non_finite_jerk_series_does_not_hang_the_jerk_scanner() {
        // A NaN in the jerk series would poison the mean/std (and thus the spike
        // threshold) into NaN, making every comparison false and the scanner
        // loop forever. Finite-only stats plus the in-scan guard must terminate.
        let jerks = vec![0.1, 0.1, f64::NAN, 0.1, 9.0, 0.1];
        let timestamps = timestamps_at(jerks.len() + 2, 10.0);
        let mut segments = Vec::new();
        // Termination is the assertion; a spike may or may not be found.
        append_jerk_segments(&jerks, &timestamps, &mut segments);
        for segment in &segments {
            assert!(segment.start_sec.is_finite() && segment.end_sec.is_finite());
            assert!(segment.end_sec >= segment.start_sec);
        }
    }

    #[test]
    fn distinct_metrics_preserve_first_seen_order_without_duplicates() {
        let segments = vec![
            ConsistencySegment {
                metric: ConsistencyMetric::MotionlessFraction,
                start_sec: 0.0,
                end_sec: 1.0,
                detail: String::new(),
            },
            ConsistencySegment {
                metric: ConsistencyMetric::Jerk,
                start_sec: 2.0,
                end_sec: 2.2,
                detail: String::new(),
            },
            ConsistencySegment {
                metric: ConsistencyMetric::MotionlessFraction,
                start_sec: 3.0,
                end_sec: 4.0,
                detail: String::new(),
            },
        ];
        assert_eq!(
            distinct_metrics_in_order(&segments),
            vec![
                ConsistencyMetric::MotionlessFraction,
                ConsistencyMetric::Jerk
            ]
        );
    }

    #[test]
    fn an_off_start_pose_is_flagged_start_pose_and_an_off_end_pose_is_flagged_end_pose() {
        // Eight visually identical episodes; seven share a start and end joint
        // pose, one has a wildly off START pose and another a wildly off END
        // pose. The joint endpoint channel must flag each on its own signal.
        let pooled_vectors: Vec<PooledEpisodeVector> = (0..8)
            .map(|index| pooled(index, unit(&[1.0, 0.0, 0.0])))
            .collect();
        let mut metrics: Vec<Option<EpisodeTrajectoryMetrics>> = (0..8)
            .map(|_| trajectory_with_poses(vec![0.0, 0.0], vec![1.0, 1.0]))
            .collect();
        metrics[6] = trajectory_with_poses(vec![9.0, 9.0], vec![1.0, 1.0]);
        metrics[7] = trajectory_with_poses(vec![0.0, 0.0], vec![9.0, 9.0]);

        let report = build_consistency_report(
            &pooled_vectors,
            3,
            Some(&metrics),
            &no_visual_endpoints(),
            &ConsistencyParams::default(),
        );
        assert!(
            report.endpoint_available,
            "8 measured poses clears MIN_EPISODES_FOR_IQR"
        );
        let episode6 = report
            .least_consistent
            .iter()
            .find(|episode| episode.episode_index == 6)
            .expect("the off-start-pose episode must surface");
        assert!(
            episode6
                .endpoint_flags
                .contains(&ConsistencyMetric::StartPose),
            "the off start pose must flag start_pose: {:?}",
            episode6.endpoint_flags
        );
        assert!(
            !episode6
                .endpoint_flags
                .contains(&ConsistencyMetric::EndPose)
        );
        let episode7 = report
            .least_consistent
            .iter()
            .find(|episode| episode.episode_index == 7)
            .expect("the off-end-pose episode must surface");
        assert!(
            episode7
                .endpoint_flags
                .contains(&ConsistencyMetric::EndPose),
            "the off end pose must flag end_pose: {:?}",
            episode7.endpoint_flags
        );
        // Two of eight episodes disagree on an endpoint.
        assert!((report.endpoint_consistency - 6.0 / 8.0).abs() < 1e-6);
    }

    #[test]
    fn an_off_start_view_is_flagged_visual_start() {
        // Identical pooled vectors and identical last frames; only one episode's
        // FIRST frame looks different, so only `visual_start` may flag.
        let pooled_vectors: Vec<PooledEpisodeVector> = (0..8)
            .map(|index| pooled(index, unit(&[1.0, 0.0, 0.0])))
            .collect();
        let mut endpoints: BTreeMap<u32, EpisodeVisualEndpoints> = (0..8)
            .map(|index| {
                (
                    index,
                    visual_endpoints(unit(&[1.0, 0.0, 0.0]), unit(&[1.0, 0.0, 0.0])),
                )
            })
            .collect();
        endpoints.insert(
            5,
            visual_endpoints(unit(&[0.0, 1.0, 0.0]), unit(&[1.0, 0.0, 0.0])),
        );

        let report = build_consistency_report(
            &pooled_vectors,
            3,
            None,
            &endpoints,
            &ConsistencyParams::default(),
        );
        assert!(
            report.endpoint_available,
            "8 visual endpoints clear the fence"
        );
        let episode5 = report
            .least_consistent
            .iter()
            .find(|episode| episode.episode_index == 5)
            .expect("the off-start-view episode must surface");
        assert!(
            episode5
                .endpoint_flags
                .contains(&ConsistencyMetric::VisualStart),
            "the off start view must flag visual_start: {:?}",
            episode5.endpoint_flags
        );
        assert!(
            !episode5
                .endpoint_flags
                .contains(&ConsistencyMetric::VisualEnd),
            "the last frames all agree, so visual_end must not flag"
        );
    }

    #[test]
    fn a_non_finite_start_pose_flags_the_corrupt_episode_without_poisoning_the_mean() {
        let pooled_vectors: Vec<PooledEpisodeVector> = (0..8)
            .map(|index| pooled(index, unit(&[1.0, 0.0, 0.0])))
            .collect();
        let mut metrics: Vec<Option<EpisodeTrajectoryMetrics>> = (0..8)
            .map(|_| trajectory_with_poses(vec![0.0, 0.0], vec![0.0, 0.0]))
            .collect();
        metrics[4] = trajectory_with_poses(vec![f32::NAN, 0.0], vec![0.0, 0.0]);

        let report = build_consistency_report(
            &pooled_vectors,
            3,
            Some(&metrics),
            &no_visual_endpoints(),
            &ConsistencyParams::default(),
        );
        let corrupt = report
            .least_consistent
            .iter()
            .find(|episode| episode.episode_index == 4)
            .expect("the corrupt episode must surface");
        assert!(
            corrupt
                .endpoint_flags
                .contains(&ConsistencyMetric::StartPose),
            "a non-finite start pose must be flagged: {:?}",
            corrupt.endpoint_flags
        );
        assert!(
            report
                .least_consistent
                .iter()
                .filter(|episode| episode.episode_index != 4)
                .all(|episode| !episode
                    .endpoint_flags
                    .contains(&ConsistencyMetric::StartPose)),
            "the NaN pose must not poison the mean and flag the clean episodes"
        );
    }

    #[test]
    fn endpoint_flags_localize_to_the_head_and_tail_of_the_timeline() {
        // A serieless episode (no steps) still localizes its endpoint flags from
        // the duration alone: start signals at the head, end signals at the tail.
        let flags = vec![ConsistencyMetric::StartPose, ConsistencyMetric::VisualEnd];
        let segments = localize_episode_trajectory(&[], &[], 10.0, &flags);
        let start = segments
            .iter()
            .find(|segment| segment.metric == ConsistencyMetric::StartPose)
            .expect("start_pose localizes a head span");
        assert!((start.start_sec - 0.0).abs() < 1e-6);
        assert!((start.end_sec - ENDPOINT_SEGMENT_SEC).abs() < 1e-6);
        let end = segments
            .iter()
            .find(|segment| segment.metric == ConsistencyMetric::VisualEnd)
            .expect("visual_end localizes a tail span");
        assert!((end.end_sec - 10.0).abs() < 1e-6);
        assert!((end.start_sec - (10.0 - ENDPOINT_SEGMENT_SEC)).abs() < 1e-6);
    }

    /// A manifest whose build markers match [`cached_report`] below, so a
    /// staleness verdict turns solely on the stored report version.
    fn manifest_with_created_at(created_at_unix_secs: u64) -> pareto_index::IndexManifest {
        pareto_index::IndexManifest {
            version: pareto_index::SUPPORTED_MANIFEST_VERSION,
            dataset_root: PathBuf::from("/data/ds"),
            embedding_model_id: "siglip/siglip2-so400m-patch16-384".to_owned(),
            embedding_dimension: 1408,
            sample_fps: 1.0,
            frame_max_dim: 512,
            preview_height: 360,
            cameras_indexed: vec!["observation.images.up".to_owned()],
            total_episodes: 8,
            total_frames_indexed: 40,
            created_at_unix_secs,
            publication_state: pareto_index::IndexPublicationState::Complete,
        }
    }

    /// A cached sidecar whose index markers match [`manifest_with_created_at`],
    /// stamped with the given report version, so only the version can make it
    /// stale.
    fn cached_report(report_version: u32) -> CachedConsistencyReport {
        CachedConsistencyReport {
            index_created_at_unix_secs: 1_760_000_000,
            embedding_model_id: "siglip/siglip2-so400m-patch16-384".to_owned(),
            report_version,
            outlier_limit: 20,
            iqr_k: 1.5,
            report: ConsistencyReport {
                episode_count: 0,
                visual_consistency: 1.0,
                trajectory_consistency: 1.0,
                endpoint_consistency: 1.0,
                overall_consistency: 1.0,
                trajectory_available: false,
                endpoint_available: false,
                least_consistent: Vec::new(),
                endpoint_deviations: Vec::new(),
                variance_heatmap: None,
            },
        }
    }

    /// Assigns each episode a task-group key from `(episode_index, task)` pairs.
    fn task_keys(pairs: &[(u32, &str)]) -> BTreeMap<u32, String> {
        pairs
            .iter()
            .map(|(episode_index, task)| (*episode_index, (*task).to_owned()))
            .collect()
    }

    #[test]
    fn task_scoping_does_not_penalize_a_second_task_for_being_different() {
        // Two tasks, each an internally tight cluster, but pointing in different
        // directions — the multi-task shape task-scoping exists to handle.
        let pooled_vectors = vec![
            pooled(0, unit(&[1.0, 0.00, 0.0])),
            pooled(1, unit(&[1.0, 0.01, 0.0])),
            pooled(2, unit(&[1.0, 0.02, 0.0])),
            pooled(3, unit(&[0.00, 1.0, 0.0])),
            pooled(4, unit(&[0.01, 1.0, 0.0])),
            pooled(5, unit(&[0.02, 1.0, 0.0])),
        ];
        let task_group_keys = task_keys(&[
            (0, "fold"),
            (1, "fold"),
            (2, "fold"),
            (3, "stack"),
            (4, "stack"),
            (5, "stack"),
        ]);

        let whole_dataset = build_consistency_report(
            &pooled_vectors,
            3,
            None,
            &no_visual_endpoints(),
            &ConsistencyParams::default(),
        );
        let task_scoped = build_task_scoped_consistency_report(
            &pooled_vectors,
            3,
            None,
            &no_visual_endpoints(),
            &task_group_keys,
            &ConsistencyParams::default(),
        );

        assert_eq!(task_scoped.episode_count, 6);
        // Whole-dataset scoring mixes the two tasks into one centroid halfway
        // between them, so every episode reads as far from center.
        assert!(
            whole_dataset.visual_consistency < 0.9,
            "mixing two orthogonal tasks depresses the whole-dataset score: {}",
            whole_dataset.visual_consistency
        );
        // Task-scoped scoring measures each episode within its own tight task, so
        // the dataset reads as highly consistent — the fix.
        assert!(
            task_scoped.visual_consistency > 0.99,
            "each task is internally tight, so task-scoped consistency is high: {}",
            task_scoped.visual_consistency
        );
        assert!(task_scoped.visual_consistency > whole_dataset.visual_consistency);
    }

    #[test]
    fn task_scoping_ranks_a_within_task_outlier_top() {
        // Task "fold" is perfectly uniform (no outliers of its own). Task "stack"
        // is tight EXCEPT episode 6, which points elsewhere — a within-task
        // anomaly that must top the merged ranking even though "fold" is the
        // larger, tighter task.
        let pooled_vectors = vec![
            pooled(0, unit(&[1.0, 0.0, 0.0])),
            pooled(1, unit(&[1.0, 0.0, 0.0])),
            pooled(2, unit(&[1.0, 0.0, 0.0])),
            pooled(3, unit(&[0.0, 1.0, 0.0])),
            pooled(4, unit(&[0.0, 1.0, 0.0])),
            pooled(5, unit(&[0.0, 1.0, 0.0])),
            pooled(6, unit(&[0.0, 0.0, 1.0])),
        ];
        let task_group_keys = task_keys(&[
            (0, "fold"),
            (1, "fold"),
            (2, "fold"),
            (3, "stack"),
            (4, "stack"),
            (5, "stack"),
            (6, "stack"),
        ]);

        let report = build_task_scoped_consistency_report(
            &pooled_vectors,
            3,
            None,
            &no_visual_endpoints(),
            &task_group_keys,
            &ConsistencyParams::default(),
        );

        assert_eq!(report.episode_count, 7);
        assert_eq!(
            report.least_consistent[0].episode_index, 6,
            "the within-task anomaly must rank most-inconsistent"
        );
        // The uniform "fold" task contributes no outliers, so every ranked
        // episode belongs to "stack".
        for record in &report.least_consistent {
            assert!(
                (3..=6).contains(&record.episode_index),
                "only the task with internal spread yields outliers, got {}",
                record.episode_index
            );
        }
    }

    #[test]
    fn a_single_task_is_scored_identically_to_the_whole_population() {
        let pooled_vectors = vec![
            pooled(0, unit(&[1.0, 0.0, 0.0])),
            pooled(1, unit(&[1.0, 0.0, 0.0])),
            pooled(2, unit(&[1.0, 0.0, 0.0])),
            pooled(3, unit(&[0.0, 1.0, 0.0])),
        ];
        let whole = build_consistency_report(
            &pooled_vectors,
            3,
            None,
            &no_visual_endpoints(),
            &ConsistencyParams::default(),
        );

        // One declared task: no partition, so the output matches exactly.
        let one_task = build_task_scoped_consistency_report(
            &pooled_vectors,
            3,
            None,
            &no_visual_endpoints(),
            &task_keys(&[(0, "fold"), (1, "fold"), (2, "fold"), (3, "fold")]),
            &ConsistencyParams::default(),
        );
        assert_eq!(one_task, whole);

        // No task metadata at all: every episode shares the empty-key group, so
        // the result is likewise identical to the whole-population build.
        let no_tasks = build_task_scoped_consistency_report(
            &pooled_vectors,
            3,
            None,
            &no_visual_endpoints(),
            &BTreeMap::new(),
            &ConsistencyParams::default(),
        );
        assert_eq!(no_tasks, whole);
    }

    #[test]
    fn a_report_version_mismatch_marks_a_marker_fresh_sidecar_stale() {
        let manifest = manifest_with_created_at(1_760_000_000);

        // Same index build + embedding model AND the current report version:
        // fresh, so the cache is served.
        assert!(
            cached_report(CONSISTENCY_REPORT_VERSION).markers_match(&manifest),
            "matching index markers at the current report version are fresh"
        );

        // Same index markers but an OLDER report version (a binary that changed
        // the schema/logic): stale, forcing a recompute+rewrite even though the
        // dataset/index never changed.
        assert!(
            !cached_report(CONSISTENCY_REPORT_VERSION - 1).markers_match(&manifest),
            "an older report version is stale even when the index markers match"
        );
    }
}

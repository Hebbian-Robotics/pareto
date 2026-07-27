//! Wire-format DTOs for the HTTP API.
//!
//! These are server-owned mirrors of the `pareto-search` / `pareto-index`
//! types: the internal crates stay free of `utoipa` derives, and asset paths
//! are converted from index-relative form into absolute `/assets/...` URLs
//! at this boundary.

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;
use pareto_analytics::ConsistencyMetric;
use pareto_index::{
    Annotation, EpisodeOrder, IndexProgress, OrderingMethod, RepresentativePreviewFrame,
};
use utoipa::ToSchema;

// Shared request and response wire types live in `pareto-api-types` (with its
// `schema` feature for `ToSchema`) and are re-exported here so existing
// `crate::dto::*` references keep resolving. Server-only projections and domain
// conversions remain below; the CLI's output envelope is a separate boundary.
pub use pareto_api_types::{
    AccessResponse, ActionVarianceHeatmapDto, AnnotationDto, AnnotationsResponse, ApiErrorBody,
    AttachDatasetRequest, AttachDatasetResponse, BackfillRequest, Capability, ConsistencyReportDto,
    CoverageRequest, CoverageResponse, CreateAcquisitionJobRequest, CreateAnnotationRequest,
    CreateBackfillRequest, CreateBackfillResponse, CreateConversionJobRequest, CreateExportRequest,
    CreateExportResponse, CreateJobResponse, DatasetConverterRequest, DatasetDetail, DatasetHitDto,
    DatasetSearchResponse, DatasetStatus, DatasetSummary, DatasetsResponse, DuplicateGroupDto,
    DuplicateGroupsResponse, EpisodeConsistencyDto, EpisodeCurationFlagDto, EpisodeHitDto,
    EpisodeNeighborDto, EpisodeSampleStrategyDto, EpisodeScoreDto, EpisodeSelectionManifestDto,
    EpisodeSelectionManifestSchema, ExportJobStatus, ExportReportDto, ExportStatusResponse,
    FrameHitDto, HuggingFaceRepoTypeDto, IndexProgressDto, JobKindDto, JobRecordDto, JobStatusDto,
    JobsResponse, PreparedCamerasRequest, PreviewFrameDto, ProbeCoverageDto,
    ProgressControlPayload, RegisterDatasetRequest, RegisterDatasetResponse, ReindexDatasetRequest,
    RemoveAnnotationResponse, SearchResponse, SetEpisodeCurationFlagRequest,
    SimilarEpisodesResponse, TaskGroupVarianceDto, UpdateDatasetTagsRequest,
};

/// Manifest-derived fields carried only by lifecycle variants with a readable
/// index snapshot.
#[derive(Debug, Clone)]
pub struct DatasetIndexSummary {
    /// Episodes currently readable from the index.
    pub total_episodes: u32,
    /// Present exactly when the index is PARTIAL: the full selection size the
    /// running build is working toward (`total_episodes` of
    /// `target_total_episodes` done so far).
    pub target_total_episodes: Option<u32>,
    /// Frame rows in the index.
    pub total_frames_indexed: u64,
    /// Original `LeRobot` camera keys that were indexed.
    pub cameras_indexed: Vec<String>,
    /// Embedding model the index is married to.
    pub embedding_model_id: String,
    /// Frames sampled per second of episode video.
    pub sample_fps: f64,
}

/// Lifecycle-specific fields in one dataset summary. The tagged variants keep
/// manifest data attached only to states where a readable index exists.
#[derive(Debug, Clone)]
pub enum DatasetSummaryLifecycle {
    Unindexed,
    Indexing { index: Option<DatasetIndexSummary> },
    Indexed { index: DatasetIndexSummary },
    Failed,
}

#[must_use]
pub fn dataset_summary_from_lifecycle(
    id: String,
    tags: Vec<String>,
    lifecycle: DatasetSummaryLifecycle,
) -> DatasetSummary {
    let (status, index) = match lifecycle {
        DatasetSummaryLifecycle::Unindexed => (DatasetStatus::Unindexed, None),
        DatasetSummaryLifecycle::Indexing { index } => (DatasetStatus::Indexing, index),
        DatasetSummaryLifecycle::Indexed { index } => (DatasetStatus::Indexed, Some(index)),
        DatasetSummaryLifecycle::Failed => (DatasetStatus::Failed, None),
    };
    let (
        total_episodes,
        target_total_episodes,
        total_frames_indexed,
        cameras_indexed,
        embedding_model_id,
        sample_fps,
    ) = index.map_or((None, None, None, None, None, None), |index| {
        (
            Some(index.total_episodes),
            index.target_total_episodes,
            Some(index.total_frames_indexed),
            Some(index.cameras_indexed),
            Some(index.embedding_model_id),
            Some(index.sample_fps),
        )
    });
    DatasetSummary {
        id,
        status,
        total_episodes,
        target_total_episodes,
        total_frames_indexed,
        cameras_indexed,
        embedding_model_id,
        sample_fps,
        tags,
    }
}

/// Maps the wire sample strategy onto the indexing library's strategy enum.
/// (Lives here, not on the shared type, so `pareto-api-types` stays a
/// dependency-free leaf that never pulls `pareto-index`.)
#[must_use]
pub fn sample_strategy_to_index(
    dto: EpisodeSampleStrategyDto,
) -> pareto_index::EpisodeSampleStrategy {
    match dto {
        EpisodeSampleStrategyDto::First => pareto_index::EpisodeSampleStrategy::First,
        EpisodeSampleStrategyDto::Uniform => pareto_index::EpisodeSampleStrategy::Uniform,
        EpisodeSampleStrategyDto::StratifiedByTask => {
            pareto_index::EpisodeSampleStrategy::StratifiedByTask
        }
        EpisodeSampleStrategyDto::StratifiedByTaskAndLength => {
            pareto_index::EpisodeSampleStrategy::StratifiedByTaskAndLength
        }
    }
}

#[must_use]
pub fn index_progress_dto(progress: &IndexProgress) -> IndexProgressDto {
    match progress {
        IndexProgress::Started {
            total_episodes,
            cameras,
        } => IndexProgressDto::Started {
            total_episodes: *total_episodes,
            cameras: cameras.clone(),
        },
        IndexProgress::EpisodeStarted { episode_index } => IndexProgressDto::EpisodeStarted {
            episode_index: *episode_index,
        },
        IndexProgress::FramesEmbedded {
            frames_done,
            frames_total_estimate,
        } => IndexProgressDto::FramesEmbedded {
            frames_done: *frames_done,
            frames_total_estimate: *frames_total_estimate,
        },
        IndexProgress::EpisodeFinished {
            episode_index,
            frames,
        } => IndexProgressDto::EpisodeFinished {
            episode_index: *episode_index,
            frames: *frames,
        },
        IndexProgress::Finished { frames_indexed } => IndexProgressDto::Finished {
            frames_indexed: *frames_indexed,
        },
    }
}

/// Lifecycle-specific fields in dataset detail. Progress and failure text are
/// impossible outside their corresponding states.
#[derive(Debug, Clone)]
pub enum DatasetDetailLifecycle {
    Unindexed,
    Indexing {
        index: Option<DatasetIndexSummary>,
        progress: Option<IndexProgressDto>,
    },
    Indexed {
        index: DatasetIndexSummary,
    },
    Failed {
        error: String,
    },
}

#[must_use]
pub fn dataset_detail_from_lifecycle(
    id: String,
    tags: Vec<String>,
    lifecycle: DatasetDetailLifecycle,
    episode_count: Option<u32>,
    episode_indices: Option<Vec<u32>>,
    tasks: Option<Vec<String>>,
) -> DatasetDetail {
    let (status, index, progress, error) = match lifecycle {
        DatasetDetailLifecycle::Unindexed => (DatasetStatus::Unindexed, None, None, None),
        DatasetDetailLifecycle::Indexing { index, progress } => {
            (DatasetStatus::Indexing, index, progress, None)
        }
        DatasetDetailLifecycle::Indexed { index } => {
            (DatasetStatus::Indexed, Some(index), None, None)
        }
        DatasetDetailLifecycle::Failed { error } => {
            (DatasetStatus::Failed, None, None, Some(error))
        }
    };
    let (
        total_episodes,
        target_total_episodes,
        total_frames_indexed,
        cameras_indexed,
        embedding_model_id,
        sample_fps,
    ) = index.map_or((None, None, None, None, None, None), |index| {
        (
            Some(index.total_episodes),
            index.target_total_episodes,
            Some(index.total_frames_indexed),
            Some(index.cameras_indexed),
            Some(index.embedding_model_id),
            Some(index.sample_fps),
        )
    });
    DatasetDetail {
        id,
        status,
        total_episodes,
        target_total_episodes,
        total_frames_indexed,
        cameras_indexed,
        embedding_model_id,
        sample_fps,
        tags,
        progress,
        error,
        episode_count,
        episode_indices,
        tasks,
    }
}

/// Representative preview frames for one requested episode.
#[derive(Debug, Clone, PartialEq, Serialize, ToSchema)]
pub struct EpisodePreviewFramesDto {
    pub episode_index: u32,
    /// Up to five chronological frames from the episode's first indexed
    /// camera. These are neutral previews, not search evidence.
    pub frames: Vec<PreviewFrameDto>,
}

/// Response of the batch episode preview-frame endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, ToSchema)]
pub struct EpisodePreviewFramesResponse {
    pub dataset_id: String,
    /// One group per requested episode, preserving request order.
    pub episodes: Vec<EpisodePreviewFramesDto>,
}

/// The video codec of a preview rendition, so a client can pick one its
/// browser decodes. Safari cannot play AV1; every browser plays h264.
/// `unknown` means the index has not recorded it — try the rendition and fall
/// back on error, which is what clients did before the codec was recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum PreviewCodecDto {
    Unknown,
    Av1,
    H264,
}

impl From<pareto_index::PreviewCodec> for PreviewCodecDto {
    fn from(codec: pareto_index::PreviewCodec) -> Self {
        match codec {
            pareto_index::PreviewCodec::Unknown => Self::Unknown,
            pareto_index::PreviewCodec::Av1 => Self::Av1,
            pareto_index::PreviewCodec::H264 => Self::H264,
        }
    }
}

/// One preview-clip rendition of a camera. Identity is `(height, codec)`: the
/// same rung can be offered in more than one codec.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct PreviewRenditionDto {
    /// Rung height in pixels (even; never upscaled past the source).
    pub height: u32,
    /// Codec of this rendition.
    pub codec: PreviewCodecDto,
    /// Absolute preview clip URL (versioned with `?v=`).
    pub url: String,
}

/// One camera of an episode with its preview-clip renditions.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct EpisodeCamera {
    /// Original `LeRobot` camera key.
    pub camera: String,
    /// Available preview renditions, ASCENDING by height. A rung may appear
    /// more than once in different codecs; the client keeps the one its
    /// browser decodes and then picks a rung ("Auto" by connection estimate,
    /// or a manual override).
    pub renditions: Vec<PreviewRenditionDto>,
}

/// Dataset-local sequence position and the metric that produced it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, ToSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EpisodeBrowseRankingDto {
    /// Episode assigned to an HDBSCAN cluster, ranked by cluster size and
    /// distance from that cluster's centroid.
    HdbscanCluster {
        /// Zero-based position in this dataset's exploration sequence.
        sequence_index: u32,
        /// Non-negative HDBSCAN cluster label.
        cluster_id: u32,
        /// Cosine distance from the assigned cluster centroid.
        distance_from_cluster_centroid: f32,
    },
    /// HDBSCAN noise episode, placed after detected clusters by distance from
    /// its nearest detected cluster centroid.
    HdbscanNoise {
        /// Zero-based position in this dataset's exploration sequence.
        sequence_index: u32,
        /// Cosine distance from the nearest detected cluster centroid.
        distance_from_nearest_cluster_centroid: f32,
    },
}

impl EpisodeBrowseRankingDto {
    pub fn parse_episode_order(
        ordering_method: OrderingMethod,
        episode_order: &EpisodeOrder,
    ) -> Option<Self> {
        match ordering_method {
            OrderingMethod::HdbscanV1 => {
                let cluster_id = episode_order.cluster_id?;
                let centroid_distance = valid_cosine_distance(episode_order.dist_to_midpoint?)?;
                match cluster_id {
                    // A noise episode may hold any rank, including the first:
                    // on high-noise datasets the most representative episode
                    // can itself be unclustered.
                    -1 => Some(Self::HdbscanNoise {
                        sequence_index: episode_order.order_index,
                        distance_from_nearest_cluster_centroid: centroid_distance,
                    }),
                    non_negative_cluster_id => Some(Self::HdbscanCluster {
                        sequence_index: episode_order.order_index,
                        cluster_id: u32::try_from(non_negative_cluster_id).ok()?,
                        distance_from_cluster_centroid: centroid_distance,
                    }),
                }
            }
        }
    }

    pub const fn sequence_index(self) -> u32 {
        match self {
            Self::HdbscanCluster { sequence_index, .. }
            | Self::HdbscanNoise { sequence_index, .. } => sequence_index,
        }
    }
}

fn valid_cosine_distance(raw_distance: f32) -> Option<f32> {
    raw_distance.is_finite().then_some(())?;
    (0.0..=2.0).contains(&raw_distance).then_some(raw_distance)
}

/// One indexed episode returned by the dataset-scope browse endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, ToSchema)]
pub struct EpisodeBrowseItemDto {
    /// Catalog id of the dataset containing this episode. Present on every
    /// item so multi/all-scope pages remain attributable.
    pub dataset_id: String,
    pub episode_index: u32,
    pub tasks: Vec<String>,
    pub length_frames: u64,
    /// Episode duration derived from the index metadata sidecar fps.
    pub duration_secs: f64,
    /// Original `LeRobot` camera keys indexed for this episode.
    pub cameras: Vec<String>,
    /// Lowest-rung preview clip URL keyed by original camera name.
    pub preview_urls: BTreeMap<String, String>,
    /// Current typed curation flag; `None` means unflagged.
    pub curation_flag: Option<EpisodeCurationFlagDto>,
    /// Dataset-local position and distance metric when representativeness
    /// ordering was requested and this episode exists in the ordering sidecar.
    pub ranking: Option<EpisodeBrowseRankingDto>,
}

/// One dataset-qualified HDBSCAN browse group. Within each dataset, dense
/// clusters are followed by the optional noise group in exploration order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, ToSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EpisodeClusterGroupDto {
    /// Episodes assigned to one detected dense cluster.
    Cluster {
        /// Dataset whose local HDBSCAN ordering produced this group.
        dataset_id: String,
        /// Non-negative HDBSCAN cluster label.
        cluster_id: u32,
        /// Matching episodes assigned to this cluster.
        episode_count: usize,
        /// Matching episode nearest the cluster centroid.
        representative_episode_index: u32,
        /// The task shared by every episode in this cluster (clustering is
        /// task-scoped, so a cluster never spans tasks). Absent when episode
        /// metadata carries no task labels.
        #[serde(skip_serializing_if = "Option::is_none")]
        task: Option<String>,
    },
    /// Episodes HDBSCAN classified as noise rather than a dense cluster.
    Noise {
        /// Dataset whose local HDBSCAN ordering produced this group.
        dataset_id: String,
        /// Matching noise episodes.
        episode_count: usize,
        /// Matching noise episode nearest any detected cluster centroid.
        representative_episode_index: u32,
    },
}

/// Stable offset page returned by `GET /api/episodes`. The scope's HDBSCAN
/// cluster overview is served separately by `GET /api/episodes/clusters`.
///
/// COORDINATE: the former `cluster_groups` field was removed in the release
/// that added `/api/episodes/clusters`, so either deploy order degrades to the
/// flat episode grid across the serve/UI window instead of erroring — the old
/// UI treats the missing field as "no overview", and the new UI treats the old
/// router's bodyless 404 for the overview endpoint the same way
/// (`EpisodeBrowseGrid`'s overview-failure fallback).
#[derive(Debug, Clone, PartialEq, Serialize, ToSchema)]
pub struct EpisodeBrowseResponse {
    /// Number of episodes matching the scope, optional task filter, and
    /// optional cluster filter before pagination.
    pub total: usize,
    pub offset: usize,
    pub limit: usize,
    /// Episodes round-robin interleaved across datasets.
    pub episodes: Vec<EpisodeBrowseItemDto>,
}

/// Stable offset page returned by `GET /api/episodes/clusters`: the dataset
/// scope's HDBSCAN cluster overview.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, ToSchema)]
pub struct EpisodeClusterOverviewResponse {
    /// Number of cluster groups matching the scope and the optional task/flag
    /// filters before pagination. 0 when any dataset in the scope lacks a
    /// complete HDBSCAN ordering — the overview is all-or-nothing across the
    /// scope, exactly like the browse overview it replaces.
    pub total: usize,
    pub offset: usize,
    pub limit: usize,
    /// The `offset`/`limit` slice of the stable group ordering: datasets in
    /// ascending dataset-id order; within each dataset, dense clusters in
    /// exploration order followed by the optional noise group.
    pub groups: Vec<EpisodeClusterGroupDto>,
}

/// One exact natural-language task available in the active dataset scope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, ToSchema)]
pub struct TaskFacetDto {
    pub task: String,
    /// Distinct episodes carrying this exact task.
    pub episode_count: usize,
}

/// Response of `GET /api/episodes/tasks`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, ToSchema)]
pub struct TaskFacetsResponse {
    /// Indexed episodes scanned across the selected datasets.
    pub total_episodes: usize,
    /// Exact task facets ordered by episode count descending, then task text.
    pub tasks: Vec<TaskFacetDto>,
}

/// Whole-dataset episode averages returned with an episode drill-down.
#[derive(Debug, Clone, Copy, Serialize, ToSchema)]
pub struct DatasetEpisodeAveragesDto {
    /// Mean native episode length across every episode in the raw dataset.
    pub average_length_frames: f64,
    /// The same mean episode length expressed in seconds at the dataset FPS.
    pub average_duration_secs: f64,
}

/// Response of `GET /api/episodes/{dataset_id}/{episode_index}`.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct EpisodeDetailResponse {
    pub episode_index: u32,
    pub tasks: Vec<String>,
    pub length_frames: u64,
    pub duration_secs: f64,
    /// Precomputed whole-dataset baseline. Absent only for legacy indexes
    /// published before dataset episode averages were persisted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset_episode_averages: Option<DatasetEpisodeAveragesDto>,
    /// Inclusive global frame index of the episode's first frame. Present only
    /// when the raw dataset is available — a stateless index-only deployment
    /// serves detail from the metadata sidecar, which does not carry the global
    /// frame range, so this is omitted there.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset_from_index: Option<u64>,
    /// Exclusive global frame index just past the episode's last frame. Omitted
    /// when the raw dataset is unavailable (see `dataset_from_index`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dataset_to_index: Option<u64>,
    /// Indexed cameras of this episode with preview URLs.
    pub cameras: Vec<EpisodeCamera>,
    /// DEPTH views of this episode with viridis-colorized preview URLs.
    /// Depth is never embedded or searchable — these are extra viewer angles.
    /// A depth camera appears here only once the previews backfill has
    /// produced its renditions; omitted entirely for RGB-only datasets.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub depth_cameras: Vec<EpisodeCamera>,
    /// Ranked frame hits for this episode; present only when `q` was given.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frames: Option<Vec<FrameHitDto>>,
    /// Current typed curation flag; `None` means unflagged.
    pub curation_flag: Option<EpisodeCurationFlagDto>,
}

/// Response of setting an episode curation flag.
#[derive(Debug, Clone, Copy, Serialize, ToSchema)]
pub struct EpisodeCurationFlagResponse {
    pub flag: EpisodeCurationFlagDto,
}

/// Response of clearing an episode curation flag.
#[derive(Debug, Clone, Copy, Serialize, ToSchema)]
pub struct ClearEpisodeCurationFlagResponse {
    /// True when at least one reserved annotation object was removed.
    pub removed: bool,
}

/// Response of `GET /api/episodes/{dataset_id}/{episode_index}/series` — the
/// downsampled per-episode state/action timeseries for the synced viewer
/// (mirror of `pareto_index::EpisodeSeries`). All camera plots share this one
/// playhead: `timestamps_sec[k]` is the episode-relative time of sample `k`, and
/// `state[k]` / `action[k]` are the joint vectors at that time.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct EpisodeSeriesResponse {
    pub episode_index: u32,
    /// The downsampled sample rate in Hz (`0.0` when the dataset fps is
    /// degenerate).
    pub fps_series: f32,
    /// Components per `observation.state` vector; `0` when the dataset has no
    /// state column.
    pub state_dims: usize,
    /// Components per `action` vector; `0` when the dataset has no action
    /// column.
    pub action_dims: usize,
    /// Episode-relative timestamp (seconds) of each sample.
    pub timestamps_sec: Vec<f32>,
    /// One state vector per timestamp; empty when the dataset has no state
    /// column.
    pub state: Vec<Vec<f32>>,
    /// One action vector per timestamp; empty when the dataset has no action
    /// column.
    pub action: Vec<Vec<f32>>,
}

/// One localized anomaly span within an episode (mirror of
/// `pareto_analytics::ConsistencySegment`).
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ConsistencySegmentDto {
    /// The metric this span localizes (`duration`, `jerk`, `peak_velocity`,
    /// `motionless_fraction`, `final_pose`, or an endpoint signal —
    /// `start_pose`, `end_pose`, `visual_start`, `visual_end`).
    #[schema(value_type = String)]
    pub metric: ConsistencyMetric,
    /// Episode-relative start of the span (seconds).
    pub start_sec: f32,
    /// Episode-relative end of the span (seconds).
    pub end_sec: f32,
    /// Short human-readable description of the anomaly.
    pub detail: String,
}

/// Response of `GET /api/episodes/{dataset_id}/{episode_index}/consistency` —
/// per-episode consistency localization (mirror of
/// `pareto_analytics::EpisodeConsistencyDetail`). Computed from the episode's
/// own series, so the viewer can highlight WHERE the flagged sections are.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct EpisodeConsistencyDetailDto {
    pub episode_index: u32,
    /// The trajectory metrics anomalous within this episode, in first-seen
    /// order.
    #[schema(value_type = Vec<String>)]
    pub flags: Vec<ConsistencyMetric>,
    /// Every localized anomaly span.
    pub segments: Vec<ConsistencySegmentDto>,
    /// The episode's total duration in seconds.
    pub duration_secs: f32,
}

#[must_use]
pub fn job_record_dto(view: pareto_jobs::JobView) -> JobRecordDto {
    let build_dir = view.build_dir.clone();
    let (status, progress, attempts, error) = match view.lifecycle {
        pareto_jobs::ProjectedJobLifecycle::Queued => (JobStatusDto::Queued, None, 0, None),
        pareto_jobs::ProjectedJobLifecycle::Running {
            attempts,
            progress,
            last_attempt_failure,
        } => (
            JobStatusDto::Running,
            progress,
            attempts,
            last_attempt_failure,
        ),
        pareto_jobs::ProjectedJobLifecycle::Succeeded { attempts, result } => {
            (JobStatusDto::Succeeded, result, attempts, None)
        }
        pareto_jobs::ProjectedJobLifecycle::Failed { attempts, error } => {
            (JobStatusDto::Failed, None, attempts, error)
        }
        pareto_jobs::ProjectedJobLifecycle::Cancelled { attempts } => {
            (JobStatusDto::Cancelled, None, attempts, None)
        }
    };
    JobRecordDto {
        id: view.id,
        kind: match view.kind {
            pareto_jobs::JobKind::Acquisition => JobKindDto::Acquisition,
            pareto_jobs::JobKind::Conversion => JobKindDto::Conversion,
            pareto_jobs::JobKind::Ingest => JobKindDto::Ingest,
            pareto_jobs::JobKind::Export => JobKindDto::Export,
            pareto_jobs::JobKind::Backfill => JobKindDto::Backfill,
        },
        dataset_id: view.dataset.dataset_id.into_inner(),
        spec: if view.spec.is_null() {
            serde_json::json!({})
        } else {
            view.spec
        },
        status,
        progress,
        build_dir,
        attempts,
        error,
        actor: view.actor,
        created_at_unix_secs: view.created_at_unix_secs,
        updated_at_unix_secs: view.updated_at_unix_secs,
    }
}

#[must_use]
pub fn annotation_dto(annotation: Annotation) -> AnnotationDto {
    AnnotationDto {
        id: annotation.id,
        created_unix_secs: annotation.created_unix_secs,
        actor: annotation.actor,
        key: annotation.key.as_str().to_owned(),
        value: annotation.value,
        episode_index: annotation.episode_index,
        note: annotation.note,
    }
}

#[must_use]
pub fn duplicate_group_dto(group: pareto_analytics::DuplicateGroup) -> DuplicateGroupDto {
    DuplicateGroupDto {
        episode_indices: group.episode_indices.into_vec(),
        mean_pairwise_similarity: group.mean_pairwise_similarity,
    }
}

#[must_use]
pub fn probe_coverage_dto(coverage: pareto_analytics::ProbeCoverage) -> ProbeCoverageDto {
    let into_episode_scores = |pairs: Vec<(u32, f32)>| {
        pairs
            .into_iter()
            .map(|(episode_index, score)| EpisodeScoreDto {
                episode_index,
                score,
            })
            .collect()
    };
    ProbeCoverageDto {
        probe: coverage.probe,
        episodes_covered: coverage.episodes_covered,
        coverage_ratio: coverage.coverage_ratio,
        mean_top_score: coverage.mean_top_score,
        top_episodes: into_episode_scores(coverage.top_episodes),
        thinnest_episodes: into_episode_scores(coverage.thinnest_episodes),
    }
}

/// One (episode, camera)'s endpoint thumbnails in the contact sheet.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ContactSheetCameraDto {
    /// The `LeRobot` video key (e.g. `observation.images.up`).
    pub camera: String,
    /// Absolute URL of the episode's FIRST-frame thumbnail for this camera.
    pub first_thumb_url: String,
    /// Absolute URL of the episode's LAST-frame thumbnail for this camera.
    pub last_thumb_url: String,
}

/// One episode's paired endpoint thumbnails plus its endpoint-deviation rank
/// key (mirror of `pareto_analytics::EpisodeEndpointFrames` plus asset URLs).
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ContactSheetEpisodeDto {
    pub episode_index: u32,
    /// The rank key: the larger of the start / end visual deviations (higher =
    /// more unusual endpoint). `0` when no precomputed deviation exists.
    pub endpoint_deviation: f32,
    /// `1 - cosine(first frame, dataset centroid-of-firsts)`.
    pub visual_start_deviation: f32,
    /// `1 - cosine(last frame, dataset centroid-of-lasts)`.
    pub visual_end_deviation: f32,
    /// Endpoint thumbnails per camera, sorted by camera key.
    pub cameras: Vec<ContactSheetCameraDto>,
}

/// Response of `GET /api/analytics/contact-sheet`: every indexed episode's
/// first/last frame per camera, ranked most-unusual-endpoint first.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ContactSheetResponse {
    pub dataset: String,
    /// The cache-buster stamped onto every thumbnail URL (the index build
    /// timestamp).
    pub asset_version: u64,
    /// The union of cameras across the dataset's episodes, sorted, for the UI's
    /// camera selector.
    pub cameras: Vec<String>,
    /// Episodes ranked by `endpoint_deviation` descending.
    pub episodes: Vec<ContactSheetEpisodeDto>,
}

/// Absolute URL under which the asset route serves `asset_rel_path` of the
/// given dataset's index assets directory.
///
/// Asset URLs are POSITIONAL (a rebuild writes different bytes behind the
/// same path), so every URL carries the index build timestamp
/// (`manifest.created_at_unix_secs`) as a `?v=` cache-buster: rebuilding
/// changes every URL and immutable-cached responses can never go stale. The
/// asset handler itself ignores the query string.
pub fn asset_url(dataset_id: &str, asset_rel_path: &str, asset_version: u64) -> String {
    format!("/assets/{dataset_id}/{asset_rel_path}?v={asset_version}")
}

#[must_use]
pub fn frame_hit_dto(
    dataset_id: &str,
    frame_hit: pareto_search::FrameHit,
    asset_version: u64,
) -> FrameHitDto {
    let thumb_url = asset_url(dataset_id, &frame_hit.thumb_rel_path, asset_version);
    FrameHitDto {
        frame_id: frame_hit.frame_id,
        episode_index: frame_hit.episode_index,
        camera: frame_hit.camera,
        t_sec: frame_hit.t_sec,
        frame_index: frame_hit.frame_index,
        score: frame_hit.score,
        thumb_url,
    }
}

#[must_use]
pub fn preview_frame_dto(
    dataset_id: &str,
    preview_frame: RepresentativePreviewFrame,
    asset_version: u64,
) -> PreviewFrameDto {
    let thumbnail_relative_path =
        pareto_index::OpenedIndex::thumb_rel_path(&preview_frame.frame_id);
    let thumb_url = asset_url(dataset_id, &thumbnail_relative_path, asset_version);
    PreviewFrameDto {
        frame_id: preview_frame.frame_id,
        camera: preview_frame.camera,
        t_sec: preview_frame.t_sec,
        frame_index: preview_frame.frame_index,
        thumb_url,
    }
}

/// How to build one dataset's versioned asset URLs. Keyed by dataset id so
/// [`SearchResponse::from_results`] can resolve each episode's assets against
/// ITS OWN dataset in a mixed, cross-dataset result.
#[derive(Debug, Clone)]
pub struct DatasetAssetContext {
    pub asset_version: u64,
}

pub type EpisodeCurationFlagsByDatasetAndEpisode = HashMap<(String, u32), EpisodeCurationFlagDto>;

#[must_use]
pub fn episode_curation_flag_dto(
    flag: pareto_index::EpisodeCurationFlag,
) -> EpisodeCurationFlagDto {
    match flag {
        pareto_index::EpisodeCurationFlag::Good => EpisodeCurationFlagDto::Good,
        pareto_index::EpisodeCurationFlag::Bad => EpisodeCurationFlagDto::Bad,
        pareto_index::EpisodeCurationFlag::NeedsReview => EpisodeCurationFlagDto::NeedsReview,
        pareto_index::EpisodeCurationFlag::FlaggedOutlier => EpisodeCurationFlagDto::FlaggedOutlier,
    }
}

/// Builds the DTO for one hit, resolving its asset URLs against the hit's own
/// dataset so mixed results stay correct.
#[must_use]
pub fn episode_hit_dto(
    episode_hit: pareto_search::EpisodeHit,
    asset_version: u64,
    curation_flag: Option<EpisodeCurationFlagDto>,
) -> EpisodeHitDto {
    let dataset_id = episode_hit.dataset;
    let mut preview_urls = BTreeMap::new();
    for (camera, preview_rel_path) in episode_hit.preview_rel_paths {
        preview_urls.insert(
            camera,
            asset_url(&dataset_id, &preview_rel_path, asset_version),
        );
    }
    let frames = episode_hit
        .frames
        .into_iter()
        .map(|frame_hit| frame_hit_dto(&dataset_id, frame_hit, asset_version))
        .collect();
    EpisodeHitDto {
        dataset: dataset_id,
        episode_index: episode_hit.episode_index,
        score: episode_hit.score,
        tasks: episode_hit.tasks,
        length_frames: episode_hit.length_frames,
        duration_secs: episode_hit.duration_secs,
        cameras: episode_hit.cameras,
        frames,
        preview_urls,
        curation_flag,
    }
}

#[must_use]
pub fn search_response_from_results<BuildHasher: std::hash::BuildHasher>(
    results: pareto_search::SearchResults,
    asset_contexts: &HashMap<String, DatasetAssetContext, BuildHasher>,
    curation_flags: &EpisodeCurationFlagsByDatasetAndEpisode,
) -> SearchResponse {
    SearchResponse {
        query: results.query,
        total_frame_hits: results.total_frame_hits,
        episodes: episode_hit_dtos(results.episodes, asset_contexts, curation_flags),
    }
}

/// Builds each episode's DTO, resolving its asset URLs against ITS OWN
/// dataset via `asset_contexts` (keyed by dataset id) so mixed, cross-dataset
/// results stay correct. An episode whose dataset is missing from the map
/// (should not happen — episodes only come from searched targets) falls back to
/// a versionless URL. Shared by [`SearchResponse`] and [`DatasetSearchResponse`].
fn episode_hit_dtos<BuildHasher: std::hash::BuildHasher>(
    episodes: Vec<pareto_search::EpisodeHit>,
    asset_contexts: &HashMap<String, DatasetAssetContext, BuildHasher>,
    curation_flags: &EpisodeCurationFlagsByDatasetAndEpisode,
) -> Vec<EpisodeHitDto> {
    episodes
        .into_iter()
        .map(|episode_hit| {
            let context = asset_contexts.get(&episode_hit.dataset);
            if context.is_none() {
                tracing::warn!(
                    dataset = %episode_hit.dataset,
                    "search hit references a dataset absent from the asset context map"
                );
            }
            let asset_version = context.map_or(0, |context| context.asset_version);
            let curation_flag = curation_flags
                .get(&(episode_hit.dataset.clone(), episode_hit.episode_index))
                .copied();
            episode_hit_dto(episode_hit, asset_version, curation_flag)
        })
        .collect()
}

#[must_use]
pub fn dataset_search_response_from_results<BuildHasher: std::hash::BuildHasher>(
    results: pareto_search::DatasetSearchResults,
    asset_contexts: &HashMap<String, DatasetAssetContext, BuildHasher>,
    curation_flags: &EpisodeCurationFlagsByDatasetAndEpisode,
) -> DatasetSearchResponse {
    DatasetSearchResponse {
        query: results.query,
        total_dataset_hits: results.total_dataset_hits,
        datasets: results
            .datasets
            .into_iter()
            .map(|dataset_hit| DatasetHitDto {
                dataset: dataset_hit.dataset,
                score: dataset_hit.score,
                matching_episode_count: dataset_hit.matching_episode_count,
                episodes: episode_hit_dtos(dataset_hit.episodes, asset_contexts, curation_flags),
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On high-noise datasets the most representative episode can itself be
    /// unclustered, so a rank-zero noise episode remains valid.
    #[test]
    fn a_noise_episode_may_hold_the_first_rank() {
        let first_ranked_noise_episode = pareto_index::EpisodeOrder {
            episode_index: 5218,
            order_index: 0,
            mean_knn_distance: 0.023,
            cluster_id: Some(-1),
            dist_to_midpoint: Some(0.012),
        };
        assert!(matches!(
            EpisodeBrowseRankingDto::parse_episode_order(
                OrderingMethod::HdbscanV1,
                &first_ranked_noise_episode,
            ),
            Some(EpisodeBrowseRankingDto::HdbscanNoise {
                sequence_index: 0,
                ..
            })
        ));
    }

    #[test]
    fn asset_urls_are_rooted_at_the_dataset_id_and_carry_the_build_version() {
        assert_eq!(
            asset_url("my-set", "thumbs/ep00000-cam-00000.jpg", 1_760_000_000),
            "/assets/my-set/thumbs/ep00000-cam-00000.jpg?v=1760000000"
        );
    }

    #[test]
    fn rebuilding_the_index_changes_every_asset_url() {
        let url_of_first_build = asset_url("my-set", "thumbs/x.jpg", 1_760_000_000);
        let url_of_rebuild = asset_url("my-set", "thumbs/x.jpg", 1_760_000_001);
        assert_ne!(
            url_of_first_build, url_of_rebuild,
            "a rebuild must bust immutable caches by changing the URL"
        );
    }

    #[test]
    fn progress_dto_serializes_with_the_same_tag_shape_as_index_progress() {
        let progress = IndexProgress::FramesEmbedded {
            frames_done: 3,
            frames_total_estimate: 51,
        };
        let dto_value = serde_json::to_value(index_progress_dto(&progress)).unwrap();
        let original_value = serde_json::to_value(&progress).unwrap();
        assert_eq!(dto_value, original_value);
    }

    fn running_ingest_view(last_attempt_failure: Option<String>) -> pareto_jobs::JobView {
        pareto_jobs::JobView {
            dataset: pareto_api_types::ScopedDatasetId::parse(
                pareto_api_types::DataScope::Public,
                "folding",
            )
            .expect("valid dataset"),
            id: "ingest-folding".to_owned(),
            kind: pareto_jobs::JobKind::Ingest,
            spec: serde_json::json!({}),
            lifecycle: pareto_jobs::ProjectedJobLifecycle::Running {
                attempts: 2,
                progress: None,
                last_attempt_failure,
            },
            run_id: Some("run-1".to_owned()),
            build_dir: None,
            actor: "tester".to_owned(),
            created_at_unix_secs: 1,
            updated_at_unix_secs: 2,
        }
    }

    #[test]
    fn a_retrying_running_job_record_surfaces_the_prior_attempt_failure_as_error() {
        let record = job_record_dto(running_ingest_view(Some(
            "embed endpoint refused connection".to_owned(),
        )));
        assert_eq!(record.status, JobStatusDto::Running);
        assert_eq!(
            record.error.as_deref(),
            Some("embed endpoint refused connection")
        );
    }

    #[test]
    fn a_running_job_record_without_retries_omits_the_error_field_entirely() {
        let serialized = serde_json::to_value(job_record_dto(running_ingest_view(None))).unwrap();
        assert_eq!(serialized["status"], serde_json::json!("running"));
        assert!(
            serialized.get("error").is_none(),
            "absent error must not serialize as null"
        );
    }

    #[test]
    fn dataset_status_serializes_snake_case() {
        assert_eq!(
            serde_json::to_value(DatasetStatus::Indexing).unwrap(),
            serde_json::json!("indexing")
        );
        assert_eq!(
            serde_json::to_value(ExportJobStatus::Done).unwrap(),
            serde_json::json!("done")
        );
    }
}

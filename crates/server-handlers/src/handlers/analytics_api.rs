//! `/api/analytics/*` — thin HTTP wrappers over the `pareto-analytics`
//! crate: episode similarity, duplicate detection, text-probe
//! coverage, consistency scoring, and endpoint contact sheets.
//!
//! Every endpoint works on any complete index: the analytics crate
//! materializes the pooled episode-embeddings table lazily on first use (a
//! one-off frames scan on indexes built before the feature existed). Each
//! successful call emits an `analytics_executed` event carrying the verb and
//! a small result digest.

use std::collections::{BTreeMap, HashMap};

use axum::Json;
use axum::extract::{Query, State};
use serde::Deserialize;
use serde_json::json;
use pareto_analytics::{ConsistencyParams, SimilarityThreshold};
use pareto_index::{EpisodeCurationFlag, OpenedIndex, representative_preview_frames_by_episode};
use pareto_lerobot::frame_count_duration_secs;
use utoipa::IntoParams;
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;

use crate::auth::{Authorized, ViewData};
use crate::dto::{
    ActionVarianceHeatmapDto, ApiErrorBody, ConsistencyReportDto, ContactSheetCameraDto,
    ContactSheetEpisodeDto, ContactSheetResponse, CoverageRequest, CoverageResponse,
    DuplicateGroupDto, DuplicateGroupsResponse, EpisodeConsistencyDto, EpisodeNeighborDto,
    ProbeCoverageDto, SimilarEpisodesResponse, TaskGroupVarianceDto, asset_url,
    duplicate_group_dto, episode_curation_flag_dto, preview_frame_dto, probe_coverage_dto,
};
use crate::error::ApiError;
use crate::events::{AnalyticsVerb, EventBody, RequestActor};
use crate::handlers::annotations::curation_flags_for_dataset;
use crate::handlers::episode_assets::{episode_preview_urls, episode_preview_urls_from_metadata};
use crate::handlers::task_filters::{ExactTaskFilter, analytics_episode_selection};
use crate::handlers::validate_query_param_range;
use crate::state::{AppState, OpenedDataset, RawDatasetAvailability};

/// Default and maximum neighbor counts of `/api/analytics/similar`.
const DEFAULT_SIMILAR_LIMIT: usize = 10;
const MAX_SIMILAR_LIMIT: usize = 200;
/// Neutral frames carried by each display-ready neighbor card.
const SIMILAR_EPISODE_PREVIEW_FRAME_COUNT: usize = 5;

/// Default similarity threshold of `/api/analytics/dupes` (works well for
/// near-duplicates in practice).
const DEFAULT_SIMILARITY_THRESHOLD: f32 = 0.97;

/// Default relative threshold of `/api/analytics/coverage`.
const DEFAULT_COVERAGE_RELATIVE_THRESHOLD: f32 = 0.6;

/// Default and maximum outlier counts of `/api/analytics/consistency`.
const DEFAULT_CONSISTENCY_OUTLIER_LIMIT: usize = 20;
const MAX_CONSISTENCY_OUTLIER_LIMIT: usize = 200;
/// Default IQR multiplier of `/api/analytics/consistency` (Tukey's rule).
const DEFAULT_CONSISTENCY_IQR_K: f32 = 1.5;

pub(crate) fn api_routes() -> OpenApiRouter<AppState> {
    OpenApiRouter::new()
        .routes(routes!(similar_episodes_route))
        .routes(routes!(duplicate_episodes_route))
        .routes(routes!(probe_coverage_route))
        .routes(routes!(dataset_consistency_route))
        .routes(routes!(endpoint_contact_sheet_route))
}

/// Resolves one registered dataset to its opened index, with the usual 404 /
/// 409 gates (shared by every analytics route).
async fn resolve_opened_dataset(
    state: &AppState,
    scope: &pareto_api_types::DataScope,
    dataset_id: &str,
) -> Result<std::sync::Arc<OpenedDataset>, ApiError> {
    let dataset = super::scoped_dataset_id(scope, dataset_id)?;
    state.require_dataset(&dataset).await?;
    state.opened_dataset(&dataset).await
}

/// Emits the `analytics_executed` event shared by every analytics route.
fn emit_analytics_event(
    state: &AppState,
    scope: &pareto_api_types::DataScope,

    actor: &str,
    verb: AnalyticsVerb,
    dataset: &str,
    summary: serde_json::Value,
) {
    state.emit_event(
        scope,
        actor,
        EventBody::AnalyticsExecuted {
            verb,
            dataset: dataset.to_owned(),
            summary,
        },
    );
}

/// Query parameters of `GET /api/analytics/similar`.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct SimilarQueryParams {
    /// Dataset id from the catalog.
    dataset: String,
    /// The query episode.
    episode_index: u32,
    /// Compare within one camera's pooled vectors (original `LeRobot` key);
    /// omitted compares the all-cameras pooled vectors.
    camera: Option<String>,
    /// Search another dataset's episodes instead of `dataset`'s own (must be
    /// built with the same embedding model).
    against: Option<String>,
    /// Maximum neighbors returned, 1..=200 (default 10).
    limit: Option<usize>,
    /// Restrict eligible neighbors to episodes carrying this exact task.
    task_exact: Option<String>,
}

/// Find the episodes most similar to one episode (pooled-vector cosine).
///
/// Searching the episode's own dataset excludes the episode itself; with
/// `against`, all target-dataset episodes are eligible.
#[utoipa::path(
    get,
    path = "/api/analytics/similar",
    params(SimilarQueryParams),
    responses(
        (status = 200, description = "Neighbors sorted by descending score", body = SimilarEpisodesResponse),
        (status = 400, description = "Invalid limit or unknown camera for the episode", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id or episode index", body = ApiErrorBody),
        (status = 409, description = "Dataset not indexed, or embedding models differ (model_mismatch)", body = ApiErrorBody)
    ),
    tag = "analytics"
)]
pub(crate) async fn similar_episodes_route(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    actor: RequestActor,

    Query(params): Query<SimilarQueryParams>,
) -> Result<Json<SimilarEpisodesResponse>, ApiError> {
    let scope = authorization.scope();
    let actor = actor.into_inner();

    let limit = params.limit.unwrap_or(DEFAULT_SIMILAR_LIMIT);
    validate_query_param_range("limit", limit, MAX_SIMILAR_LIMIT)?;

    let opened = resolve_opened_dataset(&state, scope, &params.dataset).await?;
    let against_opened = match params.against.as_deref() {
        Some(against_id) if against_id == params.dataset => Some(opened.clone()),
        Some(against_id) => Some(resolve_opened_dataset(&state, scope, against_id).await?),
        None => None,
    };
    let exact_task_filter = ExactTaskFilter::parse(params.task_exact.as_deref());
    let target_index = against_opened
        .as_ref()
        .map_or(&opened.index, |other| &other.index);
    let target_selection = analytics_episode_selection(target_index, exact_task_filter.as_ref());

    let target_opened = against_opened.as_deref().unwrap_or(&opened);
    let target_dataset_id = params.against.as_deref().unwrap_or(&params.dataset);
    let target_dataset = super::scoped_dataset_id(scope, target_dataset_id)?;
    let similarity_neighbors_future = async {
        pareto_analytics::similar_episodes_in_selection(
            &opened.index,
            params.episode_index,
            params.camera.as_deref(),
            against_opened.as_ref().map(|other| &other.index),
            &target_selection,
            limit,
        )
        .await
        .map_err(ApiError::from_analytics_error)
    };
    let (similarity_neighbors, target_curation_flags) = tokio::try_join!(
        similarity_neighbors_future,
        curation_flags_for_dataset(&state, &target_dataset),
    )?;
    let neighbors = display_ready_episode_neighbors(
        target_opened,
        target_dataset_id,
        similarity_neighbors,
        &target_curation_flags,
    )?;
    emit_analytics_event(
        &state,
        scope,
        &actor,
        AnalyticsVerb::Similar,
        &params.dataset,
        json!({
            "episode_index": params.episode_index,
            "camera": params.camera,
            "against": params.against,
            "task_exact": exact_task_filter.as_ref().map(ExactTaskFilter::as_str),
            "neighbor_count": neighbors.len(),
            "top_score": neighbors.first().map(|neighbor| neighbor.score),
        }),
    );
    Ok(Json(SimilarEpisodesResponse {
        dataset: params.dataset,
        episode_index: params.episode_index,
        camera: params.camera,
        against: params.against,
        neighbors,
    }))
}

/// Enriches an already-ranked neighbor list without changing its order. All
/// metadata comes from the one opened target index, all curation flags come
/// from one annotation-store load, and representative frames come from the
/// materialized episode metadata.
fn display_ready_episode_neighbors(
    target_opened: &OpenedDataset,
    target_dataset_id: &str,
    similarity_neighbors: Vec<pareto_analytics::EpisodeNeighbor>,
    target_curation_flags: &HashMap<u32, EpisodeCurationFlag>,
) -> Result<Vec<EpisodeNeighborDto>, ApiError> {
    let neighbors_with_metadata: Vec<_> = similarity_neighbors
        .into_iter()
        .map(|similarity_neighbor| {
            let episode_metadata = target_opened
                .index
                .episode_meta(similarity_neighbor.episode_index)
                .ok_or_else(|| {
                    ApiError::internal(format!(
                        "similarity result episode {} has no metadata in target dataset {target_dataset_id:?}",
                        similarity_neighbor.episode_index
                    ))
                })?;
            Ok((similarity_neighbor, episode_metadata))
        })
        .collect::<Result<_, ApiError>>()?;
    let mut first_camera_by_episode = BTreeMap::new();
    for (similarity_neighbor, episode_metadata) in &neighbors_with_metadata {
        if let Some(first_camera) = episode_metadata.cameras.first() {
            first_camera_by_episode.insert(similarity_neighbor.episode_index, first_camera.clone());
        }
    }

    let mut representative_frames_by_episode = representative_preview_frames_by_episode(
        &target_opened.index,
        &first_camera_by_episode,
        SIMILAR_EPISODE_PREVIEW_FRAME_COUNT,
    );
    let asset_version = target_opened.index.manifest().created_at_unix_secs;
    let dataset_fps = target_opened
        .index
        .episode_meta_dataset_fps()
        .unwrap_or_default();

    Ok(neighbors_with_metadata
        .into_iter()
        .map(|(similarity_neighbor, episode_metadata)| {
            let representative_preview_frames = representative_frames_by_episode
                .remove(&similarity_neighbor.episode_index)
                .unwrap_or_default()
                .into_iter()
                .map(|preview_frame| {
                    preview_frame_dto(target_dataset_id, preview_frame, asset_version)
                })
                .collect();
            EpisodeNeighborDto {
                episode_index: similarity_neighbor.episode_index,
                camera: similarity_neighbor.camera,
                score: similarity_neighbor.score,
                tasks: episode_metadata.tasks.clone(),
                length_frames: episode_metadata.length_frames,
                duration_secs: frame_count_duration_secs(
                    episode_metadata.length_frames,
                    dataset_fps,
                ),
                cameras: episode_metadata.cameras.clone(),
                preview_urls: episode_preview_urls_from_metadata(
                    episode_metadata,
                    target_dataset_id,
                    asset_version,
                ),
                curation_flag: target_curation_flags
                    .get(&similarity_neighbor.episode_index)
                    .copied()
                    .map(episode_curation_flag_dto),
                representative_preview_frames,
            }
        })
        .collect())
}

/// Query parameters of `GET /api/analytics/dupes`.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct DupesQueryParams {
    /// Dataset id from the catalog.
    dataset: String,
    /// Pairwise cosine threshold in `(0, 1]` (default 0.97).
    threshold: Option<f32>,
    /// Restrict the pairwise scan to episodes carrying this exact task.
    task_exact: Option<String>,
}

/// Find groups of near-duplicate episodes (transitive pairwise similarity).
#[utoipa::path(
    get,
    path = "/api/analytics/dupes",
    params(DupesQueryParams),
    responses(
        (status = 200, description = "Duplicate groups, largest first", body = DuplicateGroupsResponse),
        (status = 400, description = "Threshold outside (0, 1]", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "Dataset not indexed yet", body = ApiErrorBody),
        (status = 413, description = "Too many episodes for the O(n^2) pairwise scan", body = ApiErrorBody)
    ),
    tag = "analytics"
)]
pub(crate) async fn duplicate_episodes_route(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    actor: RequestActor,

    Query(params): Query<DupesQueryParams>,
) -> Result<Json<DuplicateGroupsResponse>, ApiError> {
    let scope = authorization.scope();
    let actor = actor.into_inner();

    let threshold =
        SimilarityThreshold::parse(params.threshold.unwrap_or(DEFAULT_SIMILARITY_THRESHOLD))
            .map_err(ApiError::from_analytics_error)?;
    let opened = resolve_opened_dataset(&state, scope, &params.dataset).await?;
    let exact_task_filter = ExactTaskFilter::parse(params.task_exact.as_deref());
    let episode_selection = analytics_episode_selection(&opened.index, exact_task_filter.as_ref());

    let groups = pareto_analytics::find_duplicate_episodes_in_selection(
        &opened.index,
        threshold,
        &episode_selection,
    )
    .await
    .map_err(ApiError::from_analytics_error)?;

    let groups: Vec<DuplicateGroupDto> = groups.into_iter().map(duplicate_group_dto).collect();
    let duplicate_episode_count: usize =
        groups.iter().map(|group| group.episode_indices.len()).sum();
    emit_analytics_event(
        &state,
        scope,
        &actor,
        AnalyticsVerb::Dupes,
        &params.dataset,
        json!({
            "threshold": threshold.value(),
            "group_count": groups.len(),
            "duplicate_episode_count": duplicate_episode_count,
            "task_exact": exact_task_filter.as_ref().map(ExactTaskFilter::as_str),
        }),
    );
    Ok(Json(DuplicateGroupsResponse {
        dataset: params.dataset,
        threshold: threshold.value(),
        groups,
    }))
}

/// Measure how well natural-language probes are covered by the dataset.
///
/// POST because of the probe list. This endpoint EMBEDS every probe with the
/// server's embedding provider, so it costs provider calls (1 to 64 probes
/// per call). An episode counts as covered when its best frame score reaches
/// `relative_threshold * best episode score for that probe` (default 0.6);
/// the threshold is relative because absolute cosine magnitudes do not
/// transfer across models or probe phrasings.
#[utoipa::path(
    post,
    path = "/api/analytics/coverage",
    request_body = CoverageRequest,
    responses(
        (status = 200, description = "One coverage report per probe, in request order", body = CoverageResponse),
        (status = 400, description = "Empty/blank/too-many probes, or relative_threshold outside (0, 1]", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "Dataset not indexed, or provider model differs from the index (model_mismatch)", body = ApiErrorBody),
        (status = 502, description = "Embedding provider failure", body = ApiErrorBody)
    ),
    tag = "analytics"
)]
pub(crate) async fn probe_coverage_route(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    actor: RequestActor,

    Json(request): Json<CoverageRequest>,
) -> Result<Json<CoverageResponse>, ApiError> {
    let scope = authorization.scope();
    let actor = actor.into_inner();

    let relative_threshold = request
        .relative_threshold
        .unwrap_or(DEFAULT_COVERAGE_RELATIVE_THRESHOLD);
    let relative_threshold =
        pareto_analytics::CoverageRelativeThreshold::try_from(relative_threshold)
            .map_err(ApiError::from_analytics_error)?;
    let relative_threshold_value = relative_threshold.get();
    let opened = resolve_opened_dataset(&state, scope, &request.dataset).await?;

    let probes = pareto_analytics::CoverageProbes::try_from(request.probes)
        .map_err(ApiError::from_analytics_error)?;
    let provider = state.provider();
    let probe_reports = pareto_analytics::probe_coverage(
        &opened.index,
        provider.as_ref(),
        &probes,
        relative_threshold,
    )
    .await
    .map_err(ApiError::from_analytics_error)?;

    let probes: Vec<ProbeCoverageDto> = probe_reports.into_iter().map(probe_coverage_dto).collect();
    let mean_coverage_ratio = if probes.is_empty() {
        0.0
    } else {
        // At most 64 probes; the cast is exact.
        #[allow(clippy::cast_precision_loss)]
        {
            probes
                .iter()
                .map(|probe| f64::from(probe.coverage_ratio))
                .sum::<f64>()
                / probes.len() as f64
        }
    };
    emit_analytics_event(
        &state,
        scope,
        &actor,
        AnalyticsVerb::Coverage,
        &request.dataset,
        json!({
            "probe_count": probes.len(),
            "relative_threshold": relative_threshold_value,
            "mean_coverage_ratio": mean_coverage_ratio,
        }),
    );
    Ok(Json(CoverageResponse {
        dataset: request.dataset,
        relative_threshold: relative_threshold_value,
        probes,
    }))
}

/// Query parameters of `GET /api/analytics/consistency`.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct ConsistencyQueryParams {
    /// Dataset id from the catalog.
    dataset: String,
    /// Least-consistent episodes returned, 1..=200 (default 20).
    outlier_limit: Option<usize>,
    /// IQR multiplier for the trajectory-metric fences (default 1.5); must be a
    /// finite positive value.
    iqr_k: Option<f32>,
    /// Recompute consistency within episodes carrying this exact task.
    task_exact: Option<String>,
}

/// Rate how consistent a dataset's episodes are (visual pooled-embedding spread
/// plus per-episode action-metric spread) and surface the least-consistent
/// episodes with preview evidence.
///
/// The trajectory axis reads each episode's per-frame `action` (or
/// `observation.state`) vectors from the dataset's data parquet; a dataset with
/// neither feature reports `trajectory_available = false` and leans on the
/// visual axis alone.
#[utoipa::path(
    get,
    path = "/api/analytics/consistency",
    params(ConsistencyQueryParams),
    responses(
        (status = 200, description = "Consistency report with ranked least-consistent episodes", body = ConsistencyReportDto),
        (status = 400, description = "outlier_limit out of range, or a non-positive iqr_k", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "Dataset not indexed yet", body = ApiErrorBody)
    ),
    tag = "analytics"
)]
pub(crate) async fn dataset_consistency_route(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    actor: RequestActor,

    Query(params): Query<ConsistencyQueryParams>,
) -> Result<Json<ConsistencyReportDto>, ApiError> {
    let scope = authorization.scope();
    let actor = actor.into_inner();

    let outlier_limit = params
        .outlier_limit
        .unwrap_or(DEFAULT_CONSISTENCY_OUTLIER_LIMIT);
    validate_query_param_range(
        "outlier_limit",
        outlier_limit,
        MAX_CONSISTENCY_OUTLIER_LIMIT,
    )?;
    let iqr_k = params.iqr_k.unwrap_or(DEFAULT_CONSISTENCY_IQR_K);
    let opened = resolve_opened_dataset(&state, scope, &params.dataset).await?;
    let exact_task_filter = ExactTaskFilter::parse(params.task_exact.as_deref());
    let episode_selection = analytics_episode_selection(&opened.index, exact_task_filter.as_ref());

    // The VISUAL axis reads the index alone; the TRAJECTORY axis needs the raw
    // dataset. A stateless index-only pod resolves the raw dataset as
    // unavailable, so consistency degrades to the visual axis
    // (`trajectory_available = false`) instead of erroring.
    let raw_dataset = match opened.raw_dataset().await {
        RawDatasetAvailability::Available(dataset) => Some(dataset),
        RawDatasetAvailability::Unavailable { reason } => {
            tracing::info!(
                dataset = %params.dataset,
                %reason,
                "raw dataset unavailable; consistency reports the visual axis only"
            );
            None
        }
    };

    // Prefer the precomputed `consistency.json` sidecar (written at ingestion);
    // recompute + rewrite only when it is absent or stale. On a stateless pod
    // this reads a small JSON instead of rescanning every parquet per request.
    let consistency_params = ConsistencyParams {
        outlier_limit,
        iqr_k,
    };
    let report = if episode_selection.is_all() {
        pareto_analytics::dataset_consistency_cached(
            &opened.index,
            raw_dataset,
            &consistency_params,
            false,
        )
        .await
    } else {
        pareto_analytics::dataset_consistency_in_selection(
            &opened.index,
            raw_dataset,
            &consistency_params,
            &episode_selection,
        )
        .await
    }
    .map_err(ApiError::from_analytics_error)?;

    let asset_version = opened.index.manifest().created_at_unix_secs;
    let least_consistent: Vec<EpisodeConsistencyDto> = report
        .least_consistent
        .into_iter()
        .map(|episode| EpisodeConsistencyDto {
            preview_urls: episode_preview_urls(
                &opened,
                &params.dataset,
                episode.episode_index,
                asset_version,
            ),
            episode_index: episode.episode_index,
            visual_deviation: episode.visual_deviation,
            trajectory_flags: consistency_metric_names(episode.trajectory_flags),
            endpoint_flags: consistency_metric_names(episode.endpoint_flags),
            combined_outlier_score: episode.combined_outlier_score,
        })
        .collect();

    emit_analytics_event(
        &state,
        scope,
        &actor,
        AnalyticsVerb::Consistency,
        &params.dataset,
        json!({
            "episode_count": report.episode_count,
            "visual_consistency": report.visual_consistency,
            "trajectory_consistency": report.trajectory_consistency,
            "endpoint_consistency": report.endpoint_consistency,
            "overall_consistency": report.overall_consistency,
            "trajectory_available": report.trajectory_available,
            "endpoint_available": report.endpoint_available,
            "least_consistent_count": least_consistent.len(),
            "task_exact": exact_task_filter.as_ref().map(ExactTaskFilter::as_str),
        }),
    );
    Ok(Json(ConsistencyReportDto {
        dataset: params.dataset,
        episode_count: report.episode_count,
        visual_consistency: report.visual_consistency,
        trajectory_consistency: report.trajectory_consistency,
        endpoint_consistency: report.endpoint_consistency,
        overall_consistency: report.overall_consistency,
        trajectory_available: report.trajectory_available,
        endpoint_available: report.endpoint_available,
        least_consistent,
        variance_heatmap: report.variance_heatmap.map(action_variance_heatmap_dto),
    }))
}

fn consistency_metric_names(metrics: Vec<pareto_analytics::ConsistencyMetric>) -> Vec<String> {
    metrics
        .into_iter()
        .map(|metric| metric.to_string())
        .collect()
}

/// Mirrors an analytics [`pareto_analytics::ActionVarianceHeatmap`] into its
/// serializable DTO.
fn action_variance_heatmap_dto(
    heatmap: pareto_analytics::ActionVarianceHeatmap,
) -> ActionVarianceHeatmapDto {
    ActionVarianceHeatmapDto {
        timestep_count: heatmap.timestep_count,
        groups: heatmap
            .groups
            .into_iter()
            .map(|group| TaskGroupVarianceDto {
                task: group.task,
                episode_count: group.episode_count,
                action_dims: group.action_dims,
                variance: group.variance,
            })
            .collect(),
    }
}

/// Query parameters of `GET /api/analytics/contact-sheet`.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct ContactSheetQueryParams {
    /// Dataset id from the catalog.
    dataset: String,
    /// Recompute endpoint deviations within episodes carrying this exact task.
    task_exact: Option<String>,
}

/// The endpoint contact sheet: every indexed episode's paired FIRST and LAST
/// sampled frame, per camera, ranked by how unusual the episode's start/end
/// frame looks for the dataset.
///
/// Frame ids come from a cheap frames-table scan (no vectors), so this is an
/// index-only read that works on a stateless pod. The endpoint-deviation rank
/// reuses the precomputed `endpoint_deviations` from the consistency report
/// sidecar (recomputed here only when that sidecar is absent or stale).
#[utoipa::path(
    get,
    path = "/api/analytics/contact-sheet",
    params(ContactSheetQueryParams),
    responses(
        (status = 200, description = "Endpoint contact sheet ranked by endpoint deviation", body = ContactSheetResponse),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "Dataset not indexed yet", body = ApiErrorBody)
    ),
    tag = "analytics"
)]
pub(crate) async fn endpoint_contact_sheet_route(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    actor: RequestActor,

    Query(params): Query<ContactSheetQueryParams>,
) -> Result<Json<ContactSheetResponse>, ApiError> {
    let scope = authorization.scope();
    let actor = actor.into_inner();

    let opened = resolve_opened_dataset(&state, scope, &params.dataset).await?;
    let exact_task_filter = ExactTaskFilter::parse(params.task_exact.as_deref());
    let episode_selection = analytics_episode_selection(&opened.index, exact_task_filter.as_ref());

    // The endpoint-deviation SCORES ride the consistency report (the visual
    // endpoint channel is index-only, so they populate even on a stateless pod).
    // The raw dataset, when present, lets the report's trajectory axis fill too;
    // its absence never blocks the contact sheet.
    let raw_dataset = match opened.raw_dataset().await {
        RawDatasetAvailability::Available(dataset) => Some(dataset),
        RawDatasetAvailability::Unavailable { .. } => None,
    };
    let report = if episode_selection.is_all() {
        pareto_analytics::dataset_consistency_cached(
            &opened.index,
            raw_dataset,
            &ConsistencyParams::default(),
            false,
        )
        .await
    } else {
        pareto_analytics::dataset_consistency_in_selection(
            &opened.index,
            raw_dataset,
            &ConsistencyParams::default(),
            &episode_selection,
        )
        .await
    }
    .map_err(ApiError::from_analytics_error)?;

    let sheet = pareto_analytics::endpoint_contact_sheet_in_selection(
        &opened.index,
        &report.endpoint_deviations,
        &episode_selection,
    )
    .await
    .map_err(ApiError::from_analytics_error)?;

    let asset_version = opened.index.manifest().created_at_unix_secs;
    let episodes: Vec<ContactSheetEpisodeDto> = sheet
        .episodes
        .into_iter()
        .map(|episode| ContactSheetEpisodeDto {
            episode_index: episode.episode_index,
            endpoint_deviation: episode.endpoint_deviation,
            visual_start_deviation: episode.visual_start_deviation,
            visual_end_deviation: episode.visual_end_deviation,
            cameras: episode
                .cameras
                .into_iter()
                .map(|camera| ContactSheetCameraDto {
                    first_thumb_url: asset_url(
                        &params.dataset,
                        &OpenedIndex::thumb_rel_path(&camera.first_frame_id),
                        asset_version,
                    ),
                    last_thumb_url: asset_url(
                        &params.dataset,
                        &OpenedIndex::thumb_rel_path(&camera.last_frame_id),
                        asset_version,
                    ),
                    camera: camera.camera,
                })
                .collect(),
        })
        .collect();

    emit_analytics_event(
        &state,
        scope,
        &actor,
        AnalyticsVerb::ContactSheet,
        &params.dataset,
        json!({
            "episode_count": episodes.len(),
            "camera_count": sheet.cameras.len(),
            "task_exact": exact_task_filter.as_ref().map(ExactTaskFilter::as_str),
        }),
    );
    Ok(Json(ContactSheetResponse {
        dataset: params.dataset,
        asset_version,
        cameras: sheet.cameras,
        episodes,
    }))
}

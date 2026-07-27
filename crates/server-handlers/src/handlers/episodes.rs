//! `GET /api/episodes` — scope-based indexed-episode browsing — plus episode
//! detail at `/{dataset_id}/{episode_index}` and the viewer's `/series`
//! (downsampled state/action timeseries) and `/consistency` (per-episode anomaly
//! localization) reads.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, Query, State};
use futures::future::try_join_all;
use serde::Deserialize;
use pareto_analytics::ConsistencyParams;
use pareto_index::{
    EpisodeCurationFlag, EpisodeMeta, OpenedIndex, OrderingMethod,
    representative_preview_frames_by_episode,
};
use pareto_lerobot::frame_count_duration_secs;
use pareto_search::{EpisodeSearchOptions, SearchParams};
use utoipa::{IntoParams, ToSchema};
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;

use crate::auth::{Authorized, ViewData};
use crate::dto::{
    ApiErrorBody, ConsistencySegmentDto, DatasetEpisodeAveragesDto, EpisodeBrowseItemDto,
    EpisodeBrowseRankingDto, EpisodeBrowseResponse, EpisodeCamera, EpisodeClusterGroupDto,
    EpisodeClusterOverviewResponse, EpisodeConsistencyDetailDto, EpisodeDetailResponse,
    EpisodePreviewFramesDto, EpisodePreviewFramesResponse, EpisodeSeriesResponse, FrameHitDto,
    PreviewFrameDto, PreviewRenditionDto, TaskFacetDto, TaskFacetsResponse, asset_url,
    episode_curation_flag_dto, frame_hit_dto, preview_frame_dto,
};
use crate::episode_clusters::{EpisodeClusterGroup, hdbscan_cluster_overview};
use crate::error::ApiError;
use crate::handlers::annotations::{curation_flags_for_dataset, curation_flags_for_datasets};
use crate::handlers::episode_assets::episode_preview_urls_from_metadata;
use crate::handlers::search_api::{SearchScope, resolve_search_scope};
use crate::handlers::task_filters::ExactTaskFilter;
use crate::handlers::validate_query_param_range;
use crate::state::{
    AppState, CachedEpisodeRepresentativeness, OpenedDataset, OptionalDatasetOpenOutcome,
    RawDatasetAvailability,
};

/// Default episode count returned by the browse endpoint.
const DEFAULT_BROWSE_LIMIT: usize = 60;
/// Upper bound of one browse page.
const MAX_BROWSE_LIMIT: usize = 1_000;
/// Frame hits returned when `q` is given without an explicit `frames` count.
const DEFAULT_EPISODE_FRAME_HITS: usize = 60;
/// Upper bound of the `frames` query parameter.
const MAX_EPISODE_FRAME_HITS: usize = 1_000;
/// The per-episode search always fetches at least this many candidates.
const MINIMUM_CANDIDATE_FRAMES: usize = 200;
/// Neutral timeline thumbnails carried by the canonical episode card.
const REPRESENTATIVE_PREVIEW_FRAME_COUNT: usize = 5;
/// Upper bound on episode groups returned by one preview-frame batch request.
const MAX_PREVIEW_FRAME_EPISODES: usize = 100;

/// Metadata-only ordering strategies supported by the episode browser.
///
/// The HTTP boundary deliberately accepts an arbitrary string and maps unknown
/// values to [`Self::RoundRobin`], allowing newer clients to talk safely to an
/// older server. [`select_browse_episode_page`] remains the single injection
/// point between a strategy and stable pagination.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ToSchema)]
#[serde(rename_all = "snake_case")]
pub(crate) enum EpisodeOrdering {
    /// Episode index ascending within each dataset, with datasets interleaved
    /// in dataset-id order. This preserves the original browse behavior.
    #[default]
    RoundRobin,
    /// Sidecar rank ascending within each dataset, followed by the same
    /// dataset-id round-robin interleaving as the default ordering.
    Representativeness,
}

enum ParsedEpisodeOrdering {
    Known(EpisodeOrdering),
    Unknown(String),
}

impl ParsedEpisodeOrdering {
    fn from_query_parameter(raw_ordering: Option<&str>) -> Self {
        match raw_ordering {
            None | Some("round_robin") => Self::Known(EpisodeOrdering::RoundRobin),
            Some("representativeness") => Self::Known(EpisodeOrdering::Representativeness),
            Some(unknown_ordering) => Self::Unknown(unknown_ordering.to_owned()),
        }
    }

    fn effective_ordering(&self) -> EpisodeOrdering {
        match self {
            Self::Known(ordering) => *ordering,
            Self::Unknown(raw_ordering) => {
                tracing::warn!(
                    ordering = raw_ordering,
                    "unknown episode browse ordering; using round_robin"
                );
                EpisodeOrdering::RoundRobin
            }
        }
    }
}

fn effective_episode_ordering(raw_ordering: Option<&str>) -> EpisodeOrdering {
    ParsedEpisodeOrdering::from_query_parameter(raw_ordering).effective_ordering()
}

pub(crate) fn api_routes() -> OpenApiRouter<AppState> {
    OpenApiRouter::new()
        .routes(routes!(browse_episodes))
        .routes(routes!(list_episode_clusters))
        .routes(routes!(list_task_facets))
        .routes(routes!(get_episode_preview_frames))
        .routes(routes!(get_episode_detail))
        .routes(routes!(get_episode_series))
        .routes(routes!(get_episode_consistency))
}

/// Query parameters of `GET /api/episodes`.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct EpisodeBrowseQueryParams {
    /// Single dataset id from the catalog. Omit (or pass `*`) to browse every
    /// indexed dataset; use `datasets` for an explicit multi-dataset list.
    dataset: Option<String>,
    /// Comma-separated dataset ids, e.g. `alpha,beta`. Takes precedence over
    /// `dataset` and is de-duplicated in first-seen order.
    datasets: Option<String>,
    /// Number of matching episodes to skip (default 0).
    offset: Option<usize>,
    /// Maximum matching episodes returned (default 60, maximum 1000).
    limit: Option<usize>,
    /// Case-insensitive substring filter over any task on the episode.
    task_contains: Option<String>,
    /// Exact, case-sensitive match against one complete episode task. Takes
    /// precedence over `task_contains`.
    task_exact: Option<String>,
    /// Restrict the page to episodes carrying any current curation flag.
    flagged_only: Option<bool>,
    /// Metadata-only ordering strategy. `representativeness` reads the
    /// per-dataset ordering sidecar; absent or unknown values use
    /// `round_robin`.
    #[param(value_type = Option<EpisodeOrdering>)]
    ordering: Option<String>,
    /// HDBSCAN group: a non-negative cluster id or `noise`. Requires
    /// `ordering=representativeness`; multi-dataset scopes also require
    /// `cluster_dataset`.
    cluster: Option<String>,
    /// Dataset owning `cluster`. Optional for a single-dataset scope and
    /// required when drilling into a group from a multi-dataset scope.
    cluster_dataset: Option<String>,
    /// When true, an explicitly selected dataset that is unknown or lacks a
    /// COMPLETE index (unindexed, failed, or still a mid-ingest checkpoint)
    /// is skipped instead of failing the request with 404/409. Exists so the
    /// public UI can browse a pinned dataset allowlist without first
    /// reconciling it against the registry. Default false.
    skip_unavailable: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EpisodeClusterSelection {
    Cluster(u32),
    Noise,
}

impl EpisodeClusterSelection {
    fn parse(raw_cluster: Option<&str>) -> Result<Option<Self>, ApiError> {
        let Some(raw_cluster) = raw_cluster else {
            return Ok(None);
        };
        if raw_cluster == "noise" {
            return Ok(Some(Self::Noise));
        }
        let cluster_id = raw_cluster.parse::<u32>().map_err(|_parse_error| {
            ApiError::bad_request(
                "invalid_cluster",
                "query parameter cluster must be a non-negative integer or \"noise\"",
            )
        })?;
        Ok(Some(Self::Cluster(cluster_id)))
    }

    const fn matches(self, ranking: EpisodeBrowseRankingDto) -> bool {
        match (self, ranking) {
            (
                Self::Cluster(selected_cluster_id),
                EpisodeBrowseRankingDto::HdbscanCluster { cluster_id, .. },
            ) => selected_cluster_id == cluster_id,
            (Self::Noise, EpisodeBrowseRankingDto::HdbscanNoise { .. }) => true,
            (Self::Cluster(_) | Self::Noise, _) => false,
        }
    }
}

/// Lightweight, borrowed browse candidates for one dataset. The endpoint
/// scans these references to compute totals and pagination before allocating
/// any response DTO strings or preview URL maps.
#[derive(Clone)]
struct BrowseDatasetCandidates<'metadata> {
    dataset_id: &'metadata str,
    asset_version: u64,
    dataset_fps: f64,
    curation_flags: HashMap<u32, EpisodeCurationFlag>,
    episode_metadata_source: BrowseEpisodeMetadataSource<'metadata>,
    representativeness: BrowseRepresentativeness<'metadata>,
}

#[derive(Clone)]
enum BrowseRepresentativeness<'metadata> {
    Available(&'metadata CachedEpisodeRepresentativeness),
    Unavailable,
}

impl BrowseRepresentativeness<'_> {
    fn ranking_for_episode(&self, episode_index: u32) -> Option<EpisodeBrowseRankingDto> {
        match self {
            Self::Available(representativeness) => {
                representativeness.ranking_for_episode(episode_index)
            }
            Self::Unavailable => None,
        }
    }
}

impl BrowseDatasetCandidates<'_> {
    /// This dataset's cluster overview over the request's (possibly task/flag
    /// filtered) candidates, through the same pure function the per-dataset
    /// cache uses. `None` without a complete HDBSCAN ordering.
    fn hdbscan_cluster_groups(&self) -> Option<Vec<EpisodeClusterGroup>> {
        let BrowseRepresentativeness::Available(representativeness) = &self.representativeness
        else {
            return None;
        };
        let ordered_episode_metadata = (0..self.episode_metadata_source.len())
            .filter_map(|ordered_position| self.episode_metadata_source.get(ordered_position));
        hdbscan_cluster_overview(
            self.dataset_id,
            ordered_episode_metadata,
            representativeness,
        )
    }

    /// Whether `cluster`/`cluster_dataset` drill-down can select groups here:
    /// exactly the condition under which [`Self::filter_to_cluster`] filters.
    fn supports_cluster_drill_down(&self) -> bool {
        matches!(
            &self.representativeness,
            BrowseRepresentativeness::Available(representativeness)
                if representativeness.method() == OrderingMethod::HdbscanV1
        )
    }

    fn filter_to_cluster(&mut self, cluster_selection: EpisodeClusterSelection) {
        let BrowseRepresentativeness::Available(representativeness) = &self.representativeness
        else {
            return;
        };
        if representativeness.method() != OrderingMethod::HdbscanV1 {
            return;
        }
        let unfiltered_episode_metadata_source = std::mem::replace(
            &mut self.episode_metadata_source,
            BrowseEpisodeMetadataSource::Filtered(Vec::new()),
        );
        self.episode_metadata_source = unfiltered_episode_metadata_source
            .filtered_to_cluster(representativeness, cluster_selection);
    }

    fn remove_all_episodes(&mut self) {
        self.episode_metadata_source = BrowseEpisodeMetadataSource::Filtered(Vec::new());
    }
}

/// Validates the `cluster`/`cluster_dataset` drill-down parameters and, when a
/// group is selected, narrows the candidates to its members (removing every
/// other dataset from the scope). Overview data itself is served by
/// [`list_episode_clusters`], never by browse.
fn prepare_clustered_browse(
    episode_ordering: EpisodeOrdering,
    cluster_selection: Option<EpisodeClusterSelection>,
    cluster_dataset_id: Option<&str>,
    browse_candidates_by_dataset: &mut [BrowseDatasetCandidates<'_>],
) -> Result<(), ApiError> {
    if cluster_selection.is_some() && episode_ordering != EpisodeOrdering::Representativeness {
        return Err(ApiError::bad_request(
            "cluster_requires_representativeness",
            "query parameter cluster requires ordering=representativeness",
        ));
    }
    if cluster_selection.is_none() && cluster_dataset_id.is_some() {
        return Err(ApiError::bad_request(
            "cluster_dataset_requires_cluster",
            "query parameter cluster_dataset requires cluster",
        ));
    }
    let Some(cluster_selection) = cluster_selection else {
        return Ok(());
    };

    let selected_dataset_position = match cluster_dataset_id {
        Some(selected_dataset_id) => browse_candidates_by_dataset
            .iter()
            .position(|dataset_candidates| dataset_candidates.dataset_id == selected_dataset_id)
            .ok_or_else(|| {
                ApiError::bad_request(
                    "cluster_dataset_outside_scope",
                    "query parameter cluster_dataset must name a dataset in the active scope",
                )
            })?,
        None if browse_candidates_by_dataset.len() == 1 => 0,
        None => {
            return Err(ApiError::bad_request(
                "cluster_requires_dataset",
                "query parameter cluster_dataset is required for a multi-dataset cluster",
            ));
        }
    };
    let selected_dataset_supports_drill_down = browse_candidates_by_dataset
        .get(selected_dataset_position)
        .is_some_and(BrowseDatasetCandidates::supports_cluster_drill_down);
    if !selected_dataset_supports_drill_down {
        return Err(ApiError::bad_request(
            "cluster_unavailable",
            "the selected dataset does not have an HDBSCAN browse ordering",
        ));
    }

    for (dataset_position, dataset_candidates) in
        browse_candidates_by_dataset.iter_mut().enumerate()
    {
        if dataset_position == selected_dataset_position {
            dataset_candidates.filter_to_cluster(cluster_selection);
        } else {
            dataset_candidates.remove_all_episodes();
        }
    }
    Ok(())
}

/// Ordered metadata access for one dataset. Unfiltered pages borrow the
/// index's open-time ordering directly; only a real task filter allocates a
/// compact vector of matching references.
#[derive(Clone)]
enum BrowseEpisodeMetadataSource<'metadata> {
    AllIndexed(&'metadata OpenedIndex),
    Representativeness {
        index: &'metadata OpenedIndex,
        episode_indices_in_sequence: &'metadata [u32],
    },
    Filtered(Vec<&'metadata EpisodeMeta>),
}

impl<'metadata> BrowseEpisodeMetadataSource<'metadata> {
    fn len(&self) -> usize {
        match self {
            Self::AllIndexed(index) => index.indexed_episode_metadata_count().unwrap_or_default(),
            Self::Representativeness {
                episode_indices_in_sequence,
                ..
            } => episode_indices_in_sequence.len(),
            Self::Filtered(episode_metadata) => episode_metadata.len(),
        }
    }

    fn get(&self, ordered_position: usize) -> Option<&'metadata EpisodeMeta> {
        match self {
            Self::AllIndexed(index) => {
                (*index).indexed_episode_metadata_at_ordered_position(ordered_position)
            }
            Self::Representativeness {
                index,
                episode_indices_in_sequence,
            } => index.episode_meta(*episode_indices_in_sequence.get(ordered_position)?),
            Self::Filtered(episode_metadata) => episode_metadata.get(ordered_position).copied(),
        }
    }

    /// Reorders the selected candidates using the validated complete sequence.
    fn ordered_by_representativeness(
        self,
        representativeness: &'metadata CachedEpisodeRepresentativeness,
    ) -> Self {
        match self {
            Self::AllIndexed(index) | Self::Representativeness { index, .. } => {
                Self::Representativeness {
                    index,
                    episode_indices_in_sequence: representativeness.episode_indices_in_sequence(),
                }
            }
            Self::Filtered(selected_episode_metadata) => {
                let mut selected_metadata_by_episode_index: HashMap<u32, &EpisodeMeta> =
                    selected_episode_metadata
                        .into_iter()
                        .map(|episode_metadata| (episode_metadata.episode_index, episode_metadata))
                        .collect();
                let ordered_episode_metadata = representativeness
                    .episode_indices_in_sequence()
                    .iter()
                    .filter_map(|episode_index| {
                        selected_metadata_by_episode_index.remove(episode_index)
                    })
                    .collect();
                Self::Filtered(ordered_episode_metadata)
            }
        }
    }

    fn filtered_to_cluster(
        self,
        representativeness: &CachedEpisodeRepresentativeness,
        cluster_selection: EpisodeClusterSelection,
    ) -> Self {
        let selected_episode_metadata = (0..self.len())
            .filter_map(|ordered_position| self.get(ordered_position))
            .filter(|episode_metadata| {
                representativeness
                    .ranking_for_episode(episode_metadata.episode_index)
                    .is_some_and(|ranking| cluster_selection.matches(ranking))
            })
            .collect();
        Self::Filtered(selected_episode_metadata)
    }
}

/// One selected episode after global round-robin pagination.
#[derive(Clone, Copy)]
struct SelectedBrowseEpisode<'metadata> {
    dataset_id: &'metadata str,
    asset_version: u64,
    dataset_fps: f64,
    episode_metadata: &'metadata EpisodeMeta,
    curation_flag: Option<EpisodeCurationFlag>,
    ranking: Option<EpisodeBrowseRankingDto>,
}

/// Browse indexed episode metadata without embedding a query. Each dataset is
/// ordered independently by the selected metadata strategy, then datasets are
/// round-robin interleaved before applying a stable global offset/limit page.
#[utoipa::path(
    get,
    path = "/api/episodes",
    params(EpisodeBrowseQueryParams),
    responses(
        (status = 200, description = "Stable page of indexed episodes", body = EpisodeBrowseResponse),
        (status = 400, description = "Malformed or out-of-range parameters", body = ApiErrorBody),
        (status = 404, description = "Unknown explicitly selected dataset id", body = ApiErrorBody),
        (status = 409, description = "An explicitly selected dataset is not indexed yet", body = ApiErrorBody)
    ),
    tag = "episodes"
)]
pub(crate) async fn browse_episodes(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    Query(query_params): Query<EpisodeBrowseQueryParams>,
) -> Result<Json<EpisodeBrowseResponse>, ApiError> {
    let data_scope = authorization.scope();
    let scope = resolve_search_scope(
        query_params.dataset.as_deref(),
        query_params.datasets.as_deref(),
    );
    let explicit_scope_availability =
        ExplicitScopeAvailability::from_skip_unavailable(query_params.skip_unavailable);
    require_explicit_scope_datasets(&state, data_scope, &scope, explicit_scope_availability)
        .await?;

    let limit = query_params.limit.unwrap_or(DEFAULT_BROWSE_LIMIT);
    validate_query_param_range("limit", limit, MAX_BROWSE_LIMIT)?;
    let offset = query_params.offset.unwrap_or_default();
    let lowercase_task_needle =
        lowercase_nonempty_task_needle(query_params.task_contains.as_deref());
    let exact_task_filter = ExactTaskFilter::parse(query_params.task_exact.as_deref());
    let flagged_only = query_params.flagged_only.unwrap_or(false);
    let episode_ordering = effective_episode_ordering(query_params.ordering.as_deref());
    let cluster_selection = EpisodeClusterSelection::parse(query_params.cluster.as_deref())?;
    let opened_datasets =
        resolve_browse_datasets(&state, data_scope, &scope, explicit_scope_availability).await?;
    let opened_dataset_ids: Vec<String> = opened_datasets
        .iter()
        .map(|(dataset_id, _opened_dataset)| dataset_id.clone())
        .collect();
    let mut curation_flags_by_dataset = if flagged_only {
        curation_flags_for_datasets(&state, data_scope, &opened_dataset_ids).await?
    } else {
        HashMap::new()
    };
    let representativeness_by_dataset = match episode_ordering {
        EpisodeOrdering::RoundRobin => vec![None; opened_datasets.len()],
        EpisodeOrdering::Representativeness => {
            read_cached_representativeness(&opened_datasets).await?
        }
    };
    let empty_curation_flags = HashMap::new();
    let mut browse_candidates_by_dataset: Vec<BrowseDatasetCandidates<'_>> = opened_datasets
        .iter()
        .zip(representativeness_by_dataset)
        .map(|((dataset_id, opened_dataset), representativeness)| {
            let curation_flags = curation_flags_by_dataset
                .get(dataset_id)
                .unwrap_or(&empty_curation_flags);
            browse_candidates_for_dataset(
                dataset_id,
                opened_dataset,
                lowercase_task_needle.as_deref(),
                exact_task_filter.as_ref(),
                flagged_only,
                curation_flags,
                representativeness,
            )
        })
        .collect();
    prepare_clustered_browse(
        episode_ordering,
        cluster_selection,
        query_params.cluster_dataset.as_deref(),
        &mut browse_candidates_by_dataset,
    )?;
    let (total, mut selected_episodes) = select_browse_episode_page(
        episode_ordering,
        browse_candidates_by_dataset,
        offset,
        limit,
    );
    if !flagged_only {
        let selected_dataset_ids: Vec<String> = selected_episodes
            .iter()
            .map(|selected_episode| selected_episode.dataset_id.to_owned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        curation_flags_by_dataset =
            curation_flags_for_datasets(&state, data_scope, &selected_dataset_ids).await?;
    }
    for selected_episode in &mut selected_episodes {
        selected_episode.curation_flag = curation_flags_by_dataset
            .get(selected_episode.dataset_id)
            .and_then(|curation_flags| {
                curation_flags
                    .get(&selected_episode.episode_metadata.episode_index)
                    .copied()
            });
    }
    let episodes = selected_episodes
        .into_iter()
        .map(browse_item_from_selected_episode)
        .collect();

    Ok(Json(EpisodeBrowseResponse {
        total,
        offset,
        limit,
        episodes,
    }))
}

/// Initializes each opened dataset's immutable representativeness cache concurrently.
async fn read_cached_representativeness(
    opened_datasets: &[(String, Arc<OpenedDataset>)],
) -> Result<Vec<Option<&CachedEpisodeRepresentativeness>>, ApiError> {
    try_join_all(
        opened_datasets
            .iter()
            .map(|(dataset_id, opened_dataset)| async move {
                opened_dataset.episode_representativeness(dataset_id).await
            }),
    )
    .await
}

/// Query parameters of `GET /api/episodes/clusters`.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct EpisodeClusterOverviewQueryParams {
    /// Single dataset id from the catalog. Omit (or pass `*`) for every
    /// indexed dataset; use `datasets` for an explicit multi-dataset list.
    dataset: Option<String>,
    /// Comma-separated dataset ids, e.g. `alpha,beta`. Takes precedence over
    /// `dataset` and is de-duplicated in first-seen order.
    datasets: Option<String>,
    /// Number of matching cluster groups to skip (default 0).
    offset: Option<usize>,
    /// Maximum matching cluster groups returned (default 60, maximum 1000).
    limit: Option<usize>,
    /// Case-insensitive substring filter over any task on an episode; group
    /// membership and counts cover only matching episodes.
    task_contains: Option<String>,
    /// Exact, case-sensitive match against one complete episode task. Takes
    /// precedence over `task_contains`.
    task_exact: Option<String>,
    /// Restrict group membership to episodes carrying any curation flag.
    flagged_only: Option<bool>,
    /// When true, an explicitly selected dataset that is unknown or lacks a
    /// COMPLETE index (unindexed, failed, or still a mid-ingest checkpoint)
    /// is skipped instead of failing the request with 404/409. Exists so the
    /// public UI can browse a pinned dataset allowlist without first
    /// reconciling it against the registry. Default false.
    skip_unavailable: Option<bool>,
}

/// The dataset scope's HDBSCAN cluster overview as a stable offset page:
/// datasets in ascending dataset-id order, each contributing its dense
/// clusters in exploration order followed by its optional noise group.
///
/// The unfiltered per-dataset overview is computed once per opened index and
/// cached, so repeat visits and scroll pages never rescan episode metadata;
/// task/flag filtered requests recompute their overview per request. `groups`
/// is empty (with `total` 0) when any dataset in the scope lacks a complete
/// HDBSCAN ordering.
#[utoipa::path(
    get,
    path = "/api/episodes/clusters",
    params(EpisodeClusterOverviewQueryParams),
    responses(
        (status = 200, description = "Stable page of dataset-qualified HDBSCAN cluster groups", body = EpisodeClusterOverviewResponse),
        (status = 400, description = "Malformed or out-of-range parameters", body = ApiErrorBody),
        (status = 404, description = "Unknown explicitly selected dataset id (unless skip_unavailable)", body = ApiErrorBody),
        (status = 409, description = "An explicitly selected dataset is not indexed yet (unless skip_unavailable)", body = ApiErrorBody)
    ),
    tag = "episodes"
)]
pub(crate) async fn list_episode_clusters(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    Query(query_params): Query<EpisodeClusterOverviewQueryParams>,
) -> Result<Json<EpisodeClusterOverviewResponse>, ApiError> {
    let data_scope = authorization.scope();
    let scope = resolve_search_scope(
        query_params.dataset.as_deref(),
        query_params.datasets.as_deref(),
    );
    let explicit_scope_availability =
        ExplicitScopeAvailability::from_skip_unavailable(query_params.skip_unavailable);
    require_explicit_scope_datasets(&state, data_scope, &scope, explicit_scope_availability)
        .await?;

    let limit = query_params.limit.unwrap_or(DEFAULT_BROWSE_LIMIT);
    validate_query_param_range("limit", limit, MAX_BROWSE_LIMIT)?;
    let offset = query_params.offset.unwrap_or_default();
    let lowercase_task_needle =
        lowercase_nonempty_task_needle(query_params.task_contains.as_deref());
    let exact_task_filter = ExactTaskFilter::parse(query_params.task_exact.as_deref());
    let flagged_only = query_params.flagged_only.unwrap_or(false);
    let opened_datasets =
        resolve_browse_datasets(&state, data_scope, &scope, explicit_scope_availability).await?;

    let has_metadata_filter =
        exact_task_filter.is_some() || lowercase_task_needle.is_some() || flagged_only;
    let complete_cluster_overview = if has_metadata_filter {
        filtered_cluster_overview(
            &state,
            data_scope,
            &opened_datasets,
            lowercase_task_needle.as_deref(),
            exact_task_filter.as_ref(),
            flagged_only,
        )
        .await?
    } else {
        cached_cluster_overview(&opened_datasets).await?
    };

    let all_groups = complete_cluster_overview.unwrap_or_default();
    let total = all_groups.len();
    let groups = all_groups.into_iter().skip(offset).take(limit).collect();
    Ok(Json(EpisodeClusterOverviewResponse {
        total,
        offset,
        limit,
        groups,
    }))
}

/// Concatenates each dataset's CACHED unfiltered overview in the scope's
/// dataset-id order. `None` when the scope is empty or any dataset lacks a
/// complete HDBSCAN ordering (the overview is all-or-nothing, matching the
/// overview browse responses used to inline).
async fn cached_cluster_overview(
    opened_datasets: &[(String, Arc<OpenedDataset>)],
) -> Result<Option<Vec<EpisodeClusterGroupDto>>, ApiError> {
    if opened_datasets.is_empty() {
        return Ok(None);
    }
    let overview_by_dataset = try_join_all(opened_datasets.iter().map(
        |(dataset_id, opened_dataset)| async move {
            opened_dataset.episode_cluster_overview(dataset_id).await
        },
    ))
    .await?;
    Ok(overview_by_dataset
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .map(|dataset_overviews| {
            dataset_overviews
                .iter()
                .flat_map(|dataset_overview| dataset_overview.iter())
                .map(episode_cluster_group_dto)
                .collect()
        }))
}

/// Recomputes the overview for a task/flag-filtered request through the same
/// pure function the cache uses, so group counts and representatives reflect
/// only matching episodes. Never cached: filters vary per request.
async fn filtered_cluster_overview(
    state: &AppState,
    data_scope: &pareto_api_types::DataScope,
    opened_datasets: &[(String, Arc<OpenedDataset>)],
    lowercase_task_needle: Option<&str>,
    exact_task_filter: Option<&ExactTaskFilter>,
    flagged_only: bool,
) -> Result<Option<Vec<EpisodeClusterGroupDto>>, ApiError> {
    if opened_datasets.is_empty() {
        return Ok(None);
    }
    let opened_dataset_ids: Vec<String> = opened_datasets
        .iter()
        .map(|(dataset_id, _opened_dataset)| dataset_id.clone())
        .collect();
    let curation_flags_by_dataset = if flagged_only {
        curation_flags_for_datasets(state, data_scope, &opened_dataset_ids).await?
    } else {
        HashMap::new()
    };
    let representativeness_by_dataset = read_cached_representativeness(opened_datasets).await?;
    let empty_curation_flags = HashMap::new();
    let mut cluster_groups = Vec::new();
    for ((dataset_id, opened_dataset), representativeness) in
        opened_datasets.iter().zip(representativeness_by_dataset)
    {
        let curation_flags = curation_flags_by_dataset
            .get(dataset_id)
            .unwrap_or(&empty_curation_flags);
        let dataset_candidates = browse_candidates_for_dataset(
            dataset_id,
            opened_dataset,
            lowercase_task_needle,
            exact_task_filter,
            flagged_only,
            curation_flags,
            representativeness,
        );
        let Some(dataset_cluster_groups) = dataset_candidates.hdbscan_cluster_groups() else {
            return Ok(None);
        };
        cluster_groups.extend(dataset_cluster_groups.iter().map(episode_cluster_group_dto));
    }
    Ok(Some(cluster_groups))
}

/// Maps the server-core overview domain type onto the wire DTO.
fn episode_cluster_group_dto(cluster_group: &EpisodeClusterGroup) -> EpisodeClusterGroupDto {
    match cluster_group {
        EpisodeClusterGroup::Cluster {
            dataset_id,
            cluster_id,
            episode_count,
            representative_episode_index,
            task,
        } => EpisodeClusterGroupDto::Cluster {
            dataset_id: dataset_id.clone(),
            cluster_id: *cluster_id,
            episode_count: *episode_count,
            representative_episode_index: *representative_episode_index,
            task: task.clone(),
        },
        EpisodeClusterGroup::Noise {
            dataset_id,
            episode_count,
            representative_episode_index,
        } => EpisodeClusterGroupDto::Noise {
            dataset_id: dataset_id.clone(),
            episode_count: *episode_count,
            representative_episode_index: *representative_episode_index,
        },
    }
}

/// How an explicit `dataset`/`datasets` selection treats a dataset that is
/// unknown or has no complete index. Explicit scopes fail fast unless the
/// caller opted out via `skip_unavailable`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExplicitScopeAvailability {
    /// Unknown ids are 404s and unindexed datasets are 409s; a readable
    /// mid-ingest checkpoint serves its partial episodes (strict clients
    /// gate on the dataset registry instead).
    FailFast,
    /// Unknown datasets and datasets without a COMPLETE index are silently
    /// dropped from the scope. Stricter than the readable-index rule of the
    /// all-dataset scope: lenient callers pin dataset lists without
    /// consulting the registry, so a mid-ingest checkpoint must not leak
    /// partial episodes here.
    SkipUnavailable,
}

impl ExplicitScopeAvailability {
    fn from_skip_unavailable(skip_unavailable: Option<bool>) -> Self {
        if skip_unavailable.unwrap_or(false) {
            Self::SkipUnavailable
        } else {
            Self::FailFast
        }
    }
}

/// The explicit scope's fail-fast 404 gate: every explicitly selected dataset
/// must exist in the catalog before any index is opened. A lenient scope
/// resolves availability per dataset in [`resolve_browse_datasets`] instead.
async fn require_explicit_scope_datasets(
    state: &AppState,
    data_scope: &pareto_api_types::DataScope,
    scope: &SearchScope,
    explicit_scope_availability: ExplicitScopeAvailability,
) -> Result<(), ApiError> {
    if let SearchScope::Explicit(dataset_ids) = scope
        && explicit_scope_availability == ExplicitScopeAvailability::FailFast
    {
        for dataset_id in dataset_ids {
            let dataset = super::scoped_dataset_id(data_scope, dataset_id)?;
            state.require_dataset(&dataset).await?;
        }
    }
    Ok(())
}

/// Opens the selected datasets without considering the active embedding
/// provider. Explicit scopes preserve their fail-fast 409 behavior unless
/// `skip_unavailable` relaxed them (which serves only COMPLETE indexes); the
/// all scope skips datasets that do not yet have a readable index.
async fn resolve_browse_datasets(
    state: &AppState,
    data_scope: &pareto_api_types::DataScope,
    scope: &SearchScope,
    explicit_scope_availability: ExplicitScopeAvailability,
) -> Result<Vec<(String, Arc<OpenedDataset>)>, ApiError> {
    match scope {
        SearchScope::Explicit(dataset_ids) => {
            let mut deterministically_ordered_ids = dataset_ids.clone();
            deterministically_ordered_ids.sort_unstable();
            let mut opened_datasets = Vec::with_capacity(deterministically_ordered_ids.len());
            for dataset_id in deterministically_ordered_ids {
                let dataset = super::scoped_dataset_id(data_scope, &dataset_id)?;
                match explicit_scope_availability {
                    ExplicitScopeAvailability::FailFast => {
                        let opened_dataset = state.opened_dataset(&dataset).await?;
                        opened_datasets.push((dataset_id, opened_dataset));
                    }
                    ExplicitScopeAvailability::SkipUnavailable => {
                        match state.opened_dataset_if_available(&dataset).await? {
                            // A readable mid-ingest CHECKPOINT is also skipped:
                            // nothing short of a complete index may leak partial
                            // episodes into a registry-blind pinned scope.
                            OptionalDatasetOpenOutcome::Available(opened_dataset)
                                if opened_dataset.index.manifest().is_complete() =>
                            {
                                opened_datasets.push((dataset_id, opened_dataset));
                            }
                            OptionalDatasetOpenOutcome::Available(_)
                            | OptionalDatasetOpenOutcome::Unavailable => {}
                        }
                    }
                }
            }
            Ok(opened_datasets)
        }
        SearchScope::AllCompatible => {
            let mut dataset_records = state.dataset_records(data_scope).await?;
            dataset_records.sort_unstable_by(|left, right| left.id.cmp(&right.id));
            let mut opened_datasets = Vec::new();
            for dataset_record in dataset_records {
                let dataset = super::scoped_dataset_id(data_scope, &dataset_record.id)?;
                let opened_dataset = match state.opened_dataset_if_available(&dataset).await? {
                    OptionalDatasetOpenOutcome::Available(opened_dataset) => opened_dataset,
                    OptionalDatasetOpenOutcome::Unavailable => continue,
                };
                opened_datasets.push((dataset_record.id, opened_dataset));
            }
            Ok(opened_datasets)
        }
    }
}

/// Selects the ordered episode metadata source for one opened dataset.
/// Metadata strings and preview maps remain un-cloned until after pagination.
fn browse_candidates_for_dataset<'metadata>(
    dataset_id: &'metadata str,
    opened_dataset: &'metadata OpenedDataset,
    lowercase_task_needle: Option<&str>,
    exact_task_filter: Option<&ExactTaskFilter>,
    flagged_only: bool,
    curation_flags: &HashMap<u32, EpisodeCurationFlag>,
    cached_representativeness: Option<&'metadata CachedEpisodeRepresentativeness>,
) -> BrowseDatasetCandidates<'metadata> {
    let asset_version = opened_dataset.index.manifest().created_at_unix_secs;
    let has_metadata_filter =
        exact_task_filter.is_some() || lowercase_task_needle.is_some() || flagged_only;
    let episode_metadata_source = if has_metadata_filter {
        let matching_episode_metadata = (0..opened_dataset
            .index
            .indexed_episode_metadata_count()
            .unwrap_or_default())
            .filter_map(|ordered_position| {
                let episode_metadata = opened_dataset
                    .index
                    .indexed_episode_metadata_at_ordered_position(ordered_position)?;
                let task_matches = exact_task_filter.map_or_else(
                    || {
                        lowercase_task_needle.is_none_or(|task_needle| {
                            episode_tasks_contain_lowercase_needle(
                                &episode_metadata.tasks,
                                task_needle,
                            )
                        })
                    },
                    |exact_task_filter| exact_task_filter.matches(&episode_metadata.tasks),
                );
                let flag_matches =
                    !flagged_only || curation_flags.contains_key(&episode_metadata.episode_index);
                (task_matches && flag_matches).then_some(episode_metadata)
            })
            .collect();
        BrowseEpisodeMetadataSource::Filtered(matching_episode_metadata)
    } else {
        BrowseEpisodeMetadataSource::AllIndexed(&opened_dataset.index)
    };
    let representativeness = cached_representativeness.map_or(
        BrowseRepresentativeness::Unavailable,
        BrowseRepresentativeness::Available,
    );
    BrowseDatasetCandidates {
        dataset_id,
        asset_version,
        dataset_fps: opened_dataset
            .index
            .episode_meta_dataset_fps()
            .unwrap_or_default(),
        curation_flags: curation_flags.clone(),
        episode_metadata_source,
        representativeness,
    }
}

/// Dataset-scope query parameters shared by the exact task-facet panel.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct TaskFacetsQueryParams {
    /// Single dataset id. Omit (or pass `*`) for every indexed dataset.
    dataset: Option<String>,
    /// Comma-separated explicit dataset ids. Takes precedence over `dataset`.
    datasets: Option<String>,
}

/// List exact natural-language tasks and their distinct episode counts using
/// the denormalized episode metadata sidecars only.
#[utoipa::path(
    get,
    path = "/api/episodes/tasks",
    params(TaskFacetsQueryParams),
    responses(
        (status = 200, description = "Exact task facets for the dataset scope", body = TaskFacetsResponse),
        (status = 404, description = "Unknown explicitly selected dataset id", body = ApiErrorBody),
        (status = 409, description = "An explicitly selected dataset is not indexed yet", body = ApiErrorBody)
    ),
    tag = "episodes"
)]
pub(crate) async fn list_task_facets(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    Query(query_params): Query<TaskFacetsQueryParams>,
) -> Result<Json<TaskFacetsResponse>, ApiError> {
    let data_scope = authorization.scope();
    let scope = resolve_search_scope(
        query_params.dataset.as_deref(),
        query_params.datasets.as_deref(),
    );
    require_explicit_scope_datasets(
        &state,
        data_scope,
        &scope,
        ExplicitScopeAvailability::FailFast,
    )
    .await?;
    let opened_datasets = resolve_browse_datasets(
        &state,
        data_scope,
        &scope,
        ExplicitScopeAvailability::FailFast,
    )
    .await?;
    let mut total_episodes = 0usize;
    let mut episode_count_by_task: BTreeMap<String, usize> = BTreeMap::new();
    for (_dataset_id, opened_dataset) in opened_datasets {
        let dataset_task_facets = opened_dataset.task_facets();
        total_episodes = total_episodes.saturating_add(dataset_task_facets.total_episodes());
        for (task, dataset_episode_count) in dataset_task_facets.episode_counts_by_task() {
            let episode_count = episode_count_by_task.entry(task.to_owned()).or_default();
            *episode_count = episode_count.saturating_add(dataset_episode_count);
        }
    }
    let mut tasks: Vec<TaskFacetDto> = episode_count_by_task
        .into_iter()
        .map(|(task, episode_count)| TaskFacetDto {
            task,
            episode_count,
        })
        .collect();
    tasks.sort_unstable_by(|left, right| {
        right
            .episode_count
            .cmp(&left.episode_count)
            .then_with(|| left.task.cmp(&right.task))
    });
    Ok(Json(TaskFacetsResponse {
        total_episodes,
        tasks,
    }))
}

/// Allocates one wire DTO only after the episode survived global pagination.
fn browse_item_from_selected_episode(
    selected_episode: SelectedBrowseEpisode<'_>,
) -> EpisodeBrowseItemDto {
    let episode_metadata = selected_episode.episode_metadata;
    EpisodeBrowseItemDto {
        dataset_id: selected_episode.dataset_id.to_owned(),
        episode_index: episode_metadata.episode_index,
        tasks: episode_metadata.tasks.clone(),
        length_frames: episode_metadata.length_frames,
        duration_secs: frame_count_duration_secs(
            episode_metadata.length_frames,
            selected_episode.dataset_fps,
        ),
        cameras: episode_metadata.cameras.clone(),
        preview_urls: episode_preview_urls_from_metadata(
            episode_metadata,
            selected_episode.dataset_id,
            selected_episode.asset_version,
        ),
        curation_flag: selected_episode
            .curation_flag
            .map(episode_curation_flag_dto),
        ranking: selected_episode.ranking,
    }
}

/// Query parameters of the batch representative preview-frame endpoint.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct EpisodePreviewFramesQueryParams {
    /// Comma-separated episode indices. Duplicates are removed while
    /// preserving first-seen order; at most 100 distinct episodes are allowed.
    #[param(value_type = String, required = true)]
    episode_indices: Option<String>,
}

/// A non-empty, request-ordered set of at most
/// [`MAX_PREVIEW_FRAME_EPISODES`] distinct episode indices.
struct RequestedPreviewFrameEpisodeIndices {
    values: Vec<u32>,
}

impl RequestedPreviewFrameEpisodeIndices {
    fn parse(raw_episode_indices: &str) -> Result<Self, ApiError> {
        if raw_episode_indices.trim().is_empty() {
            return Err(ApiError::bad_request(
                "invalid_episode_indices",
                "query parameter episode_indices must not be empty",
            ));
        }

        let mut distinct_episode_indices = BTreeSet::new();
        let mut requested_episode_indices = Vec::new();
        for raw_episode_index in raw_episode_indices.split(',') {
            let trimmed_episode_index = raw_episode_index.trim();
            let episode_index = trimmed_episode_index
                .parse::<u32>()
                .map_err(|_parse_error| {
                    ApiError::bad_request(
                        "invalid_episode_indices",
                        format!(
                            "episode index {trimmed_episode_index:?} is not a non-negative integer"
                        ),
                    )
                })?;
            if distinct_episode_indices.insert(episode_index) {
                requested_episode_indices.push(episode_index);
                if requested_episode_indices.len() > MAX_PREVIEW_FRAME_EPISODES {
                    return Err(ApiError::bad_request(
                        "too_many_episode_indices",
                        format!(
                            "episode_indices accepts at most {MAX_PREVIEW_FRAME_EPISODES} distinct episodes"
                        ),
                    ));
                }
            }
        }
        Ok(Self {
            values: requested_episode_indices,
        })
    }

    fn as_slice(&self) -> &[u32] {
        &self.values
    }

    fn into_values(self) -> Vec<u32> {
        self.values
    }
}

/// Loads neutral, query-free card frames separately from browse metadata so
/// browse and episode-detail responses remain compact.
#[utoipa::path(
    get,
    path = "/api/episodes/{dataset_id}/preview-frames",
    params(
        ("dataset_id" = String, Path, description = "Dataset id"),
        EpisodePreviewFramesQueryParams
    ),
    responses(
        (status = 200, description = "Representative preview frames grouped by requested episode", body = EpisodePreviewFramesResponse),
        (status = 400, description = "Missing, malformed, or oversized episode index list", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id or episode index", body = ApiErrorBody),
        (status = 409, description = "Dataset not indexed yet", body = ApiErrorBody)
    ),
    tag = "episodes"
)]
pub(crate) async fn get_episode_preview_frames(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    Path(dataset_id): Path<String>,
    Query(query_params): Query<EpisodePreviewFramesQueryParams>,
) -> Result<Json<EpisodePreviewFramesResponse>, ApiError> {
    let dataset = authorization.scoped_dataset_id(&dataset_id)?;
    state.require_dataset(&dataset).await?;
    let requested_episode_indices = RequestedPreviewFrameEpisodeIndices::parse(
        query_params.episode_indices.as_deref().unwrap_or_default(),
    )?;
    let opened_dataset = state.opened_dataset(&dataset).await?;
    let mut first_camera_by_episode = BTreeMap::new();
    for episode_index in requested_episode_indices.as_slice() {
        let episode_metadata = opened_dataset
            .index
            .episode_meta(*episode_index)
            .ok_or_else(|| {
                ApiError::not_found(
                    "episode_not_found",
                    format!("episode {episode_index} does not exist in dataset {dataset_id:?}"),
                )
            })?;
        if let Some(first_camera) = episode_metadata.cameras.first() {
            first_camera_by_episode.insert(*episode_index, first_camera.clone());
        }
    }

    let mut frames_by_episode =
        representative_preview_frame_dtos(&opened_dataset, &dataset_id, &first_camera_by_episode);
    let episodes = requested_episode_indices
        .into_values()
        .into_iter()
        .map(|episode_index| EpisodePreviewFramesDto {
            episode_index,
            frames: frames_by_episode.remove(&episode_index).unwrap_or_default(),
        })
        .collect();
    Ok(Json(EpisodePreviewFramesResponse {
        dataset_id,
        episodes,
    }))
}

fn representative_preview_frame_dtos(
    opened_dataset: &OpenedDataset,
    dataset_id: &str,
    first_camera_by_episode: &BTreeMap<u32, String>,
) -> BTreeMap<u32, Vec<PreviewFrameDto>> {
    let representative_frames = representative_preview_frames_by_episode(
        &opened_dataset.index,
        first_camera_by_episode,
        REPRESENTATIVE_PREVIEW_FRAME_COUNT,
    );
    let asset_version = opened_dataset.index.manifest().created_at_unix_secs;

    representative_frames
        .into_iter()
        .map(|(episode_index, preview_frames)| {
            let preview_frame_dtos = preview_frames
                .into_iter()
                .map(|preview_frame| preview_frame_dto(dataset_id, preview_frame, asset_version))
                .collect();
            (episode_index, preview_frame_dtos)
        })
        .collect()
}

/// Normalizes the optional search-style task filter once per request. Empty
/// filters select the zero-allocation unfiltered path.
fn lowercase_nonempty_task_needle(task_contains: Option<&str>) -> Option<String> {
    task_contains
        .map(str::to_lowercase)
        .filter(|task_needle| !task_needle.is_empty())
}

/// Matches the search API's case-insensitive literal substring semantics.
fn episode_tasks_contain_lowercase_needle(tasks: &[String], lowercase_task_needle: &str) -> bool {
    tasks
        .iter()
        .any(|task| task.to_lowercase().contains(lowercase_task_needle))
}

/// The one injection point between request-selected ordering and stable global
/// pagination. Every strategy consumes the candidate scope after task/flag
/// narrowing and metadata references only; a future cluster scope can narrow
/// that same input before ranking without changing pagination. Embedding or
/// preview-frame hydration happens only after this metadata-only selection.
fn select_browse_episode_page(
    episode_ordering: EpisodeOrdering,
    mut candidates_by_dataset: Vec<BrowseDatasetCandidates<'_>>,
    offset: usize,
    limit: usize,
) -> (usize, Vec<SelectedBrowseEpisode<'_>>) {
    match episode_ordering {
        EpisodeOrdering::RoundRobin => {
            round_robin_episode_page(candidates_by_dataset, offset, limit)
        }
        EpisodeOrdering::Representativeness => {
            for dataset_candidates in &mut candidates_by_dataset {
                let BrowseRepresentativeness::Available(representativeness) =
                    &dataset_candidates.representativeness
                else {
                    continue;
                };
                let filtered_episode_metadata_source = std::mem::replace(
                    &mut dataset_candidates.episode_metadata_source,
                    BrowseEpisodeMetadataSource::Filtered(Vec::new()),
                );
                dataset_candidates.episode_metadata_source = filtered_episode_metadata_source
                    .ordered_by_representativeness(representativeness);
            }
            round_robin_episode_page(candidates_by_dataset, offset, limit)
        }
    }
}

/// Sorts datasets, preserves each dataset's already-selected candidate order,
/// then extracts a stable page from their round-robin interleaving without
/// materializing DTOs for the full scope.
fn round_robin_episode_page(
    mut candidates_by_dataset: Vec<BrowseDatasetCandidates<'_>>,
    offset: usize,
    limit: usize,
) -> (usize, Vec<SelectedBrowseEpisode<'_>>) {
    candidates_by_dataset.sort_unstable_by(|left, right| left.dataset_id.cmp(right.dataset_id));

    let dataset_episode_counts: Vec<usize> = candidates_by_dataset
        .iter()
        .map(|dataset_candidates| dataset_candidates.episode_metadata_source.len())
        .collect();
    let total = dataset_episode_counts
        .iter()
        .fold(0usize, |total, episode_count| {
            total.saturating_add(*episode_count)
        });
    if limit == 0 || offset >= total {
        return (total, Vec::new());
    }
    let maximum_dataset_episode_count = dataset_episode_counts
        .iter()
        .copied()
        .max()
        .unwrap_or_default();
    let (starting_round, mut global_episode_position) = starting_round_for_offset(
        &dataset_episode_counts,
        maximum_dataset_episode_count,
        offset,
    );
    let mut page = Vec::with_capacity(limit.min(total.saturating_sub(offset)));
    'rounds: for dataset_episode_position in starting_round..maximum_dataset_episode_count {
        for dataset_candidates in &candidates_by_dataset {
            let Some(episode_metadata) = dataset_candidates
                .episode_metadata_source
                .get(dataset_episode_position)
            else {
                continue;
            };
            if global_episode_position >= offset {
                page.push(SelectedBrowseEpisode {
                    dataset_id: dataset_candidates.dataset_id,
                    asset_version: dataset_candidates.asset_version,
                    dataset_fps: dataset_candidates.dataset_fps,
                    episode_metadata,
                    curation_flag: dataset_candidates
                        .curation_flags
                        .get(&episode_metadata.episode_index)
                        .copied(),
                    ranking: dataset_candidates
                        .representativeness
                        .ranking_for_episode(episode_metadata.episode_index),
                });
            }
            global_episode_position = global_episode_position.saturating_add(1);
            if page.len() == limit {
                break 'rounds;
            }
        }
    }

    (total, page)
}

/// Number of globally interleaved episodes before `round`. Each dataset has
/// contributed one item per completed round until it runs out.
fn episode_count_before_round(dataset_episode_counts: &[usize], round: usize) -> usize {
    dataset_episode_counts
        .iter()
        .fold(0usize, |episode_count, dataset_episode_count| {
            episode_count.saturating_add((*dataset_episode_count).min(round))
        })
}

/// Finds the latest round whose first global position is not after `offset`.
/// The cumulative count is monotonic, so deep pages take logarithmic probes
/// instead of replaying every preceding episode.
fn starting_round_for_offset(
    dataset_episode_counts: &[usize],
    maximum_dataset_episode_count: usize,
    offset: usize,
) -> (usize, usize) {
    let mut earliest_possible_round = 0usize;
    let mut latest_possible_round = maximum_dataset_episode_count;
    while earliest_possible_round < latest_possible_round {
        let candidate_round =
            earliest_possible_round + (latest_possible_round - earliest_possible_round).div_ceil(2);
        if episode_count_before_round(dataset_episode_counts, candidate_round) <= offset {
            earliest_possible_round = candidate_round;
        } else {
            latest_possible_round = candidate_round.saturating_sub(1);
        }
    }
    (
        earliest_possible_round,
        episode_count_before_round(dataset_episode_counts, earliest_possible_round),
    )
}

/// Query parameters of the episode detail route.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct EpisodeDetailQueryParams {
    /// Optional query; when given, ranked frame hits for this episode are
    /// included in the response.
    q: Option<String>,
    /// Maximum frame hits returned (default 60).
    frames: Option<usize>,
}

/// Episode metadata (tasks, length, cameras with preview URLs) plus, when
/// `q` is given, the ranked frame hits for this episode only.
#[utoipa::path(
    get,
    path = "/api/episodes/{dataset_id}/{episode_index}",
    params(
        ("dataset_id" = String, Path, description = "Dataset id"),
        ("episode_index" = u32, Path, description = "Episode index within the dataset"),
        EpisodeDetailQueryParams
    ),
    responses(
        (status = 200, description = "Episode detail", body = EpisodeDetailResponse),
        (status = 400, description = "Empty query", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id or episode index", body = ApiErrorBody),
        (status = 409, description = "Dataset not indexed yet", body = ApiErrorBody),
        (status = 502, description = "Embedding provider failure", body = ApiErrorBody)
    ),
    tag = "episodes"
)]
pub(crate) async fn get_episode_detail(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    Path((dataset_id, episode_index)): Path<(String, u32)>,
    Query(query_params): Query<EpisodeDetailQueryParams>,
) -> Result<Json<EpisodeDetailResponse>, ApiError> {
    let dataset = authorization.scoped_dataset_id(&dataset_id)?;
    state.require_dataset(&dataset).await?;
    if let Some(frames) = query_params.frames {
        validate_query_param_range("frames", frames, MAX_EPISODE_FRAME_HITS)?;
    }
    let opened = state.opened_dataset(&dataset).await?;
    // Episode metadata (tasks, length, cameras, dataset fps) comes from the
    // index's denormalized sidecar — never the raw dataset — so a stateless
    // index-only pod serves episode detail. An index without the sidecar (built
    // before denormalization) has no per-episode metadata to serve.
    let episode_meta = opened.index.episode_meta(episode_index).ok_or_else(|| {
        ApiError::not_found(
            "episode_not_found",
            format!("episode {episode_index} does not exist in dataset {dataset_id:?}"),
        )
    })?;

    let asset_version = opened.index.manifest().created_at_unix_secs;
    // The sidecar's cameras are already the indexed cameras this episode has a
    // segment for (matched by KEY at index time); each carries its preview
    // rendition ladder (ascending), captured at build time. A camera with no
    // recorded renditions has nothing playable (no legacy fallback, matching
    // depth previews).
    let cameras: Vec<EpisodeCamera> = episode_meta
        .cameras
        .iter()
        .filter_map(|camera| {
            let recorded_renditions = episode_meta.renditions_for(camera);
            if recorded_renditions.is_empty() {
                return None;
            }
            let renditions: Vec<PreviewRenditionDto> = recorded_renditions
                .iter()
                .map(|rendition| PreviewRenditionDto {
                    height: rendition.height,
                    codec: rendition.codec.into(),
                    url: asset_url(&dataset_id, &rendition.rel_path, asset_version),
                })
                .collect();
            Some(EpisodeCamera {
                camera: camera.clone(),
                renditions,
            })
        })
        .collect();
    let depth_cameras = depth_camera_views(episode_meta, &dataset_id, asset_version);

    let tasks = episode_meta.tasks.clone();
    let length_frames = episode_meta.length_frames;
    let dataset_fps = opened.index.episode_meta_dataset_fps().unwrap_or_default();
    let duration_secs = frame_count_duration_secs(length_frames, dataset_fps);
    let dataset_episode_averages =
        opened
            .index
            .dataset_episode_averages()
            .map(|averages| DatasetEpisodeAveragesDto {
                average_length_frames: averages.average_length_frames,
                average_duration_secs: averages.average_duration_secs(dataset_fps),
            });
    let curation_flag = curation_flags_for_dataset(&state, &dataset)
        .await?
        .get(&episode_index)
        .copied()
        .map(episode_curation_flag_dto);

    let frames = match query_params.q.as_deref() {
        Some(query_text) => Some(
            ranked_frames_for_episode(
                &state,
                &opened,
                &dataset_id,
                episode_index,
                query_text,
                query_params.frames,
            )
            .await?,
        ),
        None => None,
    };

    Ok(Json(EpisodeDetailResponse {
        episode_index,
        tasks,
        length_frames,
        duration_secs,
        dataset_episode_averages,
        // The global frame range lives only in the raw dataset, which the serve
        // path does not open; omitted when serving from the index alone.
        dataset_from_index: None,
        dataset_to_index: None,
        cameras,
        depth_cameras,
        frames,
        curation_flag,
    }))
}

/// Depth views surface only once the previews backfill has colorized them:
/// a depth camera with no recorded renditions has nothing playable (there is
/// no legacy fallback — depth previews postdate the rendition ladder).
fn depth_camera_views(
    episode_meta: &pareto_index::EpisodeMeta,
    dataset_id: &str,
    asset_version: u64,
) -> Vec<EpisodeCamera> {
    episode_meta
        .depth_cameras
        .iter()
        .filter_map(|camera| {
            let recorded_renditions = episode_meta.renditions_for(camera);
            if recorded_renditions.is_empty() {
                return None;
            }
            let renditions = recorded_renditions
                .iter()
                .map(|rendition| PreviewRenditionDto {
                    height: rendition.height,
                    codec: rendition.codec.into(),
                    url: asset_url(dataset_id, &rendition.rel_path, asset_version),
                })
                .collect();
            Some(EpisodeCamera {
                camera: camera.clone(),
                renditions,
            })
        })
        .collect()
}

/// Runs a search restricted to this episode and returns its ranked frames.
async fn ranked_frames_for_episode(
    state: &AppState,
    opened: &OpenedDataset,
    dataset_id: &str,
    episode_index: u32,
    query_text: &str,
    requested_frames: Option<usize>,
) -> Result<Vec<FrameHitDto>, ApiError> {
    if query_text.trim().is_empty() {
        return Err(ApiError::bad_request(
            "empty_query",
            "query parameter q must not be empty",
        ));
    }
    let frames_per_episode = requested_frames.unwrap_or(DEFAULT_EPISODE_FRAME_HITS);
    let search_params = SearchParams {
        query: query_text.to_owned(),
        frames_per_episode,
        candidate_frames: frames_per_episode.max(MINIMUM_CANDIDATE_FRAMES),
        camera: None,
        task_contains: None,
        task_exact: None,
        min_score: None,
        ranking: EpisodeSearchOptions {
            limit_episodes: 1,
            episode_indices: Some(vec![episode_index]),
            episode_indices_by_dataset: None,
        },
    };

    let provider = state.provider();
    let results =
        pareto_search::search(&opened.index, dataset_id, provider.as_ref(), &search_params)
            .await
            .map_err(ApiError::from_search_error)?;

    let asset_version = opened.index.manifest().created_at_unix_secs;
    Ok(match results.episodes.into_iter().next() {
        Some(episode_hit) => episode_hit
            .frames
            .into_iter()
            .map(|frame_hit| frame_hit_dto(dataset_id, frame_hit, asset_version))
            .collect(),
        None => Vec::new(),
    })
}

/// The episode's downsampled state/action timeseries for the synced viewer.
///
/// Served straight from the index's `series/` sidecar (dataset-free); returns
/// `404 series_unavailable` when the index has no series object for this episode
/// while an incomplete publication has not produced that object yet.
#[utoipa::path(
    get,
    path = "/api/episodes/{dataset_id}/{episode_index}/series",
    params(
        ("dataset_id" = String, Path, description = "Dataset id"),
        ("episode_index" = u32, Path, description = "Episode index within the dataset")
    ),
    responses(
        (status = 200, description = "Downsampled state/action series", body = EpisodeSeriesResponse),
        (status = 404, description = "Unknown dataset id, or the index has no series for this episode (series_unavailable)", body = ApiErrorBody),
        (status = 409, description = "Dataset not indexed yet", body = ApiErrorBody)
    ),
    tag = "episodes"
)]
pub(crate) async fn get_episode_series(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    Path((dataset_id, episode_index)): Path<(String, u32)>,
) -> Result<Json<EpisodeSeriesResponse>, ApiError> {
    let dataset = authorization.scoped_dataset_id(&dataset_id)?;
    state.require_dataset(&dataset).await?;
    let opened = state.opened_dataset(&dataset).await?;
    let series = opened
        .index
        .episode_series(episode_index)
        .await
        .map_err(ApiError::internal)?
        .ok_or_else(|| {
            ApiError::not_found(
                "series_unavailable",
                format!(
                    "episode {episode_index} has no state/action series in dataset {dataset_id:?}"
                ),
            )
        })?;
    Ok(Json(EpisodeSeriesResponse {
        episode_index: series.episode_index,
        fps_series: series.fps_series,
        state_dims: series.state_dims,
        action_dims: series.action_dims,
        timestamps_sec: series.timestamps_sec,
        state: series.state,
        action: series.action,
    }))
}

/// Query parameters of the per-episode consistency route.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct EpisodeConsistencyQueryParams {
    /// Comma-separated dataset-level endpoint flags for THIS episode (a subset
    /// of `start_pose`, `end_pose`, `visual_start`, `visual_end`), threaded from
    /// the consistency tab's deep-link. Endpoint agreement is a CROSS-episode
    /// determination the dataset report makes, so the caller supplies it and the
    /// localizer places the corresponding start/end spans. Omitted for a plain
    /// viewer open.
    endpoint_flags: Option<String>,
}

/// Per-episode consistency localization: which metrics are anomalous within this
/// episode and WHERE in time, so the viewer can highlight the flagged sections.
///
/// The trajectory anomalies are computed from the episode's own series
/// (dataset-free), falling back to the raw dataset when the index has no series
/// AND the raw files are hosted here. The `endpoint_flags` are supplied by the
/// caller (the dataset report determines them) and localized to the head/tail of
/// the timeline. Returns `404 series_unavailable` when neither series nor raw
/// data is available.
#[utoipa::path(
    get,
    path = "/api/episodes/{dataset_id}/{episode_index}/consistency",
    params(
        ("dataset_id" = String, Path, description = "Dataset id"),
        ("episode_index" = u32, Path, description = "Episode index within the dataset"),
        EpisodeConsistencyQueryParams
    ),
    responses(
        (status = 200, description = "Localized consistency detail", body = EpisodeConsistencyDetailDto),
        (status = 404, description = "Unknown dataset id, or no series/raw data for this episode (series_unavailable)", body = ApiErrorBody),
        (status = 409, description = "Dataset not indexed yet", body = ApiErrorBody)
    ),
    tag = "episodes"
)]
pub(crate) async fn get_episode_consistency(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    Path((dataset_id, episode_index)): Path<(String, u32)>,
    Query(params): Query<EpisodeConsistencyQueryParams>,
) -> Result<Json<EpisodeConsistencyDetailDto>, ApiError> {
    let dataset = authorization.scoped_dataset_id(&dataset_id)?;
    state.require_dataset(&dataset).await?;
    let opened = state.opened_dataset(&dataset).await?;
    // The localization prefers the index series (dataset-free); the raw dataset
    // is only a fallback when the index has no series. A stateless index-only
    // pod resolves the raw dataset as unavailable, so an un-backfilled index
    // there degrades to a 404 series_unavailable rather than a 500.
    // The index series (dataset-free) is the preferred localization source and a
    // cheap O(1) per-episode read. Resolving the raw dataset OPENS the whole
    // (gs://) LeRobot dataset — O(dataset size), listing thousands of objects —
    // so only fall back to it when this episode has NO series. Resolving it
    // eagerly made this endpoint O(dataset size); on a large dataset concurrent
    // first-requests piled up on that one slow open and wedged the instance.
    let raw_dataset = if opened
        .index
        .episode_series(episode_index)
        .await
        .map_err(ApiError::internal)?
        .is_some()
    {
        None
    } else {
        match opened.raw_dataset().await {
            RawDatasetAvailability::Available(dataset) => Some(dataset),
            RawDatasetAvailability::Unavailable { .. } => None,
        }
    };
    let endpoint_flags: Vec<pareto_analytics::ConsistencyMetric> = params
        .endpoint_flags
        .as_deref()
        .map(|flags| {
            flags
                .split(',')
                .filter(|flag| !flag.is_empty())
                .map(str::parse)
                .collect::<Result<_, _>>()
        })
        .transpose()
        .map_err(ApiError::from_analytics_error)?
        .unwrap_or_default();
    let detail = pareto_analytics::episode_consistency_detail(
        &opened.index,
        raw_dataset,
        episode_index,
        &endpoint_flags,
        &ConsistencyParams::default(),
    )
    .await
    .map_err(ApiError::from_analytics_error)?;
    Ok(Json(EpisodeConsistencyDetailDto {
        episode_index: detail.episode_index,
        flags: detail.flags,
        segments: detail
            .segments
            .into_iter()
            .map(|segment| ConsistencySegmentDto {
                metric: segment.metric,
                start_sec: segment.start_sec,
                end_sec: segment.end_sec,
                detail: segment.detail,
            })
            .collect(),
        duration_secs: detail.duration_secs,
    }))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use arrow_schema::{DataType, Field, Schema};
    use axum::body::{Body, to_bytes};
    use axum::http::{Request, StatusCode};
    use pareto_index::{
        ACTIVE_POINTER_FILE_NAME, ActiveBuildPointer, EPISODE_METADATA_TABLE,
        EPISODE_ORDERING_FILE_NAME, EpisodeOrder, FRAMES_TABLE, IndexEpisodeMeta, IndexManifest,
        IndexPublicationState, OrderingSidecar, SUPPORTED_MANIFEST_VERSION,
        episode_metadata_record_batch,
    };
    use tower::ServiceExt;

    use super::*;

    fn episode_metadata(episode_index: u32) -> EpisodeMeta {
        EpisodeMeta {
            episode_index,
            tasks: vec![format!("task {episode_index}")],
            length_frames: u64::from(episode_index) + 100,
            cameras: vec!["observation.images.front".to_owned()],
            depth_cameras: Vec::new(),
            preview_renditions: BTreeMap::new(),
            representative_preview_frames: Vec::new(),
        }
    }

    fn browse_candidates<'metadata>(
        dataset_id: &'metadata str,
        episode_metadata: &'metadata [EpisodeMeta],
    ) -> BrowseDatasetCandidates<'metadata> {
        BrowseDatasetCandidates {
            dataset_id,
            asset_version: 123,
            dataset_fps: 30.0,
            curation_flags: HashMap::new(),
            episode_metadata_source: BrowseEpisodeMetadataSource::Filtered(
                episode_metadata.iter().collect(),
            ),
            representativeness: BrowseRepresentativeness::Unavailable,
        }
    }

    #[test]
    fn unknown_episode_ordering_preserves_the_raw_value_before_using_the_default() {
        let parsed = ParsedEpisodeOrdering::from_query_parameter(Some("future_ranking"));

        let ParsedEpisodeOrdering::Unknown(raw_ordering) = &parsed else {
            panic!("an unknown ordering must remain explicit at the boundary");
        };
        assert_eq!(raw_ordering, "future_ranking");
        assert_eq!(parsed.effective_ordering(), EpisodeOrdering::RoundRobin);
    }

    #[test]
    fn task_filter_matches_any_task_as_a_case_insensitive_literal_substring() {
        let tasks = vec![
            "Pick the RED cube".to_owned(),
            "Place at 100% power".to_owned(),
        ];

        let lowercase_needle =
            lowercase_nonempty_task_needle(Some("red CUBE")).expect("non-empty task needle");
        assert!(episode_tasks_contain_lowercase_needle(
            &tasks,
            &lowercase_needle
        ));
        assert!(episode_tasks_contain_lowercase_needle(&tasks, "100%"));
        assert!(!episode_tasks_contain_lowercase_needle(&tasks, "blue"));
        assert!(lowercase_nonempty_task_needle(None).is_none());
        assert!(lowercase_nonempty_task_needle(Some("")).is_none());
    }

    #[test]
    fn browse_page_is_deterministically_round_robin_interleaved() {
        let beta_metadata = vec![episode_metadata(5)];
        let alpha_metadata = vec![
            episode_metadata(1),
            episode_metadata(3),
            episode_metadata(7),
        ];
        let gamma_metadata = vec![episode_metadata(2), episode_metadata(4)];
        let episodes_by_dataset = vec![
            browse_candidates("beta", &beta_metadata),
            browse_candidates("alpha", &alpha_metadata),
            browse_candidates("gamma", &gamma_metadata),
        ];

        let (total, page) = round_robin_episode_page(episodes_by_dataset, 0, 10);
        let identities: Vec<(&str, u32)> = page
            .iter()
            .map(|episode| (episode.dataset_id, episode.episode_metadata.episode_index))
            .collect();

        assert_eq!(total, 6);
        assert_eq!(
            identities,
            vec![
                ("alpha", 1),
                ("beta", 5),
                ("gamma", 2),
                ("alpha", 3),
                ("gamma", 4),
                ("alpha", 7),
            ]
        );
    }

    #[test]
    fn browse_pagination_uses_the_global_interleaved_order_and_reports_total() {
        let alpha_metadata = vec![
            episode_metadata(1),
            episode_metadata(3),
            episode_metadata(5),
        ];
        let beta_metadata = vec![episode_metadata(2), episode_metadata(4)];
        let episodes_by_dataset = vec![
            browse_candidates("alpha", &alpha_metadata),
            browse_candidates("beta", &beta_metadata),
        ];

        let (total, page) = round_robin_episode_page(episodes_by_dataset.clone(), 2, 2);
        let identities: Vec<(&str, u32)> = page
            .iter()
            .map(|episode| (episode.dataset_id, episode.episode_metadata.episode_index))
            .collect();
        assert_eq!(total, 5);
        assert_eq!(identities, vec![("alpha", 3), ("beta", 4)]);

        let (total, beyond_end_page) = round_robin_episode_page(episodes_by_dataset, 99, 2);
        assert_eq!(total, 5);
        assert!(beyond_end_page.is_empty());
    }

    #[test]
    fn deep_pagination_jumps_to_the_round_near_the_offset() {
        let (starting_round, global_position) =
            starting_round_for_offset(&[1_000_000, 3, 1], 1_000_000, 900_000);

        assert_eq!(starting_round, 899_996);
        assert_eq!(global_position, 900_000);

        let alpha_metadata: Vec<EpisodeMeta> = (0..10_000_u32).map(episode_metadata).collect();
        let beta_metadata = vec![episode_metadata(20_000), episode_metadata(20_001)];
        let episodes_by_dataset = vec![
            browse_candidates("beta", &beta_metadata),
            browse_candidates("alpha", &alpha_metadata),
        ];

        let (total, page) = round_robin_episode_page(episodes_by_dataset, 9_995, 3);
        let episode_indices: Vec<u32> = page
            .iter()
            .map(|episode| episode.episode_metadata.episode_index)
            .collect();
        assert_eq!(total, 10_002);
        assert_eq!(episode_indices, vec![9_993, 9_994, 9_995]);
    }

    async fn test_state_and_router() -> (tempfile::TempDir, AppState, axum::Router) {
        let workspace = tempfile::tempdir().expect("temporary data root");
        let state = AppState::with_test_defaults(
            workspace.path().to_string_lossy(),
            Arc::new(pareto_embed::MockEmbedder::new()),
        )
        .await
        .expect("test state");
        let router = crate::build_router(state.clone());
        (workspace, state, router)
    }

    async fn response_json(response: axum::response::Response) -> serde_json::Value {
        let response_status = response.status();
        let response_bytes = to_bytes(response.into_body(), 256 * 1024)
            .await
            .expect("read JSON response body");
        let parsed: serde_json::Value =
            serde_json::from_slice(&response_bytes).expect("JSON response");
        assert!(
            response_status.is_success() || parsed.get("code").is_some(),
            "error responses carry a structured code: {parsed}"
        );
        parsed
    }

    async fn get_json(router: &axum::Router, uri: &str) -> (StatusCode, serde_json::Value) {
        let response = router
            .clone()
            .oneshot(Request::get(uri).body(Body::empty()).expect("request"))
            .await
            .expect("router response");
        let status = response.status();
        (status, response_json(response).await)
    }

    fn tasked_episode_metadata(episode_index: u32, task: &str) -> EpisodeMeta {
        EpisodeMeta {
            episode_index,
            tasks: vec![task.to_owned()],
            length_frames: 100,
            cameras: vec!["observation.images.front".to_owned()],
            depth_cameras: Vec::new(),
            preview_renditions: BTreeMap::new(),
            representative_preview_frames: Vec::new(),
        }
    }

    /// A complete HDBSCAN ordering sidecar from `(episode_index, order_index,
    /// cluster_id)` triples; `cluster_id` -1 is the noise bucket.
    fn hdbscan_ordering_sidecar(ranked_episodes: &[(u32, u32, i32)]) -> OrderingSidecar {
        OrderingSidecar {
            method: OrderingMethod::HdbscanV1,
            k_neighbors: 32,
            episode_count: u32::try_from(ranked_episodes.len()).expect("test sidecar fits u32"),
            cluster_histogram: None,
            noise_fraction: None,
            episodes: ranked_episodes
                .iter()
                .map(|(episode_index, order_index, cluster_id)| EpisodeOrder {
                    episode_index: i64::from(*episode_index),
                    order_index: *order_index,
                    mean_knn_distance: 0.1,
                    cluster_id: Some(*cluster_id),
                    dist_to_midpoint: Some(0.2),
                })
                .collect(),
        }
    }

    /// Registers `dataset_id` and fabricates a complete, openable index for it
    /// (episode-metadata table, empty frames table, published active pointer),
    /// optionally with a representativeness ordering sidecar.
    async fn fabricate_indexed_dataset(
        state: &AppState,
        data_root: &Path,
        dataset_id: &str,
        episodes: Vec<EpisodeMeta>,
        ordering_sidecar: Option<&OrderingSidecar>,
    ) {
        fabricate_published_dataset(
            state,
            data_root,
            dataset_id,
            episodes,
            ordering_sidecar,
            IndexPublicationState::Complete,
        )
        .await;
    }

    /// Like [`fabricate_indexed_dataset`] but with a caller-chosen publication
    /// state, so tests can publish a readable mid-ingest CHECKPOINT index.
    async fn fabricate_published_dataset(
        state: &AppState,
        data_root: &Path,
        dataset_id: &str,
        episodes: Vec<EpisodeMeta>,
        ordering_sidecar: Option<&OrderingSidecar>,
        publication_state: IndexPublicationState,
    ) {
        state
            .register_dataset_root(
                &pareto_api_types::DataScope::Public,
                Path::new(&format!("/datasets/{dataset_id}")),
                Some(dataset_id),
            )
            .await
            .expect("register dataset");
        let build_dir = "builds/test-1";
        let index_storage = state.index_storage(
            &super::super::scoped_dataset_id(&pareto_api_types::DataScope::Public, dataset_id)
                .expect("valid test dataset id"),
        );
        let build_storage = index_storage.child(build_dir);
        let manifest = IndexManifest {
            version: SUPPORTED_MANIFEST_VERSION,
            dataset_root: format!("/datasets/{dataset_id}").into(),
            embedding_model_id: "mock/deterministic-v1".to_owned(),
            embedding_dimension: 32,
            sample_fps: 1.0,
            frame_max_dim: 512,
            preview_height: 480,
            cameras_indexed: vec!["observation.images.front".to_owned()],
            total_episodes: u32::try_from(episodes.len()).expect("test episode count fits u32"),
            total_frames_indexed: 0,
            created_at_unix_secs: 1,
            publication_state,
        };
        build_storage
            .put_json(crate::state::MANIFEST_FILE_NAME, &manifest)
            .await
            .expect("write manifest");
        if let Some(ordering_sidecar) = ordering_sidecar {
            build_storage
                .put_json(EPISODE_ORDERING_FILE_NAME, ordering_sidecar)
                .await
                .expect("write ordering sidecar");
        }
        // `index_storage` writes under `{data_root}/indexes/{dataset_id}`;
        // the lance tables are created through the same local directory.
        let local_build_path = data_root.join("indexes").join(dataset_id).join(build_dir);
        std::fs::create_dir_all(&local_build_path).expect("create local index directory");
        let connection = lancedb::connect(local_build_path.to_str().expect("utf-8 index path"))
            .execute()
            .await
            .expect("connect to fabricated index");
        let metadata_batch = episode_metadata_record_batch(&IndexEpisodeMeta {
            fps: 30.0,
            episodes,
        })
        .expect("encode episode metadata");
        connection
            .create_table(EPISODE_METADATA_TABLE, vec![metadata_batch])
            .execute()
            .await
            .expect("create episode metadata table");
        connection
            .create_empty_table(
                FRAMES_TABLE,
                Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)])),
            )
            .execute()
            .await
            .expect("create frames table");
        index_storage
            .put_json(
                ACTIVE_POINTER_FILE_NAME,
                &ActiveBuildPointer {
                    build_dir: build_dir.to_owned(),
                },
            )
            .await
            .expect("publish fabricated index");
    }

    /// Five episodes across two dense clusters plus one noise episode:
    /// cluster 0 = {1, 2} ("fold shirt"), cluster 1 = {0, 4} ("stack cups"),
    /// noise = {3}. Exploration order: cluster 0 (seq 0), cluster 1 (seq 1),
    /// then noise.
    async fn fabricate_clustered_alpha(state: &AppState, data_root: &Path) {
        fabricate_indexed_dataset(
            state,
            data_root,
            "alpha",
            vec![
                tasked_episode_metadata(0, "stack cups"),
                tasked_episode_metadata(1, "fold shirt"),
                tasked_episode_metadata(2, "fold shirt"),
                tasked_episode_metadata(3, "open drawer"),
                tasked_episode_metadata(4, "stack cups"),
            ],
            Some(&hdbscan_ordering_sidecar(&[
                (0, 2, 1),
                (1, 0, 0),
                (2, 3, 0),
                (3, 4, -1),
                (4, 1, 1),
            ])),
        )
        .await;
    }

    #[tokio::test]
    async fn browse_pages_no_longer_inline_the_cluster_overview() {
        let (workspace, state, router) = test_state_and_router().await;
        fabricate_clustered_alpha(&state, workspace.path()).await;

        let (status, page) = get_json(
            &router,
            "/api/episodes?dataset=alpha&ordering=representativeness",
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["total"], 5);
        assert_eq!(
            page["episodes"].as_array().expect("episodes array").len(),
            5
        );
        assert!(
            page.get("cluster_groups").is_none(),
            "the overview moved to /api/episodes/clusters: {page}"
        );
    }

    #[tokio::test]
    async fn cluster_overview_endpoint_serves_a_stable_paginated_slice() {
        let (workspace, state, router) = test_state_and_router().await;
        fabricate_clustered_alpha(&state, workspace.path()).await;

        let (status, full_overview) =
            get_json(&router, "/api/episodes/clusters?dataset=alpha").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(full_overview["total"], 3);
        assert_eq!(full_overview["offset"], 0);
        assert_eq!(
            full_overview["limit"], 60,
            "the default page size matches browse"
        );
        assert_eq!(
            full_overview["groups"],
            serde_json::json!([
                {
                    "kind": "cluster",
                    "dataset_id": "alpha",
                    "cluster_id": 0,
                    "episode_count": 2,
                    "representative_episode_index": 1,
                    "task": "fold shirt",
                },
                {
                    "kind": "cluster",
                    "dataset_id": "alpha",
                    "cluster_id": 1,
                    "episode_count": 2,
                    "representative_episode_index": 4,
                    "task": "stack cups",
                },
                {
                    "kind": "noise",
                    "dataset_id": "alpha",
                    "episode_count": 1,
                    "representative_episode_index": 3,
                },
            ])
        );

        let (status, middle_page) = get_json(
            &router,
            "/api/episodes/clusters?dataset=alpha&offset=1&limit=1",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(middle_page["total"], 3);
        assert_eq!(middle_page["offset"], 1);
        assert_eq!(middle_page["limit"], 1);
        assert_eq!(
            middle_page["groups"],
            serde_json::Value::Array(
                full_overview["groups"].as_array().expect("groups array")[1..2].to_vec()
            )
        );

        let (status, beyond_end_page) =
            get_json(&router, "/api/episodes/clusters?dataset=alpha&offset=9").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(beyond_end_page["total"], 3);
        assert_eq!(beyond_end_page["groups"], serde_json::json!([]));
    }

    #[tokio::test]
    async fn cluster_overview_limit_is_range_validated() {
        let (_workspace, _state, router) = test_state_and_router().await;
        for out_of_range_uri in [
            "/api/episodes/clusters?limit=0",
            "/api/episodes/clusters?limit=1001",
        ] {
            let (status, error_body) = get_json(&router, out_of_range_uri).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(error_body["code"], "invalid_parameter");
        }
    }

    #[tokio::test]
    async fn cluster_overview_recomputes_membership_for_task_filters() {
        let (workspace, state, router) = test_state_and_router().await;
        fabricate_clustered_alpha(&state, workspace.path()).await;

        let (status, filtered_overview) = get_json(
            &router,
            "/api/episodes/clusters?dataset=alpha&task_exact=fold%20shirt",
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            filtered_overview["total"], 1,
            "groups without matching episodes disappear"
        );
        assert_eq!(filtered_overview["groups"][0]["cluster_id"], 0);
        assert_eq!(filtered_overview["groups"][0]["episode_count"], 2);
    }

    #[tokio::test]
    async fn explicit_scopes_stay_strict_by_default_and_lenient_with_skip_unavailable() {
        let (workspace, state, router) = test_state_and_router().await;
        fabricate_clustered_alpha(&state, workspace.path()).await;
        state
            .register_dataset_root(
                &pareto_api_types::DataScope::Public,
                Path::new("/datasets/pending"),
                Some("pending"),
            )
            .await
            .expect("register unindexed dataset");
        fabricate_published_dataset(
            &state,
            workspace.path(),
            "partial",
            vec![tasked_episode_metadata(0, "half done")],
            None,
            IndexPublicationState::Checkpoint {
                target_total_episodes: 9,
            },
        )
        .await;

        for strict_uri_and_status in [
            ("/api/episodes?datasets=alpha,ghost", StatusCode::NOT_FOUND),
            ("/api/episodes?datasets=alpha,pending", StatusCode::CONFLICT),
            (
                "/api/episodes/clusters?datasets=alpha,ghost",
                StatusCode::NOT_FOUND,
            ),
            (
                "/api/episodes/clusters?datasets=alpha,pending",
                StatusCode::CONFLICT,
            ),
        ] {
            let (status, _error_body) = get_json(&router, strict_uri_and_status.0).await;
            assert_eq!(
                status, strict_uri_and_status.1,
                "{}",
                strict_uri_and_status.0
            );
        }

        // A readable mid-ingest checkpoint is served by the strict path (its
        // clients gate on the dataset registry) but never leaks partial
        // episodes into a lenient registry-blind scope.
        let (status, strict_partial_page) =
            get_json(&router, "/api/episodes?datasets=alpha,partial").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(strict_partial_page["total"], 6);

        for lenient_uri in [
            "/api/episodes?datasets=alpha,ghost&skip_unavailable=true",
            "/api/episodes?datasets=alpha,pending&skip_unavailable=true",
            "/api/episodes?datasets=alpha,partial&skip_unavailable=true",
        ] {
            let (status, page) = get_json(&router, lenient_uri).await;
            assert_eq!(status, StatusCode::OK, "{lenient_uri}");
            assert_eq!(page["total"], 5, "{lenient_uri}");
            assert!(
                page["episodes"]
                    .as_array()
                    .expect("episodes array")
                    .iter()
                    .all(|episode| episode["dataset_id"] == "alpha"),
                "{lenient_uri}"
            );
        }

        for lenient_uri in [
            "/api/episodes/clusters?datasets=alpha,ghost&skip_unavailable=true",
            "/api/episodes/clusters?datasets=alpha,pending&skip_unavailable=true",
            // Skipping the checkpoint keeps alpha's overview alive; serving it
            // would zero the all-or-nothing overview (no ordering sidecar).
            "/api/episodes/clusters?datasets=alpha,partial&skip_unavailable=true",
        ] {
            let (status, overview) = get_json(&router, lenient_uri).await;
            assert_eq!(status, StatusCode::OK, "{lenient_uri}");
            assert_eq!(overview["total"], 3, "{lenient_uri}");
        }
    }

    #[tokio::test]
    async fn cluster_drill_down_still_filters_browse_pages() {
        let (workspace, state, router) = test_state_and_router().await;
        fabricate_clustered_alpha(&state, workspace.path()).await;

        let (status, cluster_page) = get_json(
            &router,
            "/api/episodes?dataset=alpha&ordering=representativeness&cluster=0",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(cluster_page["total"], 2);
        let episode_indices: Vec<u64> = cluster_page["episodes"]
            .as_array()
            .expect("episodes array")
            .iter()
            .map(|episode| episode["episode_index"].as_u64().expect("episode index"))
            .collect();
        assert_eq!(episode_indices, vec![1, 2]);

        let (status, noise_page) = get_json(
            &router,
            "/api/episodes?dataset=alpha&ordering=representativeness&cluster=noise",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(noise_page["total"], 1);
        assert_eq!(noise_page["episodes"][0]["episode_index"], 3);

        let (status, error_body) = get_json(&router, "/api/episodes?dataset=alpha&cluster=0").await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error_body["code"], "cluster_requires_representativeness");
    }

    #[tokio::test]
    async fn a_scope_without_a_complete_hdbscan_ordering_has_an_empty_cluster_overview() {
        let (workspace, state, router) = test_state_and_router().await;
        fabricate_clustered_alpha(&state, workspace.path()).await;
        fabricate_indexed_dataset(
            &state,
            workspace.path(),
            "plain",
            vec![tasked_episode_metadata(0, "wipe table")],
            None,
        )
        .await;

        let (status, overview) =
            get_json(&router, "/api/episodes/clusters?datasets=alpha,plain").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            overview["total"], 0,
            "the overview is all-or-nothing across the scope"
        );
        assert_eq!(overview["groups"], serde_json::json!([]));
    }
}

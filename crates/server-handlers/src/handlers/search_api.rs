//! `GET /api/search` — episode-ranked semantic search over one, several, or
//! all indexed datasets — and `GET /api/search/datasets`, which ranks whole
//! datasets by how well their best episodes match the query.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::extract::{Query, State};
use futures::{StreamExt, TryStreamExt};
use serde::Deserialize;
use pareto_embed::EmbeddingProvider;
use pareto_search::{DatasetSearchOptions, EpisodeSearchOptions, SearchParams, SearchTarget};
use utoipa::IntoParams;
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;

use crate::auth::{Authorized, ViewData};
use crate::dto::{
    ApiErrorBody, DatasetAssetContext, DatasetSearchResponse,
    EpisodeCurationFlagsByDatasetAndEpisode, EpisodeScoreDto, SearchResponse,
    dataset_search_response_from_results, episode_curation_flag_dto, search_response_from_results,
};
use crate::error::ApiError;
use crate::events::{EventBody, RequestActor};
use crate::handlers::annotations::curation_flags_for_datasets;
use crate::handlers::validate_query_param_range;
use crate::state::{AppState, OpenedDataset, OptionalDatasetOpenOutcome};

/// Upper bound of `limit_episodes` (and of any sane UI page size).
const MAX_LIMIT_EPISODES: usize = 1_000;
/// Upper bound of `frames_per_episode`.
const MAX_FRAMES_PER_EPISODE: usize = 1_000;
/// Upper bound of `candidate_frames` (the lance ANN fetch size).
const MAX_CANDIDATE_FRAMES: usize = 10_000;
/// Public HTTP defaults. Other transports omit these parameters so this handler
/// remains their single policy owner.
const DEFAULT_LIMIT_EPISODES: usize = 20;
const DEFAULT_FRAMES_PER_EPISODE: usize = 5;
const DEFAULT_CANDIDATE_FRAMES: usize = 100;
const DEFAULT_LIMIT_DATASETS: usize = 20;
const DEFAULT_EPISODES_PER_DATASET: usize = 3;
const DEFAULT_DATASET_FRAMES_PER_EPISODE: usize = 3;
/// Upper bound on the number of entries in the `episodes` allowlist.
const MAX_EPISODE_ALLOWLIST_LENGTH: usize = 10_000;
/// Upper bound of `limit_datasets`.
const MAX_LIMIT_DATASETS: usize = 1_000;
/// Upper bound of `episodes_per_dataset` (evidence episodes per dataset).
const MAX_EPISODES_PER_DATASET: usize = 1_000;
/// Episodes summarized in the `search_executed` event's `top` digest.
const SEARCH_EVENT_TOP_EPISODES: usize = 5;
/// Wildcard `dataset` value selecting every compatible dataset (same as
/// omitting `dataset`); also the `search_executed` event's all-scope label.
const ALL_DATASETS_SCOPE: &str = "*";
/// Opens have remote storage work when a cache entry is stale. Bound that work
/// across a broad search without serializing independent datasets or flooding
/// the object store.
const MAX_CONCURRENT_TARGET_OPENS: usize = 8;

pub(crate) fn api_routes() -> OpenApiRouter<AppState> {
    OpenApiRouter::new()
        .routes(routes!(search_frames))
        .routes(routes!(search_datasets))
}

/// Query parameters of `GET /api/search`.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct SearchQueryParams {
    /// Single dataset id from the catalog. Omit (or pass `*`) to search every
    /// compatible dataset; use `datasets` for an explicit multi-dataset list.
    dataset: Option<String>,
    /// Comma-separated dataset ids, e.g. `alpha,beta`. Takes precedence over
    /// `dataset`; results are ranked across all listed datasets together.
    datasets: Option<String>,
    /// Natural-language query text.
    q: String,
    /// Maximum episodes returned (default 20).
    limit_episodes: Option<usize>,
    /// Maximum evidence frames per episode (default 5).
    frames_per_episode: Option<usize>,
    /// Nearest frames fetched before episode grouping (default 100).
    candidate_frames: Option<usize>,
    /// Restrict hits to one camera key (original `LeRobot` key).
    camera: Option<String>,
    /// Case-insensitive substring filter on the episode task.
    task_contains: Option<String>,
    /// Exact, case-sensitive match against one complete episode task. Takes
    /// precedence over `task_contains`.
    task_exact: Option<String>,
    /// Restrict results to episodes carrying any current curation flag.
    flagged_only: Option<bool>,
    /// Comma-separated episode allowlist, e.g. `1,2,3`.
    episodes: Option<String>,
    /// Drop episodes whose match score is below this cosine threshold (e.g.
    /// `0.1`). Omit to return the top episodes regardless of absolute score.
    min_score: Option<f32>,
}

/// Which datasets a search request targets.
pub(crate) enum SearchScope {
    /// Every currently-indexed dataset whose embedding model matches the active
    /// provider (`dataset=*` or neither `dataset` nor `datasets`).
    AllCompatible,
    /// An explicit list of dataset ids (from `datasets`, or a single
    /// `dataset`), searched together. Never empty.
    Explicit(Vec<String>),
}

impl SearchScope {
    /// The `search_executed` event's `dataset` field: `*` for the all-scope,
    /// the single id, or the joined list.
    fn event_label(&self) -> String {
        match self {
            Self::AllCompatible => ALL_DATASETS_SCOPE.to_owned(),
            Self::Explicit(ids) => ids.join(","),
        }
    }
}

/// Search indexed datasets; results are episode-ranked with evidence frames,
/// thumbnails, and preview clip URLs. Every episode carries the id of the
/// dataset it came from, so results spanning several datasets stay
/// attributable. Emits a `search_executed` event on success.
#[utoipa::path(
    get,
    path = "/api/search",
    params(
        SearchQueryParams,
        ("X-Pareto-Actor" = Option<String>, Header,
         description = "Acting agent/user recorded on the search_executed event (default \"api\")"),
    ),
    responses(
        (status = 200, description = "Episode-ranked results", body = SearchResponse),
        (status = 400, description = "Empty query or malformed parameters", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "Dataset not indexed yet, or embedding model mismatch", body = ApiErrorBody),
        (status = 502, description = "Embedding provider failure", body = ApiErrorBody)
    ),
    tag = "search"
)]
pub(crate) async fn search_frames(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    actor: RequestActor,

    Query(params): Query<SearchQueryParams>,
) -> Result<Json<SearchResponse>, ApiError> {
    let data_scope = authorization.scope();
    let request_started_at = Instant::now();
    let actor = actor.into_inner();

    let scope = resolve_search_scope(params.dataset.as_deref(), params.datasets.as_deref());

    // Unknown explicitly-named ids are a 404 up front, matching the historical
    // single-dataset path (and before the cheaper query/parameter checks).
    if let SearchScope::Explicit(dataset_ids) = &scope {
        for dataset_id in dataset_ids {
            let dataset = super::scoped_dataset_id(data_scope, dataset_id)?;
            state.require_dataset(&dataset).await?;
        }
    }

    let mut search_params = build_episode_search_params(&params)?;

    let provider = state.provider();
    // Each entry keeps its `Arc<OpenedDataset>` alive so the borrowed
    // `SearchTarget`s below stay valid for the whole search.
    let target_resolution_started_at = Instant::now();
    let opened_targets = resolve_targets(&state, data_scope, &scope, provider.as_ref()).await?;
    let target_resolution_ms = target_resolution_started_at.elapsed().as_millis();
    let flagged_only = params.flagged_only.unwrap_or(false);
    let curation_started_at = Instant::now();
    let opened_dataset_ids: Vec<String> = opened_targets
        .iter()
        .map(|(dataset_id, _opened_dataset)| dataset_id.clone())
        .collect();
    let (flagged_episode_indices_by_dataset, mut curation_flags) = if flagged_only {
        load_curation_flags(&state, data_scope, opened_dataset_ids).await?
    } else {
        (BTreeMap::new(), HashMap::new())
    };
    if flagged_only {
        search_params.ranking.episode_indices_by_dataset = Some(flagged_episode_indices_by_dataset);
    }
    let targets: Vec<SearchTarget<'_>> = opened_targets
        .iter()
        .map(|(dataset_id, opened)| SearchTarget {
            dataset_id: dataset_id.clone(),
            index: &opened.index,
        })
        .collect();

    let semantic_search_started_at = Instant::now();
    let results = pareto_search::search_across(&targets, provider.as_ref(), &search_params)
        .await
        .map_err(ApiError::from_search_error)?;
    let semantic_search_ms = semantic_search_started_at.elapsed().as_millis();

    if !flagged_only {
        let result_dataset_ids: Vec<String> = results
            .episodes
            .iter()
            .map(|episode_hit| episode_hit.dataset.clone())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let (_ignored_flagged_episode_indices, result_curation_flags) =
            load_curation_flags(&state, data_scope, result_dataset_ids).await?;
        curation_flags = result_curation_flags;
    }
    let curation_flags_ms = curation_started_at.elapsed().as_millis();

    let asset_contexts = asset_contexts_by_dataset(&opened_targets);

    let top_episodes: Vec<EpisodeScoreDto> = results
        .episodes
        .iter()
        .take(SEARCH_EVENT_TOP_EPISODES)
        .map(|episode_hit| EpisodeScoreDto {
            episode_index: episode_hit.episode_index,
            score: episode_hit.score,
        })
        .collect();
    state.emit_event(
        data_scope,
        &actor,
        EventBody::SearchExecuted {
            dataset: scope.event_label(),
            query: params.q.clone(),
            camera: params.camera.clone(),
            task_contains: params.task_contains.clone(),
            task_exact: params.task_exact.clone(),
            flagged_only: params.flagged_only.unwrap_or(false),
            episode_count: results.episodes.len(),
            top: top_episodes,
        },
    );

    tracing::info!(
        target_count = opened_targets.len(),
        result_episode_count = results.episodes.len(),
        target_resolution_ms,
        semantic_search_ms,
        curation_flags_ms,
        total_ms = request_started_at.elapsed().as_millis(),
        "episode search request completed"
    );

    Ok(Json(search_response_from_results(
        results,
        &asset_contexts,
        &curation_flags,
    )))
}

fn build_episode_search_params(
    params: &SearchQueryParams,
) -> Result<SearchParams<EpisodeSearchOptions>, ApiError> {
    if params.q.trim().is_empty() {
        return Err(ApiError::bad_request(
            "empty_query",
            "query parameter q must not be empty",
        ));
    }
    let limit_episodes = params.limit_episodes.unwrap_or(DEFAULT_LIMIT_EPISODES);
    validate_query_param_range("limit_episodes", limit_episodes, MAX_LIMIT_EPISODES)?;
    let frames_per_episode = params
        .frames_per_episode
        .unwrap_or(DEFAULT_FRAMES_PER_EPISODE);
    validate_query_param_range(
        "frames_per_episode",
        frames_per_episode,
        MAX_FRAMES_PER_EPISODE,
    )?;
    let candidate_frames = params.candidate_frames.unwrap_or(DEFAULT_CANDIDATE_FRAMES);
    validate_query_param_range("candidate_frames", candidate_frames, MAX_CANDIDATE_FRAMES)?;

    let episode_indices = match params.episodes.as_deref() {
        Some(raw_episodes) => parse_episode_allowlist(raw_episodes)?,
        None => None,
    };
    Ok(SearchParams {
        query: params.q.clone(),
        frames_per_episode,
        candidate_frames,
        camera: params.camera.clone(),
        task_contains: params.task_contains.clone(),
        task_exact: params.task_exact.clone(),
        min_score: params.min_score,
        ranking: EpisodeSearchOptions {
            limit_episodes,
            episode_indices,
            episode_indices_by_dataset: None,
        },
    })
}

/// Query parameters of `GET /api/search/datasets`.
#[derive(Debug, Deserialize, IntoParams)]
pub(crate) struct DatasetSearchQueryParams {
    /// Single dataset id from the catalog. Omit (or pass `*`) to rank every
    /// compatible dataset; use `datasets` for an explicit multi-dataset list.
    dataset: Option<String>,
    /// Comma-separated dataset ids, e.g. `alpha,beta`. Takes precedence over
    /// `dataset`; only the listed datasets are ranked.
    datasets: Option<String>,
    /// Natural-language query text.
    q: String,
    /// Maximum datasets returned (default 20).
    limit_datasets: Option<usize>,
    /// Evidence episodes kept per returned dataset (default 3).
    episodes_per_dataset: Option<usize>,
    /// Maximum evidence frames per evidence episode (default 3).
    frames_per_episode: Option<usize>,
    /// Nearest frames fetched per dataset before episode grouping (default 100).
    candidate_frames: Option<usize>,
    /// Restrict hits to one camera key (original `LeRobot` key).
    camera: Option<String>,
    /// Case-insensitive substring filter on the episode task.
    task_contains: Option<String>,
    /// Exact, case-sensitive match against one complete episode task. Takes
    /// precedence over `task_contains`.
    task_exact: Option<String>,
    /// Drop datasets whose match score is below this cosine threshold (e.g.
    /// `0.1`). Omit to return the top datasets regardless of absolute score.
    min_score: Option<f32>,
}

/// Rank indexed datasets by how well their best episodes match the query, so a
/// user with many datasets can find the relevant ones before drilling into one
/// dataset's episodes. Each returned dataset carries a handful of evidence
/// episodes (with thumbnail / preview URLs). The dataset
/// score is a presence blend of its best episode scores, NOT a centroid
/// average. Emits a `dataset_search_executed` event on success.
#[utoipa::path(
    get,
    path = "/api/search/datasets",
    params(
        DatasetSearchQueryParams,
        ("X-Pareto-Actor" = Option<String>, Header,
         description = "Acting agent/user recorded on the dataset_search_executed event (default \"api\")"),
    ),
    responses(
        (status = 200, description = "Dataset-ranked results", body = DatasetSearchResponse),
        (status = 400, description = "Empty query or malformed parameters", body = ApiErrorBody),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody),
        (status = 409, description = "Dataset not indexed yet, or embedding model mismatch", body = ApiErrorBody),
        (status = 502, description = "Embedding provider failure", body = ApiErrorBody)
    ),
    tag = "search"
)]
pub(crate) async fn search_datasets(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    actor: RequestActor,

    Query(params): Query<DatasetSearchQueryParams>,
) -> Result<Json<DatasetSearchResponse>, ApiError> {
    let data_scope = authorization.scope();
    let request_started_at = Instant::now();
    let actor = actor.into_inner();

    let scope = resolve_search_scope(params.dataset.as_deref(), params.datasets.as_deref());

    // Unknown explicitly-named ids are a 404 up front (like the episode path).
    if let SearchScope::Explicit(dataset_ids) = &scope {
        for dataset_id in dataset_ids {
            let dataset = super::scoped_dataset_id(data_scope, dataset_id)?;
            state.require_dataset(&dataset).await?;
        }
    }

    if params.q.trim().is_empty() {
        return Err(ApiError::bad_request(
            "empty_query",
            "query parameter q must not be empty",
        ));
    }
    let limit_datasets = params.limit_datasets.unwrap_or(DEFAULT_LIMIT_DATASETS);
    validate_query_param_range("limit_datasets", limit_datasets, MAX_LIMIT_DATASETS)?;
    let episodes_per_dataset = params
        .episodes_per_dataset
        .unwrap_or(DEFAULT_EPISODES_PER_DATASET);
    validate_query_param_range(
        "episodes_per_dataset",
        episodes_per_dataset,
        MAX_EPISODES_PER_DATASET,
    )?;
    let frames_per_episode = params
        .frames_per_episode
        .unwrap_or(DEFAULT_DATASET_FRAMES_PER_EPISODE);
    validate_query_param_range(
        "frames_per_episode",
        frames_per_episode,
        MAX_FRAMES_PER_EPISODE,
    )?;
    let candidate_frames = params.candidate_frames.unwrap_or(DEFAULT_CANDIDATE_FRAMES);
    validate_query_param_range("candidate_frames", candidate_frames, MAX_CANDIDATE_FRAMES)?;

    let search_params = SearchParams {
        query: params.q.clone(),
        frames_per_episode,
        candidate_frames,
        camera: params.camera.clone(),
        task_contains: params.task_contains.clone(),
        task_exact: params.task_exact.clone(),
        min_score: params.min_score,
        ranking: DatasetSearchOptions {
            limit_datasets,
            episodes_per_dataset,
        },
    };

    let provider = state.provider();
    let target_resolution_started_at = Instant::now();
    let opened_targets = resolve_targets(&state, data_scope, &scope, provider.as_ref()).await?;
    let target_resolution_ms = target_resolution_started_at.elapsed().as_millis();
    let targets: Vec<SearchTarget<'_>> = opened_targets
        .iter()
        .map(|(dataset_id, opened)| SearchTarget {
            dataset_id: dataset_id.clone(),
            index: &opened.index,
        })
        .collect();

    let semantic_search_started_at = Instant::now();
    let results = pareto_search::search_datasets(&targets, provider.as_ref(), &search_params)
        .await
        .map_err(ApiError::from_search_error)?;
    let semantic_search_ms = semantic_search_started_at.elapsed().as_millis();

    let asset_contexts = asset_contexts_by_dataset(&opened_targets);

    state.emit_event(
        data_scope,
        &actor,
        EventBody::DatasetSearchExecuted {
            query: params.q.clone(),
            dataset_count: results.datasets.len(),
        },
    );

    tracing::info!(
        target_count = opened_targets.len(),
        result_dataset_count = results.datasets.len(),
        target_resolution_ms,
        semantic_search_ms,
        total_ms = request_started_at.elapsed().as_millis(),
        "dataset search request completed"
    );

    Ok(Json(dataset_search_response_from_results(
        results,
        &asset_contexts,
        &HashMap::new(),
    )))
}

async fn load_curation_flags(
    state: &AppState,
    data_scope: &pareto_api_types::DataScope,
    dataset_ids: Vec<String>,
) -> Result<
    (
        BTreeMap<String, Vec<u32>>,
        EpisodeCurationFlagsByDatasetAndEpisode,
    ),
    ApiError,
> {
    let flags_by_dataset = curation_flags_for_datasets(state, data_scope, &dataset_ids).await?;
    let mut flagged_episode_indices_by_dataset = BTreeMap::new();
    let mut curation_flags = HashMap::new();
    for (dataset_id, flags_for_dataset) in flags_by_dataset {
        let mut flagged_episode_indices: Vec<u32> = flags_for_dataset.keys().copied().collect();
        flagged_episode_indices.sort_unstable();
        for (episode_index, flag) in flags_for_dataset {
            curation_flags.insert(
                (dataset_id.clone(), episode_index),
                episode_curation_flag_dto(flag),
            );
        }
        flagged_episode_indices_by_dataset.insert(dataset_id, flagged_episode_indices);
    }
    Ok((flagged_episode_indices_by_dataset, curation_flags))
}

/// Builds the per-dataset asset context map (build timestamp)
/// keyed by dataset id, so each hit's URLs resolve against its own dataset.
/// Shared by the episode and dataset search handlers.
fn asset_contexts_by_dataset(
    opened_targets: &[(String, Arc<OpenedDataset>)],
) -> HashMap<String, DatasetAssetContext> {
    opened_targets
        .iter()
        .map(|(dataset_id, opened)| {
            (
                dataset_id.clone(),
                DatasetAssetContext {
                    asset_version: opened.index.manifest().created_at_unix_secs,
                },
            )
        })
        .collect()
}

/// Resolves the requested scope from the two dataset parameters (pure).
///
/// `datasets` (non-empty after parsing) wins and yields the explicit list; a
/// single non-wildcard `dataset` yields a one-element explicit list; `*`,
/// blank, or absent means every compatible dataset.
pub(crate) fn resolve_search_scope(dataset: Option<&str>, datasets: Option<&str>) -> SearchScope {
    if let Some(raw_datasets) = datasets {
        let dataset_ids = parse_dataset_list(raw_datasets);
        if !dataset_ids.is_empty() {
            return SearchScope::Explicit(dataset_ids);
        }
    }
    match dataset.map(str::trim) {
        None | Some("" | ALL_DATASETS_SCOPE) => SearchScope::AllCompatible,
        Some(single_dataset_id) => SearchScope::Explicit(vec![single_dataset_id.to_owned()]),
    }
}

/// Parses a comma-separated dataset id list: trims each id, drops blanks, and
/// de-duplicates while preserving first-seen order.
fn parse_dataset_list(raw_datasets: &str) -> Vec<String> {
    let mut dataset_ids: Vec<String> = Vec::new();
    for dataset_id in raw_datasets.split(',').map(str::trim) {
        if !dataset_id.is_empty() && !dataset_ids.iter().any(|seen| seen == dataset_id) {
            dataset_ids.push(dataset_id.to_owned());
        }
    }
    dataset_ids
}

/// Opens the datasets to search for `scope`.
///
/// Explicit ids are each opened, surfacing the historical 409 (`not_indexed` /
/// currently indexing / last build failed) — one named dataset that cannot be
/// searched fails the whole request. The all-scope instead SKIPS datasets that
/// cannot be opened or whose embedding model differs from the provider (with a
/// warning), so one incompatible dataset never breaks the query; zero
/// compatible datasets yields empty results, not an error.
async fn resolve_targets(
    state: &AppState,
    data_scope: &pareto_api_types::DataScope,
    scope: &SearchScope,
    provider: &dyn EmbeddingProvider,
) -> Result<Vec<(String, Arc<OpenedDataset>)>, ApiError> {
    match scope {
        SearchScope::Explicit(dataset_ids) => {
            futures::stream::iter(dataset_ids.iter().cloned())
                .map(|dataset_id| async move {
                    let dataset = super::scoped_dataset_id(data_scope, &dataset_id)?;
                    let opened_dataset = state.opened_dataset(&dataset).await?;
                    Ok::<_, ApiError>((dataset_id, opened_dataset))
                })
                .buffered(MAX_CONCURRENT_TARGET_OPENS)
                .try_collect()
                .await
        }
        SearchScope::AllCompatible => {
            let catalog_entries = state.dataset_records(data_scope).await?;
            let optional_opened_targets: Vec<Option<(String, Arc<OpenedDataset>)>> =
                futures::stream::iter(catalog_entries)
                    .map(|entry| async move {
                        let dataset = super::scoped_dataset_id(data_scope, &entry.id)?;
                        let opened_dataset = match state
                            .opened_dataset_if_available(&dataset)
                            .await?
                        {
                            OptionalDatasetOpenOutcome::Available(opened_dataset) => opened_dataset,
                            OptionalDatasetOpenOutcome::Unavailable => return Ok(None),
                        };
                        Ok(Some((entry.id, opened_dataset)))
                    })
                    .buffered(MAX_CONCURRENT_TARGET_OPENS)
                    .try_collect()
                    .await?;

            let mut opened_targets = Vec::new();
            for (dataset_id, opened) in optional_opened_targets.into_iter().flatten() {
                let manifest = opened.index.manifest();
                if manifest.embedding_model_id == provider.model_id()
                    && manifest.embedding_dimension == provider.dimension()
                {
                    opened_targets.push((dataset_id, opened));
                } else {
                    tracing::warn!(
                        dataset = %dataset_id,
                        index_model = %manifest.embedding_model_id,
                        provider_model = %provider.model_id(),
                        "skipping model-incompatible dataset in cross-dataset search"
                    );
                }
            }
            Ok(opened_targets)
        }
    }
}

/// Parses `1,2,3`; an empty/blank value means "no filter" (`None`). Lists
/// longer than [`MAX_EPISODE_ALLOWLIST_LENGTH`] are rejected up front.
fn parse_episode_allowlist(raw_episodes: &str) -> Result<Option<Vec<u32>>, ApiError> {
    let mut episode_indices = Vec::new();
    for raw_index in raw_episodes
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
    {
        let episode_index = raw_index.parse::<u32>().map_err(|_| {
            ApiError::bad_request(
                "invalid_episodes",
                format!(
                    "episodes must be comma-separated non-negative integers, got {raw_index:?}"
                ),
            )
        })?;
        episode_indices.push(episode_index);
        if episode_indices.len() > MAX_EPISODE_ALLOWLIST_LENGTH {
            return Err(ApiError::bad_request(
                "invalid_parameter",
                format!("episodes must list at most {MAX_EPISODE_ALLOWLIST_LENGTH} entries"),
            ));
        }
    }
    Ok(if episode_indices.is_empty() {
        None
    } else {
        Some(episode_indices)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope_ids(scope: &SearchScope) -> Option<Vec<String>> {
        match scope {
            SearchScope::AllCompatible => None,
            SearchScope::Explicit(ids) => Some(ids.clone()),
        }
    }

    #[test]
    fn scope_defaults_to_all_when_no_dataset_is_named() {
        assert!(matches!(
            resolve_search_scope(None, None),
            SearchScope::AllCompatible
        ));
        assert!(matches!(
            resolve_search_scope(Some("*"), None),
            SearchScope::AllCompatible
        ));
        assert!(matches!(
            resolve_search_scope(Some("  "), None),
            SearchScope::AllCompatible
        ));
    }

    #[test]
    fn a_single_dataset_is_an_explicit_one_element_scope() {
        assert_eq!(
            scope_ids(&resolve_search_scope(Some("alpha"), None)),
            Some(vec!["alpha".to_owned()])
        );
    }

    #[test]
    fn datasets_list_wins_over_dataset_and_is_deduped_in_order() {
        assert_eq!(
            scope_ids(&resolve_search_scope(
                Some("alpha"),
                Some("beta, gamma ,beta")
            )),
            Some(vec!["beta".to_owned(), "gamma".to_owned()]),
            "datasets= takes precedence, trims, and de-duplicates preserving order"
        );
        // A blank datasets= list falls through to the dataset param.
        assert_eq!(
            scope_ids(&resolve_search_scope(Some("alpha"), Some(" , "))),
            Some(vec!["alpha".to_owned()])
        );
        assert!(matches!(
            resolve_search_scope(None, Some("")),
            SearchScope::AllCompatible
        ));
    }

    #[test]
    fn event_label_names_the_actual_scope() {
        assert_eq!(SearchScope::AllCompatible.event_label(), "*");
        assert_eq!(
            SearchScope::Explicit(vec!["alpha".to_owned()]).event_label(),
            "alpha"
        );
        assert_eq!(
            SearchScope::Explicit(vec!["alpha".to_owned(), "beta".to_owned()]).event_label(),
            "alpha,beta"
        );
    }

    #[test]
    fn episode_allowlist_parses_and_tolerates_whitespace() {
        assert_eq!(
            parse_episode_allowlist("1, 2,3").unwrap(),
            Some(vec![1, 2, 3])
        );
        assert_eq!(parse_episode_allowlist("").unwrap(), None);
        assert_eq!(parse_episode_allowlist(" , ").unwrap(), None);
    }

    #[test]
    fn episode_allowlist_rejects_non_integers() {
        let error = parse_episode_allowlist("1,x").unwrap_err();
        assert_eq!(error.body.code, "invalid_episodes");
        let error = parse_episode_allowlist("-3").unwrap_err();
        assert_eq!(error.body.code, "invalid_episodes");
    }

    #[test]
    fn episode_allowlist_rejects_absurdly_long_lists() {
        let at_limit = (0..MAX_EPISODE_ALLOWLIST_LENGTH)
            .map(|index| index.to_string())
            .collect::<Vec<_>>()
            .join(",");
        assert_eq!(
            parse_episode_allowlist(&at_limit)
                .unwrap()
                .expect("allowlist at the limit parses")
                .len(),
            MAX_EPISODE_ALLOWLIST_LENGTH
        );

        let over_limit = format!("{at_limit},1");
        let error = parse_episode_allowlist(&over_limit).unwrap_err();
        assert_eq!(error.body.code, "invalid_parameter");
        assert!(error.body.message.contains("episodes"));
    }
}

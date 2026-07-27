use std::collections::{BTreeMap, HashSet};
use std::num::NonZeroUsize;
use std::time::Instant;

use arrow_array::{Float32Array, Int64Array, RecordBatch, StringArray};
use futures::{StreamExt, TryStreamExt};
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use nutype::nutype;
use pareto_embed::EmbeddingProvider;
use pareto_index::{
    OpenedIndex, PreviewRendition, card_preview_rendition, cosine_from_squared_l2_distance,
    l2_normalize,
};
use pareto_lerobot::frame_count_duration_secs;
use pareto_search_ranking::{
    EpisodeFrameCandidate, PRESENCE_SCORE_TOP_COUNT, blended_presence_score,
    rank_episode_frame_candidates,
};

use crate::error::SearchError;
use crate::params::{DatasetSearchOptions, EpisodeSearchOptions, SearchParams};
use crate::results::{DatasetHit, DatasetSearchResults, EpisodeHit, FrameHit, SearchResults};

/// Per-request cap on concurrently executing dataset vector queries. Futures'
/// bounded `buffered` combinator supplies backpressure without detached tasks
/// or a homegrown semaphore pool.
const MAX_CONCURRENT_DATASET_SEARCHES: usize = 8;
/// IVF partitions probed per vector search. Recall rises with more probes at a
/// linear IO/latency cost; 20 is a strong recall/latency point for the
/// `sqrt(rows)` partition counts the index builder picks. Ignored on tables
/// without an ANN index (a brute-force flat scan is exact regardless).
const SEARCH_NPROBES: usize = 20;
/// Re-rank factor: `LanceDB` refines the top `candidate_frames * factor` PQ
/// candidates against their full vectors, recovering the recall lost to PQ
/// quantization. Ignored on tables without an ANN index.
const SEARCH_REFINE_FACTOR: u32 = 10;

/// One dataset to search in a [`search_across`] call: its registry id and its
/// opened index. The `dataset_id` tags every [`EpisodeHit`] the target
/// contributes so merged, cross-dataset results stay attributable (episode
/// indices are only unique within a dataset). Episode enrichment (tasks,
/// length, duration, cameras) reads the index's denormalized episode-metadata
/// sidecar, so search never needs the raw dataset.
pub struct SearchTarget<'target> {
    pub dataset_id: String,
    pub index: &'target OpenedIndex,
}

/// Search inputs after boundary parsing. Counts are non-zero and the score is
/// finite, so the execution pipeline does not repeat primitive checks.
struct ValidatedCommonSearchParams<'params> {
    query: &'params str,
    frames_per_episode: NonZeroUsize,
    candidate_frames: NonZeroUsize,
    camera: Option<&'params str>,
    task_contains: Option<&'params str>,
    task_exact: Option<&'params str>,
    min_score: Option<FiniteScore>,
}

impl<'params> ValidatedCommonSearchParams<'params> {
    fn parse<Ranking>(params: &'params SearchParams<Ranking>) -> Result<Self, SearchError> {
        Ok(Self {
            query: parse_query(&params.query)?,
            frames_per_episode: parse_positive_count(
                "frames_per_episode",
                params.frames_per_episode,
            )?,
            candidate_frames: parse_positive_count("candidate_frames", params.candidate_frames)?,
            camera: params.camera.as_deref(),
            task_contains: params.task_contains.as_deref(),
            task_exact: params.task_exact.as_deref(),
            min_score: params.min_score.map(FiniteScore::parse).transpose()?,
        })
    }
}

struct ValidatedEpisodeSearchParams<'params> {
    common: ValidatedCommonSearchParams<'params>,
    limit_episodes: NonZeroUsize,
    episode_indices: Option<&'params [u32]>,
    episode_indices_by_dataset: Option<&'params BTreeMap<String, Vec<u32>>>,
}

impl<'params> ValidatedEpisodeSearchParams<'params> {
    fn parse(params: &'params SearchParams<EpisodeSearchOptions>) -> Result<Self, SearchError> {
        Ok(Self {
            common: ValidatedCommonSearchParams::parse(params)?,
            limit_episodes: parse_positive_count("limit_episodes", params.ranking.limit_episodes)?,
            episode_indices: params.ranking.episode_indices.as_deref(),
            episode_indices_by_dataset: params.ranking.episode_indices_by_dataset.as_ref(),
        })
    }
}

struct ValidatedDatasetSearchParams<'params> {
    common: ValidatedCommonSearchParams<'params>,
    limit_datasets: NonZeroUsize,
    episodes_per_dataset: NonZeroUsize,
}

impl<'params> ValidatedDatasetSearchParams<'params> {
    fn parse(params: &'params SearchParams<DatasetSearchOptions>) -> Result<Self, SearchError> {
        Ok(Self {
            common: ValidatedCommonSearchParams::parse(params)?,
            limit_datasets: parse_positive_count("limit_datasets", params.ranking.limit_datasets)?,
            episodes_per_dataset: parse_positive_count(
                "episodes_per_dataset",
                params.ranking.episodes_per_dataset,
            )?,
        })
    }
}

#[nutype(const_fn, validate(finite), derive(Clone, Copy))]
struct FiniteScore(f32);

impl FiniteScore {
    fn parse(score: f32) -> Result<Self, SearchError> {
        Self::try_new(score).map_err(|_| SearchError::InvalidParameter {
            detail: format!("min_score must be a finite number, got {score}"),
        })
    }
}

fn parse_query(query: &str) -> Result<&str, SearchError> {
    let query = query.trim();
    if query.is_empty() {
        Err(SearchError::EmptyQuery)
    } else {
        Ok(query)
    }
}

fn parse_positive_count(parameter_name: &str, count: usize) -> Result<NonZeroUsize, SearchError> {
    NonZeroUsize::new(count).ok_or_else(|| SearchError::InvalidParameter {
        detail: format!("{parameter_name} must be at least 1"),
    })
}

/// Searches one dataset's `index` for episodes matching `params.query`.
///
/// A thin wrapper over [`search_across`] with a single target, so the two
/// entry points share one aggregation, scoring, and marriage-enforcement
/// path. Every returned [`EpisodeHit::dataset`] is `dataset_id`.
///
/// Pipeline (owned by [`search_across`]): verify the provider matches the
/// index's embedding model (an index is married to its model), embed and
/// L2-normalize the query, fetch the `candidate_frames` nearest frame rows
/// (with `camera` / `episode_indices` applied as `LanceDB` prefilters),
/// convert each row's squared-L2 `_distance` to cosine (`cosine = 1 - d^2 / 2`,
/// valid because indexed vectors and the query are unit length; clamped to
/// `[-1, 1]`), post-filter on `task_contains`, group by episode, score each
/// episode as `0.7 * max + 0.3 * mean(top 3)` of its frame scores, enrich each
/// episode from the index's episode-metadata sidecar, and return episodes
/// sorted by descending score.
///
/// An episode the sidecar does not hold metadata for is skipped with a warning
/// (forward-compat rule) rather than failing the search.
///
/// # Errors
///
/// Returns [`SearchError::EmptyQuery`] for an empty or whitespace-only query,
/// [`SearchError::ModelMismatch`] / [`SearchError::DimensionMismatch`] when
/// the provider does not match the index manifest, and
/// [`SearchError::Embed`] when embedding fails, and [`SearchError::Internal`]
/// when index querying or decoding fails.
pub async fn search(
    index: &OpenedIndex,
    dataset_id: &str,
    provider: &dyn EmbeddingProvider,
    params: &SearchParams<EpisodeSearchOptions>,
) -> Result<SearchResults, SearchError> {
    let targets = [SearchTarget {
        dataset_id: dataset_id.to_owned(),
        index,
    }];
    search_across(&targets, provider, params).await
}

/// Searches many datasets with one query and ranks their episodes together.
///
/// This is the CORE episode-search operation; [`search`] is a single-target
/// wrapper. The query is embedded ONCE and reused for every target's vector
/// search. Each target runs the same per-index vector search and episode
/// aggregation ([`search_one_target`], shared with [`search_datasets`]),
/// tagging every [`EpisodeHit`] with its `dataset_id`; the per-target episode
/// lists are then merged, sorted by descending score (ties broken by dataset
/// id then episode index), and truncated to `params.limit_episodes`.
/// `total_frame_hits` is the sum of the post-filter candidate counts across
/// all targets.
///
/// Cosine scores are only comparable across indexes that share an embedding
/// model, so every target's manifest model (and dimension) must equal the
/// provider's — otherwise the call fails with [`SearchError::ModelMismatch`] /
/// [`SearchError::DimensionMismatch`]. Callers that want to tolerate
/// incompatible datasets (e.g. the server's "all datasets" scope) must
/// pre-filter the target list; this function refuses a mismatched target
/// defensively rather than silently mixing embedding spaces.
///
/// An empty target list yields empty results without embedding the query.
///
/// # Errors
///
/// Returns [`SearchError::EmptyQuery`] for an empty or whitespace-only query,
/// [`SearchError::ModelMismatch`] / [`SearchError::DimensionMismatch`] when a
/// target does not match the provider, [`SearchError::Embed`] when embedding
/// fails, and [`SearchError::Internal`] when index querying or decoding fails.
pub async fn search_across(
    targets: &[SearchTarget<'_>],
    provider: &dyn EmbeddingProvider,
    params: &SearchParams<EpisodeSearchOptions>,
) -> Result<SearchResults, SearchError> {
    let params = ValidatedEpisodeSearchParams::parse(params)?;

    // Enforce the index/model marriage up front (matching the single-dataset
    // order): cosine scores only compare across indexes sharing one model.
    enforce_model_marriage(targets, provider)?;

    // An explicit empty episode allowlist matches nothing; so does an empty
    // target list. Both short-circuit before the (billable) embed call.
    if targets.is_empty() || params.episode_indices.is_some_and(<[u32]>::is_empty) {
        return Ok(SearchResults {
            query: params.common.query.to_owned(),
            total_frame_hits: 0,
            episodes: Vec::new(),
        });
    }

    let embedding_started_at = Instant::now();
    let query_vector = embed_and_normalize_query(provider, params.common.query).await?;
    let embedding_ms = embedding_started_at.elapsed().as_millis();
    let normalized_query_vector = query_vector.as_slice();
    let effective_episode_indices_by_target: Vec<Option<Vec<u32>>> = targets
        .iter()
        .map(|target| {
            effective_episode_indices_for_target(
                &target.dataset_id,
                params.episode_indices,
                params.episode_indices_by_dataset,
            )
        })
        .collect();

    let target_search_started_at = Instant::now();
    let target_results: Vec<TargetEpisodeResults> = futures::stream::iter(0..targets.len())
        .map(|target_index| {
            let target = &targets[target_index];
            let episode_indices = effective_episode_indices_by_target[target_index].as_deref();
            let config = TargetSearchConfig {
                candidate_frames: params.common.candidate_frames.get(),
                camera: params.common.camera,
                task_contains: params.common.task_contains,
                task_exact: params.common.task_exact,
                episode_indices,
                frames_per_episode: params.common.frames_per_episode.get(),
                // Truncating each target to `limit_episodes` first is safe: the
                // global top `limit_episodes` can include at most that many
                // episodes from any one target.
                episodes_kept: params.limit_episodes.get(),
            };
            async move { search_one_target(target, normalized_query_vector, &config).await }
        })
        .buffered(MAX_CONCURRENT_DATASET_SEARCHES)
        .try_collect()
        .await?;
    tracing::info!(
        target_count = targets.len(),
        candidate_frames = params.common.candidate_frames.get(),
        embedding_ms,
        target_search_ms = target_search_started_at.elapsed().as_millis(),
        "episode semantic retrieval completed"
    );

    let mut merged_episodes: Vec<EpisodeHit> = Vec::new();
    let mut total_frame_hits = 0usize;
    for target_results in target_results {
        total_frame_hits += target_results.frame_hit_count;
        merged_episodes.extend(target_results.episodes);
    }

    // Rank across ALL datasets together, then keep the global top episodes.
    merged_episodes.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then(left.dataset.cmp(&right.dataset))
            .then(left.episode_index.cmp(&right.episode_index))
    });
    // Drop weak matches before truncating, so the returned list is the top
    // `limit_episodes` episodes that ALSO clear the optional threshold.
    merged_episodes.retain(|episode| meets_min_score(episode.score, params.common.min_score));
    merged_episodes.truncate(params.limit_episodes.get());

    Ok(SearchResults {
        query: params.common.query.to_owned(),
        total_frame_hits,
        episodes: merged_episodes,
    })
}

fn effective_episode_indices_for_target(
    dataset_id: &str,
    global_episode_indices: Option<&[u32]>,
    episode_indices_by_dataset: Option<&BTreeMap<String, Vec<u32>>>,
) -> Option<Vec<u32>> {
    match (global_episode_indices, episode_indices_by_dataset) {
        (None, None) => None,
        (Some(global_episode_indices), None) => Some(global_episode_indices.to_vec()),
        (None, Some(episode_indices_by_dataset)) => Some(
            episode_indices_by_dataset
                .get(dataset_id)
                .cloned()
                .unwrap_or_default(),
        ),
        (Some(global_episode_indices), Some(episode_indices_by_dataset)) => {
            let dataset_episode_indices = episode_indices_by_dataset
                .get(dataset_id)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let dataset_episode_index_set: HashSet<u32> =
                dataset_episode_indices.iter().copied().collect();
            Some(
                global_episode_indices
                    .iter()
                    .copied()
                    .filter(|episode_index| dataset_episode_index_set.contains(episode_index))
                    .collect(),
            )
        }
    }
}

/// Ranks whole DATASETS by how well their best episodes match one query.
///
/// A dataset is relevant when its best episodes match (presence-oriented, NOT
/// centroid averaging — averaging a diverse dataset blurs it). This reuses the
/// exact per-index episode search of [`search_across`] ([`search_one_target`])
/// and aggregates one level up: each target's ranked episodes are blended into
/// a single dataset score with the SAME presence blend used for
/// frames -> episodes, `0.7 * max_episode_score + 0.3 * mean(top-3 episode
/// scores)`. The query is embedded ONCE and reused for every target.
///
/// Per target: run the per-index episode search (`candidate_frames`,
/// `camera` / `task_contains` filters); `matching_episode_count` is the number
/// of episodes with >= 1 frame hit after filters; the dataset score blends
/// those episodes' scores; the top `episodes_per_dataset` episodes (each
/// truncated to `frames_per_episode` evidence frames) are kept as evidence.
/// Datasets with no matching episodes are dropped. `min_score` then drops weak
/// datasets by dataset score; the survivors are sorted by descending score
/// (ties broken by dataset id) and truncated to `limit_datasets`.
/// `total_dataset_hits` counts every dataset with any matching episode (before
/// the `min_score` and `limit_datasets` steps), mirroring `total_frame_hits`.
///
/// # Cost
///
/// This runs one vector search per target — `O(n_datasets)` lance queries per
/// call. That is fine at ~100 datasets; a dataset-centroid fast path can come
/// later without changing this contract.
///
/// The index/model marriage is enforced per target (defensively, like
/// [`search_across`]); callers wanting to tolerate incompatible datasets must
/// pre-filter the target list. An empty target list yields empty results
/// without embedding the query.
///
/// # Errors
///
/// Returns [`SearchError::EmptyQuery`] for an empty or whitespace-only query,
/// [`SearchError::ModelMismatch`] / [`SearchError::DimensionMismatch`] when a
/// target does not match the provider, [`SearchError::Embed`] when embedding
/// fails, and [`SearchError::Internal`] when index querying or decoding fails.
pub async fn search_datasets(
    targets: &[SearchTarget<'_>],
    provider: &dyn EmbeddingProvider,
    params: &SearchParams<DatasetSearchOptions>,
) -> Result<DatasetSearchResults, SearchError> {
    let params = ValidatedDatasetSearchParams::parse(params)?;

    enforce_model_marriage(targets, provider)?;

    if targets.is_empty() {
        return Ok(DatasetSearchResults {
            query: params.common.query.to_owned(),
            total_dataset_hits: 0,
            datasets: Vec::new(),
        });
    }

    let embedding_started_at = Instant::now();
    let query_vector = embed_and_normalize_query(provider, params.common.query).await?;
    let embedding_ms = embedding_started_at.elapsed().as_millis();
    let normalized_query_vector = query_vector.as_slice();

    let target_search_started_at = Instant::now();
    let target_results: Vec<(usize, TargetEpisodeResults)> =
        futures::stream::iter(0..targets.len())
            .map(|target_index| {
                let target = &targets[target_index];
                let config = TargetSearchConfig {
                    candidate_frames: params.common.candidate_frames.get(),
                    camera: params.common.camera,
                    task_contains: params.common.task_contains,
                    task_exact: params.common.task_exact,
                    episode_indices: None,
                    frames_per_episode: params.common.frames_per_episode.get(),
                    // Keep enough episodes that the top-3 blend sees the true
                    // best three even when fewer evidence episodes are
                    // requested.
                    episodes_kept: params
                        .episodes_per_dataset
                        .get()
                        .max(PRESENCE_SCORE_TOP_COUNT),
                };
                async move {
                    search_one_target(target, normalized_query_vector, &config)
                        .await
                        .map(|results| (target_index, results))
                }
            })
            .buffered(MAX_CONCURRENT_DATASET_SEARCHES)
            .try_collect()
            .await?;
    tracing::info!(
        target_count = targets.len(),
        candidate_frames = params.common.candidate_frames.get(),
        embedding_ms,
        target_search_ms = target_search_started_at.elapsed().as_millis(),
        "dataset semantic retrieval completed"
    );

    let mut dataset_hits: Vec<DatasetHit> = Vec::new();
    for (target_index, target_results) in target_results {
        let target = &targets[target_index];
        // A dataset whose episodes don't match the query at all (every frame
        // filtered out) contributes nothing.
        if target_results.matching_episode_count == 0 {
            continue;
        }

        // The dataset score blends its episodes exactly as an episode score
        // blends its frames: `episodes` is already sorted by descending score.
        let episode_scores: Vec<f32> = target_results
            .episodes
            .iter()
            .map(|episode| episode.score)
            .collect();
        let dataset_score = blended_presence_score(&episode_scores);

        let mut evidence_episodes = target_results.episodes;
        evidence_episodes.truncate(params.episodes_per_dataset.get());

        dataset_hits.push(DatasetHit {
            dataset: target.dataset_id.clone(),
            score: dataset_score,
            matching_episode_count: target_results.matching_episode_count,
            episodes: evidence_episodes,
        });
    }

    // Count every dataset with a match before the display filters, mirroring
    // `total_frame_hits` (which also ignores `min_score` and the limit).
    let total_dataset_hits = dataset_hits.len();

    dataset_hits.retain(|hit| meets_min_score(hit.score, params.common.min_score));
    dataset_hits.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then(left.dataset.cmp(&right.dataset))
    });
    dataset_hits.truncate(params.limit_datasets.get());

    Ok(DatasetSearchResults {
        query: params.common.query.to_owned(),
        total_dataset_hits,
        datasets: dataset_hits,
    })
}

/// Refuses any target whose index manifest disagrees with the provider on
/// embedding model or dimension: cosine scores only compare within one model.
fn enforce_model_marriage(
    targets: &[SearchTarget<'_>],
    provider: &dyn EmbeddingProvider,
) -> Result<(), SearchError> {
    for target in targets {
        let manifest = target.index.manifest();
        if provider.model_id() != manifest.embedding_model_id {
            return Err(SearchError::ModelMismatch {
                index_model: manifest.embedding_model_id.clone(),
                provider_model: provider.model_id().to_owned(),
            });
        }
        if provider.dimension() != manifest.embedding_dimension {
            return Err(SearchError::DimensionMismatch {
                expected: manifest.embedding_dimension,
                got: provider.dimension(),
            });
        }
    }
    Ok(())
}

/// Embeds the (trimmed) query text and L2-normalizes it, verifying the
/// provider returned a vector of its declared dimension.
async fn embed_and_normalize_query(
    provider: &dyn EmbeddingProvider,
    query: &str,
) -> Result<Vec<f32>, SearchError> {
    let mut query_vector = provider.embed_text(query.trim()).await?;
    if query_vector.len() != provider.dimension() {
        return Err(SearchError::DimensionMismatch {
            expected: provider.dimension(),
            got: query_vector.len(),
        });
    }
    l2_normalize(&mut query_vector);
    Ok(query_vector)
}

/// Per-target frame-search configuration shared by [`search_across`] and
/// [`search_datasets`]: how many candidate frames to fetch, the camera /
/// episode prefilters and the task post-filter, and how the resulting episodes
/// are truncated (episodes kept, evidence frames per episode).
struct TargetSearchConfig<'filters> {
    candidate_frames: usize,
    camera: Option<&'filters str>,
    task_contains: Option<&'filters str>,
    task_exact: Option<&'filters str>,
    episode_indices: Option<&'filters [u32]>,
    frames_per_episode: usize,
    episodes_kept: usize,
}

/// One target's ranked episodes plus the counts callers aggregate on.
struct TargetEpisodeResults {
    /// Episodes ranked by descending score, truncated to `episodes_kept`; each
    /// episode carries at most `frames_per_episode` evidence frames.
    episodes: Vec<EpisodeHit>,
    /// Distinct episodes with >= 1 frame hit after filters, BEFORE the
    /// `episodes_kept` truncation.
    matching_episode_count: usize,
    /// Post-filter candidate frame rows for this target.
    frame_hit_count: usize,
}

/// Runs the per-index vector search and episode aggregation for one target:
/// the single place that fetches candidate frames, applies the task filter,
/// groups frames into scored episodes, and truncates. Both [`search_across`]
/// and [`search_datasets`] go through here so episode-search and
/// dataset-search cannot drift apart.
async fn search_one_target(
    target: &SearchTarget<'_>,
    query_vector: &[f32],
    config: &TargetSearchConfig<'_>,
) -> Result<TargetEpisodeResults, SearchError> {
    if config.episode_indices.is_some_and(<[u32]>::is_empty) {
        return Ok(TargetEpisodeResults {
            episodes: Vec::new(),
            matching_episode_count: 0,
            frame_hit_count: 0,
        });
    }
    let candidate_rows = fetch_candidate_rows(target.index, config, query_vector).await?;
    let filtered_rows = apply_task_filter(candidate_rows, config.task_contains, config.task_exact);
    let frame_hit_count = filtered_rows.len();
    let mut episode_hits = group_into_episode_hits(
        filtered_rows,
        target.index,
        &target.dataset_id,
        config.frames_per_episode,
    );
    let matching_episode_count = episode_hits.len();
    episode_hits.truncate(config.episodes_kept);
    Ok(TargetEpisodeResults {
        episodes: episode_hits,
        matching_episode_count,
        frame_hit_count,
    })
}

/// One decoded row of the vector search result.
struct CandidateRow {
    frame_id: String,
    episode_index: i64,
    camera: String,
    t_sec: f32,
    frame_index: i64,
    task: String,
    /// Cosine similarity (already converted from `_distance`).
    score: f32,
}

async fn fetch_candidate_rows(
    index: &OpenedIndex,
    config: &TargetSearchConfig<'_>,
    query_vector: &[f32],
) -> Result<Vec<CandidateRow>, SearchError> {
    let mut vector_query = index
        .table()
        .query()
        .nearest_to(query_vector)?
        // ANN search knobs (no-ops on an unindexed table's flat scan): probe
        // enough IVF partitions for recall, and refine the PQ candidates
        // against full vectors so quantization does not degrade ranking.
        .nprobes(SEARCH_NPROBES)
        .refine_factor(SEARCH_REFINE_FACTOR)
        // Skip the fat vector column. `_distance` is selected EXPLICITLY:
        // relying on lance's legacy autoprojection prints a deprecation
        // warning on stderr per query.
        .select(Select::Columns(vec![
            "frame_id".to_owned(),
            "episode_index".to_owned(),
            "camera".to_owned(),
            "t_sec".to_owned(),
            "frame_index".to_owned(),
            "task".to_owned(),
            "_distance".to_owned(),
        ]))
        .limit(config.candidate_frames);
    if let Some(prefilter) = build_prefilter(config.camera, config.episode_indices) {
        // Prefilter (the Rust SDK default): the filter applies BEFORE the
        // vector search, so up to `candidate_frames` matching rows return.
        vector_query = vector_query.only_if(prefilter);
    }

    let mut record_batches = vector_query.execute().await?;
    let mut candidate_rows = Vec::with_capacity(config.candidate_frames);
    while let Some(batch) = record_batches.try_next().await? {
        decode_candidate_batch(&batch, &mut candidate_rows)?;
    }
    Ok(candidate_rows)
}

/// Builds the `LanceDB` SQL prefilter for the camera / episode allowlist
/// params (the column names are plain identifiers, so no quoting is needed).
fn build_prefilter(camera: Option<&str>, episode_indices: Option<&[u32]>) -> Option<String> {
    let mut clauses: Vec<String> = Vec::new();
    if let Some(camera) = camera {
        clauses.push(format!("camera = '{}'", escape_sql_string_literal(camera)));
    }
    if let Some(episode_indices) = episode_indices {
        let episode_list = episode_indices
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        clauses.push(format!("episode_index IN ({episode_list})"));
    }
    if clauses.is_empty() {
        None
    } else {
        Some(clauses.join(" AND "))
    }
}

/// Doubles single quotes, the SQL escape for string literals.
fn escape_sql_string_literal(raw_text: &str) -> String {
    raw_text.replace('\'', "''")
}

fn decode_candidate_batch(
    batch: &RecordBatch,
    candidate_rows: &mut Vec<CandidateRow>,
) -> Result<(), SearchError> {
    let frame_ids = require_string_column(batch, "frame_id")?;
    let episode_indices = require_int64_column(batch, "episode_index")?;
    let cameras = require_string_column(batch, "camera")?;
    let t_secs = require_f32_column(batch, "t_sec")?;
    let frame_indices = require_int64_column(batch, "frame_index")?;
    let tasks = require_string_column(batch, "task")?;
    let distances = require_f32_column(batch, "_distance")?;

    candidate_rows.reserve(batch.num_rows());
    for row in 0..batch.num_rows() {
        candidate_rows.push(CandidateRow {
            frame_id: frame_ids.value(row).to_owned(),
            episode_index: episode_indices.value(row),
            camera: cameras.value(row).to_owned(),
            t_sec: t_secs.value(row),
            frame_index: frame_indices.value(row),
            task: tasks.value(row).to_owned(),
            score: cosine_from_squared_l2_distance(distances.value(row)),
        });
    }
    Ok(())
}

fn require_string_column<'batch>(
    batch: &'batch RecordBatch,
    column_name: &str,
) -> Result<&'batch StringArray, SearchError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| {
            SearchError::Internal(anyhow::anyhow!(
                "column {column_name:?} missing or not utf8"
            ))
        })
}

fn require_int64_column<'batch>(
    batch: &'batch RecordBatch,
    column_name: &str,
) -> Result<&'batch Int64Array, SearchError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
        .ok_or_else(|| {
            SearchError::Internal(anyhow::anyhow!(
                "column {column_name:?} missing or not int64"
            ))
        })
}

fn require_f32_column<'batch>(
    batch: &'batch RecordBatch,
    column_name: &str,
) -> Result<&'batch Float32Array, SearchError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<Float32Array>())
        .ok_or_else(|| {
            SearchError::Internal(anyhow::anyhow!(
                "column {column_name:?} missing or not float32"
            ))
        })
}

/// Case-insensitive substring post-filter on the denormalized `task` column.
/// Applied in Rust rather than as a `LIKE` prefilter so needles containing
/// SQL wildcard characters (`%`, `_`) keep exact substring semantics.
fn apply_task_filter(
    candidate_rows: Vec<CandidateRow>,
    task_contains: Option<&str>,
    task_exact: Option<&str>,
) -> Vec<CandidateRow> {
    if let Some(exact_task) = task_exact.filter(|task| !task.is_empty()) {
        return candidate_rows
            .into_iter()
            .filter(|row| row.task.split('\n').any(|task| task == exact_task))
            .collect();
    }
    let Some(task_needle) = task_contains else {
        return candidate_rows;
    };
    let lowered_needle = task_needle.to_lowercase();
    if lowered_needle.is_empty() {
        return candidate_rows;
    }
    candidate_rows
        .into_iter()
        .filter(|row| row.task.to_lowercase().contains(&lowered_needle))
        .collect()
}

/// The per-episode fields needed to enrich an [`EpisodeHit`]. Resolved from a
/// single source ([`resolve_episode_enrichment`]).
struct EpisodeEnrichment {
    tasks: Vec<String>,
    length_frames: u64,
    duration_secs: f64,
    cameras: Vec<String>,
    /// Camera key -> ascending preview renditions, from the index sidecar.
    preview_renditions: BTreeMap<String, Vec<PreviewRendition>>,
}

/// Resolves one episode's enrichment from the index's denormalized sidecar, or
/// `None` when the sidecar does not carry the episode (the caller skips the
/// episode with a warning). The single place search reads episode metadata.
fn resolve_episode_enrichment(
    index: &OpenedIndex,
    episode_index: u32,
) -> Option<EpisodeEnrichment> {
    let episode_meta = index.episode_meta(episode_index)?;
    // The sidecar always carries the dataset fps when it carries episodes.
    let dataset_fps = index.episode_meta_dataset_fps().unwrap_or_default();
    Some(EpisodeEnrichment {
        tasks: episode_meta.tasks.clone(),
        length_frames: episode_meta.length_frames,
        duration_secs: frame_count_duration_secs(episode_meta.length_frames, dataset_fps),
        cameras: episode_meta.cameras.clone(),
        preview_renditions: episode_meta.preview_renditions.clone(),
    })
}

/// Groups candidate rows by episode, scores each episode, enriches it from the
/// index sidecar, tags each hit with `dataset_id`, and returns episodes sorted
/// by descending score (each truncated to `frames_per_episode` evidence
/// frames). The caller decides how many episodes to keep.
fn group_into_episode_hits(
    candidate_rows: Vec<CandidateRow>,
    index: &OpenedIndex,
    dataset_id: &str,
    frames_per_episode: usize,
) -> Vec<EpisodeHit> {
    let mut frame_candidates = Vec::with_capacity(candidate_rows.len());
    for row in candidate_rows {
        let Ok(episode_index) = u32::try_from(row.episode_index) else {
            tracing::warn!(
                episode_index = row.episode_index,
                frame_id = row.frame_id,
                "frame row has an episode_index outside u32 range; skipping"
            );
            continue;
        };
        frame_candidates.push(EpisodeFrameCandidate {
            episode_index,
            frame_id: row.frame_id,
            camera: row.camera,
            time_seconds: row.t_sec,
            frame_index: row.frame_index,
            score: row.score,
        });
    }

    let ranked_episode_frames = rank_episode_frame_candidates(frame_candidates, frames_per_episode);
    let mut episode_hits = Vec::with_capacity(ranked_episode_frames.len());
    for ranked_episode in ranked_episode_frames {
        let episode_index = ranked_episode.episode_index;
        let Some(enrichment) = resolve_episode_enrichment(index, episode_index) else {
            tracing::warn!(
                episode_index,
                "no episode metadata in the index sidecar; skipping the episode"
            );
            continue;
        };

        // Result cards want ONE lightweight preview per camera. The choice —
        // lowest rung, universally playable codec — belongs to
        // `EpisodeMeta::card_preview_rendition` so this path and the browse
        // handlers cannot drift apart. A camera with no recorded rendition has
        // no preview (no legacy fallback).
        let preview_rel_paths: BTreeMap<String, String> = enrichment
            .cameras
            .iter()
            .filter_map(|camera| {
                let rendition = card_preview_rendition(enrichment.preview_renditions.get(camera)?)?;
                Some((camera.clone(), rendition.rel_path.clone()))
            })
            .collect();

        let frame_hits = ranked_episode
            .frames
            .into_iter()
            .map(|frame_candidate| FrameHit {
                thumb_rel_path: OpenedIndex::thumb_rel_path(&frame_candidate.frame_id),
                frame_id: frame_candidate.frame_id,
                episode_index,
                camera: frame_candidate.camera,
                t_sec: frame_candidate.time_seconds,
                frame_index: frame_candidate.frame_index,
                score: frame_candidate.score,
            })
            .collect();
        episode_hits.push(EpisodeHit {
            dataset: dataset_id.to_owned(),
            episode_index,
            score: ranked_episode.score,
            tasks: enrichment.tasks,
            length_frames: enrichment.length_frames,
            duration_secs: enrichment.duration_secs,
            cameras: enrichment.cameras,
            frames: frame_hits,
            preview_rel_paths,
        });
    }
    episode_hits
}

/// Whether a score clears the optional minimum-match threshold. `None` (no
/// threshold configured) always passes.
fn meets_min_score(score: f32, min_score: Option<FiniteScore>) -> bool {
    match min_score {
        Some(threshold) => score >= threshold.into_inner(),
        None => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_score_threshold_passes_only_scores_at_or_above() {
        assert!(meets_min_score(0.5, None), "no threshold always passes");
        let threshold = FiniteScore::parse(0.20).expect("finite threshold");
        assert!(meets_min_score(0.20, Some(threshold)), "equal passes");
        assert!(meets_min_score(0.21, Some(threshold)), "above passes");
        assert!(!meets_min_score(0.19, Some(threshold)), "below is dropped");
    }

    #[test]
    fn min_score_must_be_finite() {
        // A negative threshold is legitimate: cross-modal cosine can be negative.
        assert!(FiniteScore::parse(-0.5).is_ok());
        assert!(FiniteScore::parse(0.1).is_ok());
        for non_finite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                matches!(
                    FiniteScore::parse(non_finite),
                    Err(SearchError::InvalidParameter { .. })
                ),
                "min_score {non_finite} must be rejected at the boundary"
            );
        }
    }

    #[test]
    fn search_counts_must_be_positive() {
        let mut episode_params = SearchParams {
            query: "query".to_owned(),
            frames_per_episode: 1,
            candidate_frames: 1,
            camera: None,
            task_contains: None,
            task_exact: None,
            min_score: None,
            ranking: EpisodeSearchOptions {
                limit_episodes: 1,
                episode_indices: None,
                episode_indices_by_dataset: None,
            },
        };
        episode_params.candidate_frames = 0;
        assert!(matches!(
            ValidatedEpisodeSearchParams::parse(&episode_params),
            Err(SearchError::InvalidParameter { .. })
        ));

        let mut dataset_params = SearchParams {
            query: "query".to_owned(),
            frames_per_episode: 1,
            candidate_frames: 1,
            camera: None,
            task_contains: None,
            task_exact: None,
            min_score: None,
            ranking: DatasetSearchOptions {
                limit_datasets: 1,
                episodes_per_dataset: 1,
            },
        };
        dataset_params.ranking.episodes_per_dataset = 0;
        assert!(matches!(
            ValidatedDatasetSearchParams::parse(&dataset_params),
            Err(SearchError::InvalidParameter { .. })
        ));
    }

    #[test]
    fn prefilter_combines_camera_and_episode_clauses() {
        assert_eq!(build_prefilter(None, None), None);

        assert_eq!(
            build_prefilter(Some("observation.images.up"), None).as_deref(),
            Some("camera = 'observation.images.up'")
        );

        assert_eq!(
            build_prefilter(Some("observation.images.up"), Some(&[1, 3, 5])).as_deref(),
            Some("camera = 'observation.images.up' AND episode_index IN (1, 3, 5)")
        );

        assert_eq!(
            build_prefilter(None, Some(&[2, 4])).as_deref(),
            Some("episode_index IN (2, 4)")
        );
    }

    #[test]
    fn dataset_specific_episode_allowlists_are_scoped_and_intersect_global_filters() {
        let episode_indices_by_dataset = BTreeMap::from([
            ("alpha".to_owned(), vec![1, 3, 5]),
            ("beta".to_owned(), vec![2, 4]),
        ]);
        assert_eq!(
            effective_episode_indices_for_target("alpha", None, Some(&episode_indices_by_dataset),),
            Some(vec![1, 3, 5])
        );
        assert_eq!(
            effective_episode_indices_for_target(
                "alpha",
                Some(&[3, 4, 5]),
                Some(&episode_indices_by_dataset),
            ),
            Some(vec![3, 5])
        );
        assert_eq!(
            effective_episode_indices_for_target(
                "missing",
                None,
                Some(&episode_indices_by_dataset),
            ),
            Some(Vec::new()),
            "a dataset absent from the metadata filter must match nothing"
        );
    }

    #[test]
    fn sql_string_literals_escape_single_quotes() {
        assert_eq!(escape_sql_string_literal("it's"), "it''s");
        assert_eq!(escape_sql_string_literal("plain"), "plain");
    }

    fn synthetic_candidate_row(task: &str) -> CandidateRow {
        CandidateRow {
            frame_id: "ep00000-cam-00000".to_owned(),
            episode_index: 0,
            camera: "cam".to_owned(),
            t_sec: 0.0,
            frame_index: 0,
            task: task.to_owned(),
            score: 0.5,
        }
    }

    #[test]
    fn task_contains_filter_is_case_insensitive_substring() {
        let rows = vec![
            synthetic_candidate_row("Pick the RED cube"),
            synthetic_candidate_row("wave hello"),
        ];
        let filtered = apply_task_filter(rows, Some("red CUBE"), None);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].task, "Pick the RED cube");
    }

    #[test]
    fn task_contains_filter_treats_wildcards_literally() {
        let rows = vec![synthetic_candidate_row("100% pick rate")];
        assert_eq!(apply_task_filter(rows, Some("100%"), None).len(), 1);
        let rows = vec![synthetic_candidate_row("pick")];
        assert!(apply_task_filter(rows, Some("p%k"), None).is_empty());
    }

    #[test]
    fn exact_task_filter_matches_one_complete_task_and_takes_precedence() {
        let rows = vec![
            synthetic_candidate_row("pick red cube\nplace red cube"),
            synthetic_candidate_row("pick red cube carefully"),
            synthetic_candidate_row("Pick red cube"),
        ];

        let filtered = apply_task_filter(rows, Some("carefully"), Some("pick red cube"));

        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].task, "pick red cube\nplace red cube");
    }
}

use arrow_array::RecordBatch;
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use pareto_index::{
    CameraScope, OpenedIndex, cosine_from_squared_l2_distance, ensure_episode_embeddings,
};

use crate::episode_selection::EpisodeSelection;
use crate::error::AnalyticsError;
use crate::pooled::{
    decode_vector_row, ensure_same_embedding_model, escape_sql_string_literal, require_f32_column,
    require_int64_column, require_string_column, require_vector_column,
};

/// One episode ranked by pooled-vector similarity to the query episode.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct EpisodeNeighbor {
    pub episode_index: u32,
    /// `camera` column of the matched row: the original `LeRobot` key, or
    /// `*` for all-cameras pooled rows.
    pub camera: String,
    /// Cosine similarity of the pooled vectors, in `[-1, 1]`.
    pub score: f32,
}

/// Finds the episodes most similar to `episode_index`, by cosine over pooled
/// episode vectors (materialized lazily on first use).
///
/// `camera` selects the vector space: `None` compares all-cameras pooled
/// rows; `Some(key)` compares that camera's per-camera rows (neighbors are
/// searched in the SAME camera scope as the query row). `against` searches a
/// second index instead of `index` itself; the query episode is excluded from
/// the results only when searching its own index.
///
/// # Errors
///
/// Returns [`AnalyticsError::InvalidArgument`] for `limit == 0` (and for a
/// `camera` with no pooled row on an existing episode),
/// [`AnalyticsError::ModelMismatch`] when `against` was built with a
/// different embedding model, [`AnalyticsError::EpisodeNotFound`] when the
/// query episode has no pooled vectors, and [`AnalyticsError::Internal`] on
/// storage or decoding failures.
pub async fn similar_episodes(
    index: &OpenedIndex,
    episode_index: u32,
    camera: Option<&str>,
    against: Option<&OpenedIndex>,
    limit: usize,
) -> Result<Vec<EpisodeNeighbor>, AnalyticsError> {
    similar_episodes_in_selection(
        index,
        episode_index,
        camera,
        against,
        &EpisodeSelection::All,
        limit,
    )
    .await
}

/// Finds the episodes most similar to `episode_index`, restricting eligible
/// neighbors in the target index to `target_selection`.
///
/// The query episode itself remains resolvable outside the target selection;
/// the selection applies only to returned neighbors (and is therefore also
/// usable with a different `against` index).
///
/// # Errors
///
/// Returns the same argument, model-marriage, episode lookup, storage, and
/// decoding errors as [`similar_episodes`].
pub async fn similar_episodes_in_selection(
    index: &OpenedIndex,
    episode_index: u32,
    camera: Option<&str>,
    against: Option<&OpenedIndex>,
    target_selection: &EpisodeSelection,
    limit: usize,
) -> Result<Vec<EpisodeNeighbor>, AnalyticsError> {
    if limit == 0 {
        return Err(AnalyticsError::InvalidArgument {
            detail: "limit must be at least 1".to_owned(),
        });
    }
    if let Some(target_index) = against {
        ensure_same_embedding_model(index, target_index)?;
    }

    ensure_episode_embeddings(index).await?;
    let source_table = index.episodes_table().await?;
    let camera_scope = CameraScope::from_optional_camera(camera);
    let query_vector = fetch_episode_vector(&source_table, episode_index, camera_scope).await?;

    let target_table = match against {
        Some(other_index) => {
            ensure_episode_embeddings(other_index).await?;
            other_index.episodes_table().await?
        }
        None => source_table,
    };

    if target_selection.is_empty() {
        return Ok(Vec::new());
    }

    let camera_clause = format!(
        "camera = '{}'",
        escape_sql_string_literal(camera_scope.column_value())
    );
    let mut prefilter_clauses = vec![camera_clause];
    if against.is_none() {
        // Only a same-index search can return the query episode itself.
        prefilter_clauses.push(format!("episode_index != {episode_index}"));
    }
    if let Some(selection_clause) = target_selection.lance_filter_clause() {
        prefilter_clauses.push(selection_clause);
    }
    let batches: Vec<RecordBatch> = target_table
        .query()
        .nearest_to(query_vector.as_slice())?
        .only_if(prefilter_clauses.join(" AND "))
        // `_distance` is selected EXPLICITLY: relying on lance's legacy
        // autoprojection prints a deprecation warning on stderr per query.
        .select(Select::Columns(vec![
            "episode_index".to_owned(),
            "camera".to_owned(),
            "_distance".to_owned(),
        ]))
        .limit(limit)
        .execute()
        .await?
        .try_collect()
        .await?;

    let mut neighbors: Vec<EpisodeNeighbor> = Vec::new();
    for batch in &batches {
        decode_neighbor_batch(batch, &mut neighbors)?;
    }
    // LanceDB returns rows ordered by ascending distance already; the sort is
    // a cheap guarantee of the documented descending-score contract.
    neighbors.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then(left.episode_index.cmp(&right.episode_index))
    });
    neighbors.truncate(limit);
    Ok(neighbors)
}

/// Fetches the pooled vector of one (episode, camera-scope) row.
async fn fetch_episode_vector(
    episodes_table: &lancedb::Table,
    episode_index: u32,
    camera_scope: CameraScope<'_>,
) -> Result<Vec<f32>, AnalyticsError> {
    if let Some(vector) =
        fetch_vector_for_scope(episodes_table, episode_index, camera_scope).await?
    {
        return Ok(vector);
    }
    // Only a NAMED camera can be the thing that is missing; a pooled miss just
    // means the episode has no vectors at all. The scope answers that — no
    // companion flag needed.
    if camera_scope.names_a_specific_camera() {
        // Distinguish "unknown camera" from "unknown episode" so the caller
        // gets an actionable error.
        let episode_exists =
            fetch_vector_for_scope(episodes_table, episode_index, CameraScope::AllCamerasPooled)
                .await?
                .is_some();
        if episode_exists {
            let camera_key = camera_scope.column_value();
            return Err(AnalyticsError::InvalidArgument {
                detail: format!(
                    "episode {episode_index} has no pooled vector for camera {camera_key:?}"
                ),
            });
        }
    }
    Err(AnalyticsError::EpisodeNotFound { episode_index })
}

async fn fetch_vector_for_scope(
    episodes_table: &lancedb::Table,
    episode_index: u32,
    camera_scope: CameraScope<'_>,
) -> Result<Option<Vec<f32>>, AnalyticsError> {
    let batches: Vec<RecordBatch> = episodes_table
        .query()
        .only_if(format!(
            "episode_index = {episode_index} AND camera = '{}'",
            escape_sql_string_literal(camera_scope.column_value())
        ))
        .select(Select::Columns(vec!["vector".to_owned()]))
        .limit(1)
        .execute()
        .await?
        .try_collect()
        .await?;
    for batch in &batches {
        if batch.num_rows() > 0 {
            let vectors = require_vector_column(batch, "vector")?;
            return Ok(Some(decode_vector_row(vectors, 0)?));
        }
    }
    Ok(None)
}

fn decode_neighbor_batch(
    batch: &RecordBatch,
    neighbors: &mut Vec<EpisodeNeighbor>,
) -> Result<(), AnalyticsError> {
    let episode_indices = require_int64_column(batch, "episode_index")?;
    let cameras = require_string_column(batch, "camera")?;
    let distances = require_f32_column(batch, "_distance")?;
    neighbors.reserve(batch.num_rows());
    for row in 0..batch.num_rows() {
        let raw_episode_index = episode_indices.value(row);
        let Ok(neighbor_episode_index) = u32::try_from(raw_episode_index) else {
            tracing::warn!(
                episode_index = raw_episode_index,
                "neighbor row has an episode_index outside u32 range; skipping"
            );
            continue;
        };
        neighbors.push(EpisodeNeighbor {
            episode_index: neighbor_episode_index,
            camera: cameras.value(row).to_owned(),
            score: cosine_from_squared_l2_distance(distances.value(row)),
        });
    }
    Ok(())
}

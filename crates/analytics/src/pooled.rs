//! Shared internals: loading pooled episode vectors from the `episodes`
//! table, model-marriage checks, and unit-vector math.

use arrow_array::{Array, FixedSizeListArray, Float32Array, Int64Array, RecordBatch, StringArray};
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use pareto_embed::EmbeddingProvider;
use pareto_index::{ALL_CAMERAS_POOLED_ROW, OpenedIndex, ensure_episode_embeddings, l2_normalize};

use crate::error::AnalyticsError;

/// Hard ceiling for the brute-force O(n^2) duplicate scan.
pub(crate) const MAX_PAIRWISE_SCAN_EPISODES: usize = 20_000;

/// One pooled all-cameras episode vector (unit length by the pooling
/// contract).
#[derive(Clone)]
pub(crate) struct PooledEpisodeVector {
    pub(crate) episode_index: u32,
    pub(crate) vector: Vec<f32>,
}

/// Ensures the episodes table exists (materializing it lazily when the index
/// predates episode embeddings), then loads every all-cameras (`camera = '*'`)
/// pooled row sorted by ascending episode index.
pub(crate) async fn load_pooled_episode_vectors(
    index: &OpenedIndex,
) -> Result<Vec<PooledEpisodeVector>, AnalyticsError> {
    ensure_episode_embeddings(index).await?;
    let episodes_table = index.episodes_table().await?;
    let mut batches = episodes_table
        .query()
        .only_if(format!("camera = '{ALL_CAMERAS_POOLED_ROW}'"))
        .select(Select::Columns(vec![
            "episode_index".to_owned(),
            "vector".to_owned(),
        ]))
        .execute()
        .await?;

    let mut pooled_vectors: Vec<PooledEpisodeVector> = Vec::new();
    while let Some(batch) = batches.try_next().await? {
        let episode_indices = require_int64_column(&batch, "episode_index")?;
        let vectors = require_vector_column(&batch, "vector")?;
        for row in 0..batch.num_rows() {
            let raw_episode_index = episode_indices.value(row);
            let Ok(episode_index) = u32::try_from(raw_episode_index) else {
                tracing::warn!(
                    episode_index = raw_episode_index,
                    "pooled episode row has an episode_index outside u32 range; skipping"
                );
                continue;
            };
            pooled_vectors.push(PooledEpisodeVector {
                episode_index,
                vector: decode_vector_row(vectors, row)?,
            });
        }
    }
    if pooled_vectors.is_empty() {
        return Err(AnalyticsError::EpisodeEmbeddingsUnavailable);
    }
    pooled_vectors.sort_by_key(|pooled| pooled.episode_index);
    Ok(pooled_vectors)
}

/// Refuses to mix embedding spaces across two indexes (`left`/`right` name
/// the argument order of the caller).
pub(crate) fn ensure_same_embedding_model(
    left: &OpenedIndex,
    right: &OpenedIndex,
) -> Result<(), AnalyticsError> {
    let left_model = &left.manifest().embedding_model_id;
    let right_model = &right.manifest().embedding_model_id;
    if left_model != right_model {
        return Err(AnalyticsError::ModelMismatch {
            left_model: left_model.clone(),
            right_model: right_model.clone(),
        });
    }
    let left_dimension = left.manifest().embedding_dimension;
    let right_dimension = right.manifest().embedding_dimension;
    if left_dimension != right_dimension {
        // Same model id but different dimensions means a corrupt manifest;
        // surface it as its own detail rather than a silent bad search.
        return Err(AnalyticsError::InvalidArgument {
            detail: format!(
                "indexes report the same embedding model {left_model:?} but different \
                 dimensions ({left_dimension} vs {right_dimension})"
            ),
        });
    }
    Ok(())
}

/// Refuses to mix embedding spaces between an index and a provider
/// (`left_model` is the index's manifest model, `right_model` the provider's).
pub(crate) fn ensure_provider_matches_index(
    index: &OpenedIndex,
    provider: &dyn EmbeddingProvider,
) -> Result<(), AnalyticsError> {
    let index_model = &index.manifest().embedding_model_id;
    if provider.model_id() != index_model {
        return Err(AnalyticsError::ModelMismatch {
            left_model: index_model.clone(),
            right_model: provider.model_id().to_owned(),
        });
    }
    let index_dimension = index.manifest().embedding_dimension;
    if provider.dimension() != index_dimension {
        return Err(AnalyticsError::InvalidArgument {
            detail: format!(
                "provider {:?} produces {}-dim vectors but the index expects {index_dimension}",
                provider.model_id(),
                provider.dimension()
            ),
        });
    }
    Ok(())
}

/// Refuses O(n^2) pairwise scans above [`MAX_PAIRWISE_SCAN_EPISODES`].
pub(crate) fn ensure_pairwise_scan_size(episode_count: usize) -> Result<(), AnalyticsError> {
    if episode_count > MAX_PAIRWISE_SCAN_EPISODES {
        return Err(AnalyticsError::TooManyEpisodes {
            count: episode_count,
            max: MAX_PAIRWISE_SCAN_EPISODES,
        });
    }
    Ok(())
}

/// Mean of `vectors` re-normalized to unit length (the same pooling contract
/// episode vectors use, applied one level up for dataset centroids).
pub(crate) fn renormalized_mean(vectors: &[&[f32]], dimension: usize) -> Vec<f32> {
    let mut component_sums = vec![0.0_f64; dimension];
    for vector in vectors {
        for (component_sum, component) in component_sums.iter_mut().zip(*vector) {
            *component_sum += f64::from(*component);
        }
    }
    // Rounding f64 -> f32 after summation is the intended precision.
    #[allow(clippy::cast_possible_truncation)]
    let mut mean: Vec<f32> = component_sums
        .into_iter()
        .map(|component_sum| component_sum as f32)
        .collect();
    l2_normalize(&mut mean);
    mean
}

/// Doubles single quotes, the SQL escape for string literals in `LanceDB`
/// prefilters.
pub(crate) fn escape_sql_string_literal(raw_text: &str) -> String {
    raw_text.replace('\'', "''")
}

pub(crate) fn require_string_column<'batch>(
    batch: &'batch RecordBatch,
    column_name: &str,
) -> Result<&'batch StringArray, AnalyticsError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| {
            AnalyticsError::internal(anyhow::anyhow!(
                "column {column_name:?} missing or not utf8"
            ))
        })
}

pub(crate) fn require_int64_column<'batch>(
    batch: &'batch RecordBatch,
    column_name: &str,
) -> Result<&'batch Int64Array, AnalyticsError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
        .ok_or_else(|| {
            AnalyticsError::internal(anyhow::anyhow!(
                "column {column_name:?} missing or not int64"
            ))
        })
}

pub(crate) fn require_f32_column<'batch>(
    batch: &'batch RecordBatch,
    column_name: &str,
) -> Result<&'batch Float32Array, AnalyticsError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<Float32Array>())
        .ok_or_else(|| {
            AnalyticsError::internal(anyhow::anyhow!(
                "column {column_name:?} missing or not float32"
            ))
        })
}

pub(crate) fn require_vector_column<'batch>(
    batch: &'batch RecordBatch,
    column_name: &str,
) -> Result<&'batch FixedSizeListArray, AnalyticsError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<FixedSizeListArray>())
        .ok_or_else(|| {
            AnalyticsError::internal(anyhow::anyhow!(
                "column {column_name:?} missing or not a fixed-size list"
            ))
        })
}

/// Decodes one row of a `FixedSizeList<Float32, dim>` vector column.
pub(crate) fn decode_vector_row(
    vectors: &FixedSizeListArray,
    row: usize,
) -> Result<Vec<f32>, AnalyticsError> {
    if vectors.is_null(row) {
        return Err(AnalyticsError::internal(anyhow::anyhow!(
            "vector at row {row} is null"
        )));
    }
    let vector_values = vectors.value(row);
    let vector = vector_values
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| AnalyticsError::internal(anyhow::anyhow!("vector items are not float32")))?;
    Ok(vector.values().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renormalized_mean_pools_onto_the_unit_sphere() {
        let mean = renormalized_mean(&[&[1.0, 0.0], &[0.0, 1.0]], 2);
        let expected_component = 1.0_f32 / 2.0_f32.sqrt();
        assert!((mean[0] - expected_component).abs() < 1e-6);
        assert!((mean[1] - expected_component).abs() < 1e-6);
    }

    #[test]
    fn pairwise_scan_guard_refuses_only_above_the_maximum() {
        assert!(ensure_pairwise_scan_size(MAX_PAIRWISE_SCAN_EPISODES).is_ok());
        let rejection = ensure_pairwise_scan_size(MAX_PAIRWISE_SCAN_EPISODES + 1)
            .expect_err("must refuse above the guard");
        assert!(matches!(
            rejection,
            AnalyticsError::TooManyEpisodes {
                count,
                max: MAX_PAIRWISE_SCAN_EPISODES,
            } if count == MAX_PAIRWISE_SCAN_EPISODES + 1
        ));
    }

    #[test]
    fn sql_string_literals_escape_single_quotes() {
        assert_eq!(escape_sql_string_literal("it's"), "it''s");
        assert_eq!(escape_sql_string_literal("plain"), "plain");
    }
}

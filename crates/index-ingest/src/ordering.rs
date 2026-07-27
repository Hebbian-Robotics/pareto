//! Episode-ordering curation sidecar: ranks each dataset's episodes by a
//! "representativeness" proxy so the serve path can offer a "most representative
//! first" homescreen ordering (and a curator's drill-in order) alongside the
//! default browse order.
//!
//! # What it computes
//!
//! Every non-empty build asks the configured Python GPU service to run the
//! canonical PCA + HDBSCAN pipeline, validates the response against the build,
//! and writes the ordering before the build can become complete. The Rust
//! process remains the only sidecar writer.

use std::collections::HashMap;

use futures::TryStreamExt as _;
use lancedb::query::{ExecutableQuery as _, QueryBase as _, Select};
use serde::{Deserialize, Serialize};

use crate::EPISODES_TABLE;
use crate::cluster_service::request_clustered_episode_ordering;
use crate::episodes::ALL_CAMERAS_POOLED_ROW;
use crate::error::IndexError;
use crate::opened::OpenedIndex;
use crate::paths;

/// Number of nearest neighbors averaged for the kNN-density score. Matches the
/// cross-check baseline the pipeline design settled on (32 neighbors + self).
pub const ORDERING_K_NEIGHBORS: usize = 32;

/// Base URL of the Python service that exposes `POST /cluster`.
pub const PARETO_CLUSTER_URL_ENV_VAR: &str = "PARETO_CLUSTER_URL";

/// How the ordering sidecar was computed. The serve path treats every method
/// the same (it reads `order_index`); the tag is provenance and tells consumers
/// whether the cluster fields are meaningful.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrderingMethod {
    /// HDBSCAN clustering + midpoint ranking (populates the cluster fields).
    /// A task whose clustering is degenerate joins the noise (`-1`) bucket
    /// whole, ranked by distance to its own task centroid — clustering is a
    /// REQUIRED product feature and publication never proceeds without it.
    HdbscanV1,
}

/// One episode's place in the representativeness ordering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeOrder {
    /// The episode this entry ranks.
    pub episode_index: i64,
    /// 0-based rank; 0 = most representative. The serve path orders by this.
    pub order_index: u32,
    /// Mean cosine distance to the episode's `k` nearest neighbors (the score
    /// `order_index` sorts by; lower = denser = more representative).
    pub mean_knn_distance: f32,
    /// HDBSCAN cluster label (`-1` = noise).
    #[serde(default)]
    pub cluster_id: Option<i32>,
    /// Cosine distance to the episode's cluster midpoint.
    #[serde(default)]
    pub dist_to_midpoint: Option<f32>,
}

/// The per-dataset ordering sidecar (`curation/ordering.json`), one object per
/// index, with `episodes` PRE-SORTED by `order_index`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrderingSidecar {
    /// How the ordering was computed.
    pub method: OrderingMethod,
    /// Neighbors averaged per episode for the density score.
    pub k_neighbors: u32,
    /// Number of episodes ranked (equals `episodes.len()`).
    pub episode_count: u32,
    /// HDBSCAN cluster-size histogram.
    #[serde(default)]
    pub cluster_histogram: Option<Vec<u32>>,
    /// Fraction of episodes labeled noise by HDBSCAN.
    #[serde(default)]
    pub noise_fraction: Option<f32>,
    /// Every episode, ordered most-representative first.
    pub episodes: Vec<EpisodeOrder>,
}

/// Outcome of [`build_episode_ordering`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderingStatus {
    /// The sidecar was (re)computed and written for `episodes` episodes.
    Written { episodes: u32 },
    /// The complete build contains no episodes; an empty sidecar was written.
    WrittenEmpty,
}

/// Computes and writes the representativeness ordering sidecar over an existing
/// index's pooled episode vectors. Non-empty builds require the configured
/// clustering service to return a validated HDBSCAN result.
///
/// # Errors
///
/// Returns [`IndexError::Lance`] when the episodes table cannot be read and
/// [`IndexError::Storage`] when the sidecar cannot be written.
pub async fn build_episode_ordering(index: &OpenedIndex) -> Result<OrderingStatus, IndexError> {
    let episode_vectors = load_pooled_episode_vectors(index).await?;
    let sidecar = if episode_vectors.is_empty() {
        OrderingSidecar {
            method: OrderingMethod::HdbscanV1,
            k_neighbors: 0,
            episode_count: 0,
            cluster_histogram: Some(Vec::new()),
            noise_fraction: Some(0.0),
            episodes: Vec::new(),
        }
    } else {
        let service_base_url = configured_cluster_service_base_url()?;
        let expected_episode_indices = episode_vectors
            .iter()
            .map(|(episode_index, _vector)| *episode_index)
            .collect::<Vec<_>>();
        // Scope clustering within tasks for multi-task datasets; a single-task
        // (or task-less) dataset sends an empty map and clusters as a whole.
        let task_by_episode = task_labels_by_episode(index);
        request_clustered_episode_ordering(
            &service_base_url,
            &index.storage().describe(),
            &expected_episode_indices,
            &task_by_episode,
        )
        .await
        .map_err(|cluster_service_error| IndexError::Clustering {
            // Alternate format so the anyhow context chain (transport/API/
            // validation detail) survives into the Clustering detail string.
            detail: format!("required episode clustering failed: {cluster_service_error:#}"),
        })?
    };
    let episode_count = sidecar.episode_count;

    index
        .storage()
        .put_json(paths::EPISODE_ORDERING_FILE_NAME, &sidecar)
        .await?;
    Ok(if episode_count == 0 {
        OrderingStatus::WrittenEmpty
    } else {
        OrderingStatus::Written {
            episodes: episode_count,
        }
    })
}

fn configured_cluster_service_base_url() -> Result<String, IndexError> {
    std::env::var(PARETO_CLUSTER_URL_ENV_VAR)
        .ok()
        .map(|configured_url| configured_url.trim().to_owned())
        .filter(|configured_url| !configured_url.is_empty())
        .ok_or_else(|| IndexError::InvalidConfig {
            detail: format!(
                "{PARETO_CLUSTER_URL_ENV_VAR} is required to cluster episodes before publication"
            ),
        })
}

/// Builds the per-episode task-group key map from the loaded metadata so the
/// cluster service can scope clustering within tasks. Returns an EMPTY map when
/// the dataset has at most one distinct task (or has no metadata): such
/// datasets cluster as a whole, exactly as before, and pay no request payload.
fn task_labels_by_episode(index: &OpenedIndex) -> HashMap<i64, String> {
    let Some(sidecar) = index.episode_metadata_snapshot() else {
        return HashMap::new();
    };
    let task_by_episode: HashMap<i64, String> = sidecar
        .episodes
        .iter()
        .map(|episode| {
            (
                i64::from(episode.episode_index),
                task_group_key(&episode.tasks),
            )
        })
        .collect();
    let distinct_task_count = task_by_episode
        .values()
        .collect::<std::collections::HashSet<_>>()
        .len();
    if distinct_task_count <= 1 {
        return HashMap::new();
    }
    task_by_episode
}

/// Deterministic grouping key for an episode's task set: empty for an untasked
/// episode, the single task for the common case, and a stable joined form for a
/// rare multi-task episode — so identical task sets group together and no
/// cluster ever mixes tasks.
fn task_group_key(tasks: &[String]) -> String {
    if tasks.is_empty() {
        return String::new();
    }
    let mut sorted_tasks: Vec<&str> = tasks.iter().map(String::as_str).collect();
    sorted_tasks.sort_unstable();
    sorted_tasks.dedup();
    sorted_tasks.join("\u{1f}")
}

/// Reads the ordering sidecar required by a complete published build.
///
/// # Errors
///
/// Returns [`IndexError::Storage`] when the sidecar cannot be read and
/// [`IndexError::Json`] when it cannot be parsed.
pub async fn read_episode_ordering(index: &OpenedIndex) -> Result<OrderingSidecar, IndexError> {
    index
        .storage()
        .get_json(paths::EPISODE_ORDERING_FILE_NAME)
        .await
        .map_err(IndexError::from)?
        .ok_or_else(|| IndexError::MissingRequiredArtifact {
            root: index.storage().describe(),
            artifact: paths::EPISODE_ORDERING_FILE_NAME.to_owned(),
        })
}

/// Loads the pooled per-episode vectors (the episodes table's `camera == "*"`
/// rows). Returns empty when the episodes table does not exist yet. Vectors are
/// already L2-normalized by the pooling contract, so dot products are cosine
/// similarities.
async fn load_pooled_episode_vectors(
    index: &OpenedIndex,
) -> Result<Vec<(i64, Vec<f32>)>, IndexError> {
    let connection = index.connection();
    let table_names = connection.table_names().execute().await?;
    if !table_names.iter().any(|name| name == EPISODES_TABLE) {
        return Ok(Vec::new());
    }

    let episodes_table = connection.open_table(EPISODES_TABLE).execute().await?;
    let mut batches = episodes_table
        .query()
        .only_if(format!("camera = '{ALL_CAMERAS_POOLED_ROW}'"))
        .select(Select::Columns(vec![
            "episode_index".to_owned(),
            "vector".to_owned(),
        ]))
        .execute()
        .await?;

    let embedding_dimension = index.manifest().embedding_dimension;
    let mut episode_vectors: Vec<(i64, Vec<f32>)> = Vec::new();
    while let Some(batch) = batches.try_next().await? {
        let episode_indices = crate::episodes::require_int64_column(&batch, "episode_index")?;
        let vectors = crate::episodes::require_vector_column(&batch, "vector")?;
        for row in 0..batch.num_rows() {
            if arrow_array::Array::is_null(vectors, row) {
                tracing::warn!(
                    row,
                    "pooled episode row has a null vector; skipping it in ordering"
                );
                continue;
            }
            let vector_values = vectors.value(row);
            let Some(vector) = vector_values
                .as_any()
                .downcast_ref::<arrow_array::Float32Array>()
            else {
                return Err(IndexError::Arrow(
                    arrow_schema::ArrowError::InvalidArgumentError(
                        "episode vector items are not float32".to_owned(),
                    ),
                ));
            };
            if vector.len() != embedding_dimension {
                return Err(IndexError::Arrow(
                    arrow_schema::ArrowError::InvalidArgumentError(format!(
                        "episode vector has {} components, expected {embedding_dimension}",
                        vector.len()
                    )),
                ));
            }
            episode_vectors.push((episode_indices.value(row), vector.values().to_vec()));
        }
    }
    Ok(episode_vectors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidecar_round_trips_through_json() {
        let sidecar = OrderingSidecar {
            method: OrderingMethod::HdbscanV1,
            k_neighbors: 32,
            episode_count: 1,
            cluster_histogram: Some(vec![1]),
            noise_fraction: Some(0.0),
            episodes: vec![EpisodeOrder {
                episode_index: 3,
                order_index: 0,
                mean_knn_distance: 0.25,
                cluster_id: Some(0),
                dist_to_midpoint: Some(0.25),
            }],
        };
        let bytes = serde_json::to_vec(&sidecar).unwrap();
        let parsed: OrderingSidecar = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(parsed, sidecar);
        // The method serializes to snake_case for a stable on-disk contract.
        let text = String::from_utf8(bytes).unwrap();
        assert!(text.contains("hdbscan_v1"));
    }
}

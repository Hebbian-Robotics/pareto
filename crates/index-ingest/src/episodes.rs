//! Episode-level pooled embeddings: the `episodes` `LanceDB` table.
//!
//! # Pooling contract
//!
//! Every row's vector is the MEAN of that episode's L2-normalized frame
//! vectors (per camera, or across all cameras for the `"*"` row),
//! RE-normalized to unit length afterwards. Mean-of-normalized + renormalize
//! keeps every stored vector on the unit sphere, so the crate-level
//! `cosine = 1 - d^2 / 2` distance conversion stays valid for episode
//! vectors exactly as it is for frame vectors.
//!
//! # Validation
//!
//! [`ensure_episode_embeddings`] validates the table already written by the
//! immutable build. Table presence is the single source of truth for
//! whether the embeddings exist — the manifest carries no duplicate flag —
//! and COMPLETENESS is verified against the manifest: a table is complete iff
//! its all-cameras pooled (`camera == "*"`) row count equals the manifest's
//! `total_episodes`. An existing table with any other count is reported as a
//! typed inconsistency and NEVER modified by this serving-safe path. Only an
//! a missing table is an invalid complete build and is never repaired by a
//! serving request.
//!
//! # Concurrency
//!
//! Validation is serialized and memoized in-process through a mutex-protected
//! cache on [`OpenedIndex`].

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::types::Float32Type;
use arrow_array::{Array, FixedSizeListArray, Float32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};

use crate::EPISODES_TABLE;
use crate::error::IndexError;
use crate::opened::{CachedEpisodeEmbeddingsState, OpenedIndex};
use crate::paths;

/// Rows per `RecordBatch` handed to the single `create_table` call (mirrors
/// the frames-table append chunking size).
const ROWS_PER_RECORD_BATCH: usize = 256;

/// Value of the `camera` column for the all-cameras pooled row. Reserved:
/// `*` can never be a `LeRobot` video key.
pub const ALL_CAMERAS_POOLED_ROW: &str = "*";

/// Which vector space an episode-level query compares in.
///
/// The episodes table stores one row per camera PLUS one all-cameras pooled
/// row keyed by [`ALL_CAMERAS_POOLED_ROW`]. Callers used to pass that space as
/// an `Option<&str>` where `None` and `Some("*")` meant the same thing and a
/// separate `bool` recorded which one the user had actually asked for. This
/// type collapses all three into one value: the sentinel is spelled once, the
/// two spellings of "pooled" normalize to one variant in
/// [`CameraScope::from_optional_camera`], and "did the user name a camera" is
/// the variant itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraScope<'camera> {
    /// The all-cameras pooled row.
    AllCamerasPooled,
    /// One camera's own row, named by its `LeRobot` video key.
    SingleCamera(&'camera str),
}

impl<'camera> CameraScope<'camera> {
    /// Interprets an optional camera key from an API or CLI boundary. An
    /// absent camera and an explicit `*` both mean the pooled row.
    #[must_use]
    pub fn from_optional_camera(camera: Option<&'camera str>) -> Self {
        match camera {
            None | Some(ALL_CAMERAS_POOLED_ROW) => Self::AllCamerasPooled,
            Some(camera_key) => Self::SingleCamera(camera_key),
        }
    }

    /// The `camera` column value identifying this scope's rows.
    #[must_use]
    pub const fn column_value(&self) -> &'camera str {
        match self {
            Self::AllCamerasPooled => ALL_CAMERAS_POOLED_ROW,
            Self::SingleCamera(camera_key) => camera_key,
        }
    }

    /// Whether the caller named a specific camera, as opposed to accepting the
    /// pooled default. Only a named camera can be "unknown" for an episode
    /// that otherwise exists.
    #[must_use]
    pub const fn names_a_specific_camera(&self) -> bool {
        matches!(self, Self::SingleCamera(_))
    }
}

/// Outcome of [`ensure_episode_embeddings`]. Both variants are successes the
/// caller can branch on; `rows` is the row count of the episodes table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum EpisodeEmbeddingsStatus {
    /// The table already existed and passed the completeness check; nothing
    /// was (re)built.
    AlreadyMaterialized { rows: u64 },
}

/// Makes sure `<index_dir>/episodes.lance` exists and is COMPLETE. Completeness invariant: the
/// table's all-cameras pooled (`camera == "*"`) row count equals the manifest's
/// `total_episodes`. An existing table that disagrees is returned as
/// [`IndexError::EpisodesTableInconsistent`] without being dropped, rewritten,
/// or otherwise repaired by the caller's read path.
///
/// Concurrent callers sharing `index` reuse a mutex-protected validation cache,
/// including a cached typed inconsistency.
///
/// Row layout and the pooling contract are documented on
/// [`crate::EPISODES_TABLE`] and the module docs.
///
/// # Errors
///
/// Returns [`IndexError::EpisodesTableInconsistent`] when an existing complete-
/// manifest table has the wrong pooled-row count, [`IndexError::Lance`] when
/// scanning the frames table or writing the absent episodes table fails,
/// [`IndexError::Arrow`] when a frames batch is missing an expected column, and
/// [`IndexError::Storage`] when the absent-table lock marker cannot be written.
pub async fn ensure_episode_embeddings(
    index: &OpenedIndex,
) -> Result<EpisodeEmbeddingsStatus, IndexError> {
    let mut cached_state = index.episode_embeddings_cache().lock().await;
    if let Some(cached_state) = *cached_state {
        return cached_episode_embeddings_result(index, cached_state);
    }

    let materialization_result = materialize_or_confirm_episodes_table(index).await;
    match &materialization_result {
        Ok(EpisodeEmbeddingsStatus::AlreadyMaterialized { rows }) => {
            *cached_state = Some(CachedEpisodeEmbeddingsState::Available { rows: *rows });
        }
        Err(IndexError::EpisodesTableInconsistent {
            expected_pooled_rows,
            actual_pooled_rows,
            ..
        }) => {
            *cached_state = Some(CachedEpisodeEmbeddingsState::Inconsistent {
                expected_pooled_rows: *expected_pooled_rows,
                actual_pooled_rows: *actual_pooled_rows,
            });
        }
        Err(_) => {
            // Storage, Lance, and Arrow failures may be transient. Leaving the
            // cache empty lets a later request retry without reopening the index.
        }
    }
    materialization_result
}

fn cached_episode_embeddings_result(
    index: &OpenedIndex,
    cached_state: CachedEpisodeEmbeddingsState,
) -> Result<EpisodeEmbeddingsStatus, IndexError> {
    match cached_state {
        CachedEpisodeEmbeddingsState::Available { rows } => {
            Ok(EpisodeEmbeddingsStatus::AlreadyMaterialized { rows })
        }
        CachedEpisodeEmbeddingsState::Inconsistent {
            expected_pooled_rows,
            actual_pooled_rows,
        } => Err(episodes_table_inconsistent_error(
            index,
            expected_pooled_rows,
            actual_pooled_rows,
        )),
    }
}

/// The check-and-materialize section, run while the in-process mutex is held.
async fn materialize_or_confirm_episodes_table(
    index: &OpenedIndex,
) -> Result<EpisodeEmbeddingsStatus, IndexError> {
    match inspect_episode_embeddings_table(index).await? {
        EpisodeEmbeddingsTableInspection::Available { rows } => {
            Ok(EpisodeEmbeddingsStatus::AlreadyMaterialized { rows })
        }
        EpisodeEmbeddingsTableInspection::Inconsistent {
            expected_pooled_rows,
            actual_pooled_rows,
        } => Err(episodes_table_inconsistent_error(
            index,
            expected_pooled_rows,
            actual_pooled_rows,
        )),
        EpisodeEmbeddingsTableInspection::Absent if !index.manifest().is_complete() => {
            Err(IndexError::InvalidConfig {
                detail: "this dataset is still indexing and its first checkpoint has not \
                         published episode embeddings yet; retry shortly"
                    .to_owned(),
            })
        }
        EpisodeEmbeddingsTableInspection::Absent => Err(IndexError::EpisodesNotMaterialized {
            root: index.storage().describe(),
        }),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EpisodeEmbeddingsTableInspection {
    Absent,
    Available {
        rows: u64,
    },
    Inconsistent {
        expected_pooled_rows: u64,
        actual_pooled_rows: u64,
    },
}

/// Inspects table presence and, for a complete manifest, its pooled-row
/// invariant. This function is deliberately read-only: a disagreement is data
/// for a typed error, never permission to mutate the table.
async fn inspect_episode_embeddings_table(
    index: &OpenedIndex,
) -> Result<EpisodeEmbeddingsTableInspection, IndexError> {
    let connection = index.connection();
    let table_names = connection.table_names().execute().await?;
    if !table_names.iter().any(|name| name == EPISODES_TABLE) {
        return Ok(EpisodeEmbeddingsTableInspection::Absent);
    }
    let episodes_table = connection.open_table(EPISODES_TABLE).execute().await?;
    // A checkpoint-publishing build owns a partial index's episodes table and
    // may have appended rows beyond its last published manifest. Readers trust
    // its atomic Lance commits and must never compare/drop against the moving
    // checkpoint count.
    if !index.manifest().is_complete() {
        let rows = episodes_table.count_rows(None).await?;
        return Ok(EpisodeEmbeddingsTableInspection::Available {
            rows: u64::try_from(rows).unwrap_or(u64::MAX),
        });
    }

    let actual_pooled_rows = episodes_table
        .count_rows(Some(format!("camera = '{ALL_CAMERAS_POOLED_ROW}'")))
        .await?;
    let actual_pooled_rows = u64::try_from(actual_pooled_rows).unwrap_or(u64::MAX);
    let expected_pooled_rows = u64::from(index.manifest().total_episodes);
    if actual_pooled_rows != expected_pooled_rows {
        return Ok(EpisodeEmbeddingsTableInspection::Inconsistent {
            expected_pooled_rows,
            actual_pooled_rows,
        });
    }

    let rows = episodes_table.count_rows(None).await?;
    Ok(EpisodeEmbeddingsTableInspection::Available {
        rows: u64::try_from(rows).unwrap_or(u64::MAX),
    })
}

fn episodes_table_inconsistent_error(
    index: &OpenedIndex,
    expected_pooled_rows: u64,
    actual_pooled_rows: u64,
) -> IndexError {
    IndexError::EpisodesTableInconsistent {
        root: index.storage().describe(),
        expected_pooled_rows,
        actual_pooled_rows,
    }
}

/// Sum-of-frame-vectors accumulator for one (episode, camera-or-`"*"`) group.
struct PooledVectorAccumulator {
    /// Component sums in f64 so pooling thousands of f32 frames stays stable.
    component_sums: Vec<f64>,
    frame_count: u64,
}

impl PooledVectorAccumulator {
    fn new(dimension: usize) -> Self {
        Self {
            component_sums: vec![0.0; dimension],
            frame_count: 0,
        }
    }

    fn accumulate(&mut self, frame_vector: &Float32Array) {
        for (component_sum, component) in self.component_sums.iter_mut().zip(frame_vector.values())
        {
            *component_sum += f64::from(*component);
        }
        self.frame_count += 1;
    }

    /// Mean of the accumulated L2-normalized frame vectors, RE-normalized to
    /// unit length (the pooling contract).
    fn pooled_unit_vector(&self) -> Vec<f32> {
        // Dividing by frame_count and renormalizing are both scalings, so the
        // renormalized mean can be computed directly from the sums.
        let sum_of_squares: f64 = self
            .component_sums
            .iter()
            .map(|component| component.powi(2))
            .sum();
        let l2_norm = sum_of_squares.sqrt();
        self.component_sums
            .iter()
            .map(|component| {
                // Rounding f64 -> f32 after division is the intended precision.
                #[allow(clippy::cast_possible_truncation)]
                if l2_norm > f64::EPSILON {
                    (component / l2_norm) as f32
                } else {
                    // A zero mean (perfect cancellation) stays zero, mirroring
                    // the frame-level l2_normalize contract.
                    *component as f32
                }
            })
            .collect()
    }
}

/// Scans the frames table (streamed in batches), pools frame vectors by
/// (episode, camera) plus one all-cameras `"*"` group per episode, and
/// creates the episodes table in ONE `create_table` call — a single lance
/// commit, so an interrupted materialization leaves either the complete table
/// or none at all, never a partial one. Returns the number of rows written.
///
/// This is the SINGLE materialization path: `build_index` calls it at the end
/// of a fresh build and [`ensure_episode_embeddings`] calls it for backfills.
pub(crate) async fn materialize_episodes_table(
    connection: &lancedb::Connection,
    frames_table: &lancedb::Table,
    embedding_dimension: usize,
) -> Result<u64, IndexError> {
    let dimension_i32 =
        i32::try_from(embedding_dimension).map_err(|_| IndexError::InvalidConfig {
            detail: format!("embedding dimension {embedding_dimension} exceeds i32 range"),
        })?;

    let mut accumulators: BTreeMap<(i64, String), PooledVectorAccumulator> = BTreeMap::new();
    let mut frame_batches = frames_table
        .query()
        .select(Select::Columns(vec![
            "episode_index".to_owned(),
            "camera".to_owned(),
            "vector".to_owned(),
        ]))
        .execute()
        .await?;
    while let Some(batch) = frame_batches.try_next().await? {
        accumulate_frame_batch(&batch, embedding_dimension, &mut accumulators)?;
    }

    let schema = episodes_table_schema(dimension_i32);
    let mut record_batches: Vec<RecordBatch> = Vec::new();
    let mut rows_written: u64 = 0;
    let mut pending_rows: Vec<EpisodeVectorRow> = Vec::new();
    for ((episode_index, camera), accumulator) in &accumulators {
        pending_rows.push(EpisodeVectorRow {
            key: episode_vector_key(*episode_index, camera),
            episode_index: *episode_index,
            camera: camera.clone(),
            frame_count: i64::try_from(accumulator.frame_count).unwrap_or(i64::MAX),
            vector: accumulator.pooled_unit_vector(),
        });
        if pending_rows.len() >= ROWS_PER_RECORD_BATCH {
            rows_written += drain_pending_rows_into_record_batch(
                &schema,
                dimension_i32,
                &mut pending_rows,
                &mut record_batches,
            )?;
        }
    }
    rows_written += drain_pending_rows_into_record_batch(
        &schema,
        dimension_i32,
        &mut pending_rows,
        &mut record_batches,
    )?;

    // Overwrite so a resumed finalize/build (a prior attempt materialized this
    // table then died) re-pools cleanly instead of failing with "Table
    // 'episodes' already exists". The episodes table is fully re-derived from
    // the frames table on every call, so overwriting never loses durable work.
    if record_batches.is_empty() {
        // An empty frames table still yields a well-formed (empty) episodes
        // table; an empty Vec<RecordBatch> cannot carry the schema on its own.
        connection
            .create_empty_table(EPISODES_TABLE, schema)
            .mode(lancedb::database::CreateTableMode::Overwrite)
            .execute()
            .await?;
    } else {
        connection
            .create_table(EPISODES_TABLE, record_batches)
            .mode(lancedb::database::CreateTableMode::Overwrite)
            .execute()
            .await?;
    }
    Ok(rows_written)
}

/// Decodes one frames batch and folds every row into the per-(episode,
/// camera) and per-episode `"*"` accumulators.
fn accumulate_frame_batch(
    batch: &RecordBatch,
    embedding_dimension: usize,
    accumulators: &mut BTreeMap<(i64, String), PooledVectorAccumulator>,
) -> Result<(), IndexError> {
    let episode_indices = require_int64_column(batch, "episode_index")?;
    let cameras = require_string_column(batch, "camera")?;
    let vectors = require_vector_column(batch, "vector")?;

    for row in 0..batch.num_rows() {
        if vectors.is_null(row) {
            tracing::warn!(row, "frame row has a null vector; skipping it in pooling");
            continue;
        }
        let frame_vector_values = vectors.value(row);
        let Some(frame_vector) = frame_vector_values.as_any().downcast_ref::<Float32Array>() else {
            return Err(vector_decode_error("vector items are not float32"));
        };
        if frame_vector.len() != embedding_dimension {
            return Err(vector_decode_error(&format!(
                "frame vector has {} components, expected {embedding_dimension}",
                frame_vector.len()
            )));
        }
        let episode_index = episode_indices.value(row);
        let camera = cameras.value(row);
        for group_camera in [camera, ALL_CAMERAS_POOLED_ROW] {
            accumulators
                .entry((episode_index, group_camera.to_owned()))
                .or_insert_with(|| PooledVectorAccumulator::new(embedding_dimension))
                .accumulate(frame_vector);
        }
    }
    Ok(())
}

/// One row of the episodes table.
struct EpisodeVectorRow {
    key: String,
    episode_index: i64,
    camera: String,
    frame_count: i64,
    vector: Vec<f32>,
}

/// `ep{episode_index:05}-{camera_sanitized}`, or `ep{episode_index:05}-all`
/// for the all-cameras pooled (`camera == "*"`) row.
fn episode_vector_key(episode_index: i64, camera: &str) -> String {
    if camera == ALL_CAMERAS_POOLED_ROW {
        format!("ep{episode_index:05}-all")
    } else {
        let camera_sanitized = paths::sanitize_camera_key(camera);
        format!("ep{episode_index:05}-{camera_sanitized}")
    }
}

/// Converts the pending rows into one `RecordBatch` appended to
/// `record_batches` (a plain buffer — nothing touches storage until the
/// single `create_table` call). Returns the number of rows drained.
fn drain_pending_rows_into_record_batch(
    schema: &Arc<Schema>,
    embedding_dimension: i32,
    pending_rows: &mut Vec<EpisodeVectorRow>,
    record_batches: &mut Vec<RecordBatch>,
) -> Result<u64, IndexError> {
    if pending_rows.is_empty() {
        return Ok(0);
    }
    let rows = std::mem::take(pending_rows);
    let row_count = u64::try_from(rows.len()).unwrap_or(u64::MAX);
    record_batches.push(episode_rows_to_record_batch(
        schema,
        embedding_dimension,
        rows,
    )?);
    Ok(row_count)
}

/// The exact episodes table schema (documented on [`crate::EPISODES_TABLE`]).
fn episodes_table_schema(embedding_dimension: i32) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("key", DataType::Utf8, false),
        Field::new("episode_index", DataType::Int64, false),
        Field::new("camera", DataType::Utf8, false),
        Field::new("frame_count", DataType::Int64, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                embedding_dimension,
            ),
            true,
        ),
    ]))
}

fn episode_rows_to_record_batch(
    schema: &Arc<Schema>,
    embedding_dimension: i32,
    rows: Vec<EpisodeVectorRow>,
) -> Result<RecordBatch, IndexError> {
    let row_count = rows.len();
    let mut keys = Vec::with_capacity(row_count);
    let mut episode_indices = Vec::with_capacity(row_count);
    let mut cameras = Vec::with_capacity(row_count);
    let mut frame_counts = Vec::with_capacity(row_count);
    let mut vectors: Vec<Option<Vec<Option<f32>>>> = Vec::with_capacity(row_count);
    for row in rows {
        keys.push(row.key);
        episode_indices.push(row.episode_index);
        cameras.push(row.camera);
        frame_counts.push(row.frame_count);
        vectors.push(Some(row.vector.into_iter().map(Some).collect()));
    }
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(keys)),
            Arc::new(Int64Array::from(episode_indices)),
            Arc::new(StringArray::from(cameras)),
            Arc::new(Int64Array::from(frame_counts)),
            Arc::new(
                FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                    vectors,
                    embedding_dimension,
                ),
            ),
        ],
    )
    .map_err(IndexError::from)
}

fn require_string_column<'batch>(
    batch: &'batch RecordBatch,
    column_name: &str,
) -> Result<&'batch StringArray, IndexError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| vector_decode_error(&format!("column {column_name:?} missing or not utf8")))
}

/// Returns a named `Int64` column from a record batch.
///
/// # Errors
///
/// Returns [`IndexError::Arrow`] when the column is absent or has another type.
pub fn require_int64_column<'batch>(
    batch: &'batch RecordBatch,
    column_name: &str,
) -> Result<&'batch Int64Array, IndexError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
        .ok_or_else(|| vector_decode_error(&format!("column {column_name:?} missing or not int64")))
}

/// Returns a named fixed-size-list vector column from a record batch.
///
/// # Errors
///
/// Returns [`IndexError::Arrow`] when the column is absent or has another type.
pub fn require_vector_column<'batch>(
    batch: &'batch RecordBatch,
    column_name: &str,
) -> Result<&'batch FixedSizeListArray, IndexError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<FixedSizeListArray>())
        .ok_or_else(|| {
            vector_decode_error(&format!(
                "column {column_name:?} missing or not a fixed-size list"
            ))
        })
}

fn vector_decode_error(detail: &str) -> IndexError {
    IndexError::Arrow(ArrowError::InvalidArgumentError(detail.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooled_unit_vector_renormalizes_the_mean_of_frame_vectors() {
        let mut accumulator = PooledVectorAccumulator::new(2);
        accumulator.accumulate(&Float32Array::from(vec![1.0_f32, 0.0]));
        accumulator.accumulate(&Float32Array::from(vec![0.0_f32, 1.0]));
        let pooled = accumulator.pooled_unit_vector();
        // Mean is (0.5, 0.5); renormalized it must be (1/sqrt(2), 1/sqrt(2)).
        let expected_component = 1.0_f32 / 2.0_f32.sqrt();
        assert!((pooled[0] - expected_component).abs() < 1e-6);
        assert!((pooled[1] - expected_component).abs() < 1e-6);
        let norm: f32 = pooled.iter().map(|component| component * component).sum();
        assert!((norm - 1.0).abs() < 1e-6, "pooled vector must be unit norm");
        assert_eq!(accumulator.frame_count, 2);
    }

    #[test]
    fn pooled_unit_vector_leaves_a_perfectly_cancelled_mean_at_zero() {
        let mut accumulator = PooledVectorAccumulator::new(2);
        accumulator.accumulate(&Float32Array::from(vec![1.0_f32, 0.0]));
        accumulator.accumulate(&Float32Array::from(vec![-1.0_f32, 0.0]));
        let pooled = accumulator.pooled_unit_vector();
        assert!(pooled.iter().all(|component| component.abs() < 1e-9));
    }

    #[test]
    fn episode_vector_keys_follow_the_documented_format() {
        assert_eq!(
            episode_vector_key(7, "observation.images.up"),
            "ep00007-observation-images-up"
        );
        assert_eq!(episode_vector_key(7, ALL_CAMERAS_POOLED_ROW), "ep00007-all");
        assert_eq!(episode_vector_key(12345, "*"), "ep12345-all");
    }

    #[test]
    fn episodes_table_schema_has_the_documented_columns_in_order() {
        let schema = episodes_table_schema(1408);
        let column_names: Vec<&str> = schema
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect();
        assert_eq!(
            column_names,
            ["key", "episode_index", "camera", "frame_count", "vector"]
        );
        assert_eq!(
            schema.field(4).data_type(),
            &DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 1408)
        );
    }

    #[test]
    fn episode_rows_convert_to_a_record_batch() {
        let schema = episodes_table_schema(4);
        let rows = vec![EpisodeVectorRow {
            key: "ep00000-all".to_owned(),
            episode_index: 0,
            camera: "*".to_owned(),
            frame_count: 10,
            vector: vec![0.5, 0.5, 0.5, 0.5],
        }];
        let batch = episode_rows_to_record_batch(&schema, 4, rows).unwrap();
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch.num_columns(), 5);
    }
}

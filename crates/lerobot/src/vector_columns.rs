//! The single canonical reader for an episode's per-frame vector columns
//! (`observation.state`, `action`, …) out of the dataset's data parquet.
//!
//! Both the Rerun exporter (per-dimension scalar series) and the analytics
//! trajectory-consistency path used to carry their own byte-identical copy of
//! this decode (row filtering by `episode_index`, List/LargeList/FixedSizeList
//! → `Vec<f32>`, and data-path-template rendering). This module owns it once so
//! the two callers cannot drift.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, Float32Array, Int64Array, LargeListArray,
    ListArray, RecordBatch,
};
use arrow_schema::ArrowError;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowPredicateFn, ParquetRecordBatchReaderBuilder, RowFilter};

use crate::dataset::Dataset;
use crate::error::LerobotError;

/// The bookkeeping column that identifies which parquet rows belong to an
/// episode (a data file concatenates many episodes' rows in v3 datasets).
const EPISODE_INDEX_COLUMN: &str = "episode_index";

/// One requested vector column's decoded per-frame rows.
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeVectorColumn {
    /// The column name exactly as requested (e.g. `observation.state`).
    pub name: String,
    /// One `Vec<f32>` per frame row of the episode, in frame order. A null list
    /// element decodes to `0.0`. Empty when the column is absent from the data
    /// parquet (a dataset that does not carry it), so callers render such a
    /// dataset gracefully rather than erroring.
    pub rows: Vec<Vec<f32>>,
}

/// One episode's decoded per-frame vector columns, in the order they were
/// requested.
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeVectorColumns {
    columns: Vec<EpisodeVectorColumn>,
}

impl EpisodeVectorColumns {
    /// The decoded frame rows of a requested column, or `None` when the column
    /// was not requested. A requested column that is absent from the parquet
    /// returns `Some(&[])`.
    #[must_use]
    pub fn column(&self, name: &str) -> Option<&[Vec<f32>]> {
        self.columns
            .iter()
            .find(|column| column.name == name)
            .map(|column| column.rows.as_slice())
    }

    /// Every requested column, in request order.
    #[must_use]
    pub fn columns(&self) -> &[EpisodeVectorColumn] {
        &self.columns
    }
}

impl Dataset {
    /// Reads one episode's per-frame vector columns from the dataset's data
    /// parquet, decoding each `Float32` list column (`List`, `LargeList`, or
    /// `FixedSizeList`) into `Vec<f32>` rows in frame order.
    ///
    /// Rows are matched by the `episode_index` COLUMN value, not by global row
    /// position (a data file need not begin at global row 0). A requested column
    /// absent from the parquet yields an empty [`EpisodeVectorColumn::rows`]
    /// (not an error), so a dataset lacking `action` or `observation.state`
    /// still reads cleanly.
    ///
    /// The download of an object-store data file is awaited, and the CPU-bound
    /// parquet scan of the resulting local file runs on a blocking thread.
    ///
    /// # Errors
    ///
    /// Returns [`LerobotError::EpisodeNotFound`] for an unknown episode index,
    /// [`LerobotError::Io`] when the data parquet cannot be opened,
    /// [`LerobotError::Parquet`] / [`LerobotError::Arrow`] when it cannot be
    /// read or decoded, and [`LerobotError::InconsistentMetadata`] when a
    /// selected column is not a float32 list or the `episode_index` column is
    /// missing or not int64.
    pub async fn read_episode_vector_columns(
        &self,
        episode_index: u32,
        columns: &[&str],
    ) -> Result<EpisodeVectorColumns, LerobotError> {
        let data_parquet_path = self.episode_data_parquet_path(episode_index).await?;
        let task_data_parquet_path = data_parquet_path.clone();
        let owned_requested_columns: Vec<String> = columns
            .iter()
            .map(|column_name| (*column_name).to_owned())
            .collect();
        tokio::task::spawn_blocking(move || {
            let requested_column_names: Vec<&str> =
                owned_requested_columns.iter().map(String::as_str).collect();
            let mut columns_by_episode = read_episodes_vector_columns_from_file(
                &data_parquet_path,
                &[episode_index],
                &requested_column_names,
            )?;
            Ok(columns_by_episode
                .remove(&episode_index)
                .unwrap_or_else(|| empty_columns(&requested_column_names)))
        })
        .await
        .map_err(|join_error| LerobotError::Io {
            path: task_data_parquet_path,
            source: std::io::Error::other(format!(
                "episode vector parquet scan task failed: {join_error}"
            )),
        })?
    }
}

/// Reads the requested vector columns for a SET of episodes out of a single
/// data parquet file in ONE pass, decoding each `Float32` list column (`List`,
/// `LargeList`, or `FixedSizeList`) into `Vec<f32>` rows in frame order.
///
/// A v3 data file concatenates MANY episodes' rows, so grouping episodes by
/// their data-parquet path ([`Dataset::episode_data_parquet_path`]) and calling
/// this once per file scans each file exactly ONCE — far cheaper than a full
/// scan per episode. Rows are matched by the `episode_index` COLUMN value, not
/// by global row position.
///
/// Every requested episode gets an entry in the returned map: an episode with
/// no matching rows — or a file that declares none of the requested columns —
/// maps to empty [`EpisodeVectorColumn::rows`] (not a missing key and not an
/// error), so callers can align results positionally.
///
/// BLOCKING: opens and scans a parquet file synchronously; async callers must
/// wrap this in `tokio::task::spawn_blocking` (or accept the block on a
/// batch/offline path).
///
/// # Errors
///
/// Returns [`LerobotError::Io`] when the data parquet cannot be opened,
/// [`LerobotError::Parquet`] / [`LerobotError::Arrow`] when it cannot be read
/// or decoded, and [`LerobotError::InconsistentMetadata`] when a selected
/// column is not a float32 list or the `episode_index` column is missing or not
/// int64.
pub fn read_episodes_vector_columns_from_file(
    data_parquet_path: &Path,
    episode_indices: &[u32],
    requested_columns: &[&str],
) -> Result<BTreeMap<u32, EpisodeVectorColumns>, LerobotError> {
    let file = File::open(data_parquet_path).map_err(|source| LerobotError::Io {
        path: data_parquet_path.to_path_buf(),
        source,
    })?;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|source| LerobotError::Parquet {
            path: data_parquet_path.to_path_buf(),
            source,
        })?;

    // Only the requested columns the parquet actually declares are read; the
    // rest come back with empty rows. Keeping them in request order lets the
    // caller map results back positionally.
    let present_columns: Vec<&str> = requested_columns
        .iter()
        .copied()
        .filter(|name| builder.schema().column_with_name(name).is_some())
        .collect();
    if present_columns.is_empty() {
        return Ok(episode_indices
            .iter()
            .map(|&episode_index| (episode_index, empty_columns(requested_columns)))
            .collect());
    }

    // Project to the episode filter plus the present vector columns only.
    let wanted_column_names: Vec<&str> = std::iter::once(EPISODE_INDEX_COLUMN)
        .chain(present_columns.iter().copied())
        .collect();
    let wanted_root_indices =
        root_indices_for_columns(builder.schema().as_ref(), &wanted_column_names);
    let projection = ProjectionMask::roots(builder.parquet_schema(), wanted_root_indices);
    let episode_filter = episode_row_filter(builder.parquet_schema(), episode_indices);
    let reader = builder
        .with_projection(projection)
        .with_row_filter(episode_filter)
        .build()
        .map_err(|source| LerobotError::Parquet {
            path: data_parquet_path.to_path_buf(),
            source,
        })?;

    // One row accumulator per (requested episode, present column). Pre-populating
    // every requested episode means an episode with no rows still yields an
    // entry, and `get_mut` on the outer map doubles as the "this row belongs to
    // a requested episode" filter during the single pass.
    let mut rows_by_episode: BTreeMap<i64, BTreeMap<&str, Vec<Vec<f32>>>> = episode_indices
        .iter()
        .map(|&episode_index| {
            (
                i64::from(episode_index),
                present_columns
                    .iter()
                    .map(|name| (*name, Vec::new()))
                    .collect(),
            )
        })
        .collect();
    for batch_result in reader {
        let batch = batch_result?;
        let episode_column = require_int64_column(&batch, EPISODE_INDEX_COLUMN, data_parquet_path)?;
        for &column_name in &present_columns {
            let column = batch.column_by_name(column_name).ok_or_else(|| {
                LerobotError::InconsistentMetadata {
                    detail: format!(
                        "projected column {column_name:?} missing from a batch of {}",
                        data_parquet_path.display()
                    ),
                }
            })?;
            for row in 0..batch.num_rows() {
                if episode_column.is_null(row) {
                    continue;
                }
                let Some(per_column_rows) = rows_by_episode.get_mut(&episode_column.value(row))
                else {
                    continue;
                };
                let decoded_rows = per_column_rows
                    .get_mut(column_name)
                    .expect("present column has an accumulator");
                decoded_rows.push(decode_float32_list_row(
                    column,
                    row,
                    column_name,
                    data_parquet_path,
                )?);
            }
        }
    }

    Ok(episode_indices
        .iter()
        .map(|&episode_index| {
            let mut per_column_rows = rows_by_episode
                .remove(&i64::from(episode_index))
                .unwrap_or_default();
            let columns = requested_columns
                .iter()
                .map(|name| EpisodeVectorColumn {
                    name: (*name).to_owned(),
                    rows: per_column_rows.remove(name).unwrap_or_default(),
                })
                .collect();
            (episode_index, EpisodeVectorColumns { columns })
        })
        .collect())
}

fn root_indices_for_columns(
    schema: &arrow_schema::Schema,
    wanted_column_names: &[&str],
) -> Vec<usize> {
    schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, field)| wanted_column_names.contains(&field.name().as_str()))
        .map(|(position, _)| position)
        .collect()
}

fn episode_row_filter(
    parquet_schema: &parquet::schema::types::SchemaDescriptor,
    episode_indices: &[u32],
) -> RowFilter {
    let episode_filter_projection = ProjectionMask::columns(parquet_schema, [EPISODE_INDEX_COLUMN]);
    let selected_episode_indices: Arc<HashSet<i64>> = Arc::new(
        episode_indices
            .iter()
            .map(|&episode_index| i64::from(episode_index))
            .collect(),
    );
    let episode_filter = ArrowPredicateFn::new(episode_filter_projection, move |batch| {
        let episode_column = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| {
                ArrowError::CastError("episode_index predicate column is not int64".to_owned())
            })?;
        Ok(episode_column
            .iter()
            .map(|episode_index| {
                episode_index.map(|episode_index| selected_episode_indices.contains(&episode_index))
            })
            .collect::<BooleanArray>())
    });
    RowFilter::new(vec![Box::new(episode_filter)])
}

/// Every requested column with empty rows (no requested column exists in the
/// parquet).
fn empty_columns(requested_columns: &[&str]) -> EpisodeVectorColumns {
    EpisodeVectorColumns {
        columns: requested_columns
            .iter()
            .map(|name| EpisodeVectorColumn {
                name: (*name).to_owned(),
                rows: Vec::new(),
            })
            .collect(),
    }
}

fn require_int64_column<'batch>(
    batch: &'batch RecordBatch,
    column_name: &str,
    path: &Path,
) -> Result<&'batch Int64Array, LerobotError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
        .ok_or_else(|| LerobotError::InconsistentMetadata {
            detail: format!(
                "data parquet {} lacks an int64 {column_name} column",
                path.display()
            ),
        })
}

/// Decodes one row of a `Float32` list column into a `Vec<f32>`. The parquet
/// stores the vector as a variable-size `list<element: float32>`, but arrow may
/// materialize it as a `List`, `LargeList`, or `FixedSizeList`; all three are
/// accepted. Null elements collapse to `0.0`.
fn decode_float32_list_row(
    column: &ArrayRef,
    row: usize,
    column_name: &str,
    path: &Path,
) -> Result<Vec<f32>, LerobotError> {
    let row_values: ArrayRef = if let Some(list) = column.as_any().downcast_ref::<ListArray>() {
        list.value(row)
    } else if let Some(list) = column.as_any().downcast_ref::<LargeListArray>() {
        list.value(row)
    } else if let Some(list) = column.as_any().downcast_ref::<FixedSizeListArray>() {
        list.value(row)
    } else {
        return Err(LerobotError::InconsistentMetadata {
            detail: format!(
                "column {column_name:?} in {} is not a float32 list",
                path.display()
            ),
        });
    };

    let floats = row_values
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| LerobotError::InconsistentMetadata {
            detail: format!(
                "column {column_name:?} in {} does not hold float32 elements",
                path.display()
            ),
        })?;
    Ok((0..floats.len())
        .map(|element| {
            if floats.is_null(element) {
                0.0
            } else {
                floats.value(element)
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::types::Float32Type;
    use arrow_array::{FixedSizeListArray, Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;

    use super::*;

    /// Writes a single data parquet holding every `(episode_index, per-frame
    /// 1-D action values)` concatenated in order — the v3 layout where one file
    /// packs many episodes' rows.
    fn write_shared_action_parquet(path: &Path, episodes: &[(u32, Vec<f32>)]) {
        let mut episode_index_column: Vec<i64> = Vec::new();
        let mut action_values: Vec<Option<Vec<Option<f32>>>> = Vec::new();
        for (episode_index, frames) in episodes {
            for &frame in frames {
                episode_index_column.push(i64::from(*episode_index));
                action_values.push(Some(vec![Some(frame)]));
            }
        }
        let schema = Arc::new(Schema::new(vec![
            Field::new("episode_index", DataType::Int64, false),
            Field::new(
                "action",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 1),
                true,
            ),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(episode_index_column)),
                Arc::new(
                    FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(action_values, 1),
                ),
            ],
        )
        .expect("data batch");
        let file = File::create(path).expect("create parquet");
        let mut writer = ArrowWriter::try_new(file, schema, None).expect("arrow writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close parquet");
    }

    #[test]
    fn reads_many_episodes_from_one_shared_file_in_a_single_pass() {
        // Three episodes packed into ONE file: a single batch read must recover
        // each episode's own rows, in frame order, rather than one scan each.
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let data_path = temp_dir.path().join("file-000.parquet");
        write_shared_action_parquet(
            &data_path,
            &[
                (0, vec![0.0, 1.0]),
                (1, vec![10.0, 11.0, 12.0]),
                (2, vec![20.0]),
            ],
        );

        let columns_by_episode =
            read_episodes_vector_columns_from_file(&data_path, &[0, 1, 2], &["action"])
                .expect("batch read");

        assert_eq!(
            columns_by_episode.len(),
            3,
            "one entry per requested episode"
        );
        assert_eq!(
            columns_by_episode[&0u32]
                .column("action")
                .map(<[Vec<f32>]>::len),
            Some(2)
        );
        let episode_one = columns_by_episode[&1u32]
            .column("action")
            .expect("episode 1 action rows");
        assert_eq!(episode_one.len(), 3, "episode 1 keeps only its own rows");
        assert_eq!(episode_one[0], vec![10.0_f32]);
        assert_eq!(episode_one[2], vec![12.0_f32]);
        assert_eq!(
            columns_by_episode[&2u32]
                .column("action")
                .expect("episode 2 action rows")[0],
            vec![20.0_f32]
        );
    }

    #[test]
    fn a_requested_episode_absent_from_the_file_reads_back_empty() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let data_path = temp_dir.path().join("file-000.parquet");
        write_shared_action_parquet(&data_path, &[(0, vec![1.0, 2.0])]);

        // Episode 7 has no rows in the file: it still gets an entry with empty
        // rows so callers can align positionally without a missing-key panic.
        let columns_by_episode =
            read_episodes_vector_columns_from_file(&data_path, &[0, 7], &["action"])
                .expect("batch read");
        assert_eq!(
            columns_by_episode[&0u32]
                .column("action")
                .map(<[Vec<f32>]>::len),
            Some(2)
        );
        assert_eq!(
            columns_by_episode[&7u32].column("action"),
            Some([].as_slice()),
            "an episode absent from the file reads back empty, not missing"
        );
    }

    #[test]
    fn column_lookup_returns_requested_rows_and_none_for_unrequested() {
        let columns = EpisodeVectorColumns {
            columns: vec![
                EpisodeVectorColumn {
                    name: "action".to_owned(),
                    rows: vec![vec![1.0, 2.0], vec![3.0, 4.0]],
                },
                EpisodeVectorColumn {
                    name: "observation.state".to_owned(),
                    rows: Vec::new(),
                },
            ],
        };
        assert_eq!(columns.column("action").map(<[Vec<f32>]>::len), Some(2));
        // A requested-but-absent column reads back as an empty slice, not None.
        assert_eq!(
            columns.column("observation.state"),
            Some([].as_slice()),
            "a requested column absent from the parquet is an empty slice"
        );
        // A column that was never requested is absent from the result entirely.
        assert!(columns.column("timestamp").is_none());
    }

    #[test]
    fn empty_columns_preserves_request_order_with_no_rows() {
        let columns = empty_columns(&["observation.state", "action"]);
        let names: Vec<&str> = columns
            .columns()
            .iter()
            .map(|column| column.name.as_str())
            .collect();
        assert_eq!(names, ["observation.state", "action"]);
        assert!(
            columns
                .columns()
                .iter()
                .all(|column| column.rows.is_empty())
        );
    }
}

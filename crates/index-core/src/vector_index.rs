//! Approximate-nearest-neighbor (`IVF_PQ`) vector index over the frames table.
//!
//! Without an ANN index every `nearest_to` frame search is a brute-force flat
//! scan that reads the whole (GCS-backed) vector column — `O(total frames)` per
//! query, which turns a large dataset's search into tens of seconds. An `IVF_PQ`
//! index groups the vectors into partitions and stores compressed product-
//! quantization codes, so a query probes only a few partitions and re-ranks a
//! small candidate set against the full vectors.
//!
//! Ingest builds the index over the committed frames table before marking the
//! build complete. It re-reads the stored embeddings and never re-embeds.

use lancedb::index::Index;
use lancedb::index::scalar::{BTreeIndexBuilder, BitmapIndexBuilder};
use lancedb::index::vector::IvfPqIndexBuilder;

use crate::error::IndexError;
use crate::opened::OpenedIndex;

/// The frames-table column holding the per-frame embedding.
const VECTOR_COLUMN: &str = "vector";
const EPISODE_INDEX_COLUMN: &str = "episode_index";
const CAMERA_COLUMN: &str = "camera";

/// Below this row count a brute-force scan is already sub-second, and IVF/PQ
/// training on so few vectors is both pointless and unreliable (too few points
/// for the partition kmeans). Small tables are deliberately left unindexed.
pub const MIN_ROWS_FOR_VECTOR_INDEX: usize = 50_000;

/// Outcome of building (or skipping) a frames-table vector index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorIndexStatus {
    /// The table has fewer than [`MIN_ROWS_FOR_VECTOR_INDEX`] rows; brute-force
    /// search is already fast, so no index was built.
    SkippedTooSmall { rows: usize },
    /// A vector index already covered the column during resumed finalization.
    AlreadyPresent { rows: usize },
    /// A fresh `IVF_PQ` index was created over `rows` frame vectors.
    Created { rows: usize },
}

/// Builds the required `IVF_PQ` index directly over a frames `table` handle.
/// The operation remains idempotent so interrupted build finalization can
/// resume safely.
///
/// # Errors
///
/// Returns [`IndexError::Lance`] when the table cannot be counted, its indices
/// cannot be listed, or the index cannot be created.
pub async fn build_index(table: &lancedb::Table) -> Result<VectorIndexStatus, IndexError> {
    let rows = table.count_rows(None).await?;
    if rows < MIN_ROWS_FOR_VECTOR_INDEX {
        ensure_scalar_filter_indexes(table).await?;
        return Ok(VectorIndexStatus::SkippedTooSmall { rows });
    }
    if vector_index_present(table).await? {
        ensure_scalar_filter_indexes(table).await?;
        return Ok(VectorIndexStatus::AlreadyPresent { rows });
    }
    // The builder defaults auto-select `num_partitions = sqrt(rows)` and
    // `num_sub_vectors = dim / 16`, and default to L2 distance — which MUST
    // match the search query's metric. The search reads `_distance` as squared
    // L2 (indexed vectors and the query are unit length), so L2 is correct.
    table
        .create_index(&[VECTOR_COLUMN], Index::IvfPq(IvfPqIndexBuilder::default()))
        .execute()
        .await?;
    ensure_scalar_filter_indexes(table).await?;
    Ok(VectorIndexStatus::Created { rows })
}

/// Forces the frames-table ANN index resident by issuing one throwaway
/// nearest-neighbour query. Opening the table does NOT load the index into
/// memory; the first real search otherwise pays a multi-second index load, so
/// callers warm it up front (e.g. the server at boot, per instance). A zero
/// probe vector is fine — the index files load regardless of the query values,
/// and the single-row result is discarded. On an unindexed (small) table this
/// is just a cheap brute-force scan that warms the vectors instead.
///
/// # Errors
///
/// Returns [`IndexError::Lance`] when the warmup query cannot be planned or run.
pub async fn warm_vector_index(index: &OpenedIndex) -> Result<(), IndexError> {
    use futures::TryStreamExt as _;
    use lancedb::query::{ExecutableQuery as _, QueryBase as _};

    let probe = vec![0.0_f32; index.manifest().embedding_dimension];
    let mut result_stream = index
        .table()
        .query()
        .nearest_to(probe.as_slice())?
        .limit(1)
        .execute()
        .await?;
    // Drain the (single-batch) stream so the index is actually read, not just
    // planned.
    while result_stream.try_next().await?.is_some() {}
    Ok(())
}

/// Whether an ANN vector index already covers this index's embedding column.
/// Callers use this to avoid a brute-force warmup/search on a large unindexed
/// table (which reads the whole vector column — see [`warm_vector_index`]).
///
/// # Errors
///
/// Returns [`IndexError::Lance`] when the table's indices cannot be listed.
pub async fn has_vector_index(index: &OpenedIndex) -> Result<bool, IndexError> {
    vector_index_present(index.table()).await
}

/// Whether a vector index already covers the embedding column.
async fn vector_index_present(table: &lancedb::Table) -> Result<bool, IndexError> {
    let existing_indices = table.list_indices().await?;
    Ok(column_index_present(&existing_indices, VECTOR_COLUMN))
}

fn column_index_present(
    existing_indices: &[lancedb::index::IndexConfig],
    column_name: &str,
) -> bool {
    existing_indices.iter().any(|index_config| {
        index_config
            .columns
            .iter()
            .any(|column| column == column_name)
    })
}

async fn ensure_scalar_filter_indexes(table: &lancedb::Table) -> Result<(), IndexError> {
    let table_schema = table.schema().await?;
    let existing_indices = table.list_indices().await?;
    if table_schema.field_with_name(EPISODE_INDEX_COLUMN).is_ok()
        && !column_index_present(&existing_indices, EPISODE_INDEX_COLUMN)
    {
        table
            .create_index(
                &[EPISODE_INDEX_COLUMN],
                Index::BTree(BTreeIndexBuilder::default()),
            )
            .execute()
            .await?;
    }
    if table_schema.field_with_name(CAMERA_COLUMN).is_ok()
        && !column_index_present(&existing_indices, CAMERA_COLUMN)
    {
        table
            .create_index(
                &[CAMERA_COLUMN],
                Index::Bitmap(BitmapIndexBuilder::default()),
            )
            .execute()
            .await?;
    }
    Ok(())
}

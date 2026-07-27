"""Load pooled episode vectors from a Pareto Lance index."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import lancedb
import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from .ordering import EpisodeClusteringError

EPISODES_TABLE_NAME = "episodes"

type Float32Matrix = NDArray[np.float32]
type Int64Vector = NDArray[np.int64]


@dataclass(frozen=True)
class EpisodeVectors:
    """Pooled episode rows loaded from the episodes Lance table."""

    episode_indices: Int64Vector
    vectors: Float32Matrix


def load_pooled_episode_vectors(
    database_uri: str,
    storage_options: dict[str, str] | None = None,
) -> EpisodeVectors:
    """Read only camera='*' episode indices and fixed-size float32 vectors."""

    normalized_database_uri = database_uri.strip().rstrip("/")
    if not normalized_database_uri:
        raise EpisodeClusteringError("index URI must not be blank")
    try:
        connection = lancedb.connect(normalized_database_uri, storage_options=storage_options)
        episodes_table = connection.open_table(EPISODES_TABLE_NAME)
        pooled_rows = (
            episodes_table.search()
            .where("camera = '*'")
            .select(["episode_index", "vector"])
            .limit(None)
            .to_arrow()
        )
    except Exception as table_error:
        raise EpisodeClusteringError(
            f"cannot read {EPISODES_TABLE_NAME}.lance at {normalized_database_uri}: {table_error}"
        ) from table_error
    return episode_vectors_from_arrow(pooled_rows)


def episode_vectors_from_arrow(pooled_rows: pa.Table) -> EpisodeVectors:
    """Validate and convert pooled Lance rows into sorted NumPy arrays."""

    if "episode_index" not in pooled_rows.column_names or "vector" not in pooled_rows.column_names:
        raise EpisodeClusteringError(
            "episodes query did not return episode_index and vector columns"
        )

    episode_index_column = pooled_rows.column("episode_index").combine_chunks()
    vector_column = pooled_rows.column("vector").combine_chunks()
    if not pa.types.is_int64(episode_index_column.type):
        raise EpisodeClusteringError(
            f"episode_index must be int64, got {episode_index_column.type}"
        )
    if not pa.types.is_fixed_size_list(vector_column.type):
        raise EpisodeClusteringError(f"vector must be fixed-size-list, got {vector_column.type}")
    if not pa.types.is_float32(vector_column.type.value_type):
        raise EpisodeClusteringError(
            f"vector items must be float32, got {vector_column.type.value_type}"
        )
    if episode_index_column.null_count:
        raise EpisodeClusteringError("pooled episode rows contain null episode_index values")

    vector_dimension = vector_column.type.list_size
    episode_indices = np.asarray(
        episode_index_column.to_numpy(zero_copy_only=False),
        dtype=np.int64,
    )
    flattened_vectors = np.asarray(
        vector_column.values.to_numpy(zero_copy_only=False),
        dtype=np.float32,
    )
    vectors = flattened_vectors.reshape(len(vector_column), vector_dimension)
    if vector_column.null_count:
        valid_vector_mask = np.asarray(
            vector_column.is_valid().to_numpy(zero_copy_only=False),
            dtype=np.bool_,
        )
        logging.warning(
            "Skipping %d pooled episode rows with null vectors",
            vector_column.null_count,
        )
        episode_indices = episode_indices[valid_vector_mask]
        vectors = vectors[valid_vector_mask]

    if np.unique(episode_indices).size != episode_indices.size:
        raise EpisodeClusteringError("pooled episode rows contain duplicate episode_index values")
    episode_sort_order = np.argsort(episode_indices, kind="stable")
    return EpisodeVectors(
        episode_indices=np.asarray(episode_indices[episode_sort_order], dtype=np.int64),
        vectors=np.asarray(vectors[episode_sort_order], dtype=np.float32),
    )

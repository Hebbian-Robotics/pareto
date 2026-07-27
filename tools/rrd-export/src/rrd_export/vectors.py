"""Reads an episode's per-frame vector columns out of a LeRobot data parquet.

A LeRobot v3 data file concatenates MANY episodes' rows; rows are matched by the
``episode_index`` COLUMN value (never by global row position), mirroring the
canonical Rust reader in ``pareto-lerobot``. A file that declares none of the
requested columns — or an episode with no matching rows — yields empty rows for
those columns (not an error), so datasets without state/action still export an
imagery-only recording.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pyarrow
import pyarrow.parquet as pyarrow_parquet

EPISODE_INDEX_COLUMN: str = "episode_index"


class VectorColumnError(ValueError):
    """The data parquet is unreadable or a requested column has the wrong shape."""


@dataclass(frozen=True)
class EpisodeVectorColumns:
    """Per-column rows (frame order) of one episode's float-vector columns."""

    rows_by_column: dict[str, list[list[float]]]


def read_episode_vector_columns(
    data_parquet_path: Path,
    episode_index: int,
    columns: tuple[str, ...],
) -> EpisodeVectorColumns:
    """Reads the requested vector ``columns`` for ``episode_index`` from the file.

    Only the columns actually present in the file are returned; a missing
    column simply has no entry. Raises :class:`VectorColumnError` when the file
    cannot be read, lacks the ``episode_index`` column, or a present column's
    rows are not lists of numbers.
    """
    try:
        schema_names = set(pyarrow_parquet.read_schema(data_parquet_path).names)
    except (OSError, ValueError) as read_error:
        raise VectorColumnError(
            f"cannot read parquet schema from {data_parquet_path}: {read_error}"
        ) from read_error

    present_columns = [column for column in columns if column in schema_names]
    if not present_columns:
        return EpisodeVectorColumns(rows_by_column={})
    if EPISODE_INDEX_COLUMN not in schema_names:
        raise VectorColumnError(
            f"{data_parquet_path} has no {EPISODE_INDEX_COLUMN!r} column; "
            "episode rows cannot be selected"
        )

    try:
        table = pyarrow_parquet.read_table(
            data_parquet_path, columns=[EPISODE_INDEX_COLUMN, *present_columns]
        )
    except (OSError, ValueError) as read_error:
        raise VectorColumnError(
            f"cannot read parquet {data_parquet_path}: {read_error}"
        ) from read_error

    # Rows are matched by the episode_index COLUMN value (never by global row
    # position); the mask is computed via numpy so the selection stays fully
    # statically typed.
    episode_index_values = table[EPISODE_INDEX_COLUMN].to_numpy()
    episode_table = table.filter(pyarrow.array(episode_index_values == episode_index))

    rows_by_column: dict[str, list[list[float]]] = {}
    for column in present_columns:
        rows_by_column[column] = _decode_vector_rows(
            episode_table[column].to_pylist(), column, data_parquet_path
        )
    return EpisodeVectorColumns(rows_by_column=rows_by_column)


def _decode_vector_rows(
    raw_rows: list[object], column: str, data_parquet_path: Path
) -> list[list[float]]:
    """Decodes one column's python values into float rows; ``None`` rows become
    empty vectors (tolerated), non-list rows are a hard error."""
    decoded_rows: list[list[float]] = []
    for row_ordinal, raw_row in enumerate(raw_rows):
        if raw_row is None:
            decoded_rows.append([])
            continue
        if not isinstance(raw_row, list):
            raise VectorColumnError(
                f"{data_parquet_path} column {column!r} row {row_ordinal} is not a list "
                f"(got {type(raw_row).__name__}); expected a float-vector column"
            )
        components: list[float] = []
        for component in raw_row:
            if component is None:
                continue
            if not isinstance(component, int | float):
                raise VectorColumnError(
                    f"{data_parquet_path} column {column!r} row {row_ordinal} holds a "
                    f"{type(component).__name__}; expected a float-vector column"
                )
            components.append(float(component))
        decoded_rows.append(components)
    return decoded_rows

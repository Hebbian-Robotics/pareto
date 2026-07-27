"""Resolve service credentials and apply the canonical episode-ordering pipeline."""

from __future__ import annotations

import os

from pareto_episode_ordering import (
    EpisodeVectors,
    OrderingSidecar,
    build_episode_ordering,
    build_task_scoped_ordering,
)
from pareto_episode_ordering import (
    load_pooled_episode_vectors as load_canonical_pooled_episode_vectors,
)

GCP_ACCESS_TOKEN_ENV_VAR = "PARETO_GCP_ACCESS_TOKEN"  # noqa: S105 -- name, not a token.


def cluster_index(
    index_uri: str,
    task_by_episode: dict[int, str] | None = None,
) -> OrderingSidecar:
    """Load pooled vectors from one resolved index build and compute its ordering.

    When per-episode task labels are supplied, clustering is scoped WITHIN each
    task (no cluster spans tasks); otherwise the whole build clusters together.
    """

    episode_vectors = load_pooled_episode_vectors(index_uri)
    if task_by_episode:
        return build_task_scoped_ordering(
            episode_vectors.episode_indices,
            episode_vectors.vectors,
            task_by_episode,
        )
    return build_episode_ordering(episode_vectors.episode_indices, episode_vectors.vectors)


def load_pooled_episode_vectors(index_uri: str) -> EpisodeVectors:
    """Load pooled vectors using the service's optional explicit GCS token."""

    access_token = os.environ.get(GCP_ACCESS_TOKEN_ENV_VAR, "").strip()
    storage_options = {"google_storage_token": access_token} if access_token else None
    return load_canonical_pooled_episode_vectors(index_uri, storage_options)

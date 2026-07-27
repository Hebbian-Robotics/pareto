"""Canonical episode clustering and representativeness ordering."""

from .lance import EpisodeVectors, episode_vectors_from_arrow, load_pooled_episode_vectors
from .ordering import (
    DegenerateClusteringError,
    EpisodeClusteringError,
    EpisodeOrder,
    OrderingSidecar,
    build_clustered_sidecar,
    build_episode_ordering,
    build_task_scoped_ordering,
    compute_mean_knn_distances,
    normalize_episode_vectors,
    summarize_cluster_quality,
)

__all__ = [
    "DegenerateClusteringError",
    "EpisodeClusteringError",
    "EpisodeOrder",
    "EpisodeVectors",
    "OrderingSidecar",
    "build_clustered_sidecar",
    "build_episode_ordering",
    "build_task_scoped_ordering",
    "compute_mean_knn_distances",
    "episode_vectors_from_arrow",
    "load_pooled_episode_vectors",
    "normalize_episode_vectors",
    "summarize_cluster_quality",
]

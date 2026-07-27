"""Business-logic tests for the episode-ordering clustering pipeline."""

from __future__ import annotations

from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa
import pytest
from pareto_episode_ordering import (
    EpisodeClusteringError,
    build_task_scoped_ordering,
    summarize_cluster_quality,
)
from pareto_episode_ordering.ordering import hdbscan_min_cluster_size

from app.clustering import build_episode_ordering, load_pooled_episode_vectors


def test_loads_only_sorted_pooled_episode_vectors_from_lance(tmp_path: Path) -> None:
    connection = lancedb.connect(tmp_path)
    vector_type = pa.list_(pa.float32(), 3)
    connection.create_table(
        "episodes",
        data=pa.table(
            {
                "episode_index": pa.array([9, 4, 4], type=pa.int64()),
                "camera": pa.array(["*", "observation.images.front", "*"]),
                "vector": pa.array(
                    [[0.0, 1.0, 0.0], [0.5, 0.5, 0.0], [1.0, 0.0, 0.0]],
                    type=vector_type,
                ),
            }
        ),
    )

    episode_vectors = load_pooled_episode_vectors(str(tmp_path))

    assert episode_vectors.episode_indices.tolist() == [4, 9]
    assert episode_vectors.vectors.tolist() == [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]


def test_hdbscan_orders_separated_synthetic_episode_groups() -> None:
    random_generator = np.random.default_rng(42)
    vector_dimension = 64
    cluster_centers = np.eye(3, vector_dimension, dtype=np.float32)
    episode_vectors = np.asarray(
        np.vstack(
            [
                cluster_center + random_generator.normal(0.0, 0.025, size=(40, vector_dimension))
                for cluster_center in cluster_centers
            ]
        ),
        dtype=np.float32,
    )
    episode_indices = np.arange(1000, 1000 + episode_vectors.shape[0], dtype=np.int64)

    ordering_sidecar = build_episode_ordering(episode_indices, episode_vectors)

    assert ordering_sidecar.method == "hdbscan_v1"
    assert ordering_sidecar.cluster_histogram == [40, 40, 40]
    assert ordering_sidecar.noise_fraction == pytest.approx(0.0)
    assert [episode.order_index for episode in ordering_sidecar.episodes] == list(range(120))


def test_minority_structure_is_valid_up_to_the_noise_bar() -> None:
    # Diffuse tasks often hold real dense cores covering under half the
    # episodes; a clustering is degenerate only beyond 70% noise (or with no
    # clusters at all).
    minority_structure_labels = np.asarray([0] * 25 + [1] * 15 + [-1] * 60, dtype=np.int32)
    assert not summarize_cluster_quality(minority_structure_labels).is_degenerate

    mostly_noise_labels = np.asarray([0] * 25 + [-1] * 75, dtype=np.int32)
    assert summarize_cluster_quality(mostly_noise_labels).is_degenerate

    all_noise_labels = np.asarray([-1] * 100, dtype=np.int32)
    assert summarize_cluster_quality(all_noise_labels).is_degenerate


def test_min_cluster_size_floor_scales_with_group_size() -> None:
    # The granularity floor scales down for tail tasks and is IDENTICAL to the
    # historical max(25, n/100) for every group of at least 125 episodes.
    assert hdbscan_min_cluster_size(4) == 5  # below the floor: unclusterable
    assert hdbscan_min_cluster_size(10) == 5
    assert hdbscan_min_cluster_size(30) == 6
    assert hdbscan_min_cluster_size(100) == 20
    assert hdbscan_min_cluster_size(125) == 25
    assert hdbscan_min_cluster_size(2_500) == 25
    assert hdbscan_min_cluster_size(10_000) == 100


def test_small_task_with_real_structure_forms_clusters() -> None:
    # 24 episodes in two tight behavior modes: impossible under the old fixed
    # 25-episode floor, but the scaled floor (5) lets the sweep find both.
    random_generator = np.random.default_rng(7)
    vector_dimension = 64
    cluster_centers = np.eye(2, vector_dimension, dtype=np.float32)
    episode_vectors = np.asarray(
        np.vstack(
            [
                cluster_center + random_generator.normal(0.0, 0.02, size=(12, vector_dimension))
                for cluster_center in cluster_centers
            ]
        ),
        dtype=np.float32,
    )
    episode_indices = np.arange(episode_vectors.shape[0], dtype=np.int64)

    ordering_sidecar = build_episode_ordering(episode_indices, episode_vectors)

    assert ordering_sidecar.method == "hdbscan_v1"
    assert ordering_sidecar.cluster_histogram == [12, 12]
    assert ordering_sidecar.noise_fraction == pytest.approx(0.0)


def test_degenerate_hdbscan_fails_instead_of_publishing_unclustered_ordering() -> None:
    # An unlabeled dataset that cannot cluster must FAIL LOUD — clustering is
    # a required product feature; publication never proceeds without it.
    episode_indices = np.asarray([4, 9], dtype=np.int64)
    episode_vectors = np.asarray([[2.0, 0.0], [0.0, 3.0]], dtype=np.float32)

    with pytest.raises(EpisodeClusteringError, match="all HDBSCAN attempts"):
        build_episode_ordering(episode_indices, episode_vectors)


def test_single_behavior_group_keeps_one_cluster_with_anomaly_noise() -> None:
    # A single-behavior group (one dense blob) that the multi-cluster HDBSCAN
    # passes return as all-noise. The allow_single_cluster attempt must recover
    # it as ONE cluster PLUS a noise bucket for the few anomalies, rather than
    # erasing the anomaly signal.
    random_generator = np.random.default_rng(11)
    vector_dimension = 64
    main_behavior = np.eye(1, vector_dimension, dtype=np.float32)[0] + random_generator.normal(
        0.0, 0.02, size=(28, vector_dimension)
    )
    anomalies = np.asarray(
        [np.eye(1, vector_dimension, k=offset, dtype=np.float32)[0] for offset in (20, 25)],
        dtype=np.float32,
    )
    episode_vectors = np.asarray(np.vstack([main_behavior, anomalies]), dtype=np.float32)
    episode_indices = np.arange(episode_vectors.shape[0], dtype=np.int64)

    ordering_sidecar = build_episode_ordering(episode_indices, episode_vectors)

    assert ordering_sidecar.method == "hdbscan_v1"
    assert ordering_sidecar.cluster_histogram is not None
    assert len(ordering_sidecar.cluster_histogram) == 1  # exactly one behavior cluster
    assert ordering_sidecar.noise_fraction is not None and ordering_sidecar.noise_fraction > 0.0
    cluster_ids = {episode.cluster_id for episode in ordering_sidecar.episodes}
    assert -1 in cluster_ids  # anomalies stay a noise bucket
    assert any(cluster_id is not None and cluster_id >= 0 for cluster_id in cluster_ids)


def _three_cluster_group(seed: int, vector_dimension: int = 64) -> np.ndarray:
    """Three well-separated blobs of 40 vectors each (the shape HDBSCAN splits)."""

    random_generator = np.random.default_rng(seed)
    cluster_centers = np.eye(3, vector_dimension, dtype=np.float32)
    return np.asarray(
        np.vstack(
            [
                cluster_center + random_generator.normal(0.0, 0.025, size=(40, vector_dimension))
                for cluster_center in cluster_centers
            ]
        ),
        dtype=np.float32,
    )


def test_task_scoped_clustering_keeps_every_cluster_within_one_task() -> None:
    # Two tasks that occupy the SAME three regions of space: clustered globally
    # they would merge into three cross-task clusters, so six task-pure clusters
    # proves the grouping happened per task.
    episode_vectors = np.asarray(
        np.vstack([_three_cluster_group(1), _three_cluster_group(2)]),
        dtype=np.float32,
    )
    episode_indices = np.arange(episode_vectors.shape[0], dtype=np.int64)
    task_by_episode = {
        int(episode_index): ("fold" if episode_index < 120 else "stack")
        for episode_index in episode_indices
    }

    ordering_sidecar = build_task_scoped_ordering(episode_indices, episode_vectors, task_by_episode)

    assert ordering_sidecar.method == "hdbscan_v1"
    assert ordering_sidecar.cluster_histogram == [40, 40, 40, 40, 40, 40]
    assert [episode.order_index for episode in ordering_sidecar.episodes] == list(range(240))
    tasks_by_cluster: dict[int, set[str]] = {}
    for episode in ordering_sidecar.episodes:
        assert episode.cluster_id is not None and episode.cluster_id >= 0
        tasks_by_cluster.setdefault(episode.cluster_id, set()).add(
            task_by_episode[episode.episode_index]
        )
    assert len(tasks_by_cluster) == 6
    assert all(len(cluster_tasks) == 1 for cluster_tasks in tasks_by_cluster.values())


def test_task_scoped_clustering_places_a_degenerate_task_in_the_noise_bucket() -> None:
    vector_dimension = 64
    big_task_vectors = _three_cluster_group(3, vector_dimension)
    # A task below the 5-episode granularity floor cannot form a cluster: the
    # WHOLE task joins the unclustered (noise, -1) bucket — like anomaly noise
    # in other tasks — ranked by distance to its own task centroid, and it
    # never blocks the big task's real clusters.
    small_generator = np.random.default_rng(4)
    small_task_vectors = np.asarray(
        np.eye(1, vector_dimension, dtype=np.float32)[0]
        + small_generator.normal(0.0, 0.02, size=(4, vector_dimension)),
        dtype=np.float32,
    )
    episode_vectors = np.asarray(
        np.vstack([big_task_vectors, small_task_vectors]), dtype=np.float32
    )
    episode_indices = np.arange(episode_vectors.shape[0], dtype=np.int64)
    task_by_episode = {
        int(episode_index): ("big" if episode_index < 120 else "small")
        for episode_index in episode_indices
    }

    ordering_sidecar = build_task_scoped_ordering(episode_indices, episode_vectors, task_by_episode)

    assert ordering_sidecar.method == "hdbscan_v1"
    assert ordering_sidecar.episode_count == 124
    assert ordering_sidecar.cluster_histogram == [40, 40, 40]
    assert ordering_sidecar.noise_fraction == pytest.approx(4 / 124)
    assert [episode.order_index for episode in ordering_sidecar.episodes] == list(range(124))
    noise_episodes = [episode for episode in ordering_sidecar.episodes if episode.cluster_id == -1]
    assert {episode.episode_index for episode in noise_episodes} == set(range(120, 124))
    assert all(
        episode.dist_to_midpoint is not None and episode.dist_to_midpoint >= 0.0
        for episode in noise_episodes
    )


def test_task_scoped_clustering_fails_when_every_task_is_degenerate() -> None:
    # If NO task yields a cluster the dataset is unclusterable and must fail
    # loud rather than publish a noise-only sidecar.
    orthogonal_vectors = np.asarray(np.eye(4, 8, dtype=np.float32), dtype=np.float32)
    episode_indices = np.arange(4, dtype=np.int64)
    task_by_episode = {0: "a", 1: "a", 2: "b", 3: "b"}

    with pytest.raises(EpisodeClusteringError, match="every task group"):
        build_task_scoped_ordering(episode_indices, orthogonal_vectors, task_by_episode)

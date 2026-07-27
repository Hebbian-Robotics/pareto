"""Pure episode clustering and ranking logic shared by every Python caller."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from hdbscan import HDBSCAN
from joblib import Memory
from numpy.typing import NDArray
from sklearn.decomposition import PCA

ORDERING_K_NEIGHBORS = 32
HDBSCAN_MIN_SAMPLES_GRID = (15, 10, 5)
# A clustering may leave up to this fraction of a group as noise and still be
# valid: diffuse manipulation tasks often hold real minority structure (dense
# cores covering under half the episodes) worth surfacing, while anything
# noisier than this is indistinguishable from no structure at all.
DEGENERATE_NOISE_FRACTION = 0.7
PCA_MAX_COMPONENTS = 50
MAX_SIMILARITY_CHUNK_ELEMENTS = 4_000_000

type Float32Matrix = NDArray[np.float32]
type Float32Vector = NDArray[np.float32]
type Int32Vector = NDArray[np.int32]
type Int64Vector = NDArray[np.int64]
type OrderingMethod = Literal["hdbscan_v1"]
type ClusterSelectionMethod = Literal["eom", "leaf"]


class EpisodeClusteringError(ValueError):
    """Raised when episode vectors cannot produce a valid ordering."""


class DegenerateClusteringError(EpisodeClusteringError):
    """Every HDBSCAN attempt was invalid or degenerate for these vectors.

    Distinct from input-shape errors so the task-scoped combiner can treat a
    degenerate TASK as one unclustered (noise) group while a malformed input
    still fails loud.
    """


@dataclass(frozen=True)
class EpisodeOrder:
    """One episode's place in the representativeness ordering."""

    episode_index: int
    order_index: int
    mean_knn_distance: float
    cluster_id: int | None
    dist_to_midpoint: float | None


@dataclass(frozen=True)
class OrderingSidecar:
    """The episode-ordering sidecar contract consumed by Rust."""

    method: OrderingMethod
    k_neighbors: int
    episode_count: int
    cluster_histogram: list[int] | None
    noise_fraction: float | None
    episodes: list[EpisodeOrder]


@dataclass(frozen=True)
class ClusterQuality:
    """Cluster-size summary and whether it trips the degeneracy guard."""

    cluster_histogram: list[int]
    noise_fraction: float
    largest_cluster_fraction_of_non_noise: float
    is_degenerate: bool


@dataclass(frozen=True)
class HdbscanCandidate:
    """One HDBSCAN parameterization tried during the per-group sweep."""

    min_cluster_size: int
    min_samples: int
    cluster_selection_method: ClusterSelectionMethod
    allow_single_cluster: bool


@dataclass(frozen=True)
class _ScoredClustering:
    """A non-degenerate candidate result with its density-based validity."""

    candidate: HdbscanCandidate
    cluster_labels: Int32Vector
    quality: ClusterQuality
    relative_validity: float


def hdbscan_min_cluster_size(episode_count: int) -> int:
    """The smallest episode group we present as one behavior neighborhood.

    A product-chosen granularity floor, not a fitted parameter: it scales down
    to 5 for tiny task groups (so tail tasks can still form real clusters),
    reaches the historical 25-episode floor at 125 episodes, and keeps the 1%
    rule for very large groups — identical to the previous constants for every
    group of at least 125 episodes.
    """

    return max(5, min(25, episode_count // 5), episode_count // 100)


def _sweep_candidates(
    episode_count: int,
    allow_single_cluster: bool,
) -> tuple[HdbscanCandidate, ...]:
    """The per-group grid: min_samples x selection method x cluster size.

    ``min_samples`` (density smoothing) and the selection method are the
    data-drivable knobs. The multi-cluster tier keeps ``min_cluster_size`` at
    the product granularity floor; the single-cluster rescue asks "is this
    group one dominant behavior?", so its sizes are group-scale (at least half
    the group, or the historical large-group floor) — a small rescue size just
    carves a tiny core out of the blob and calls the rest noise. Sizes larger
    than the group are unclusterable by definition and are dropped, which also
    sidesteps hdbscan's everything-is-one-cluster quirk on tiny inputs. The
    grid is ordered most-conservative first so validity ties resolve toward
    smoother density estimates.
    """

    if allow_single_cluster:
        min_cluster_sizes = sorted(
            {
                candidate_size
                for candidate_size in (
                    max(25, episode_count // 100),
                    max(5, min(25, episode_count // 2)),
                )
                if candidate_size <= episode_count
            },
            reverse=True,
        )
        cluster_selection_methods: tuple[ClusterSelectionMethod, ...] = ("eom",)
    else:
        min_cluster_sizes = [
            candidate_size
            for candidate_size in (hdbscan_min_cluster_size(episode_count),)
            if candidate_size <= episode_count
        ]
        cluster_selection_methods = ("eom", "leaf")
    return tuple(
        HdbscanCandidate(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_method=cluster_selection_method,
            allow_single_cluster=allow_single_cluster,
        )
        for cluster_selection_method in cluster_selection_methods
        for min_cluster_size in min_cluster_sizes
        for min_samples in sorted(
            {min(min_samples, min_cluster_size) for min_samples in HDBSCAN_MIN_SAMPLES_GRID},
            reverse=True,
        )
    )


def _fit_scored_clustering(
    pca_vectors: Float32Matrix,
    candidate: HdbscanCandidate,
    clustering_cache: Memory,
) -> _ScoredClustering | None:
    """Fit one candidate; None when it fails or trips the degeneracy guard."""

    try:
        clusterer = HDBSCAN(
            min_cluster_size=candidate.min_cluster_size,
            min_samples=candidate.min_samples,
            cluster_selection_method=candidate.cluster_selection_method,
            allow_single_cluster=candidate.allow_single_cluster,
            # relative_validity_ is only computed over the generated MST.
            gen_min_span_tree=True,
            # Candidates with the same min_samples share the expensive
            # single-linkage computation; cluster selection stays cheap.
            memory=clustering_cache,
        ).fit(pca_vectors)
    except ValueError as clustering_error:
        logging.info("HDBSCAN %s failed: %s", candidate, clustering_error)
        return None
    cluster_labels = np.asarray(clusterer.labels_, dtype=np.int32)
    quality = summarize_cluster_quality(cluster_labels)
    if quality.is_degenerate:
        logging.info(
            "HDBSCAN %s degenerate: noise_fraction=%.6f histogram=%s",
            candidate,
            quality.noise_fraction,
            quality.cluster_histogram,
        )
        return None
    if quality.cluster_histogram and quality.cluster_histogram[-1] < candidate.min_cluster_size:
        # Guard against library quirks (e.g. tiny inputs lumped into one
        # sub-floor cluster): the granularity floor is an invariant.
        logging.info(
            "HDBSCAN %s returned a sub-floor cluster; histogram=%s",
            candidate,
            quality.cluster_histogram,
        )
        return None
    try:
        raw_relative_validity = float(clusterer.relative_validity_)
    except (ValueError, ZeroDivisionError) as validity_error:
        logging.info("HDBSCAN %s validity unavailable: %s", candidate, validity_error)
        raw_relative_validity = float("-inf")
    return _ScoredClustering(
        candidate=candidate,
        cluster_labels=cluster_labels,
        quality=quality,
        relative_validity=(
            raw_relative_validity if np.isfinite(raw_relative_validity) else float("-inf")
        ),
    )


def normalize_episode_vectors(episode_vectors: Float32Matrix) -> Float32Matrix:
    """Return defensively L2-normalized finite episode vectors."""

    vectors = np.asarray(episode_vectors, dtype=np.float32)
    if vectors.ndim != 2:
        raise EpisodeClusteringError("episode vectors must be a two-dimensional matrix")
    if vectors.shape[1] == 0:
        raise EpisodeClusteringError("episode vectors must have at least one component")
    if not np.all(np.isfinite(vectors)):
        raise EpisodeClusteringError("episode vectors must contain only finite values")

    vector_norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(vector_norms == 0.0):
        raise EpisodeClusteringError("episode vectors must not contain zero-length vectors")
    return np.asarray(vectors / vector_norms, dtype=np.float32)


def compute_mean_knn_distances(
    normalized_episode_vectors: Float32Matrix,
    requested_neighbor_count: int = ORDERING_K_NEIGHBORS,
) -> Float32Vector:
    """Compute the v0 mean cosine distance to each row's nearest other rows."""

    episode_count = normalized_episode_vectors.shape[0]
    effective_neighbor_count = min(requested_neighbor_count, max(0, episode_count - 1))
    if effective_neighbor_count == 0:
        return np.zeros(episode_count, dtype=np.float32)

    mean_distances = np.empty(episode_count, dtype=np.float32)
    rows_per_chunk = max(1, MAX_SIMILARITY_CHUNK_ELEMENTS // episode_count)
    transposed_vectors = normalized_episode_vectors.T

    for chunk_start in range(0, episode_count, rows_per_chunk):
        chunk_end = min(episode_count, chunk_start + rows_per_chunk)
        cosine_similarities = normalized_episode_vectors[chunk_start:chunk_end] @ transposed_vectors
        chunk_row_indices = np.arange(chunk_end - chunk_start)
        source_row_indices = np.arange(chunk_start, chunk_end)
        cosine_similarities[chunk_row_indices, source_row_indices] = -np.inf

        nearest_partition_start = episode_count - effective_neighbor_count
        nearest_similarities = np.partition(
            cosine_similarities,
            kth=nearest_partition_start,
            axis=1,
        )[:, nearest_partition_start:]
        mean_similarities = np.mean(nearest_similarities, axis=1, dtype=np.float32)
        mean_distances[chunk_start:chunk_end] = np.float32(1.0) - mean_similarities

    return mean_distances


def summarize_cluster_quality(cluster_labels: Int32Vector) -> ClusterQuality:
    """Summarize HDBSCAN labels and apply the required degeneracy thresholds."""

    episode_count = int(cluster_labels.size)
    non_noise_labels = cluster_labels[cluster_labels != -1]
    _, cluster_sizes = np.unique(non_noise_labels, return_counts=True)
    cluster_histogram = sorted((int(size) for size in cluster_sizes), reverse=True)
    noise_count = int(np.count_nonzero(cluster_labels == -1))
    noise_fraction = noise_count / episode_count if episode_count else 1.0
    non_noise_count = episode_count - noise_count
    largest_cluster_fraction = (
        cluster_histogram[0] / non_noise_count if non_noise_count and cluster_histogram else 1.0
    )
    # Degenerate only when there is no structure to rank: no clusters at all,
    # or noise beyond DEGENERATE_NOISE_FRACTION. A single dominant cluster is
    # NOT degenerate on its own — that is the "one main behavior + a few
    # anomalies" shape we want to keep (its HDBSCAN noise is the anomaly
    # bucket) — and neither is minority structure in a diffuse task.
    is_degenerate = not cluster_histogram or noise_fraction > DEGENERATE_NOISE_FRACTION
    return ClusterQuality(
        cluster_histogram=cluster_histogram,
        noise_fraction=noise_fraction,
        largest_cluster_fraction_of_non_noise=largest_cluster_fraction,
        is_degenerate=is_degenerate,
    )


def build_clustered_sidecar(
    episode_indices: Int64Vector,
    normalized_episode_vectors: Float32Matrix,
    mean_knn_distances: Float32Vector,
    cluster_labels: Int32Vector,
) -> OrderingSidecar:
    """Rank valid HDBSCAN labels by cluster size and original-space midpoint distance."""

    _validate_aligned_episode_arrays(
        episode_indices,
        normalized_episode_vectors,
        mean_knn_distances,
        cluster_labels,
    )
    cluster_quality = summarize_cluster_quality(cluster_labels)
    if cluster_quality.is_degenerate:
        raise EpisodeClusteringError("cannot rank a degenerate HDBSCAN clustering")

    cluster_sizes_by_label = {
        int(cluster_label): int(np.count_nonzero(cluster_labels == cluster_label))
        for cluster_label in np.unique(cluster_labels)
        if cluster_label != -1
    }
    cluster_labels_in_rank_order = sorted(
        cluster_sizes_by_label,
        key=lambda cluster_label: (-cluster_sizes_by_label[cluster_label], cluster_label),
    )

    cluster_midpoints: dict[int, Float32Vector] = {}
    distances_to_midpoint = np.empty(episode_indices.size, dtype=np.float32)
    for cluster_label in cluster_labels_in_rank_order:
        member_mask = cluster_labels == cluster_label
        midpoint = np.mean(normalized_episode_vectors[member_mask], axis=0, dtype=np.float32)
        midpoint_norm = float(np.linalg.norm(midpoint))
        if not np.isfinite(midpoint_norm) or midpoint_norm == 0.0:
            raise EpisodeClusteringError(f"cluster {cluster_label} has an invalid zero midpoint")
        normalized_midpoint = np.asarray(midpoint / midpoint_norm, dtype=np.float32)
        cluster_midpoints[cluster_label] = normalized_midpoint
        member_similarities = normalized_episode_vectors[member_mask] @ normalized_midpoint
        distances_to_midpoint[member_mask] = _cosine_distances(member_similarities)

    noise_mask = cluster_labels == -1
    if np.any(noise_mask):
        midpoint_matrix = np.stack(
            [cluster_midpoints[cluster_label] for cluster_label in cluster_labels_in_rank_order]
        )
        noise_similarities = normalized_episode_vectors[noise_mask] @ midpoint_matrix.T
        distances_to_midpoint[noise_mask] = np.min(
            _cosine_distances(noise_similarities),
            axis=1,
        )

    ranked_row_indices: list[int] = []
    for cluster_label in cluster_labels_in_rank_order:
        member_row_indices = np.flatnonzero(cluster_labels == cluster_label)
        ranked_row_indices.extend(
            sorted(
                (int(row_index) for row_index in member_row_indices),
                key=lambda row_index: (
                    float(distances_to_midpoint[row_index]),
                    int(episode_indices[row_index]),
                ),
            )
        )
    noise_row_indices = np.flatnonzero(noise_mask)
    ranked_row_indices.extend(
        sorted(
            (int(row_index) for row_index in noise_row_indices),
            key=lambda row_index: (
                float(distances_to_midpoint[row_index]),
                int(episode_indices[row_index]),
            ),
        )
    )

    episodes = [
        EpisodeOrder(
            episode_index=int(episode_indices[row_index]),
            order_index=order_index,
            mean_knn_distance=float(mean_knn_distances[row_index]),
            cluster_id=int(cluster_labels[row_index]),
            dist_to_midpoint=float(distances_to_midpoint[row_index]),
        )
        for order_index, row_index in enumerate(ranked_row_indices)
    ]
    return OrderingSidecar(
        method="hdbscan_v1",
        k_neighbors=ORDERING_K_NEIGHBORS,
        episode_count=int(episode_indices.size),
        cluster_histogram=cluster_quality.cluster_histogram,
        noise_fraction=cluster_quality.noise_fraction,
        episodes=episodes,
    )


def build_episode_ordering(
    episode_indices: Int64Vector,
    episode_vectors: Float32Matrix,
) -> OrderingSidecar:
    """Run the required HDBSCAN pipeline or fail without publishing an ordering."""

    normalized_episode_vectors = normalize_episode_vectors(episode_vectors)
    normalized_episode_indices = np.asarray(episode_indices, dtype=np.int64)
    if normalized_episode_indices.ndim != 1:
        raise EpisodeClusteringError("episode indices must be a one-dimensional array")
    if normalized_episode_indices.size != normalized_episode_vectors.shape[0]:
        raise EpisodeClusteringError("episode indices and vectors must have equal row counts")
    if np.unique(normalized_episode_indices).size != normalized_episode_indices.size:
        raise EpisodeClusteringError("episode indices must be unique")

    if normalized_episode_indices.size == 0:
        raise EpisodeClusteringError("HDBSCAN requires at least one episode vector")

    pca_component_count = min(
        PCA_MAX_COMPONENTS,
        normalized_episode_vectors.shape[1],
        normalized_episode_vectors.shape[0],
    )
    pca_vectors = PCA(n_components=pca_component_count, random_state=0).fit_transform(
        normalized_episode_vectors
    )

    # Sweep the per-group parameter grid and keep the non-degenerate candidate
    # with the best relative validity — hdbscan's fast approximation of DBCV,
    # a validity index built for density-based clusters (convexity scores like
    # silhouette are the wrong tool for HDBSCAN's cluster shapes). Multi-cluster
    # candidates are preferred outright so multi-mode groups keep their
    # sub-clusters; allow_single_cluster only rescues single-behavior groups
    # whose every multi-cluster candidate is degenerate, yielding ONE cluster
    # plus its anomaly (noise) bucket.
    episode_count = int(normalized_episode_indices.size)
    mean_knn_distances: Float32Vector | None = None
    with TemporaryDirectory(
        prefix="pareto-hdbscan-",
        ignore_cleanup_errors=True,
    ) as clustering_cache_directory:
        clustering_cache = Memory(location=clustering_cache_directory, verbose=0)
        for allow_single_cluster in (False, True):
            scored_clusterings = [
                scored_clustering
                for candidate in _sweep_candidates(episode_count, allow_single_cluster)
                if (
                    scored_clustering := _fit_scored_clustering(
                        pca_vectors,
                        candidate,
                        clustering_cache,
                    )
                )
                is not None
            ]
            # Stable sort: best validity first, then lower noise, then grid order.
            for scored_clustering in sorted(
                scored_clusterings,
                key=lambda scored: (-scored.relative_validity, scored.quality.noise_fraction),
            ):
                try:
                    if mean_knn_distances is None:
                        mean_knn_distances = compute_mean_knn_distances(normalized_episode_vectors)
                    ordering_sidecar = build_clustered_sidecar(
                        normalized_episode_indices,
                        normalized_episode_vectors,
                        mean_knn_distances,
                        scored_clustering.cluster_labels,
                    )
                except EpisodeClusteringError as midpoint_error:
                    logging.warning(
                        "HDBSCAN %s produced an unrankable clustering (%s); histogram=%s",
                        scored_clustering.candidate,
                        midpoint_error,
                        scored_clustering.quality.cluster_histogram,
                    )
                    continue
                logging.info(
                    "selected HDBSCAN %s: relative_validity=%.4f noise_fraction=%.4f histogram=%s",
                    scored_clustering.candidate,
                    scored_clustering.relative_validity,
                    scored_clustering.quality.noise_fraction,
                    scored_clustering.quality.cluster_histogram,
                )
                return ordering_sidecar

    raise DegenerateClusteringError(
        "all HDBSCAN attempts (multi-cluster sweep and single-cluster fallback) "
        "were invalid or degenerate"
    )


def build_task_scoped_ordering(
    episode_indices: Int64Vector,
    episode_vectors: Float32Matrix,
    task_by_episode: dict[int, str],
) -> OrderingSidecar:
    """Cluster WITHIN each task so no cluster ever spans tasks.

    Episodes are grouped by their task label ("" for untasked); the standard
    per-group pipeline runs on each group, cluster ids are namespaced to be
    globally unique, and every task group must produce a valid HDBSCAN result.
    Representativeness (mean kNN distance) is therefore measured within the task
    as well.

    The merged sidecar keeps one global ``order_index`` (0..n-1): task groups are
    concatenated largest-first, each already in its own ranked order, so the
    browse's cluster overview lists every task's clusters while each individual
    cluster stays single-task. Noise (-1) stays a single cross-task bucket (it is
    not a cluster). Uses whole-dataset clustering when there are no task labels
    to group by.
    """

    episode_indices_array = np.asarray(episode_indices, dtype=np.int64)
    episode_vectors_array = np.asarray(episode_vectors, dtype=np.float32)
    if episode_indices_array.ndim != 1:
        raise EpisodeClusteringError("episode indices must be a one-dimensional array")
    if episode_indices_array.size != episode_vectors_array.shape[0]:
        raise EpisodeClusteringError("episode indices and vectors must have equal row counts")
    if np.unique(episode_indices_array).size != episode_indices_array.size:
        raise EpisodeClusteringError("episode indices must be unique")
    if episode_indices_array.size == 0 or not task_by_episode:
        return build_episode_ordering(episode_indices_array, episode_vectors_array)

    rows_by_task_label: dict[str, list[int]] = {}
    for row_position in range(int(episode_indices_array.size)):
        task_label = task_by_episode.get(int(episode_indices_array[row_position]), "")
        rows_by_task_label.setdefault(task_label, []).append(row_position)

    # Largest task first, ties broken by label — a deterministic order that keeps
    # the most-populated tasks (and their clusters) toward the top of the browse.
    ordered_task_labels = sorted(
        rows_by_task_label,
        key=lambda task_label: (-len(rows_by_task_label[task_label]), task_label),
    )

    merged_episodes: list[EpisodeOrder] = []
    total_noise_count = 0
    next_cluster_id_base = 0
    for task_label in ordered_task_labels:
        group_rows = np.asarray(rows_by_task_label[task_label], dtype=np.int64)
        try:
            group_sidecar = build_episode_ordering(
                episode_indices_array[group_rows],
                episode_vectors_array[group_rows],
            )
        except DegenerateClusteringError:
            # A task too small (or too uniform) to sub-cluster joins the
            # UNCLUSTERED (noise) bucket whole — like anomaly noise in other
            # tasks — ranked within it by distance to its own task centroid.
            # A degenerate task never blocks the rest of the dataset's real
            # clusters. Input-shape errors still propagate.
            logging.warning(
                "task %r has no valid HDBSCAN clustering for %d episodes; "
                "placing the whole task in the unclustered bucket",
                task_label,
                int(group_rows.size),
            )
            for noise_episode in _noise_group_from_task_centroid(
                episode_indices_array[group_rows],
                episode_vectors_array[group_rows],
                order_index_base=len(merged_episodes),
            ):
                merged_episodes.append(noise_episode)
                total_noise_count += 1
            continue
        highest_local_cluster_id = -1
        for group_episode in group_sidecar.episodes:
            local_cluster_id = group_episode.cluster_id
            if local_cluster_id is None:
                raise EpisodeClusteringError(
                    f"task {task_label!r} returned an episode without an HDBSCAN cluster label"
                )
            if local_cluster_id < 0:
                global_cluster_id = -1
                distance_to_midpoint = group_episode.dist_to_midpoint
                total_noise_count += 1
            else:
                global_cluster_id = local_cluster_id + next_cluster_id_base
                distance_to_midpoint = group_episode.dist_to_midpoint
                highest_local_cluster_id = max(highest_local_cluster_id, local_cluster_id)
            merged_episodes.append(
                EpisodeOrder(
                    episode_index=group_episode.episode_index,
                    order_index=len(merged_episodes),
                    mean_knn_distance=group_episode.mean_knn_distance,
                    cluster_id=global_cluster_id,
                    dist_to_midpoint=distance_to_midpoint,
                )
            )
        next_cluster_id_base += highest_local_cluster_id + 1

    episode_count = int(episode_indices_array.size)
    merged_cluster_ids = np.asarray(
        [episode.cluster_id for episode in merged_episodes if episode.cluster_id is not None],
        dtype=np.int64,
    )
    non_noise_cluster_ids = merged_cluster_ids[merged_cluster_ids >= 0]
    if non_noise_cluster_ids.size == 0:
        # No task produced a single cluster: the dataset as a whole is
        # unclusterable and must fail loud, never publish clusterless.
        raise DegenerateClusteringError(
            "every task group's HDBSCAN clustering was invalid or degenerate"
        )
    _, cluster_sizes = np.unique(non_noise_cluster_ids, return_counts=True)
    merged_cluster_histogram = sorted((int(size) for size in cluster_sizes), reverse=True)
    return OrderingSidecar(
        method="hdbscan_v1",
        k_neighbors=ORDERING_K_NEIGHBORS,
        episode_count=episode_count,
        cluster_histogram=merged_cluster_histogram,
        noise_fraction=total_noise_count / episode_count if episode_count else 1.0,
        episodes=merged_episodes,
    )


def _noise_group_from_task_centroid(
    episode_indices: Int64Vector,
    episode_vectors: Float32Matrix,
    order_index_base: int,
) -> list[EpisodeOrder]:
    """Rank one degenerate task as noise (-1) by distance to its own centroid."""

    normalized_vectors = normalize_episode_vectors(episode_vectors)
    mean_knn_distances = compute_mean_knn_distances(normalized_vectors)
    centroid = np.mean(normalized_vectors, axis=0, dtype=np.float32)
    centroid_norm = float(np.linalg.norm(centroid))
    if not np.isfinite(centroid_norm) or centroid_norm == 0.0:
        raise EpisodeClusteringError("degenerate task has an invalid zero centroid")
    normalized_centroid = np.asarray(centroid / centroid_norm, dtype=np.float32)
    distances_to_centroid = _cosine_distances(normalized_vectors @ normalized_centroid)

    ranked_row_indices = sorted(
        range(int(episode_indices.size)),
        key=lambda row_index: (
            float(distances_to_centroid[row_index]),
            int(episode_indices[row_index]),
        ),
    )
    return [
        EpisodeOrder(
            episode_index=int(episode_indices[row_index]),
            order_index=order_index_base + group_position,
            mean_knn_distance=float(mean_knn_distances[row_index]),
            cluster_id=-1,
            dist_to_midpoint=float(distances_to_centroid[row_index]),
        )
        for group_position, row_index in enumerate(ranked_row_indices)
    ]


def _validate_aligned_episode_arrays(
    episode_indices: Int64Vector,
    normalized_episode_vectors: Float32Matrix,
    mean_knn_distances: Float32Vector,
    cluster_labels: Int32Vector,
) -> None:
    expected_episode_count = episode_indices.size
    if episode_indices.ndim != 1:
        raise EpisodeClusteringError("episode indices must be one-dimensional")
    if normalized_episode_vectors.ndim != 2:
        raise EpisodeClusteringError("episode vectors must be two-dimensional")
    if mean_knn_distances.ndim != 1 or cluster_labels.ndim != 1:
        raise EpisodeClusteringError("episode scores and cluster labels must be one-dimensional")
    if not (
        normalized_episode_vectors.shape[0]
        == mean_knn_distances.size
        == cluster_labels.size
        == expected_episode_count
    ):
        raise EpisodeClusteringError("episode arrays must have equal row counts")


def _cosine_distances(
    cosine_similarities: Float32Vector | Float32Matrix,
) -> NDArray[np.float32]:
    clipped_similarities = np.clip(cosine_similarities, -1.0, 1.0)
    return np.asarray(np.float32(1.0) - clipped_similarities, dtype=np.float32)

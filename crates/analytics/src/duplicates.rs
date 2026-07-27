use std::collections::BTreeMap;

use nonempty::NonEmpty;
use pareto_index::{OpenedIndex, unit_cosine};

use crate::episode_selection::EpisodeSelection;
use crate::error::AnalyticsError;
use crate::pooled::{PooledEpisodeVector, ensure_pairwise_scan_size, load_pooled_episode_vectors};
use crate::threshold::SimilarityThreshold;

/// A group of near-duplicate episodes (transitively connected by pairwise
/// pooled-vector similarity above the threshold).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct DuplicateGroup {
    /// Members in ascending episode order; always at least two.
    pub episode_indices: DuplicateEpisodeIndices,
    /// Mean cosine over ALL member pairs (including pairs that fell below
    /// the threshold but were pulled in transitively).
    pub mean_pairwise_similarity: f32,
}

/// Episode indices belonging to one duplicate group. One explicit first
/// member plus a non-empty remainder proves every group contains at least two.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuplicateEpisodeIndices {
    first: u32,
    remainder: NonEmpty<u32>,
}

impl serde::Serialize for DuplicateEpisodeIndices {
    fn serialize<Serializer>(
        &self,
        serializer: Serializer,
    ) -> Result<Serializer::Ok, Serializer::Error>
    where
        Serializer: serde::Serializer,
    {
        serializer.collect_seq(self.iter())
    }
}

impl DuplicateEpisodeIndices {
    fn from_sorted_indices(episode_indices: Vec<u32>) -> Option<Self> {
        let mut episode_indices = episode_indices.into_iter();
        let first = episode_indices.next()?;
        let remainder = NonEmpty::collect(episode_indices)?;
        Some(Self { first, remainder })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        1 + self.remainder.len()
    }

    /// Always false because duplicate groups contain at least two members.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        std::iter::once(self.first).chain(self.remainder.iter().copied())
    }

    #[must_use]
    pub const fn first(&self) -> u32 {
        self.first
    }

    #[must_use]
    pub fn into_vec(self) -> Vec<u32> {
        std::iter::once(self.first).chain(self.remainder).collect()
    }
}

/// Finds groups of near-duplicate episodes by brute-force pairwise cosine
/// over the all-cameras pooled vectors (a caller-side default threshold of
/// `0.97` works well in practice).
///
/// Pairs at or above the threshold are merged with union-find, so groups are
/// TRANSITIVE closures: A~B and B~C group {A, B, C} even when A and C fall
/// below the threshold. Groups of two or more episodes are returned sorted by
/// size (descending), ties by their smallest episode index.
///
/// The scan is O(n^2) in the episode count — fine at dataset scale, and
/// guarded: more than 20 000 episodes are refused with
/// [`AnalyticsError::TooManyEpisodes`].
///
/// # Errors
///
/// Returns [`AnalyticsError::TooManyEpisodes`] above the scan guard,
/// [`AnalyticsError::EpisodeEmbeddingsUnavailable`] when the index holds no
/// pooled vectors, and [`AnalyticsError::Internal`] on storage, decoding, or
/// background-task failures.
pub async fn find_duplicate_episodes(
    index: &OpenedIndex,
    threshold: SimilarityThreshold,
) -> Result<Vec<DuplicateGroup>, AnalyticsError> {
    find_duplicate_episodes_in_selection(index, threshold, &EpisodeSelection::All).await
}

/// Finds duplicate groups using only episodes in `selection`.
///
/// # Errors
///
/// Returns the same pooled-vector loading, scan-size, and background-task
/// errors as [`find_duplicate_episodes`].
pub async fn find_duplicate_episodes_in_selection(
    index: &OpenedIndex,
    threshold: SimilarityThreshold,
    selection: &EpisodeSelection,
) -> Result<Vec<DuplicateGroup>, AnalyticsError> {
    let mut pooled_vectors = load_pooled_episode_vectors(index).await?;
    pooled_vectors.retain(|pooled| selection.includes(pooled.episode_index));
    ensure_pairwise_scan_size(pooled_vectors.len())?;
    // The O(n^2 * d) pairwise scan can pin a runtime worker for minutes at
    // scale; run it on the blocking pool so async workers stay responsive.
    tokio::task::spawn_blocking(move || group_by_pairwise_similarity(&pooled_vectors, threshold))
        .await
        .map_err(AnalyticsError::from_join_error)
}

/// Pure grouping core over already-loaded pooled vectors.
fn group_by_pairwise_similarity(
    pooled_vectors: &[PooledEpisodeVector],
    threshold: SimilarityThreshold,
) -> Vec<DuplicateGroup> {
    let episode_count = pooled_vectors.len();
    let mut union_find = UnionFind::new(episode_count);
    for left in 0..episode_count {
        for right in (left + 1)..episode_count {
            let similarity =
                unit_cosine(&pooled_vectors[left].vector, &pooled_vectors[right].vector);
            if similarity >= threshold.value() {
                union_find.union(left, right);
            }
        }
    }

    let mut members_by_root: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for position in 0..episode_count {
        members_by_root
            .entry(union_find.find(position))
            .or_default()
            .push(position);
    }

    let mut duplicate_groups: Vec<DuplicateGroup> = members_by_root
        .into_values()
        .filter(|members| members.len() >= 2)
        .filter_map(|members| {
            let episode_indices: Vec<u32> = members
                .iter()
                .map(|&position| pooled_vectors[position].episode_index)
                .collect();
            let episode_indices = DuplicateEpisodeIndices::from_sorted_indices(episode_indices)?;
            Some(DuplicateGroup {
                mean_pairwise_similarity: mean_pairwise_similarity(pooled_vectors, &members),
                episode_indices,
            })
        })
        .collect();
    // Size descending; ties by the smallest member episode so the order is
    // deterministic.
    duplicate_groups.sort_by(|left, right| {
        right
            .episode_indices
            .len()
            .cmp(&left.episode_indices.len())
            .then(
                left.episode_indices
                    .first()
                    .cmp(&right.episode_indices.first()),
            )
    });
    duplicate_groups
}

/// Mean cosine over all `C(n, 2)` member pairs of one group.
fn mean_pairwise_similarity(pooled_vectors: &[PooledEpisodeVector], members: &[usize]) -> f32 {
    let mut similarity_sum = 0.0_f64;
    let mut pair_count = 0_u64;
    for (offset, &left) in members.iter().enumerate() {
        for &right in &members[offset + 1..] {
            similarity_sum += f64::from(unit_cosine(
                &pooled_vectors[left].vector,
                &pooled_vectors[right].vector,
            ));
            pair_count += 1;
        }
    }
    if pair_count == 0 {
        return 0.0;
    }
    // Pair counts are small; the casts round, they cannot mislead.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    {
        (similarity_sum / pair_count as f64) as f32
    }
}

/// Minimal union-find with path halving (well-known algorithm; a dependency
/// would cost more than these ~25 lines).
struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(element_count: usize) -> Self {
        Self {
            parent: (0..element_count).collect(),
        }
    }

    fn find(&mut self, element: usize) -> usize {
        let mut current = element;
        while self.parent[current] != current {
            self.parent[current] = self.parent[self.parent[current]];
            current = self.parent[current];
        }
        current
    }

    fn union(&mut self, left: usize, right: usize) {
        let left_root = self.find(left);
        let right_root = self.find(right);
        if left_root != right_root {
            // Always attach the larger root under the smaller one so group
            // roots are deterministic regardless of union order.
            self.parent[left_root.max(right_root)] = left_root.min(right_root);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pooled(episode_index: u32, vector: Vec<f32>) -> PooledEpisodeVector {
        PooledEpisodeVector {
            episode_index,
            vector,
        }
    }

    #[test]
    fn identical_vectors_group_and_distinct_vectors_do_not() {
        let pooled_vectors = vec![
            pooled(0, vec![1.0, 0.0, 0.0]),
            pooled(1, vec![1.0, 0.0, 0.0]),
            pooled(2, vec![0.0, 1.0, 0.0]),
            pooled(3, vec![0.0, 1.0, 0.0]),
            pooled(4, vec![0.0, 0.0, 1.0]),
        ];
        let threshold = SimilarityThreshold::parse(0.97).expect("valid threshold");
        let groups = group_by_pairwise_similarity(&pooled_vectors, threshold);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].episode_indices.iter().collect::<Vec<_>>(), [0, 1]);
        assert_eq!(groups[1].episode_indices.iter().collect::<Vec<_>>(), [2, 3]);
        for group in &groups {
            assert!((group.mean_pairwise_similarity - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn groups_sort_by_size_descending() {
        let pooled_vectors = vec![
            pooled(0, vec![1.0, 0.0]),
            pooled(1, vec![0.0, 1.0]),
            pooled(2, vec![0.0, 1.0]),
            pooled(3, vec![0.0, 1.0]),
            pooled(4, vec![1.0, 0.0]),
        ];
        let threshold = SimilarityThreshold::parse(0.97).expect("valid threshold");
        let groups = group_by_pairwise_similarity(&pooled_vectors, threshold);
        assert_eq!(groups.len(), 2);
        assert_eq!(
            groups[0].episode_indices.iter().collect::<Vec<_>>(),
            [1, 2, 3]
        );
        assert_eq!(groups[1].episode_indices.iter().collect::<Vec<_>>(), [0, 4]);
    }

    #[test]
    fn similarity_below_the_threshold_yields_no_groups() {
        // cos = 0.9 exactly: [1, 0] vs [0.9, sqrt(1 - 0.81)].
        let second_component = (1.0_f32 - 0.81).sqrt();
        let pooled_vectors = vec![
            pooled(0, vec![1.0, 0.0]),
            pooled(1, vec![0.9, second_component]),
        ];
        let strict = SimilarityThreshold::parse(0.97).expect("valid threshold");
        assert!(group_by_pairwise_similarity(&pooled_vectors, strict).is_empty());
        // The same pair groups once the threshold drops below its similarity.
        let lenient = SimilarityThreshold::parse(0.5).expect("valid threshold");
        let groups = group_by_pairwise_similarity(&pooled_vectors, lenient);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].episode_indices.iter().collect::<Vec<_>>(), [0, 1]);
        assert!((groups[0].mean_pairwise_similarity - 0.9).abs() < 1e-5);
    }

    #[test]
    fn transitive_chains_merge_into_one_group() {
        // 0 ~ 1 and 1 ~ 2 but 0 !~ 2: union-find must still group all three.
        let angle_step = 20.0_f32.to_radians();
        let vector_at = |angle: f32| vec![angle.cos(), angle.sin()];
        let pooled_vectors = vec![
            pooled(0, vector_at(0.0)),
            pooled(1, vector_at(angle_step)),
            pooled(2, vector_at(2.0 * angle_step)),
        ];
        // cos(20 deg) ~ 0.94 >= 0.93; cos(40 deg) ~ 0.77 < 0.93.
        let threshold = SimilarityThreshold::parse(0.93).expect("valid threshold");
        let groups = group_by_pairwise_similarity(&pooled_vectors, threshold);
        assert_eq!(groups.len(), 1);
        assert_eq!(
            groups[0].episode_indices.iter().collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert!(
            groups[0].mean_pairwise_similarity < 0.97,
            "the mean includes the below-threshold transitive pair"
        );
    }
}

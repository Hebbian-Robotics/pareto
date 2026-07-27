//! Index-time episode SAMPLING: choosing a representative SUBSET of a dataset's
//! episodes to index when the full set is too large to embed.
//!
//! Sampling only decides WHICH episodes are indexed; it never renumbers them.
//! Every selected episode keeps its DATASET-NATIVE `episode_index` throughout
//! the build (frames/episode tables, sidecars, consistency), so search results,
//! rerun export, raw-dataset lookups, and the viewer keep working. Selection is
//! fully DETERMINISTIC — no RNG — so re-running a build over the same dataset
//! picks the same subset.

use std::collections::HashMap;

use crate::error::IndexError;

/// How to choose which episodes to index when [`EpisodeSampleSpec`] caps the
/// build to a maximum episode count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EpisodeSampleStrategy {
    /// The first N episodes in native episode-index order (a prefix).
    First,
    /// N episodes evenly spaced across the whole ordered set: a deterministic
    /// even stride (`floor(i * len / N)` for `i in 0..N`), no RNG.
    Uniform,
    /// N episodes allocated across the dataset's tasks PROPORTIONALLY to each
    /// task's size (largest-remainder method), then even-strided within each
    /// task. Reduces to [`EpisodeSampleStrategy::Uniform`] when the dataset has
    /// a single task (or none). The default.
    #[default]
    StratifiedByTask,
    /// Like [`EpisodeSampleStrategy::StratifiedByTask`], but within each task
    /// group the even stride runs over the group's episodes sorted by LENGTH
    /// (frame count) instead of native order. Striding the length-sorted order
    /// samples the group's empirical length quantiles evenly, so the subset
    /// preserves the episode-length distribution (including short/long
    /// outliers) as closely as a deterministic sample can — the right choice
    /// when the sampled subset feeds distribution-sensitive analytics such as
    /// the consistency report.
    StratifiedByTaskAndLength,
}

/// A validated index-time sampling spec: EITHER a global episode budget
/// distributed across tasks by a [`EpisodeSampleStrategy`], OR a per-task cap
/// that keeps at most N episodes from EVERY task group. The two modes are
/// mutually exclusive by construction (an enum), so a spec can never be both or
/// neither. Construct with [`EpisodeSampleSpec::new`] (total budget) or
/// [`EpisodeSampleSpec::per_task`] (per-task cap); downstream code trusts the
/// refined value and never re-checks it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpisodeSampleSpec {
    mode: SampleMode,
}

/// The two mutually-exclusive sampling modes (see [`EpisodeSampleSpec`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SampleMode {
    /// Index at most `max_episodes` total, distributed by `strategy`.
    Total {
        max_episodes: usize,
        strategy: EpisodeSampleStrategy,
    },
    /// Index at most `max_per_task` episodes from EACH task group, keeping every
    /// group. Within a group the kept episodes are even-strided over LENGTH
    /// order (so a group's length quantiles are covered), matching
    /// [`EpisodeSampleStrategy::StratifiedByTaskAndLength`]. There is no global
    /// cap: the total indexed is `sum over groups of min(max_per_task, size)`.
    /// This maximizes TASK/INSTRUCTION diversity — the right choice for
    /// exploring datasets with many distinct instructions.
    PerTask { max_per_task: usize },
}

impl EpisodeSampleSpec {
    /// Builds a TOTAL-budget spec, rejecting a non-positive cap.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::InvalidConfig`] when `max_episodes` is `0`.
    pub fn new(max_episodes: usize, strategy: EpisodeSampleStrategy) -> Result<Self, IndexError> {
        if max_episodes < 1 {
            return Err(IndexError::InvalidConfig {
                detail: format!("max_episodes must be at least 1, got {max_episodes}"),
            });
        }
        Ok(Self {
            mode: SampleMode::Total {
                max_episodes,
                strategy,
            },
        })
    }

    /// Builds a PER-TASK-cap spec (at most `max_per_task` episodes per task
    /// group), rejecting a non-positive cap.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::InvalidConfig`] when `max_per_task` is `0`.
    pub fn per_task(max_per_task: usize) -> Result<Self, IndexError> {
        if max_per_task < 1 {
            return Err(IndexError::InvalidConfig {
                detail: format!("max_per_task must be at least 1, got {max_per_task}"),
            });
        }
        Ok(Self {
            mode: SampleMode::PerTask { max_per_task },
        })
    }

    /// The global maximum episodes (total-budget mode), or `None` in per-task
    /// mode.
    #[must_use]
    pub fn max_episodes(&self) -> Option<usize> {
        match self.mode {
            SampleMode::Total { max_episodes, .. } => Some(max_episodes),
            SampleMode::PerTask { .. } => None,
        }
    }

    /// The per-task cap (per-task mode), or `None` in total-budget mode.
    #[must_use]
    pub fn max_per_task(&self) -> Option<usize> {
        match self.mode {
            SampleMode::PerTask { max_per_task } => Some(max_per_task),
            SampleMode::Total { .. } => None,
        }
    }

    /// The distribution strategy (total-budget mode), or `None` in per-task
    /// mode (which always length-strides within each group).
    #[must_use]
    pub fn strategy(&self) -> Option<EpisodeSampleStrategy> {
        match self.mode {
            SampleMode::Total { strategy, .. } => Some(strategy),
            SampleMode::PerTask { .. } => None,
        }
    }
}

/// One candidate episode for sampling: its native dataset index and the
/// task-group key it belongs to.
///
/// The task key is EVERY task of the episode joined (see
/// [`episode_task_group_key`]), so a single-task episode groups by its one task
/// and a multi-task episode forms its own group keyed by the exact task set.
/// This keeps each episode in exactly one group, which the proportional
/// allocation needs.
pub struct SampleCandidate {
    pub episode_index: u32,
    pub task_group_key: String,
    /// Episode length in frames, used only by
    /// [`EpisodeSampleStrategy::StratifiedByTaskAndLength`] to sample each
    /// task group's length quantiles evenly.
    pub length_frames: u64,
}

/// The task-group key of an episode: its tasks joined with `'\n'` (empty when
/// the episode declares no task). Mirrors the frames-table `task` column
/// convention so an episode's task identity is represented one way across the
/// codebase.
pub fn episode_task_group_key(episode_tasks: &[String]) -> String {
    episode_tasks.join("\n")
}

/// Selects up to `spec.max_episodes()` native episode indices from `candidates`
/// (given in native episode-index order) per the strategy, returned SORTED
/// ascending. When the cap is at least the candidate count, every candidate's
/// index is returned (nothing to drop).
pub fn select_sampled_episode_indices(
    candidates: &[SampleCandidate],
    spec: EpisodeSampleSpec,
) -> Vec<u32> {
    let selected_positions = match spec.mode {
        SampleMode::Total {
            max_episodes,
            strategy,
        } => total_budget_positions(candidates, max_episodes, strategy),
        SampleMode::PerTask { max_per_task } => per_task_cap_positions(candidates, max_per_task),
    };
    let mut selected_indices: Vec<u32> = selected_positions
        .into_iter()
        .map(|position| candidates[position].episode_index)
        .collect();
    selected_indices.sort_unstable();
    selected_indices
}

/// Positions selected under a TOTAL episode budget: every candidate when the
/// cap is at least the candidate count, else the strategy's chosen subset.
fn total_budget_positions(
    candidates: &[SampleCandidate],
    max_episodes: usize,
    strategy: EpisodeSampleStrategy,
) -> Vec<usize> {
    if candidates.len() <= max_episodes {
        return (0..candidates.len()).collect();
    }
    match strategy {
        EpisodeSampleStrategy::First => (0..max_episodes).collect(),
        EpisodeSampleStrategy::Uniform => even_stride_positions(candidates.len(), max_episodes),
        EpisodeSampleStrategy::StratifiedByTask => {
            stratified_by_task_positions(candidates, max_episodes, WithinGroupOrder::Native)
        }
        EpisodeSampleStrategy::StratifiedByTaskAndLength => {
            stratified_by_task_positions(candidates, max_episodes, WithinGroupOrder::ByLength)
        }
    }
}

/// Positions selected under a PER-TASK cap: from each task group keep at most
/// `max_per_task` episodes, even-strided over the group's LENGTH order (so the
/// group's length quantiles are covered, including short/long outliers). Every
/// group is represented; there is no global cap. Maximizes task/instruction
/// diversity.
fn per_task_cap_positions(candidates: &[SampleCandidate], max_per_task: usize) -> Vec<usize> {
    let mut group_index_by_key: HashMap<&str, usize> = HashMap::new();
    let mut group_positions: Vec<Vec<usize>> = Vec::new();
    for (position, candidate) in candidates.iter().enumerate() {
        if let Some(&group_index) = group_index_by_key.get(candidate.task_group_key.as_str()) {
            group_positions[group_index].push(position);
        } else {
            group_index_by_key.insert(candidate.task_group_key.as_str(), group_positions.len());
            group_positions.push(vec![position]);
        }
    }

    let mut selected_positions = Vec::new();
    for positions_in_group in &mut group_positions {
        // Stable ascending length; position is the deterministic tie-breaker.
        positions_in_group.sort_by_key(|&position| candidates[position].length_frames);
        let keep = max_per_task.min(positions_in_group.len());
        for stride_ordinal in even_stride_positions(positions_in_group.len(), keep) {
            selected_positions.push(positions_in_group[stride_ordinal]);
        }
    }
    selected_positions
}

/// `count` positions evenly spaced across `0..len` by a deterministic even
/// stride: `floor(i * len / count)` for `i in 0..count`. Requires
/// `count <= len`; the positions are strictly increasing and distinct because
/// `len / count >= 1`. `count == 0` yields an empty vec.
fn even_stride_positions(len: usize, count: usize) -> Vec<usize> {
    (0..count)
        .map(|selection_ordinal| selection_ordinal * len / count)
        .collect()
}

/// The order a task group's episodes are strided over when picking its share.
#[derive(Clone, Copy)]
enum WithinGroupOrder {
    /// Native episode-index order (the stratified-by-task behavior).
    Native,
    /// Ascending episode length (frames), ties broken by native order. Striding
    /// this order samples the group's length quantiles evenly.
    ByLength,
}

/// Positions selected by the stratified-by-task strategies: group the candidate
/// positions by task-group key (groups ordered by first appearance, i.e. native
/// order), allocate `max_episodes` across the groups PROPORTIONALLY to their
/// size via the largest-remainder method, then pick each group's share by an
/// even stride within that group, striding the given `within_group_order`.
fn stratified_by_task_positions(
    candidates: &[SampleCandidate],
    max_episodes: usize,
    within_group_order: WithinGroupOrder,
) -> Vec<usize> {
    let mut group_index_by_key: HashMap<&str, usize> = HashMap::new();
    let mut group_positions: Vec<Vec<usize>> = Vec::new();
    for (position, candidate) in candidates.iter().enumerate() {
        if let Some(&group_index) = group_index_by_key.get(candidate.task_group_key.as_str()) {
            group_positions[group_index].push(position);
        } else {
            group_index_by_key.insert(candidate.task_group_key.as_str(), group_positions.len());
            group_positions.push(vec![position]);
        }
    }

    let group_sizes: Vec<usize> = group_positions.iter().map(Vec::len).collect();
    let allocation = largest_remainder_allocation(&group_sizes, max_episodes);

    let mut selected_positions = Vec::with_capacity(max_episodes);
    for (group_index, positions_in_group) in group_positions.iter_mut().enumerate() {
        if let WithinGroupOrder::ByLength = within_group_order {
            // Stable ascending length; the position itself is the deterministic
            // tie-breaker (stable sort keeps native order among equal lengths).
            positions_in_group.sort_by_key(|&position| candidates[position].length_frames);
        }
        for stride_ordinal in
            even_stride_positions(positions_in_group.len(), allocation[group_index])
        {
            selected_positions.push(positions_in_group[stride_ordinal]);
        }
    }
    selected_positions
}

/// Allocates `total_to_allocate` slots across groups of the given `sizes`
/// PROPORTIONALLY to each size, using the largest-remainder (Hamilton) method:
/// each group gets `floor(total_to_allocate * size / total_size)`, then the
/// leftover slots go one each to the groups with the largest fractional
/// remainders. Ties break by larger group size, then lower group index, so the
/// result is deterministic. Each group's allocation never exceeds its size (a
/// group cannot yield more episodes than it has).
///
/// Requires `total_to_allocate <= total_size`; the returned allocations then sum
/// to exactly `total_to_allocate`.
fn largest_remainder_allocation(sizes: &[usize], total_to_allocate: usize) -> Vec<usize> {
    let total_size: usize = sizes.iter().sum();
    if total_size == 0 {
        return vec![0; sizes.len()];
    }

    let total_size_u128 = total_size as u128;
    let mut allocation = Vec::with_capacity(sizes.len());
    // (group_index, remainder, size) for distributing the leftover slots.
    let mut remainders: Vec<(usize, u128, usize)> = Vec::with_capacity(sizes.len());
    let mut allocated_so_far = 0_usize;
    for (group_index, &size) in sizes.iter().enumerate() {
        let exact_numerator = total_to_allocate as u128 * size as u128;
        // floor(exact) fits usize: it is <= size (since total_to_allocate <= total_size).
        let floor_quota = (exact_numerator / total_size_u128) as usize;
        let remainder = exact_numerator % total_size_u128;
        allocation.push(floor_quota);
        allocated_so_far += floor_quota;
        remainders.push((group_index, remainder, size));
    }

    let mut leftover = total_to_allocate.saturating_sub(allocated_so_far);
    remainders.sort_by(|left, right| {
        right
            .1
            .cmp(&left.1)
            .then_with(|| right.2.cmp(&left.2))
            .then_with(|| left.0.cmp(&right.0))
    });
    for &(group_index, _remainder, size) in &remainders {
        if leftover == 0 {
            break;
        }
        if allocation[group_index] < size {
            allocation[group_index] += 1;
            leftover -= 1;
        }
    }
    allocation
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(episode_index: u32, task: &str) -> SampleCandidate {
        // Length equals the index so length order matches native order unless a
        // test overrides it explicitly.
        candidate_with_length(episode_index, task, u64::from(episode_index))
    }

    fn candidate_with_length(
        episode_index: u32,
        task: &str,
        length_frames: u64,
    ) -> SampleCandidate {
        SampleCandidate {
            episode_index,
            task_group_key: task.to_owned(),
            length_frames,
        }
    }

    /// Native, non-contiguous indices (an exported subset can start at nonzero
    /// and skip values) all sharing one task.
    fn single_task_candidates(episode_indices: &[u32]) -> Vec<SampleCandidate> {
        episode_indices
            .iter()
            .map(|&episode_index| candidate(episode_index, "pick the brick"))
            .collect()
    }

    #[test]
    fn new_rejects_a_zero_cap_and_accepts_a_positive_one() {
        let rejected = EpisodeSampleSpec::new(0, EpisodeSampleStrategy::Uniform)
            .expect_err("a zero cap must be rejected");
        assert!(matches!(rejected, IndexError::InvalidConfig { .. }));

        let accepted = EpisodeSampleSpec::new(3, EpisodeSampleStrategy::First)
            .expect("a positive cap must be accepted");
        assert_eq!(accepted.max_episodes(), Some(3));
        assert_eq!(accepted.strategy(), Some(EpisodeSampleStrategy::First));
        assert_eq!(accepted.max_per_task(), None);
    }

    #[test]
    fn per_task_rejects_a_zero_cap_and_exposes_its_mode() {
        let rejected =
            EpisodeSampleSpec::per_task(0).expect_err("a zero per-task cap must be rejected");
        assert!(matches!(rejected, IndexError::InvalidConfig { .. }));

        let accepted = EpisodeSampleSpec::per_task(5).expect("a positive per-task cap");
        assert_eq!(accepted.max_per_task(), Some(5));
        assert_eq!(accepted.max_episodes(), None);
        assert_eq!(accepted.strategy(), None);
    }

    #[test]
    fn per_task_caps_each_group_and_keeps_every_group() {
        // Task A: 10 episodes, task B: 3, task C: 1. Cap 5 per task ->
        // A contributes 5, B contributes 3 (only has 3), C contributes 1 => 9.
        let mut candidates = Vec::new();
        candidates.extend((0..10).map(|episode_index| candidate(episode_index, "a")));
        candidates.extend((10..13).map(|episode_index| candidate(episode_index, "b")));
        candidates.extend(std::iter::once(candidate(13, "c")));
        let spec = EpisodeSampleSpec::per_task(5).expect("spec");

        let selected = select_sampled_episode_indices(&candidates, spec);
        let from_a = selected.iter().filter(|&&i| i < 10).count();
        let from_b = selected.iter().filter(|&&i| (10..13).contains(&i)).count();
        let from_c = selected.iter().filter(|&&i| i == 13).count();
        assert_eq!((from_a, from_b, from_c), (5, 3, 1));
        assert_eq!(selected.len(), 9);
        assert!(
            selected.windows(2).all(|pair| pair[0] < pair[1]),
            "selected indices sorted ascending and distinct: {selected:?}"
        );
    }

    #[test]
    fn per_task_strides_each_group_by_length_quantiles() {
        // One task, 10 episodes; native order is NOT length order. Cap 5 per
        // task must stride the LENGTH-sorted order (same as task-and-length).
        let lengths = [900_u64, 100, 500, 300, 950, 200, 700, 400, 800, 600];
        let candidates: Vec<SampleCandidate> = lengths
            .iter()
            .enumerate()
            .map(|(episode_index, &length_frames)| {
                let episode_index = u32::try_from(episode_index).expect("small test index");
                candidate_with_length(episode_index, "fold", length_frames)
            })
            .collect();
        let spec = EpisodeSampleSpec::per_task(5).expect("spec");

        let selected = select_sampled_episode_indices(&candidates, spec);
        let mut selected_lengths: Vec<u64> =
            selected.iter().map(|&i| lengths[i as usize]).collect();
        selected_lengths.sort_unstable();
        assert_eq!(selected_lengths, vec![100, 300, 500, 700, 900]);
    }

    #[test]
    fn per_task_keeps_all_when_every_group_is_under_the_cap() {
        let mut candidates = Vec::new();
        candidates.extend((0..3).map(|episode_index| candidate(episode_index, "a")));
        candidates.extend((3..5).map(|episode_index| candidate(episode_index, "b")));
        let spec = EpisodeSampleSpec::per_task(5).expect("spec");
        assert_eq!(
            select_sampled_episode_indices(&candidates, spec),
            vec![0, 1, 2, 3, 4],
            "when no group exceeds the cap every episode is kept"
        );
    }

    #[test]
    fn strategy_default_is_stratified_by_task() {
        assert_eq!(
            EpisodeSampleStrategy::default(),
            EpisodeSampleStrategy::StratifiedByTask
        );
    }

    #[test]
    fn a_cap_at_or_above_the_candidate_count_keeps_every_native_index() {
        let candidates = single_task_candidates(&[5, 6, 7]);
        for cap in [3, 4, 100] {
            let spec = EpisodeSampleSpec::new(cap, EpisodeSampleStrategy::Uniform).expect("spec");
            assert_eq!(
                select_sampled_episode_indices(&candidates, spec),
                vec![5, 6, 7],
                "cap {cap} >= 3 candidates keeps all"
            );
        }
    }

    #[test]
    fn first_takes_the_native_prefix() {
        let candidates = single_task_candidates(&[10, 11, 12, 13, 14, 15]);
        let spec = EpisodeSampleSpec::new(3, EpisodeSampleStrategy::First).expect("spec");
        assert_eq!(
            select_sampled_episode_indices(&candidates, spec),
            vec![10, 11, 12],
            "first picks the first N in native order"
        );
    }

    #[test]
    fn uniform_is_even_strided_across_the_whole_set() {
        // 10 episodes, pick 5 -> stride 2 -> positions 0,2,4,6,8.
        let candidates = single_task_candidates(&(0..10).collect::<Vec<u32>>());
        let spec = EpisodeSampleSpec::new(5, EpisodeSampleStrategy::Uniform).expect("spec");
        let selected = select_sampled_episode_indices(&candidates, spec);
        assert_eq!(selected, vec![0, 2, 4, 6, 8]);

        // The stride between consecutive picks stays even (differs by at most 1).
        let strides: Vec<u32> = selected.windows(2).map(|pair| pair[1] - pair[0]).collect();
        let min_stride = *strides.iter().min().expect("strides");
        let max_stride = *strides.iter().max().expect("strides");
        assert!(
            max_stride - min_stride <= 1,
            "uniform strides {strides:?} must be even (within 1 of each other)"
        );
    }

    #[test]
    fn uniform_maps_positions_through_native_indices() {
        // Non-contiguous native indices, 5 candidates, pick 3: even-stride
        // positions floor(i*5/3) = 0,1,3 -> native indices 20,22,26.
        let candidates = single_task_candidates(&[20, 22, 24, 26, 28]);
        let spec = EpisodeSampleSpec::new(3, EpisodeSampleStrategy::Uniform).expect("spec");
        assert_eq!(
            select_sampled_episode_indices(&candidates, spec),
            vec![20, 22, 26],
            "uniform selects native indices, never renumbering to 0..N"
        );
    }

    #[test]
    fn single_task_stratified_reduces_to_uniform() {
        let candidates = single_task_candidates(&(0..10).collect::<Vec<u32>>());
        for cap in [1, 2, 3, 4, 5, 7, 9] {
            let uniform_spec =
                EpisodeSampleSpec::new(cap, EpisodeSampleStrategy::Uniform).expect("spec");
            let stratified_spec =
                EpisodeSampleSpec::new(cap, EpisodeSampleStrategy::StratifiedByTask).expect("spec");
            assert_eq!(
                select_sampled_episode_indices(&candidates, stratified_spec),
                select_sampled_episode_indices(&candidates, uniform_spec),
                "on a single-task dataset stratified must equal uniform (cap {cap})"
            );
        }
    }

    #[test]
    fn stratified_allocates_proportionally_to_task_size() {
        // Task A: 60 episodes (indices 0..60), task B: 40 (indices 60..100).
        // Pick 10 -> 6 from A, 4 from B (largest-remainder of 6.0 and 4.0).
        let mut candidates = Vec::new();
        candidates.extend((0..60).map(|episode_index| candidate(episode_index, "task-a")));
        candidates.extend((60..100).map(|episode_index| candidate(episode_index, "task-b")));
        let spec =
            EpisodeSampleSpec::new(10, EpisodeSampleStrategy::StratifiedByTask).expect("spec");

        let selected = select_sampled_episode_indices(&candidates, spec);
        assert_eq!(selected.len(), 10, "the whole budget is allocated");
        let from_task_a = selected.iter().filter(|&&index| index < 60).count();
        let from_task_b = selected.iter().filter(|&&index| index >= 60).count();
        assert_eq!(from_task_a, 6, "60% of 10 -> 6 episodes from task A");
        assert_eq!(from_task_b, 4, "40% of 10 -> 4 episodes from task B");
    }

    #[test]
    fn stratified_uses_largest_remainder_for_leftover_slots() {
        // Three equal tasks of 3 (total 9), pick 5. Exact quota 5/3 = 1.666 each
        // -> floor 1 each (3 allocated), 2 leftover slots go to the two largest
        // remainders. Equal remainders -> tie broken by (size desc, index asc),
        // so groups 0 and 1 each get 2; group 2 gets 1.
        let mut candidates = Vec::new();
        candidates.extend((0..3).map(|episode_index| candidate(episode_index, "a")));
        candidates.extend((3..6).map(|episode_index| candidate(episode_index, "b")));
        candidates.extend((6..9).map(|episode_index| candidate(episode_index, "c")));
        let spec =
            EpisodeSampleSpec::new(5, EpisodeSampleStrategy::StratifiedByTask).expect("spec");

        let selected = select_sampled_episode_indices(&candidates, spec);
        assert_eq!(selected.len(), 5);
        let from_a = selected.iter().filter(|&&index| index < 3).count();
        let from_b = selected
            .iter()
            .filter(|&&index| (3..6).contains(&index))
            .count();
        let from_c = selected.iter().filter(|&&index| index >= 6).count();
        assert_eq!((from_a, from_b, from_c), (2, 2, 1));
    }

    #[test]
    fn task_and_length_samples_the_length_quantiles_of_each_task() {
        // One task, 10 episodes whose native order is NOT length order. Picking
        // 5 must stride the LENGTH-sorted order (quantiles), not native order.
        let lengths = [900_u64, 100, 500, 300, 950, 200, 700, 400, 800, 600];
        let candidates: Vec<SampleCandidate> = lengths
            .iter()
            .enumerate()
            .map(|(episode_index, &length_frames)| {
                let episode_index = u32::try_from(episode_index).expect("small test index");
                candidate_with_length(episode_index, "fold", length_frames)
            })
            .collect();
        let spec = EpisodeSampleSpec::new(5, EpisodeSampleStrategy::StratifiedByTaskAndLength)
            .expect("spec");

        let selected = select_sampled_episode_indices(&candidates, spec);
        let mut selected_lengths: Vec<u64> = selected
            .iter()
            .map(|&index| lengths[index as usize])
            .collect();
        selected_lengths.sort_unstable();
        // Length-sorted order is 100..950 by 100s (with 950 last); stride
        // positions floor(i*10/5) = 0,2,4,6,8 -> lengths 100,300,500,700,900.
        assert_eq!(
            selected_lengths,
            vec![100, 300, 500, 700, 900],
            "the sample must cover the length quantiles evenly, including the short tail"
        );
    }

    #[test]
    fn task_and_length_keeps_proportional_task_allocation() {
        // Task A: 60 episodes, task B: 40. The allocation must stay 6/4 for a
        // cap of 10 regardless of the within-group order change.
        let mut candidates = Vec::new();
        candidates.extend(
            (0..60).map(|episode_index| candidate_with_length(episode_index, "task-a", 1000)),
        );
        candidates.extend(
            (60..100).map(|episode_index| candidate_with_length(episode_index, "task-b", 1000)),
        );
        let spec = EpisodeSampleSpec::new(10, EpisodeSampleStrategy::StratifiedByTaskAndLength)
            .expect("spec");

        let selected = select_sampled_episode_indices(&candidates, spec);
        assert_eq!(selected.len(), 10);
        let from_task_a = selected.iter().filter(|&&index| index < 60).count();
        assert_eq!(from_task_a, 6, "60% of 10 -> 6 episodes from task A");
    }

    #[test]
    fn task_and_length_equals_task_only_when_native_order_is_length_order() {
        // candidate() sets length == index, so length order IS native order and
        // the two stratified strategies must agree exactly.
        let mut candidates = Vec::new();
        candidates.extend((0..17).map(|episode_index| candidate(episode_index, "wipe")));
        candidates.extend((17..40).map(|episode_index| candidate(episode_index, "fold")));
        for cap in [3, 7, 12] {
            let by_task =
                EpisodeSampleSpec::new(cap, EpisodeSampleStrategy::StratifiedByTask).expect("spec");
            let by_task_and_length =
                EpisodeSampleSpec::new(cap, EpisodeSampleStrategy::StratifiedByTaskAndLength)
                    .expect("spec");
            assert_eq!(
                select_sampled_episode_indices(&candidates, by_task_and_length),
                select_sampled_episode_indices(&candidates, by_task),
                "cap {cap}: with length == native order the strategies must agree"
            );
        }
    }

    #[test]
    fn stratified_is_deterministic_across_runs() {
        let mut candidates = Vec::new();
        candidates.extend((0..17).map(|episode_index| candidate(episode_index, "wipe")));
        candidates.extend((17..40).map(|episode_index| candidate(episode_index, "fold")));
        candidates.extend((40..53).map(|episode_index| candidate(episode_index, "stack")));
        let spec =
            EpisodeSampleSpec::new(12, EpisodeSampleStrategy::StratifiedByTask).expect("spec");

        let first_run = select_sampled_episode_indices(&candidates, spec);
        let second_run = select_sampled_episode_indices(&candidates, spec);
        assert_eq!(first_run, second_run, "selection must be deterministic");
        assert_eq!(first_run.len(), 12);
        // The result is always sorted ascending regardless of task grouping.
        assert!(
            first_run.windows(2).all(|pair| pair[0] < pair[1]),
            "selected indices must be sorted ascending and distinct: {first_run:?}"
        );
    }

    #[test]
    fn largest_remainder_allocation_sums_to_the_budget_and_respects_capacity() {
        let sizes = [7, 3, 1, 9];
        for budget in 1..=sizes.iter().sum::<usize>() {
            let allocation = largest_remainder_allocation(&sizes, budget);
            assert_eq!(
                allocation.iter().sum::<usize>(),
                budget,
                "allocation must sum to the budget {budget}"
            );
            for (group_index, &allocated) in allocation.iter().enumerate() {
                assert!(
                    allocated <= sizes[group_index],
                    "group {group_index} over-allocated: {allocated} > {}",
                    sizes[group_index]
                );
            }
        }
    }

    #[test]
    fn episode_task_group_key_joins_every_task() {
        assert_eq!(episode_task_group_key(&[]), "");
        assert_eq!(episode_task_group_key(&["only".to_owned()]), "only");
        assert_eq!(
            episode_task_group_key(&["fold".to_owned(), "stack".to_owned()]),
            "fold\nstack",
            "a multi-task episode keys by its exact task set, forming its own group"
        );
    }
}

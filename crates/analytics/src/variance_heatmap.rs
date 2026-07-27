//! Normalized-time action-variance heatmap: WHERE, along a demonstration's
//! timeline, a task group's episodes diverge in their commanded motion.
//!
//! Each episode's per-frame `action` (or `observation.state`) series is
//! resampled onto a common normalized-time grid (`0..1`, so episodes of
//! different lengths line up), then, per TASK GROUP, the variance across
//! episodes is taken at each (normalized timestep, action dimension). High
//! variance early means the episodes start out differently; high variance late
//! means they end differently — the "where do demonstrations disagree" view.
//!
//! Computed at ingest from the raw per-frame trajectories (which are only
//! available where the dataset is), precomputed into the `consistency.json`
//! sidecar so the serve path reads it back for free.

use std::collections::BTreeMap;

/// Normalized-time columns each episode's action series is resampled onto.
pub(crate) const HEATMAP_TIMESTEPS: usize = 32;
/// Action dimensions the heatmap keeps (the leading dims); caps the payload for
/// a high-DoF robot without changing the "where in time" story.
pub(crate) const HEATMAP_MAX_ACTION_DIMS: usize = 32;
/// A task group needs at least this many episodes for a variance to mean
/// anything (variance of one sample is trivially zero).
const HEATMAP_MIN_GROUP_EPISODES: usize = 2;
/// Task groups kept, most-represented first, so a dataset with a long tail of
/// one-off task strings yields a bounded heatmap.
const HEATMAP_MAX_GROUPS: usize = 32;

/// One task group's action variance over normalized time.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TaskGroupVariance {
    /// The task-group key: the episode's tasks joined with `'\n'` (empty for
    /// episodes with no task), matching the sampling/ frames-table convention.
    pub task: String,
    /// Episodes pooled into this group's variance.
    pub episode_count: usize,
    /// Action dimensions in [`Self::variance`] (≤ [`HEATMAP_MAX_ACTION_DIMS`]).
    pub action_dims: usize,
    /// `variance[dim][timestep]`: the across-episode variance of action
    /// dimension `dim` at normalized time `timestep / (timestep_count - 1)`.
    pub variance: Vec<Vec<f32>>,
}

/// The dataset's action-variance heatmap: one grid per task group.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ActionVarianceHeatmap {
    /// Normalized-time columns per group row (= [`HEATMAP_TIMESTEPS`]).
    pub timestep_count: usize,
    /// Per task group, ranked by episode count descending.
    pub groups: Vec<TaskGroupVariance>,
}

/// Resamples one episode's per-frame vectors onto [`HEATMAP_TIMESTEPS`] points
/// spread evenly over normalized time `0..1` (linear interpolation), keeping the
/// leading `max_dims` dimensions. Returns `[timestep][dim]`, or empty when the
/// episode has no frames or dimensions.
pub(crate) fn resample_to_normalized_time(
    steps: &[Vec<f32>],
    timesteps: usize,
    max_dims: usize,
) -> Vec<Vec<f32>> {
    if steps.is_empty() || timesteps == 0 {
        return Vec::new();
    }
    let dims = steps.iter().map(Vec::len).min().unwrap_or(0).min(max_dims);
    if dims == 0 {
        return Vec::new();
    }
    let last_index = steps.len() - 1;
    (0..timesteps)
        .map(|column| {
            // Frame counts and grid sizes are tiny relative to f64 precision.
            #[allow(clippy::cast_precision_loss)]
            let normalized = if timesteps == 1 {
                0.0
            } else {
                column as f64 / (timesteps - 1) as f64
            };
            #[allow(clippy::cast_precision_loss)]
            let position = normalized * last_index as f64;
            // `position` is within `[0, last_index]`, so these casts never wrap.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let lower = position.floor() as usize;
            let upper = (lower + 1).min(last_index);
            #[allow(clippy::cast_possible_truncation)]
            let fraction = (position - position.floor()) as f32;
            (0..dims)
                .map(|dim| {
                    let low = steps[lower][dim];
                    let high = steps[upper][dim];
                    low + (high - low) * fraction
                })
                .collect()
        })
        .collect()
}

/// Builds the [`ActionVarianceHeatmap`] from each episode's task key and its
/// already-resampled action series (`[timestep][dim]`, from
/// [`resample_to_normalized_time`]). Groups by task, drops groups below
/// [`HEATMAP_MIN_GROUP_EPISODES`], keeps the [`HEATMAP_MAX_GROUPS`] largest, and
/// returns `None` when no group qualifies.
pub(crate) fn action_variance_heatmap(
    episode_series: &[(&str, &[Vec<f32>])],
) -> Option<ActionVarianceHeatmap> {
    let mut by_task: BTreeMap<&str, Vec<&[Vec<f32>]>> = BTreeMap::new();
    for (task_key, resampled) in episode_series {
        if !resampled.is_empty() {
            by_task.entry(task_key).or_default().push(resampled);
        }
    }

    let mut groups: Vec<TaskGroupVariance> = by_task
        .into_iter()
        .filter_map(|(task, resamples)| task_group_variance(task, &resamples))
        .collect();
    if groups.is_empty() {
        return None;
    }
    // Most-represented task first; ties by task key for a deterministic order.
    groups.sort_by(|left, right| {
        right
            .episode_count
            .cmp(&left.episode_count)
            .then_with(|| left.task.cmp(&right.task))
    });
    groups.truncate(HEATMAP_MAX_GROUPS);
    let timestep_count = groups
        .first()
        .and_then(|group| group.variance.first())
        .map_or(0, Vec::len);
    Some(ActionVarianceHeatmap {
        timestep_count,
        groups,
    })
}

/// One task group's variance grid, or `None` when the group is too small or its
/// resampled series carry no timesteps/dimensions.
fn task_group_variance(task: &str, resamples: &[&[Vec<f32>]]) -> Option<TaskGroupVariance> {
    if resamples.len() < HEATMAP_MIN_GROUP_EPISODES {
        return None;
    }
    // Every episode was resampled to the same grid; use the common shape and
    // guard indexing so a ragged series can never panic.
    let timesteps = resamples.iter().map(|series| series.len()).min()?;
    let dims = resamples
        .iter()
        .flat_map(|series| series.iter().map(Vec::len))
        .min()?;
    if timesteps == 0 || dims == 0 {
        return None;
    }
    let mut variance = vec![vec![0.0_f32; timesteps]; dims];
    let mut values: Vec<f32> = Vec::with_capacity(resamples.len());
    for (dim, dim_row) in variance.iter_mut().enumerate() {
        for (timestep, cell) in dim_row.iter_mut().enumerate() {
            values.clear();
            values.extend(resamples.iter().map(|series| series[timestep][dim]));
            *cell = population_variance(&values);
        }
    }
    Some(TaskGroupVariance {
        task: task.to_owned(),
        episode_count: resamples.len(),
        action_dims: dims,
        variance,
    })
}

/// Population variance of `values` (`0` for fewer than two samples), computed in
/// f64 and returned as f32.
fn population_variance(values: &[f32]) -> f32 {
    if values.len() < 2 {
        return 0.0;
    }
    // Sample counts are tiny relative to f64 precision.
    #[allow(clippy::cast_precision_loss)]
    let count = values.len() as f64;
    let mean = values.iter().map(|value| f64::from(*value)).sum::<f64>() / count;
    let variance = values
        .iter()
        .map(|value| {
            let deviation = f64::from(*value) - mean;
            deviation * deviation
        })
        .sum::<f64>()
        / count;
    // Variance magnitudes are small; f64 -> f32 is the intended output precision.
    #[allow(clippy::cast_possible_truncation)]
    {
        variance as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_maps_endpoints_and_midpoint_onto_the_grid() {
        // A 3-frame ramp on one dim: 0, 10, 20.
        let steps = vec![vec![0.0_f32], vec![10.0], vec![20.0]];
        let grid = resample_to_normalized_time(&steps, 5, 8);
        assert_eq!(grid.len(), 5);
        // First and last grid points hit the literal endpoints.
        assert!((grid[0][0] - 0.0).abs() < 1e-4);
        assert!((grid[4][0] - 20.0).abs() < 1e-4);
        // The middle grid point is the interpolated midpoint.
        assert!((grid[2][0] - 10.0).abs() < 1e-4);
    }

    #[test]
    fn variance_is_high_where_episodes_diverge_and_zero_where_they_agree() {
        // Two episodes agree at the start (both 0) and diverge at the end
        // (0 vs 10) on a single action dim, resampled onto 3 timesteps.
        let agree_then_low = vec![vec![0.0_f32], vec![0.0], vec![0.0]];
        let agree_then_high = vec![vec![0.0_f32], vec![5.0], vec![10.0]];
        let low = resample_to_normalized_time(&agree_then_low, 3, 4);
        let high = resample_to_normalized_time(&agree_then_high, 3, 4);
        let series: Vec<(&str, &[Vec<f32>])> =
            vec![("fold", low.as_slice()), ("fold", high.as_slice())];

        let heatmap = action_variance_heatmap(&series).expect("one qualifying group");
        assert_eq!(heatmap.timestep_count, 3);
        assert_eq!(heatmap.groups.len(), 1);
        let group = &heatmap.groups[0];
        assert_eq!(group.task, "fold");
        assert_eq!(group.episode_count, 2);
        assert_eq!(group.action_dims, 1);
        // Start agrees → ~0 variance; end diverges → positive variance.
        assert!(group.variance[0][0] < 1e-4);
        assert!(group.variance[0][2] > group.variance[0][0]);
    }

    #[test]
    fn a_single_episode_group_is_dropped() {
        let only = vec![vec![1.0_f32], vec![2.0]];
        let resampled = resample_to_normalized_time(&only, 3, 4);
        let series: Vec<(&str, &[Vec<f32>])> = vec![("solo", resampled.as_slice())];
        assert!(
            action_variance_heatmap(&series).is_none(),
            "a lone episode cannot yield a variance"
        );
    }
}

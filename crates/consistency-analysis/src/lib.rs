//! Dependency-free trajectory measurement for dataset consistency analysis.
//!
//! Dataset readers own loading per-frame vectors and callers own population
//! scoring. This crate owns the pure reduction of one episode's motion and
//! joint-state vectors into trajectory metrics.

/// A first-difference step whose L2 norm is below this counts as motionless.
pub const MOTIONLESS_STEP_EPSILON: f64 = 1e-4;

/// One episode's reduced trajectory metrics.
///
/// `mean_jerk` and `peak_velocity` are per-frame relative motion magnitudes
/// (L2 norms of the first and second finite differences), not physical units.
/// They are intended for comparisons between episodes sampled consistently.
#[derive(Debug, Clone, PartialEq)]
pub struct MeasuredEpisodeTrajectory {
    pub duration_secs: f32,
    pub mean_jerk: f32,
    pub peak_velocity: f32,
    pub motionless_fraction: f32,
    /// Last vector from the motion column, or empty when there are no steps.
    pub final_pose: Vec<f32>,
    /// First vector from the joint-state column, or empty when unavailable.
    pub start_pose: Vec<f32>,
    /// Last vector from the joint-state column, or empty when unavailable.
    pub end_pose: Vec<f32>,
}

/// Reduces one episode's per-frame vectors to trajectory metrics.
///
/// `motion_steps` is the action or fallback state column. `joint_state_steps`
/// is specifically the joint-state column used for endpoint poses and may be
/// empty. `duration_secs` is computed by the dataset owner from its frame rate.
#[must_use]
pub fn measure_episode_trajectory(
    motion_steps: &[Vec<f32>],
    joint_state_steps: &[Vec<f32>],
    duration_secs: f64,
) -> MeasuredEpisodeTrajectory {
    let mut peak_velocity = 0.0_f64;
    let mut motionless_step_count = 0_usize;
    let first_difference_count = motion_steps.len().saturating_sub(1);
    for adjacent_steps in motion_steps.windows(2) {
        let velocity = vector_difference_l2_norm(&adjacent_steps[1], &adjacent_steps[0]);
        peak_velocity = peak_velocity.max(velocity);
        if velocity < MOTIONLESS_STEP_EPSILON {
            motionless_step_count += 1;
        }
    }
    let motionless_fraction = if first_difference_count == 0 {
        0.0
    } else {
        // Frame counts are tiny relative to f64 precision.
        #[allow(clippy::cast_precision_loss)]
        {
            motionless_step_count as f64 / first_difference_count as f64
        }
    };

    let mut jerk_sum = 0.0_f64;
    let mut jerk_count = 0_u64;
    for adjacent_steps in motion_steps.windows(3) {
        jerk_sum += vector_second_difference_l2_norm(
            &adjacent_steps[0],
            &adjacent_steps[1],
            &adjacent_steps[2],
        );
        jerk_count += 1;
    }
    let mean_jerk = if jerk_count == 0 {
        0.0
    } else {
        // Frame counts are tiny relative to f64 precision.
        #[allow(clippy::cast_precision_loss)]
        {
            jerk_sum / jerk_count as f64
        }
    };

    // f64 -> f32 rounding is the intended output precision for every metric.
    #[allow(clippy::cast_possible_truncation)]
    MeasuredEpisodeTrajectory {
        duration_secs: duration_secs as f32,
        mean_jerk: mean_jerk as f32,
        peak_velocity: peak_velocity as f32,
        motionless_fraction: motionless_fraction as f32,
        final_pose: motion_steps.last().cloned().unwrap_or_default(),
        start_pose: joint_state_steps.first().cloned().unwrap_or_default(),
        end_pose: joint_state_steps.last().cloned().unwrap_or_default(),
    }
}

/// Computes the L2 norm of `left - right` over their common dimensions.
#[must_use]
pub fn vector_difference_l2_norm(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left_component, right_component)| {
            let delta = f64::from(*left_component) - f64::from(*right_component);
            delta * delta
        })
        .sum::<f64>()
        .sqrt()
}

/// Computes the L2 norm of `next - 2*current + previous` over common dimensions.
#[must_use]
pub fn vector_second_difference_l2_norm(previous: &[f32], current: &[f32], next: &[f32]) -> f64 {
    previous
        .iter()
        .zip(current)
        .zip(next)
        .map(
            |((previous_component, current_component), next_component)| {
                let second_difference = f64::from(*next_component)
                    - 2.0 * f64::from(*current_component)
                    + f64::from(*previous_component);
                second_difference * second_difference
            },
        )
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::measure_episode_trajectory;

    fn assert_metrics_are_close(actual: f32, expected: f32, metric_name: &str) {
        assert!(
            (actual - expected).abs() < 1e-6,
            "{metric_name}: expected {expected}, got {actual}"
        );
    }

    #[test]
    fn still_trajectory_has_no_motion_and_preserves_endpoint_poses() {
        let motion_steps = vec![vec![1.0, 2.0]; 5];
        let joint_state_steps = vec![vec![10.0, 20.0], vec![30.0, 40.0]];

        let measured = measure_episode_trajectory(&motion_steps, &joint_state_steps, 0.5);

        assert_metrics_are_close(measured.duration_secs, 0.5, "duration");
        assert_metrics_are_close(measured.peak_velocity, 0.0, "peak velocity");
        assert_metrics_are_close(measured.mean_jerk, 0.0, "mean jerk");
        assert_metrics_are_close(measured.motionless_fraction, 1.0, "motionless fraction");
        assert_eq!(measured.final_pose, vec![1.0, 2.0]);
        assert_eq!(measured.start_pose, vec![10.0, 20.0]);
        assert_eq!(measured.end_pose, vec![30.0, 40.0]);
    }

    #[test]
    fn steady_motion_has_constant_velocity_without_jerk() {
        #[allow(clippy::cast_precision_loss)]
        let motion_steps: Vec<Vec<f32>> = (0..5)
            .map(|step_index| vec![step_index as f32, 0.0])
            .collect();

        let measured = measure_episode_trajectory(&motion_steps, &[], 0.5);

        assert_metrics_are_close(measured.peak_velocity, 1.0, "peak velocity");
        assert_metrics_are_close(measured.mean_jerk, 0.0, "mean jerk");
        assert_metrics_are_close(measured.motionless_fraction, 0.0, "motionless fraction");
        assert!(measured.start_pose.is_empty());
        assert!(measured.end_pose.is_empty());
    }
}

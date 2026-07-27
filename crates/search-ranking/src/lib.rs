//! Dependency-free ranking policies for semantic search results.
//!
//! Search execution owns vector retrieval and result enrichment. This crate
//! owns the pure scoring rules that turn already-ranked evidence scores into a
//! presence score, allowing those rules to be tested without storage or model
//! dependencies.

use std::collections::BTreeMap;

/// Weight of the best score in a blended presence score.
const BLEND_MAX_WEIGHT: f32 = 0.7;
/// Weight of the mean of the top scores in a blended presence score.
const BLEND_TOP_MEAN_WEIGHT: f32 = 0.3;
/// How many of the best scores feed the mean term of a blended presence score.
///
/// Search execution uses this to retain enough evidence for this crate to
/// compute the score before applying presentation limits.
pub const PRESENCE_SCORE_TOP_COUNT: usize = 3;

/// Computes a presence-oriented score from scores sorted in descending order.
///
/// The score is `0.7 * max + 0.3 * mean(top 3)`. Max alone is noise-sensitive;
/// mean alone dilutes short appearances. With fewer than three scores, the mean
/// uses every available score. An empty input produces `0.0`.
///
/// The same policy is used to aggregate frame scores into an episode score and
/// episode scores into a dataset score.
#[must_use]
pub fn blended_presence_score(descending_scores: &[f32]) -> f32 {
    let Some(&maximum_score) = descending_scores.first() else {
        return 0.0;
    };
    let top_scores = &descending_scores[..PRESENCE_SCORE_TOP_COUNT.min(descending_scores.len())];
    let top_scores_sum: f32 = top_scores.iter().sum();
    // Top-score counts are tiny (<= 3), so the usize -> f32 cast is exact.
    #[allow(clippy::cast_precision_loss)]
    let top_scores_mean = top_scores_sum / top_scores.len() as f32;
    BLEND_MAX_WEIGHT * maximum_score + BLEND_TOP_MEAN_WEIGHT * top_scores_mean
}

/// One valid frame-search result ready for episode-level ranking.
///
/// Retrieval-specific fields such as the denormalized task are deliberately
/// absent: search execution applies those filters before constructing this
/// value. The remaining frame metadata is carried through unchanged so the
/// caller can enrich the ranked evidence after the pure ranking step.
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeFrameCandidate {
    pub episode_index: u32,
    pub frame_id: String,
    pub camera: String,
    pub time_seconds: f32,
    pub frame_index: i64,
    pub score: f32,
}

/// Ranked frame evidence for one episode.
#[derive(Debug, Clone, PartialEq)]
pub struct RankedEpisodeFrames {
    pub episode_index: u32,
    pub score: f32,
    /// Evidence ordered by descending score and truncated to the requested
    /// presentation limit.
    pub frames: Vec<EpisodeFrameCandidate>,
}

/// Groups frame candidates by episode and returns ranked episode evidence.
///
/// Every episode score uses all of its candidates before its retained evidence
/// is truncated. Episodes are ordered by descending score, with ascending
/// episode index as the deterministic tie-breaker. Frames within an episode
/// are ordered by descending score.
#[must_use]
pub fn rank_episode_frame_candidates(
    frame_candidates: Vec<EpisodeFrameCandidate>,
    frames_per_episode: usize,
) -> Vec<RankedEpisodeFrames> {
    let mut frame_candidates_by_episode: BTreeMap<u32, Vec<EpisodeFrameCandidate>> =
        BTreeMap::new();
    for frame_candidate in frame_candidates {
        frame_candidates_by_episode
            .entry(frame_candidate.episode_index)
            .or_default()
            .push(frame_candidate);
    }

    let mut ranked_episodes = Vec::with_capacity(frame_candidates_by_episode.len());
    for (episode_index, mut episode_frame_candidates) in frame_candidates_by_episode {
        episode_frame_candidates.sort_by(|left, right| right.score.total_cmp(&left.score));
        let descending_frame_scores: Vec<f32> = episode_frame_candidates
            .iter()
            .map(|frame_candidate| frame_candidate.score)
            .collect();
        let episode_score = blended_presence_score(&descending_frame_scores);
        episode_frame_candidates.truncate(frames_per_episode);
        ranked_episodes.push(RankedEpisodeFrames {
            episode_index,
            score: episode_score,
            frames: episode_frame_candidates,
        });
    }

    ranked_episodes.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then(left.episode_index.cmp(&right.episode_index))
    });
    ranked_episodes
}

#[cfg(test)]
mod tests {
    use super::{EpisodeFrameCandidate, blended_presence_score, rank_episode_frame_candidates};

    fn assert_scores_are_close(actual_score: f32, expected_score: f32, context: &str) {
        assert!(
            (actual_score - expected_score).abs() < 1e-6,
            "{context}: expected {expected_score}, got {actual_score}"
        );
    }

    fn frame_candidate(episode_index: u32, frame_id: &str, score: f32) -> EpisodeFrameCandidate {
        EpisodeFrameCandidate {
            episode_index,
            frame_id: frame_id.to_owned(),
            camera: "observation.images.front".to_owned(),
            time_seconds: 1.5,
            frame_index: 45,
            score,
        }
    }

    #[test]
    fn presence_score_blends_maximum_with_mean_of_top_three() {
        // 0.7 * 0.9 + 0.3 * mean(0.9, 0.5, 0.1) = 0.63 + 0.15 = 0.78.
        assert_scores_are_close(
            blended_presence_score(&[0.9, 0.5, 0.1]),
            0.78,
            "three scores",
        );
        // Extra scores beyond the top three are ignored by the mean term.
        assert_scores_are_close(
            blended_presence_score(&[0.9, 0.5, 0.1, -0.9, -1.0]),
            0.78,
            "top three only",
        );
    }

    #[test]
    fn presence_score_with_fewer_than_three_scores_uses_every_available_score() {
        // Single score: 0.7 * 0.4 + 0.3 * 0.4 = 0.4.
        assert_scores_are_close(blended_presence_score(&[0.4]), 0.4, "one score");
        // Two scores: 0.7 * 0.8 + 0.3 * mean(0.8, 0.2) = 0.56 + 0.15 = 0.71.
        assert_scores_are_close(blended_presence_score(&[0.8, 0.2]), 0.71, "two scores");
        assert_scores_are_close(blended_presence_score(&[]), 0.0, "no scores");
    }

    #[test]
    fn frame_candidates_are_grouped_scored_ranked_and_truncated_by_episode() {
        let ranked_episodes = rank_episode_frame_candidates(
            vec![
                frame_candidate(10, "episode-10-low", 0.1),
                frame_candidate(20, "episode-20", 0.75),
                frame_candidate(10, "episode-10-high", 0.9),
                frame_candidate(10, "episode-10-middle", 0.5),
            ],
            2,
        );

        assert_eq!(ranked_episodes.len(), 2);
        assert_eq!(ranked_episodes[0].episode_index, 10);
        // The third candidate contributes to the score even though only two
        // evidence frames are retained for presentation.
        assert_scores_are_close(ranked_episodes[0].score, 0.78, "episode 10 score");
        assert_eq!(
            ranked_episodes[0]
                .frames
                .iter()
                .map(|frame| frame.frame_id.as_str())
                .collect::<Vec<_>>(),
            vec!["episode-10-high", "episode-10-middle"]
        );
        assert_eq!(ranked_episodes[1].episode_index, 20);
        assert_scores_are_close(ranked_episodes[1].score, 0.75, "episode 20 score");
    }

    #[test]
    fn equal_episode_scores_are_ordered_by_ascending_episode_index() {
        let ranked_episodes = rank_episode_frame_candidates(
            vec![
                frame_candidate(8, "episode-8", -0.25),
                frame_candidate(2, "episode-2", -0.25),
            ],
            1,
        );

        assert_eq!(
            ranked_episodes
                .iter()
                .map(|episode| episode.episode_index)
                .collect::<Vec<_>>(),
            vec![2, 8]
        );
    }
}

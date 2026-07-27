use std::collections::BTreeMap;

use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use nonempty::NonEmpty;
use nutype::nutype;
use pareto_embed::EmbeddingProvider;
use pareto_index::{OpenedIndex, l2_normalize, unit_cosine};

use crate::error::AnalyticsError;
use crate::pooled::{
    decode_vector_row, ensure_provider_matches_index, require_int64_column, require_vector_column,
};

const MAX_PROBES: usize = 64;
/// How many episodes the top/thinnest evidence lists carry.
const COVERAGE_LIST_EPISODE_COUNT: usize = 5;

/// Validated coverage probes. Constructing this type proves that the list is
/// non-empty, contains no blank text, and fits the provider-work budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoverageProbes(NonEmpty<String>);

/// A coverage cutoff expressed relative to the best episode score.
#[nutype(
    const_fn,
    validate(finite, greater = 0.0, less_or_equal = 1.0),
    derive(Debug, Clone, Copy, PartialEq)
)]
pub struct CoverageRelativeThreshold(f32);

impl TryFrom<f32> for CoverageRelativeThreshold {
    type Error = AnalyticsError;

    fn try_from(relative_threshold: f32) -> Result<Self, Self::Error> {
        Self::try_new(relative_threshold).map_err(|_| AnalyticsError::InvalidArgument {
            detail: format!(
                "relative_threshold must be a finite value in (0.0, 1.0], got {relative_threshold}"
            ),
        })
    }
}

impl CoverageRelativeThreshold {
    /// The validated floating-point value used by scoring.
    #[must_use]
    pub const fn get(self) -> f32 {
        self.into_inner()
    }
}

impl TryFrom<Vec<String>> for CoverageProbes {
    type Error = AnalyticsError;

    fn try_from(probes: Vec<String>) -> Result<Self, Self::Error> {
        if probes.len() > MAX_PROBES {
            return Err(AnalyticsError::InvalidArgument {
                detail: format!(
                    "{} probes exceed the maximum of {MAX_PROBES} per call",
                    probes.len()
                ),
            });
        }
        if let Some(blank_position) = probes.iter().position(|probe| probe.trim().is_empty()) {
            return Err(AnalyticsError::InvalidArgument {
                detail: format!("probe at position {blank_position} is blank"),
            });
        }
        let Some(probes) = NonEmpty::from_vec(probes) else {
            return Err(AnalyticsError::InvalidArgument {
                detail: "probes list is empty; provide at least one probe text".to_owned(),
            });
        };
        Ok(Self(probes))
    }
}

impl CoverageProbes {
    /// The number of probes, guaranteed to be at least one.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Always false; retained for collection API consistency.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Iterates over validated probe text in request order.
    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(String::as_str)
    }
}

/// Coverage of one text probe across the dataset's episodes.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ProbeCoverage {
    /// The probe text this report describes.
    pub probe: String,
    /// Episodes whose score reached `relative_threshold * best episode score`.
    pub episodes_covered: usize,
    /// `episodes_covered / total episodes in the index`.
    pub coverage_ratio: f32,
    /// Mean over episodes of the per-episode (max-frame) score.
    pub mean_top_score: f32,
    /// Up to five best-scoring `(episode_index, score)` pairs, best first.
    pub top_episodes: Vec<(u32, f32)>,
    /// Up to five WORST-scoring `(episode_index, score)` pairs, worst first —
    /// the most useful gap signal when hunting missing coverage.
    pub thinnest_episodes: Vec<(u32, f32)>,
}

/// Measures how well each text probe is covered by the indexed episodes.
///
/// Per probe, every episode is scored with the MAX cosine over that episode's
/// FRAME vectors (from the frames table, not the pooled episode vectors —
/// presence of a concept anywhere in the episode is a max signal, and pooling
/// would dilute short appearances). An episode counts as covered when its
/// score reaches `relative_threshold * max_episode_score_for_this_probe`.
///
/// The threshold is RELATIVE to the best episode on purpose: absolute cosine
/// magnitudes differ wildly across embedding models (and even across probe
/// phrasings within one model), so a fixed absolute cutoff would not
/// transfer. Normalizing by the best episode for the same probe
/// self-calibrates per model and per probe; `0.6` is a sensible caller-side
/// default. When the best score is not positive (the probe matches nothing),
/// no episode counts as covered.
///
/// The frames table is scanned ONCE for all probes.
///
/// # Errors
///
/// [`CoverageProbes`] and [`CoverageRelativeThreshold`] ensure the request
/// invariants before this business operation begins. Returns
/// [`AnalyticsError::ModelMismatch`] when the provider's model does not match
/// the index manifest; [`AnalyticsError::Embed`] on embedding failures; and
/// [`AnalyticsError::Internal`] on storage or decoding failures.
pub async fn probe_coverage(
    index: &OpenedIndex,
    provider: &dyn EmbeddingProvider,
    probes: &CoverageProbes,
    relative_threshold: CoverageRelativeThreshold,
) -> Result<Vec<ProbeCoverage>, AnalyticsError> {
    ensure_provider_matches_index(index, provider)?;

    let mut probe_vectors: Vec<Vec<f32>> = Vec::with_capacity(probes.len());
    for probe in probes.iter() {
        probe_vectors.push(normalize_provider_embedding(
            provider.embed_text(probe.trim()).await?,
            provider.dimension(),
        )?);
    }

    let best_scores_by_probe = scan_best_frame_scores(index, &probe_vectors).await?;

    Ok(probes
        .iter()
        .zip(&best_scores_by_probe)
        .map(|(probe, episode_scores)| {
            build_probe_coverage(probe, episode_scores, relative_threshold.get())
        })
        .collect())
}

fn normalize_provider_embedding(
    mut embedding: Vec<f32>,
    expected_dimension: usize,
) -> Result<Vec<f32>, AnalyticsError> {
    if embedding.len() != expected_dimension {
        return Err(AnalyticsError::DimensionMismatch {
            expected: expected_dimension,
            got: embedding.len(),
        });
    }
    l2_normalize(&mut embedding);
    Ok(embedding)
}

/// One streaming pass over the frames table: for every probe, the max cosine
/// per episode.
async fn scan_best_frame_scores(
    index: &OpenedIndex,
    probe_vectors: &[Vec<f32>],
) -> Result<Vec<BTreeMap<u32, f32>>, AnalyticsError> {
    let mut best_scores_by_probe: Vec<BTreeMap<u32, f32>> =
        vec![BTreeMap::new(); probe_vectors.len()];
    let mut batches = index
        .table()
        .query()
        .select(Select::Columns(vec![
            "episode_index".to_owned(),
            "vector".to_owned(),
        ]))
        .execute()
        .await?;
    while let Some(batch) = batches.try_next().await? {
        let episode_indices = require_int64_column(&batch, "episode_index")?;
        let vectors = require_vector_column(&batch, "vector")?;
        for row in 0..batch.num_rows() {
            let raw_episode_index = episode_indices.value(row);
            let Ok(episode_index) = u32::try_from(raw_episode_index) else {
                tracing::warn!(
                    episode_index = raw_episode_index,
                    "frame row has an episode_index outside u32 range; skipping"
                );
                continue;
            };
            let frame_vector = decode_vector_row(vectors, row)?;
            for (probe_vector, best_scores) in probe_vectors.iter().zip(&mut best_scores_by_probe) {
                let score = unit_cosine(probe_vector, &frame_vector);
                best_scores
                    .entry(episode_index)
                    .and_modify(|best_score| *best_score = best_score.max(score))
                    .or_insert(score);
            }
        }
    }
    Ok(best_scores_by_probe)
}

fn build_probe_coverage(
    probe: &str,
    episode_scores: &BTreeMap<u32, f32>,
    relative_threshold: f32,
) -> ProbeCoverage {
    let total_episodes = episode_scores.len();
    let max_episode_score = episode_scores
        .values()
        .fold(f32::NEG_INFINITY, |best, &score| best.max(score));

    // A non-positive best score means the probe matches nothing; a relative
    // threshold against a negative maximum would invert (scores BELOW the
    // maximum pass), so coverage is defined as zero instead.
    let episodes_covered = if total_episodes > 0 && max_episode_score > 0.0 {
        episode_scores
            .values()
            .filter(|&&score| score >= relative_threshold * max_episode_score)
            .count()
    } else {
        0
    };

    let mut scores_descending: Vec<(u32, f32)> = episode_scores
        .iter()
        .map(|(&episode_index, &score)| (episode_index, score))
        .collect();
    scores_descending.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));

    let score_sum: f64 = scores_descending
        .iter()
        .map(|(_, score)| f64::from(*score))
        .sum();
    // Episode counts are small relative to f32/f64 precision.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let (coverage_ratio, mean_top_score) = if total_episodes == 0 {
        (0.0, 0.0)
    } else {
        (
            episodes_covered as f32 / total_episodes as f32,
            (score_sum / total_episodes as f64) as f32,
        )
    };

    let top_episodes: Vec<(u32, f32)> = scores_descending
        .iter()
        .take(COVERAGE_LIST_EPISODE_COUNT)
        .copied()
        .collect();
    let thinnest_episodes: Vec<(u32, f32)> = scores_descending
        .iter()
        .rev()
        .take(COVERAGE_LIST_EPISODE_COUNT)
        .copied()
        .collect();

    ProbeCoverage {
        probe: probe.to_owned(),
        episodes_covered,
        coverage_ratio,
        mean_top_score,
        top_episodes,
        thinnest_episodes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scores(pairs: &[(u32, f32)]) -> BTreeMap<u32, f32> {
        pairs.iter().copied().collect()
    }

    #[test]
    fn provider_embeddings_must_match_the_declared_dimension() {
        let error = normalize_provider_embedding(vec![1.0, 0.0], 3)
            .expect_err("a short provider embedding must be rejected");
        assert!(matches!(
            error,
            AnalyticsError::DimensionMismatch {
                expected: 3,
                got: 2
            }
        ));
    }

    #[test]
    fn coverage_counts_episodes_relative_to_the_best_episode() {
        let episode_scores = scores(&[(0, 0.8), (1, 0.5), (2, 0.4), (3, 0.1)]);
        // Threshold 0.6 of best (0.8) = 0.48: episodes 0 and 1 are covered.
        let coverage = build_probe_coverage("a probe", &episode_scores, 0.6);
        assert_eq!(coverage.episodes_covered, 2);
        assert!((coverage.coverage_ratio - 0.5).abs() < 1e-6);
        assert!((coverage.mean_top_score - 0.45).abs() < 1e-6);
        assert_eq!(coverage.top_episodes[0], (0, 0.8));
        assert_eq!(coverage.thinnest_episodes[0], (3, 0.1));
    }

    #[test]
    fn threshold_one_covers_only_the_best_episode() {
        let episode_scores = scores(&[(0, 0.8), (1, 0.5), (2, 0.4)]);
        let coverage = build_probe_coverage("a probe", &episode_scores, 1.0);
        assert_eq!(coverage.episodes_covered, 1);
    }

    #[test]
    fn a_probe_that_matches_nothing_covers_nothing() {
        // All scores negative: the relative rule would invert, so coverage is
        // pinned to zero.
        let episode_scores = scores(&[(0, -0.2), (1, -0.5)]);
        let coverage = build_probe_coverage("nothing", &episode_scores, 0.6);
        assert_eq!(coverage.episodes_covered, 0);
        assert!(coverage.coverage_ratio.abs() < 1e-6);
        assert!(coverage.mean_top_score < 0.0);
    }

    #[test]
    fn coverage_probes_make_invalid_collections_unrepresentable() {
        assert!(CoverageProbes::try_from(vec!["a cat".to_owned()]).is_ok());
        assert!(CoverageProbes::try_from(Vec::new()).is_err());
        assert!(CoverageProbes::try_from(vec!["p".to_owned(); MAX_PROBES + 1]).is_err());
        assert!(CoverageProbes::try_from(vec!["  ".to_owned()]).is_err());
    }

    #[test]
    fn relative_threshold_rejects_bad_inputs_at_the_boundary() {
        for bad_threshold in [0.0, -0.1, 1.5, f32::NAN] {
            assert!(CoverageRelativeThreshold::try_from(bad_threshold).is_err());
        }
    }
}

use std::num::NonZeroUsize;

use anyhow::Context as _;
use pareto_http_client_utils::HttpServiceBaseUrl;
use pareto_media::PreviewRungHeights;

use crate::error::IndexError;
use crate::sample::EpisodeSampleSpec;

/// Default number of decode requests allowed in flight against the sidecar.
pub const DEFAULT_GPU_DECODE_CONCURRENCY: usize = 32;

/// Validated configuration for the persistent GPU decode sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuDecodeConfig {
    base_url: HttpServiceBaseUrl,
    request_concurrency: usize,
}

impl GpuDecodeConfig {
    /// Validates and constructs sidecar configuration.
    ///
    /// `base_url` must be an HTTP(S) URL without a query or fragment, and
    /// `request_concurrency` must be positive. Whitespace and trailing slashes
    /// are removed so endpoint construction is deterministic.
    ///
    /// # Errors
    ///
    /// Fails for a blank or invalid URL, an unsupported URL scheme, or zero
    /// concurrency.
    pub fn new(base_url: impl Into<String>, request_concurrency: usize) -> anyhow::Result<Self> {
        let base_url =
            HttpServiceBaseUrl::parse(base_url).context("invalid GPU decode sidecar URL")?;
        anyhow::ensure!(
            request_concurrency > 0,
            "GPU decode request concurrency must be at least 1"
        );
        Ok(Self {
            base_url,
            request_concurrency,
        })
    }

    /// Constructs configuration with [`DEFAULT_GPU_DECODE_CONCURRENCY`].
    ///
    /// # Errors
    ///
    /// Fails when `base_url` is invalid.
    pub fn with_default_concurrency(base_url: impl Into<String>) -> anyhow::Result<Self> {
        Self::new(base_url, DEFAULT_GPU_DECODE_CONCURRENCY)
    }

    /// Normalized sidecar base URL.
    #[must_use]
    pub fn base_url(&self) -> &str {
        self.base_url.as_str().trim_end_matches('/')
    }

    /// Builds a URL under the validated sidecar base URL.
    #[must_use]
    pub fn endpoint_url(&self, endpoint_path: &str) -> String {
        self.base_url.endpoint_url(endpoint_path).to_string()
    }

    /// Maximum logical clip requests allowed in flight.
    #[must_use]
    pub fn request_concurrency(&self) -> usize {
        self.request_concurrency
    }
}

/// Configuration for [`crate::build_index`].
///
/// The index location is not part of the config: [`crate::build_index`] takes a
/// [`pareto_storage::Storage`] rooted at the index directory. Construct a config
/// with [`IndexConfig::new`] (which fills every field with its documented
/// default) and adjust fields as needed.
#[derive(Debug, Clone)]
pub struct IndexConfig {
    /// Frames sampled per second of episode video. Default `1.0`.
    pub sample_fps: f64,
    /// `max(width, height)` cap for sampled frames, never upscaling.
    /// Default `512`.
    pub frame_max_dim: u32,
    /// Desired deferred preview-clip ladder, each height EVEN for h264 yuv420p.
    /// Ingest itself stream-copies only the source-height native rung; the
    /// post-publication preview backfill encodes each distinct configured rung
    /// below the source height. Default `[480, 720, 1080]`.
    pub preview_heights: Vec<u32>,
    /// h264 CRF for deferred downscaled previews (lower = higher quality/larger
    /// file). The native ingest preview is stream-copied. Default `20`.
    pub preview_crf: u32,
    /// Camera keys to index; `None` indexes every dataset video key.
    /// Cameras are matched by key, never by position. Default `None`.
    pub cameras: Option<Vec<String>>,
    /// Maximum concurrent embedding batches in flight. Default `8`.
    ///
    /// This is the client-side throughput control for the self-hosted SigLIP
    /// provider, which has NO client-side rate limiter (it is
    /// GPU-throughput-bound), so `embed_concurrency` x the provider's
    /// `max_batch_size` bounds the images in flight against it.
    pub embed_concurrency: usize,
    /// Maximum (episode, camera) pairs whose frame sampling/native preview
    /// media work runs concurrently. Each pair runs at most one ffmpeg process
    /// at a time, so this directly controls host CPU saturation. Default
    /// [`default_media_concurrency`] (half the available cores, at least 2).
    pub media_concurrency: usize,
    /// Persistent GPU video-decode sidecar — REQUIRED for index builds; there
    /// is no CPU decode path. `None` here (the default) fails the build at
    /// startup with an actionable error, keeping "unconfigured" representable
    /// only long enough to be rejected at the build boundary. Startup,
    /// transport, unsupported-input, implementation, and response-contract
    /// failures abort the build.
    pub gpu_decode: Option<GpuDecodeConfig>,
    /// When the index location already contains an index: `false` fails with
    /// [`crate::IndexError::AlreadyExists`], `true` deletes the pareto-owned
    /// keys (`manifest.json`, `frames.lance/`, `episodes.lance/`,
    /// `episode_metadata.lance/`, `series/`, `assets/`) and
    /// rebuilds. Annotations
    /// (`annotations/`) and unrelated keys sharing the location are never
    /// touched. Default `false`.
    pub overwrite: bool,
    /// Episode indices to index; `None` indexes every episode. Default `None`.
    pub episodes: Option<Vec<u32>>,
    /// Index-time SAMPLING: when `Some`, cap the build to a representative
    /// subset of at most [`EpisodeSampleSpec::max_episodes`] episodes chosen by
    /// its strategy. The subset is drawn from the episodes selected by
    /// `episodes` (all episodes when that is `None`), so combining the two caps
    /// an explicit list. `None` indexes the whole selection uncapped. Default
    /// `None`.
    pub episode_sample: Option<EpisodeSampleSpec>,
}

/// Proven policy for handling an index location that already has artifacts.
/// An INTERRUPTED build needs no policy: the staged kernel resumes it off
/// its durable chunk markers by construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExistingIndexPolicy {
    Reject,
    Overwrite,
}

/// Configuration accepted by index construction after all dataset-independent
/// invariants have been checked once at the input boundary.
#[derive(Debug, Clone)]
pub struct ValidatedIndexConfig {
    config: IndexConfig,
    preview_heights: PreviewRungHeights,
    embed_concurrency: NonZeroUsize,
    media_concurrency: NonZeroUsize,
    existing_index_policy: ExistingIndexPolicy,
}

impl TryFrom<IndexConfig> for ValidatedIndexConfig {
    type Error = IndexError;

    fn try_from(config: IndexConfig) -> Result<Self, Self::Error> {
        if !config.sample_fps.is_finite() || config.sample_fps <= 0.0 {
            return Err(IndexError::InvalidConfig {
                detail: format!("sample_fps must be positive, got {}", config.sample_fps),
            });
        }
        if config.frame_max_dim < 2 {
            return Err(IndexError::InvalidConfig {
                detail: format!(
                    "frame_max_dim must be at least 2, got {}",
                    config.frame_max_dim
                ),
            });
        }
        let preview_heights = parse_preview_settings(&config.preview_heights, config.preview_crf)?;
        let embed_concurrency = NonZeroUsize::new(config.embed_concurrency).ok_or_else(|| {
            IndexError::InvalidConfig {
                detail: "embed_concurrency must be at least 1".to_owned(),
            }
        })?;
        let media_concurrency = NonZeroUsize::new(config.media_concurrency).ok_or_else(|| {
            IndexError::InvalidConfig {
                detail: "media_concurrency must be at least 1".to_owned(),
            }
        })?;
        if config.cameras.as_ref().is_some_and(Vec::is_empty) {
            return Err(IndexError::InvalidConfig {
                detail: "cameras list is empty; use None to index all cameras".to_owned(),
            });
        }
        if config.episodes.as_ref().is_some_and(Vec::is_empty) {
            return Err(IndexError::InvalidConfig {
                detail: "episodes list is empty; use None to index all episodes".to_owned(),
            });
        }
        let existing_index_policy = if config.overwrite {
            ExistingIndexPolicy::Overwrite
        } else {
            ExistingIndexPolicy::Reject
        };
        Ok(Self {
            config,
            preview_heights,
            embed_concurrency,
            media_concurrency,
            existing_index_policy,
        })
    }
}

impl std::ops::Deref for ValidatedIndexConfig {
    type Target = IndexConfig;

    fn deref(&self) -> &Self::Target {
        &self.config
    }
}

impl ValidatedIndexConfig {
    #[must_use]
    pub const fn embed_concurrency(&self) -> NonZeroUsize {
        self.embed_concurrency
    }

    #[must_use]
    pub const fn media_concurrency(&self) -> NonZeroUsize {
        self.media_concurrency
    }

    /// The parsed preview ladder. Prefer this over the raw
    /// [`IndexConfig::preview_heights`] reachable through `Deref`: this one
    /// carries the non-empty/even/ascending guarantees, so readers need no
    /// fallback for a ladder that cannot occur.
    #[must_use]
    pub const fn preview_heights(&self) -> &PreviewRungHeights {
        &self.preview_heights
    }

    #[must_use]
    pub const fn existing_index_policy(&self) -> ExistingIndexPolicy {
        self.existing_index_policy
    }
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl IndexConfig {
    /// Creates a config with every field at its documented default.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sample_fps: 1.0,
            frame_max_dim: 512,
            preview_heights: default_preview_heights().heights().to_vec(),
            preview_crf: 20,
            cameras: None,
            embed_concurrency: 8,
            media_concurrency: default_media_concurrency(),
            gpu_decode: None,
            overwrite: false,
            episodes: None,
            episode_sample: None,
        }
    }
}

/// The documented default preview ladder (`[480, 720, 1080]`): most robot
/// datasets are 480p, so the bottom rung matches the common source instead of
/// downscaling it, and viewers on slow connections still get the smallest rung
/// as the floor.
///
/// # Panics
///
/// Never in practice: the literal ladder above is even and non-empty, and the
/// parse is what proves it — which is why no test asserts that separately.
#[must_use]
pub fn default_preview_heights() -> PreviewRungHeights {
    PreviewRungHeights::parse([480, 720, 1080]).expect("the default preview ladder is valid")
}

/// Default media-stage pair concurrency: HALF the available cores (minimum 2).
/// Each pair's ffmpeg uses a couple of threads itself, so half-the-cores pairs
/// saturates the host without heavy oversubscription.
#[must_use]
pub fn default_media_concurrency() -> usize {
    std::thread::available_parallelism().map_or(2, |cores| (cores.get() / 2).max(2))
}

/// Highest accepted h264 constant-rate factor (0 = lossless, 51 = worst).
const MAX_PREVIEW_CRF: u32 = 51;

/// Parses the preview ladder and h264 constant-rate factor shared by ingest
/// configuration and preview backfill settings, returning the ladder as the
/// refined [`PreviewRungHeights`] every downstream encoder takes.
///
/// The rung rules themselves live in [`PreviewRungHeights::parse`] — this
/// wrapper only adds the CRF bound and restates the failure in this crate's
/// error type.
///
/// # Errors
///
/// Returns [`IndexError::InvalidConfig`] for an empty ladder, an odd or
/// sub-2-pixel rung, or an h264 CRF outside `0..=51`.
pub fn parse_preview_settings(
    preview_heights: &[u32],
    preview_crf: u32,
) -> Result<PreviewRungHeights, IndexError> {
    let preview_heights =
        PreviewRungHeights::parse(preview_heights.iter().copied()).map_err(|ladder_error| {
            IndexError::InvalidConfig {
                detail: ladder_error.to_string(),
            }
        })?;
    if preview_crf > MAX_PREVIEW_CRF {
        return Err(IndexError::InvalidConfig {
            detail: format!(
                "preview_crf must be in 0..={MAX_PREVIEW_CRF} (h264 rate factor), got \
                 {preview_crf}"
            ),
        });
    }
    Ok(preview_heights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_fills_documented_defaults() {
        let config = IndexConfig::new();
        assert!((config.sample_fps - 1.0).abs() < f64::EPSILON);
        assert_eq!(config.frame_max_dim, 512);
        assert_eq!(config.preview_heights, vec![480, 720, 1080]);
        assert_eq!(config.preview_crf, 20);
        assert!(config.cameras.is_none());
        assert_eq!(config.embed_concurrency, 8);
        assert!(config.gpu_decode.is_none());
        assert!(!config.overwrite);
        assert!(config.episodes.is_none());
        assert!(config.episode_sample.is_none());
    }

    // Ladder shape (ordering, dedupe, native top rung, sub-2px sources) is
    // proved once beside the type in `pareto_media::preview_ladder`. What
    // belongs here is the PRODUCT choice of default ladder and the CRF bound
    // this wrapper adds.

    #[test]
    fn the_default_ladder_gives_480p_sources_a_single_native_quality_rung() {
        // The common robot-dataset case: a 480p source with the default ladder
        // previews at source quality with no redundant lower rung.
        let resolved = default_preview_heights()
            .resolve_for_source(480)
            .expect("a 480p source has rungs");
        assert_eq!(resolved.heights(), [480]);
    }

    #[test]
    fn a_crf_beyond_the_h264_range_is_not_a_valid_preview_setting() {
        assert!(matches!(
            parse_preview_settings(&[480], MAX_PREVIEW_CRF + 1),
            Err(IndexError::InvalidConfig { .. })
        ));
        assert!(parse_preview_settings(&[480], MAX_PREVIEW_CRF).is_ok());
    }
}

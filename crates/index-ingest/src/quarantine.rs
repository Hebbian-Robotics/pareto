//! Episode-level quarantine: deterministic per-episode data failures skip the
//! episode instead of killing the whole build.
//!
//! A 32k-episode shard must never die because six episodes have degenerate
//! timestamps or a codec edge the decoder rejects. When one (episode, camera)
//! pair fails with an error that is provably scoped to that episode's DATA
//! (never infrastructure), the episode is quarantined: its rows are purged
//! from the frames table, it is excluded from every derived artifact
//! (episodes table, metadata, series, manifest totals), and the build carries
//! on. The quarantine log is persisted next to the build
//! ([`QUARANTINE_FILE_NAME`]) so resumed attempts skip the same episodes and
//! operators can review exactly what was dropped and why.
//!
//! A budget caps how many episodes one build may quarantine
//! ([`quarantine_budget`]): mass failure means something systemic (wrong fps,
//! wrong codec, wrong dataset layout), and papering over it with thousands of
//! quarantines would hide a build that should loudly fail.

use serde::{Deserialize, Serialize};
use pareto_storage::Storage;

use crate::error::{GpuDecodeFailureKind, IndexError};

/// Build-directory sidecar recording every quarantined episode of the build.
pub const QUARANTINE_FILE_NAME: &str = "quarantine.json";

const QUARANTINE_LOG_VERSION: u32 = 1;

/// One quarantined episode: which episode, the (episode, camera) pair whose
/// failure triggered it, and the failure text for operator review.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantinedEpisode {
    pub episode_index: u32,
    /// The camera whose pair failed first (other cameras of the episode are
    /// skipped or purged as a consequence).
    pub camera: String,
    /// Human-readable failure that caused the quarantine.
    pub detail: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct QuarantineLog {
    version: u32,
    episodes: Vec<QuarantinedEpisode>,
}

/// Maximum episodes one build may quarantine: 1% of the selection, floor 8.
/// Exceeding it fails the build with the triggering error — mass quarantine
/// means a systemic problem, not data edges.
#[must_use]
pub fn quarantine_budget(selected_episodes: u32) -> u32 {
    (selected_episodes / 100).max(8)
}

/// Whether `build_error` is deterministically scoped to one episode's DATA,
/// making the episode safe to quarantine. Everything else (transport, storage,
/// embedding, shared-table failures) stays build-fatal so infrastructure
/// trouble is never silently recorded as "bad episode".
#[must_use]
pub fn error_is_episode_scoped(build_error: &IndexError) -> bool {
    match build_error {
        // The sidecar deterministically rejected this clip's bytes/plan;
        // retrying replays the same request. An UNAVAILABLE sidecar is
        // infrastructure and redelivers the whole attempt instead.
        IndexError::GpuDecode { kind, .. } => *kind == GpuDecodeFailureKind::RequestRejected,
        // ffmpeg preview/probe failures caused by this episode's video bytes.
        // Io / FfmpegUnavailable are host trouble, not data.
        IndexError::Media(media_error) => matches!(
            media_error,
            pareto_media::MediaError::CommandFailed { .. }
                | pareto_media::MediaError::EmptyOutput { .. }
                | pareto_media::MediaError::InvalidArguments { .. }
                | pareto_media::MediaError::Probe { .. }
        ),
        _ => false,
    }
}

/// Reads the build's quarantine log (empty when none exists yet).
///
/// # Errors
///
/// Returns [`IndexError::Storage`] on read failure or corrupt JSON.
pub async fn read_quarantine_log(storage: &Storage) -> Result<Vec<QuarantinedEpisode>, IndexError> {
    let log: Option<QuarantineLog> = storage.get_json(QUARANTINE_FILE_NAME).await?;
    Ok(log.map(|log| log.episodes).unwrap_or_default())
}

/// Persists the build's complete quarantine log (prior + this run's entries).
///
/// # Errors
///
/// Returns [`IndexError::Storage`] on write failure.
pub async fn write_quarantine_log(
    storage: &Storage,
    episodes: &[QuarantinedEpisode],
) -> Result<(), IndexError> {
    let log = QuarantineLog {
        version: QUARANTINE_LOG_VERSION,
        episodes: episodes.to_vec(),
    };
    storage
        .put_json_atomically(QUARANTINE_FILE_NAME, &log)
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejected_decode_is_episode_scoped_but_unavailable_sidecar_is_not() {
        assert!(error_is_episode_scoped(&IndexError::GpuDecode {
            kind: GpuDecodeFailureKind::RequestRejected,
            detail: "422 timestamp beyond duration".to_owned(),
        }));
        assert!(!error_is_episode_scoped(&IndexError::GpuDecode {
            kind: GpuDecodeFailureKind::SidecarUnavailable,
            detail: "connection refused".to_owned(),
        }));
    }

    #[test]
    fn infrastructure_errors_are_never_episode_scoped() {
        assert!(!error_is_episode_scoped(&IndexError::InvalidConfig {
            detail: "bad config".to_owned(),
        }));
        assert!(!error_is_episode_scoped(&IndexError::Media(
            pareto_media::MediaError::Io(std::io::Error::other("disk full"))
        )));
        assert!(!error_is_episode_scoped(&IndexError::StepTimeout {
            step: "frames_lance_commit",
            context: "256-row append".to_owned(),
            timeout_secs: 180,
        }));
    }

    #[test]
    fn budget_scales_with_selection_and_never_drops_below_the_floor() {
        assert_eq!(quarantine_budget(0), 8);
        assert_eq!(quarantine_budget(500), 8);
        assert_eq!(quarantine_budget(32_246), 322);
    }
}

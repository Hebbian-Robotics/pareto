//! Deferred per-episode Rerun recording (`.rrd`) sidecars, generated after an
//! index is complete by shelling out to the Python `rrd-export` tool
//! (`tools/rrd-export`). The Rust `rerun` SDK is deliberately NOT compiled into
//! the workspace (it dominated build time); the serve path only returns cached
//! recording bytes.
//!
//! Per episode the exporter receives a spec JSON describing the episode's
//! top-rung preview mp4s (one per camera, already encoded — no frame is
//! decoded) plus the LOCAL data parquet holding its `observation.state` /
//! `action` rows, and writes an `.rrd` whose entity paths match the retired
//! Rust exporter (`cameras/{camera}`, `state/{i}`, `action/{i}` on the
//! `episode_time` timeline). The resulting bytes land on storage at
//! `assets/rrd/ep{episode_index:05}.rrd`.
//!
//! Backfill failures are returned to the caller so a durable job can retry them;
//! they can never invalidate the already-published index because neither this
//! module nor its callers rewrite the completeness manifest.

use std::collections::BTreeMap;
use std::path::Path;

use pareto_lerobot::{Dataset, Episode};
use pareto_storage::{PutOutcome, Storage};

use crate::episode_meta::PreviewRendition;
use crate::error::IndexError;
use crate::opened::OpenedIndex;
use crate::paths;

/// Environment variable that enables scheduling deferred Rerun backfills when
/// set to `1` or `true` (case-insensitive). Read by the boundaries (CLI,
/// server) — this library never touches the environment itself.
pub const RRD_EXPORT_ENV_VAR: &str = "PARETO_RRD_EXPORT";

/// Environment variable overriding the exporter command (whitespace-split;
/// see [`RrdExportSettings::from_command_override`]).
pub const RRD_EXPORT_CMD_ENV_VAR: &str = "PARETO_RRD_EXPORT_CMD";

/// Parsed meaning of the deployment's [`RRD_EXPORT_ENV_VAR`] value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RrdExportEnvironmentSetting {
    /// Unset, blank, `0`, or `false`: do not schedule RRD work.
    Disabled,
    /// `1` or `true`: schedule RRD work.
    Enabled,
    /// A non-empty value outside the documented finite set.
    Unknown { raw_value: String },
}

/// Default executable name of the exporter tool (`tools/rrd-export`'s console
/// script), used when no explicit command override is configured.
const DEFAULT_EXPORTER_PROGRAM: &str = "rrd-export";

/// File name of the spec JSON handed to the exporter inside the episode's
/// scratch directory.
const SPEC_FILE_NAME: &str = "spec.json";

/// File name the exporter is asked to write the recording to inside the
/// episode's scratch directory.
const OUTPUT_FILE_NAME: &str = "episode.rrd";

/// How a deferred backfill runs the `rrd-export` tool: the program plus any
/// leading arguments (the spec path is appended per invocation).
///
/// Parsed at the boundary (CLI flag / server env) via
/// [`RrdExportSettings::from_command_override`]; the pipeline itself never
/// reads the environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RrdExportSettings {
    program: String,
    leading_arguments: Vec<String>,
}

impl RrdExportSettings {
    /// Builds the settings from an optional command override (the value of
    /// `PARETO_RRD_EXPORT_CMD`, whitespace-split): `None` or a blank string
    /// selects the default `rrd-export` program on `PATH`; e.g.
    /// `"uv run --project tools/rrd-export rrd-export"` runs it from the repo.
    ///
    #[must_use]
    pub fn from_command_override(command_override: Option<&str>) -> Self {
        let Some(command_override) = command_override
            .map(str::trim)
            .filter(|value| !value.is_empty())
        else {
            return Self {
                program: DEFAULT_EXPORTER_PROGRAM.to_owned(),
                leading_arguments: Vec::new(),
            };
        };
        let mut command_parts = command_override.split_whitespace();
        let Some(program) = command_parts.next() else {
            return Self {
                program: DEFAULT_EXPORTER_PROGRAM.to_owned(),
                leading_arguments: Vec::new(),
            };
        };
        let program = program.to_owned();
        let leading_arguments = command_parts.map(str::to_owned).collect();
        Self {
            program,
            leading_arguments,
        }
    }

    /// Parses an [`RRD_EXPORT_ENV_VAR`] value into its explicit domain state.
    #[must_use]
    pub fn parse_environment_setting(
        environment_value: Option<&str>,
    ) -> RrdExportEnvironmentSetting {
        let Some(trimmed_value) = environment_value
            .map(str::trim)
            .filter(|value| !value.is_empty())
        else {
            return RrdExportEnvironmentSetting::Disabled;
        };
        if trimmed_value == "1" || trimmed_value.eq_ignore_ascii_case("true") {
            RrdExportEnvironmentSetting::Enabled
        } else if trimmed_value == "0" || trimmed_value.eq_ignore_ascii_case("false") {
            RrdExportEnvironmentSetting::Disabled
        } else {
            RrdExportEnvironmentSetting::Unknown {
                raw_value: trimmed_value.to_owned(),
            }
        }
    }

    /// The program to spawn.
    fn program(&self) -> &str {
        &self.program
    }

    /// The leading arguments before the spec path.
    fn leading_arguments(&self) -> &[String] {
        &self.leading_arguments
    }
}

/// The spec JSON contract with the `rrd-export` tool (see
/// `tools/rrd-export/src/rrd_export/spec.py`, the parsing twin).
#[derive(Debug, serde::Serialize)]
struct ExporterSpec {
    application_id: String,
    fps: f64,
    episode_index: u32,
    output_path: String,
    cameras: Vec<ExporterCameraSpec>,
    data_parquet_path: Option<String>,
}

/// One camera the exporter embeds: its `LeRobot` key and the LOCAL top-rung
/// preview mp4.
#[derive(Debug, serde::Serialize)]
struct ExporterCameraSpec {
    key: String,
    video_path: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EpisodeRrdWriteOutcome {
    AlreadyPresent,
    Written,
}

/// Outcome of backfilling one episode's Rerun recording.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RrdBackfillStatus {
    /// The recording object already existed; no exporter was launched.
    AlreadyPresent { episode_index: u32 },
    /// This run generated and atomically stored the recording object.
    Written { episode_index: u32 },
}

/// Aggregate outcome of a whole-index Rerun recording backfill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RrdBackfillReport {
    pub episodes: u64,
    pub recordings_written: u64,
}

/// Backfills a Rerun recording for every episode named by the index metadata.
///
/// This convenience wrapper is sequential. Durable workers can fan out with
/// [`backfill_episode_rrd`], one independently retryable episode per job.
///
/// # Errors
///
/// Returns an error when the index has no episode metadata, an episode is
/// absent from the raw dataset, the exporter fails, or storage cannot be read
/// or written.
pub async fn backfill_rrds(
    index: &OpenedIndex,
    dataset: &Dataset,
    settings: &RrdExportSettings,
) -> Result<RrdBackfillReport, IndexError> {
    let episode_indices =
        index
            .indexed_episode_indices()
            .ok_or_else(|| IndexError::ArtifactBackfill {
                detail: "cannot backfill Rerun recordings: the index has no episode metadata"
                    .to_owned(),
            })?;
    let mut recordings_written = 0_u64;
    for &episode_index in &episode_indices {
        match backfill_episode_rrd(index, dataset, episode_index, settings).await? {
            RrdBackfillStatus::AlreadyPresent { .. } => {}
            RrdBackfillStatus::Written { .. } => recordings_written += 1,
        }
    }
    Ok(RrdBackfillReport {
        episodes: u64::try_from(episode_indices.len()).unwrap_or(u64::MAX),
        recordings_written,
    })
}

/// Generates and caches one indexed episode's Rerun recording when absent.
///
/// The final object write is create-if-absent, so concurrent workers can race
/// safely. A later call sees the object and returns without launching the
/// exporter.
///
/// # Errors
///
/// Returns an error when the episode is absent from the index or raw dataset,
/// the exporter cannot be launched or exits unsuccessfully, or storage fails.
pub async fn backfill_episode_rrd(
    index: &OpenedIndex,
    dataset: &Dataset,
    episode_index: u32,
    settings: &RrdExportSettings,
) -> Result<RrdBackfillStatus, IndexError> {
    let episode = dataset
        .episode(episode_index)
        .ok_or(IndexError::EpisodeNotFound {
            index: episode_index,
        })?;
    let episode_metadata =
        index
            .episode_meta(episode_index)
            .ok_or_else(|| IndexError::ArtifactBackfill {
                detail: format!(
                    "cannot backfill a Rerun recording for episode {episode_index}: it is not \
                 present in the index metadata"
                ),
            })?;
    let renditions_by_episode =
        BTreeMap::from([(episode_index, episode_metadata.preview_renditions.clone())]);
    match export_one_episode_rrd(
        index.storage(),
        dataset,
        episode,
        &renditions_by_episode,
        settings,
        &dataset_application_namespace(dataset),
    )
    .await?
    {
        EpisodeRrdWriteOutcome::AlreadyPresent => {
            Ok(RrdBackfillStatus::AlreadyPresent { episode_index })
        }
        EpisodeRrdWriteOutcome::Written => Ok(RrdBackfillStatus::Written { episode_index }),
    }
}

/// Exports one episode: materializes its top-rung preview mp4s from storage
/// into a scratch directory, resolves the LOCAL data parquet, invokes the
/// tool, and puts the produced recording onto storage.
async fn export_one_episode_rrd(
    storage: &Storage,
    dataset: &Dataset,
    episode: &Episode,
    renditions_by_episode: &BTreeMap<u32, BTreeMap<String, Vec<PreviewRendition>>>,
    settings: &RrdExportSettings,
    application_namespace: &str,
) -> Result<EpisodeRrdWriteOutcome, IndexError> {
    let recording_storage_key = paths::rrd_storage_key(episode.episode_index);
    if storage
        .exists(&recording_storage_key)
        .await
        .map_err(|storage_error| IndexError::ArtifactBackfill {
            detail: format!("checking for an existing Rerun recording: {storage_error}"),
        })?
    {
        return Ok(EpisodeRrdWriteOutcome::AlreadyPresent);
    }
    let scratch_dir = tempfile::tempdir().map_err(|io_error| IndexError::ArtifactBackfill {
        detail: format!("creating the Rerun recording scratch directory: {io_error}"),
    })?;

    let cameras = materialize_top_rung_previews(
        storage,
        episode.episode_index,
        renditions_by_episode,
        scratch_dir.path(),
    )
    .await?;

    // The parquet resolve is a local join for a local source and an awaited
    // download for an object-store source — the same seam every data-parquet
    // reader in the workspace goes through.
    let data_parquet_path = match dataset
        .episode_data_parquet_path(episode.episode_index)
        .await
    {
        Ok(local_path) => Some(local_path.display().to_string()),
        Err(resolve_error) => {
            tracing::warn!(
                episode_index = episode.episode_index,
                %resolve_error,
                "could not resolve the episode's data parquet; exporting imagery only"
            );
            None
        }
    };

    let output_path = scratch_dir.path().join(OUTPUT_FILE_NAME);
    let spec = ExporterSpec {
        application_id: format!(
            "pareto/{application_namespace}/episode_{}",
            episode.episode_index
        ),
        fps: dataset.fps(),
        episode_index: episode.episode_index,
        output_path: output_path.display().to_string(),
        cameras,
        data_parquet_path,
    };
    let spec_path = scratch_dir.path().join(SPEC_FILE_NAME);
    let spec_json =
        serde_json::to_vec(&spec).map_err(|json_error| IndexError::ArtifactBackfill {
            detail: format!("serializing the exporter spec: {json_error}"),
        })?;
    tokio::fs::write(&spec_path, spec_json)
        .await
        .map_err(|io_error| IndexError::ArtifactBackfill {
            detail: format!(
                "writing the exporter spec {}: {io_error}",
                spec_path.display()
            ),
        })?;

    run_exporter(settings, &spec_path).await?;

    let recording_bytes =
        tokio::fs::read(&output_path)
            .await
            .map_err(|io_error| IndexError::ArtifactBackfill {
                detail: format!(
                    "reading the produced recording {}: {io_error}",
                    output_path.display()
                ),
            })?;
    let put_outcome = storage
        .put_if_absent(&recording_storage_key, recording_bytes)
        .await
        .map_err(|storage_error| IndexError::ArtifactBackfill {
            detail: format!("storing the Rerun recording: {storage_error}"),
        })?;
    Ok(match put_outcome {
        PutOutcome::Created => EpisodeRrdWriteOutcome::Written,
        PutOutcome::AlreadyExists => EpisodeRrdWriteOutcome::AlreadyPresent,
    })
}

/// Copies each camera's TOP-RUNG preview mp4 from storage into `scratch_dir`,
/// returning the exporter camera specs. Cameras without any recorded rendition
/// are skipped with a warning (they contributed no preview to embed).
async fn materialize_top_rung_previews(
    storage: &Storage,
    episode_index: u32,
    renditions_by_episode: &BTreeMap<u32, BTreeMap<String, Vec<PreviewRendition>>>,
    scratch_dir: &Path,
) -> Result<Vec<ExporterCameraSpec>, IndexError> {
    let empty_renditions = BTreeMap::new();
    let camera_renditions = renditions_by_episode
        .get(&episode_index)
        .unwrap_or(&empty_renditions);

    let mut cameras = Vec::with_capacity(camera_renditions.len());
    for (camera_key, renditions) in camera_renditions {
        // Renditions are recorded ascending by height; the TOP rung is the
        // sharpest preview and the one worth embedding once per camera.
        let Some(top_rendition) = renditions.iter().max_by_key(|rendition| rendition.height) else {
            tracing::warn!(
                episode_index,
                camera = camera_key,
                "camera has no preview rendition; leaving it out of the recording"
            );
            continue;
        };
        let preview_key = format!("{}/{}", paths::ASSETS_DIR_NAME, top_rendition.rel_path);
        let preview_bytes = storage
            .get_bytes(&preview_key)
            .await
            .map_err(|storage_error| IndexError::ArtifactBackfill {
                detail: format!("reading preview {preview_key}: {storage_error}"),
            })?
            .ok_or_else(|| IndexError::ArtifactBackfill {
                detail: format!("preview {preview_key} vanished from storage"),
            })?;
        let local_video_path =
            scratch_dir.join(format!("{}.mp4", paths::sanitize_camera_key(camera_key)));
        tokio::fs::write(&local_video_path, preview_bytes)
            .await
            .map_err(|io_error| IndexError::ArtifactBackfill {
                detail: format!(
                    "writing preview copy {}: {io_error}",
                    local_video_path.display()
                ),
            })?;
        cameras.push(ExporterCameraSpec {
            key: camera_key.clone(),
            video_path: local_video_path.display().to_string(),
        });
    }
    Ok(cameras)
}

/// Spawns the exporter on `spec_path` and waits for it. Failures retain launch
/// or exit context and the tool's stderr for the durable job record.
async fn run_exporter(settings: &RrdExportSettings, spec_path: &Path) -> Result<(), IndexError> {
    let output = tokio::process::Command::new(settings.program())
        .args(settings.leading_arguments())
        .arg(spec_path)
        .output()
        .await
        .map_err(|spawn_error| IndexError::ArtifactBackfill {
            detail: format!("the Rerun exporter could not be launched: {spawn_error}"),
        })?;
    if !output.status.success() {
        return Err(IndexError::ArtifactBackfill {
            detail: format!(
                "the Rerun exporter exited with {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            ),
        });
    }
    Ok(())
}

/// The recording application-id namespace: the dataset root's last path
/// component (`pareto/{this}/episode_{N}`), or `dataset` for a degenerate root.
fn dataset_application_namespace(dataset: &Dataset) -> String {
    dataset
        .root_identifier()
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "dataset".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_override_defaults_to_the_rrd_export_program() {
        let settings = RrdExportSettings::from_command_override(None);
        assert_eq!(settings.program(), "rrd-export");
        assert!(settings.leading_arguments().is_empty());

        let blank = RrdExportSettings::from_command_override(Some("   "));
        assert_eq!(blank, settings, "a blank override counts as unset");
    }

    #[test]
    fn environment_setting_preserves_unknown_values() {
        assert_eq!(
            RrdExportSettings::parse_environment_setting(Some(" treu ")),
            RrdExportEnvironmentSetting::Unknown {
                raw_value: "treu".to_owned(),
            }
        );
    }

    #[test]
    fn command_override_splits_program_and_leading_arguments() {
        let settings = RrdExportSettings::from_command_override(Some(
            "uv run --project tools/rrd-export rrd-export",
        ));
        assert_eq!(settings.program(), "uv");
        assert_eq!(
            settings.leading_arguments(),
            ["run", "--project", "tools/rrd-export", "rrd-export"]
        );
    }
}

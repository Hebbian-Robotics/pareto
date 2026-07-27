//! `pareto export`: write selected episodes out as a new dataset.
//!
//! Direct mode runs the export in-process; proxy mode creates a server export
//! job (`POST /api/exports`) and polls it to completion. Both produce the
//! same `export_report` payload.

use std::path::PathBuf;

use anyhow::Context;
use pareto_api_types::{
    EpisodeSelectionManifestParseOutcome, NonEmptyEpisodeSelection,
    parse_episode_selection_manifest,
};
use pareto_index::MediaVideoSegmentWriter;
use pareto_lerobot::{Dataset, ExportReport, LerobotError, export_subset};

use crate::args::{ExportArgs, ExportEpisodeSelection};
use crate::commands::print_envelope;
use crate::context::CliContext;
use crate::contract::{EnvelopeKind, ExportReportData};

pub(crate) async fn run(args: ExportArgs, context: &CliContext) -> anyhow::Result<()> {
    anyhow::ensure!(
        args.height >= 2 && args.height.is_multiple_of(2),
        "--height must be an even number >= 2 (h264 yuv420p chroma subsampling), got {}",
        args.height
    );

    let server_client = context.server_client()?;
    let episode_selection =
        resolve_export_episode_selection(&args, server_client.is_some()).await?;
    let report = match server_client {
        Some(client) => {
            let dest_path = args
                .dest_path
                .to_str()
                .context("destination path must be valid UTF-8 to send to the server")?;
            client
                .export(
                    &args.dataset,
                    episode_selection.as_slice(),
                    dest_path,
                    args.height,
                )
                .await?
        }
        None => export_directly(&args, episode_selection).await?,
    };

    if args.json {
        print_envelope(EnvelopeKind::ExportReport, &report)?;
    } else {
        println!(
            "exported {} episodes ({} frames) -> {}",
            report.episodes_written, report.frames_written, report.dest_path,
        );
    }
    Ok(())
}

/// Direct mode: the whole export on a blocking worker.
async fn export_directly(
    args: &ExportArgs,
    episode_selection: NonEmptyEpisodeSelection,
) -> anyhow::Result<ExportReportData> {
    let dataset_path = PathBuf::from(&args.dataset);
    let dest_path = args.dest_path.clone();
    let episode_indices = episode_selection.into_inner();
    let output_height = args.height;

    // `Dataset::open`, ffmpeg setup, and `export_subset` all block the
    // calling thread; run the whole export on a blocking worker. The direct
    // export path only supports local dataset directories, so the local-source
    // export proof applies without a prefetch.
    let report: ExportReport =
        tokio::task::spawn_blocking(move || -> anyhow::Result<ExportReport> {
            pareto_media::ensure_ffmpeg().context("preparing ffmpeg")?;
            let dataset = Dataset::open(&dataset_path)
                .with_context(|| format!("opening dataset at {}", dataset_path.display()))?;
            let inputs_materialized =
                pareto_lerobot::ExportInputsMaterialized::for_local_source(&dataset)
                    .map_err(anyhow::Error::new)?;
            let video_writer = MediaVideoSegmentWriter::new(output_height);
            let export_episodes = pareto_lerobot::ExportEpisodes::try_from(episode_indices)
                .map_err(anyhow::Error::new)?;
            export_subset(
                &dataset,
                &export_episodes,
                &dest_path,
                &video_writer,
                inputs_materialized,
            )
            .map_err(|export_error| {
                // The library's destination guard already produces a
                // precise message; add the actionable next step.
                let is_destination_refusal =
                    matches!(export_error, LerobotError::ExportDestination { .. });
                let wrapped_error = anyhow::Error::new(export_error);
                if is_destination_refusal {
                    wrapped_error.context(
                        "choose a destination that is a new or empty directory \
                             outside the source dataset",
                    )
                } else {
                    wrapped_error.context(format!("exporting to {}", dest_path.display()))
                }
            })
        })
        .await
        .context("export task failed")??;

    Ok(ExportReportData {
        episodes_written: report.episodes_written,
        frames_written: report.frames_written,
        dest_path: args.dest_path.display().to_string(),
        export_id: None,
    })
}

async fn resolve_export_episode_selection(
    args: &ExportArgs,
    server_mode: bool,
) -> anyhow::Result<NonEmptyEpisodeSelection> {
    match &args.episode_selection {
        ExportEpisodeSelection::Inline(episodes_spec) => {
            NonEmptyEpisodeSelection::new(episodes_spec.0.iter().copied())
                .map_err(anyhow::Error::new)
        }
        ExportEpisodeSelection::ManifestFile(_manifest_path) if !server_mode => {
            anyhow::bail!(
                "UI selection manifests require server mode (`--server` or PARETO_SERVER_URL); \
                 direct exports continue to use an inline episode specification such as \
                 `0,3,7-9`"
            )
        }
        ExportEpisodeSelection::ManifestFile(manifest_path) => {
            let manifest_json = tokio::fs::read_to_string(manifest_path)
                .await
                .with_context(|| {
                    format!("reading selection manifest {}", manifest_path.display())
                })?;
            match parse_episode_selection_manifest(&manifest_json).with_context(|| {
                format!("parsing selection manifest {}", manifest_path.display())
            })? {
                EpisodeSelectionManifestParseOutcome::Parsed(manifest) => {
                    anyhow::ensure!(
                        manifest.dataset_id.as_str() == args.dataset,
                        "selection manifest dataset {:?} does not match export dataset {:?}",
                        manifest.dataset_id.as_str(),
                        args.dataset
                    );
                    Ok(manifest.episode_selection)
                }
                EpisodeSelectionManifestParseOutcome::UnsupportedSchema { schema } => {
                    anyhow::bail!(
                        "selection manifest schema {schema:?} is not supported by this pareto CLI"
                    )
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::episodes_spec::EpisodesSpec;

    fn export_args(episode_selection: ExportEpisodeSelection) -> ExportArgs {
        ExportArgs {
            dataset: "customer-dataset".to_owned(),
            episode_selection,
            dest_path: PathBuf::from("/tmp/export-destination"),
            height: 480,
            json: false,
        }
    }

    #[tokio::test]
    async fn manifest_selection_resolves_in_server_mode_with_normalized_order() {
        let workspace = tempfile::tempdir().expect("temporary manifest directory");
        let manifest_path = workspace.path().join("selection.json");
        std::fs::write(
            &manifest_path,
            r#"{
                "schema": "pareto.episode-selection/v1",
                "dataset_id": "customer-dataset",
                "episode_indices": [3, 7, 3, 2]
            }"#,
        )
        .expect("write manifest");
        let args = export_args(ExportEpisodeSelection::ManifestFile(manifest_path));

        let selection = resolve_export_episode_selection(&args, true)
            .await
            .expect("manifest resolves");
        assert_eq!(selection.as_slice(), [3, 7, 2]);
    }

    #[tokio::test]
    async fn manifest_selection_rejects_dataset_mismatches() {
        let workspace = tempfile::tempdir().expect("temporary manifest directory");
        let manifest_path = workspace.path().join("selection.json");
        std::fs::write(
            &manifest_path,
            r#"{
                "schema": "pareto.episode-selection/v1",
                "dataset_id": "different-dataset",
                "episode_indices": [3]
            }"#,
        )
        .expect("write manifest");
        let args = export_args(ExportEpisodeSelection::ManifestFile(manifest_path));

        let error = resolve_export_episode_selection(&args, true)
            .await
            .expect_err("dataset mismatch must fail");
        assert!(error.to_string().contains("does not match"));
    }

    #[tokio::test]
    async fn direct_mode_explains_that_manifests_require_server_mode() {
        let args = export_args(ExportEpisodeSelection::ManifestFile(PathBuf::from(
            "selection.json",
        )));
        let error = resolve_export_episode_selection(&args, false)
            .await
            .expect_err("direct manifests must fail");
        assert!(error.to_string().contains("require server mode"));
    }

    #[tokio::test]
    async fn inline_selection_keeps_the_existing_export_path() {
        let args = export_args(ExportEpisodeSelection::Inline(EpisodesSpec(vec![
            0, 3, 7, 8, 9,
        ])));
        let selection = resolve_export_episode_selection(&args, false)
            .await
            .expect("inline selection resolves directly");
        assert_eq!(selection.as_slice(), [0, 3, 7, 8, 9]);
    }
}

//! `pareto rerun`: fetch the PRECOMPUTED Rerun recording (`.rrd`) for one
//! episode.
//!
//! Recordings are generated after publication by `pareto backfill rrd` or the
//! durable worker queue (`PARETO_RRD_EXPORT=1`); nothing is built at fetch time.
//! Direct mode reads the sidecar from the dataset's index directory; proxy
//! mode downloads it from the server's
//! `GET /api/episodes/{dataset}/{episode}/rerun.rrd` endpoint. Both write the
//! `.rrd` to `--out` (default `./{dataset}-ep{N}.rrd`) and print the same
//! `rerun_export` payload.

use std::path::{Path, PathBuf};

use anyhow::Context;
use pareto_index::OpenedIndex;

use crate::args::RerunArgs;
use crate::commands::{open_index_storage, print_envelope, resolve_index_dir};
use crate::context::CliContext;
use crate::contract::{EnvelopeKind, RerunExportData};

pub(crate) async fn run(args: RerunArgs, context: &CliContext) -> anyhow::Result<()> {
    let out_path = args
        .out
        .clone()
        .unwrap_or_else(|| default_out_path(&args.dataset, args.episode));

    let report = match context.server_client()? {
        Some(client) => download_from_server(&client, &args, &out_path).await?,
        None => read_from_index(&args, &out_path).await?,
    };

    if args.json {
        print_envelope(EnvelopeKind::RerunExport, &report)?;
    } else {
        print_human_report(&report);
    }
    Ok(())
}

/// Default output path for a recording: `{dataset-basename}-ep{N}.rrd` in the
/// current directory. The dataset argument may be a filesystem path (direct
/// mode) or a server id (proxy mode); either way only its last path component
/// is used, sanitized to filename-safe characters.
pub(crate) fn default_out_path(dataset: &str, episode_index: u32) -> PathBuf {
    let basename = Path::new(dataset)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| dataset.to_owned());
    let sanitized: String = basename
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '-' || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect();
    PathBuf::from(format!("{sanitized}-ep{episode_index}.rrd"))
}

/// Direct mode: opens the dataset's index and copies the precomputed sidecar
/// (`assets/rrd/ep{episode:05}.rrd`) to `out_path`. A missing sidecar is a
/// hard error telling the user to run the backfill.
async fn read_from_index(args: &RerunArgs, out_path: &Path) -> anyhow::Result<RerunExportData> {
    let dataset_path = PathBuf::from(&args.dataset);
    let index_location = resolve_index_dir(&dataset_path, args.index_dir.as_deref());
    let index_root_storage = open_index_storage(&index_location)?;
    let active_index_storage = pareto_index::resolve_active_build_storage(&index_root_storage)
        .await
        .with_context(|| {
            format!(
                "resolving the active index build at {}",
                index_location.display()
            )
        })?;
    let index = OpenedIndex::open(active_index_storage)
        .await
        .with_context(|| format!("opening the index at {}", index_location.display()))?;

    let recording_bytes = index
        .episode_rrd_bytes(args.episode)
        .await
        .context("reading the recording sidecar")?
        .with_context(|| {
            format!(
                "no precomputed Rerun recording for episode {} in {}: run \
                 `pareto backfill rrd` to generate the .rrd sidecars",
                args.episode,
                index_location.display()
            )
        })?;

    std::fs::write(out_path, &recording_bytes)
        .with_context(|| format!("writing the recording to {}", out_path.display()))?;
    Ok(RerunExportData {
        dataset: args.dataset.clone(),
        episode_index: args.episode,
        out_path: out_path.display().to_string(),
        bytes_written: recording_bytes.len() as u64,
    })
}

/// Proxy mode: downloads the precomputed recording bytes from the server and
/// writes them to `out_path`.
async fn download_from_server(
    client: &crate::server_client::ServerClient,
    args: &RerunArgs,
    out_path: &Path,
) -> anyhow::Result<RerunExportData> {
    let recording_bytes = client
        .download_episode_rerun(&args.dataset, args.episode)
        .await?;
    std::fs::write(out_path, &recording_bytes)
        .with_context(|| format!("writing the recording to {}", out_path.display()))?;
    Ok(RerunExportData {
        dataset: args.dataset.clone(),
        episode_index: args.episode,
        out_path: out_path.display().to_string(),
        bytes_written: recording_bytes.len() as u64,
    })
}

fn print_human_report(report: &RerunExportData) {
    println!(
        "wrote rerun recording ({} bytes) -> {}",
        report.bytes_written, report.out_path
    );
    println!("open it with: rerun {}", report.out_path);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_out_path_uses_the_dataset_basename() {
        assert_eq!(
            default_out_path("/data/robot_data", 0),
            PathBuf::from("robot_data-ep0.rrd")
        );
        assert_eq!(
            default_out_path("robot_data", 7),
            PathBuf::from("robot_data-ep7.rrd")
        );
    }

    #[test]
    fn default_out_path_sanitizes_unsafe_basename_characters() {
        assert_eq!(
            default_out_path("weird name!", 2),
            PathBuf::from("weird_name_-ep2.rrd")
        );
    }
}

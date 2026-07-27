//! `pareto finalize`: finalize the chunked index build at an EXPLICIT build
//! directory into one complete index and (by default) publish it.
//!
//! Every input is explicit data: the build directory holds a frozen
//! `plan.json` and one completion marker per chunk at exact keys — nothing is
//! discovered by listing. The merge is convergent (an existing merged table
//! matching the markers' row sum is reused; anything else is rebuilt from the
//! immutable chunk tables), the row count is re-verified immediately before
//! the seal, and publication is a compare-and-swap on `active.json`, so
//! re-running this command any number of times is safe.

use anyhow::Context;

use pareto_index::{finalize_build, publish_build, read_active_snapshot};

use crate::args::FinalizeArgs;
use crate::commands::{open_index_storage, resolve_index_dir};
use crate::context::CliContext;

pub(crate) async fn run(args: FinalizeArgs, _context: &CliContext) -> anyhow::Result<()> {
    let index_location = resolve_index_dir(&args.dataset_path, args.index_dir.as_deref());
    let index_root = open_index_storage(&index_location)?;
    let build_storage = index_root.child(&args.build_dir);

    eprintln!("finalizing {}", build_storage.describe());
    let report = finalize_build(&build_storage)
        .await
        .with_context(|| format!("finalizing the chunked build at {}", args.build_dir))?;

    let published = if args.no_publish {
        false
    } else {
        let snapshot = read_active_snapshot(&index_root)
            .await
            .context("reading the active build pointer before publishing")?;
        publish_build(&index_root, &args.build_dir, &snapshot)
            .await
            .context("publishing the finalized build")?;
        true
    };

    if args.json {
        let envelope = serde_json::json!({
            "build_dir": args.build_dir,
            "episodes": report.episodes,
            "episodes_quarantined": report.episodes_quarantined,
            "frames_indexed": report.frames_indexed,
            "elapsed_secs": report.elapsed_secs,
            "published": published,
        });
        println!("{}", serde_json::to_string_pretty(&envelope)?);
    } else {
        println!(
            "Finalized {}: {} episodes ({} quarantined), {} frames in {:.1}s{}",
            args.build_dir,
            report.episodes,
            report.episodes_quarantined,
            report.frames_indexed,
            report.elapsed_secs,
            if published {
                " (published)"
            } else {
                " (not published; --no-publish)"
            }
        );
    }
    Ok(())
}

//! `pareto reindex`: re-run the index build for a dataset already registered
//! on the server, by its id. The server resolves the source root from its
//! catalog, so the raw path is not repeated. Proxy mode only: the dataset
//! catalog is server state.

use crate::args::ReindexArgs;
use crate::commands::index::ProgressPrinter;
use crate::commands::print_envelope;
use crate::context::CliContext;
use crate::contract::{EnvelopeKind, IndexReportData};

/// Direct mode cannot serve this verb: there is no local registry that knows a
/// dataset id's source root.
#[derive(Debug, thiserror::Error)]
#[error("reindex runs against the server catalog; pass --server or set PARETO_SERVER_URL")]
pub(crate) struct ReindexRequiresServer;

pub(crate) async fn run(args: ReindexArgs, context: &CliContext) -> anyhow::Result<()> {
    let Some(client) = context.server_client()? else {
        return Err(ReindexRequiresServer.into());
    };

    // Omitting overwrite lets the server default to a rebuild (reindex intent).
    let request = pareto_api_types::ReindexDatasetRequest {
        sample_fps: Some(args.fps),
        frame_max_dim: Some(args.max_dim),
        preview_heights: Some(args.preview_heights.clone()),
        preview_crf: Some(args.preview_crf),
        cameras: args.cameras.clone(),
        episodes: args
            .episodes
            .as_ref()
            .map(|episodes_spec| episodes_spec.0.clone()),
        max_episodes: args.max_episodes,
        sample: Some(args.sample.to_api_dto()),
        max_episodes_per_task: args.max_episodes_per_task,
        embed_concurrency: args.embed_concurrency,
        media_concurrency: args.media_concurrency,
        overwrite: None,
    };

    let progress_printer = ProgressPrinter::default();
    let outcome = client
        .reindex(&args.dataset, request, |server_event| {
            progress_printer.print_server_event(server_event);
        })
        .await?;

    eprintln!(
        "re-indexed {} episodes, {} frames",
        outcome.episodes, outcome.frames_indexed
    );
    if args.json {
        let report = IndexReportData {
            dataset_id: Some(outcome.dataset_id),
            index_dir: None,
            episodes: outcome.episodes,
            frames_indexed: outcome.frames_indexed,
            previews_written: None,
            rrd_written: None,
            elapsed_secs: None,
        };
        print_envelope(EnvelopeKind::IndexReport, &report)?;
    }
    Ok(())
}

//! `pareto consistency`: rate how consistent a dataset is across its episodes
//! (visual pooled-embedding spread plus per-episode action-metric spread) and
//! list the least-consistent episodes.

use std::path::{Path, PathBuf};

use pareto_analytics::{ConsistencyParams, dataset_consistency_cached};

use crate::args::ConsistencyArgs;
use crate::commands::{open_dataset, open_index, print_envelope};
use crate::context::CliContext;
use crate::contract::{ConsistencyReportData, EnvelopeKind};
use crate::human::format_consistency_report;

pub(crate) async fn run(args: ConsistencyArgs, context: &CliContext) -> anyhow::Result<()> {
    let data = if let Some(client) = context.server_client()? {
        client
            .consistency(&args.dataset, args.outlier_limit, args.iqr_k)
            .await?
    } else {
        // Direct mode needs BOTH the opened index (pooled vectors) and the raw
        // dataset (per-frame action rows for the trajectory axis).
        let index = open_index(Path::new(&args.dataset), args.index_dir.as_deref()).await?;
        let dataset = open_dataset(PathBuf::from(&args.dataset)).await?;
        // The CLI flag is f64 so the JSON payload echoes it exactly; the
        // analytics boundary works in f32 (vector-space precision).
        #[allow(clippy::cast_possible_truncation)]
        let params = ConsistencyParams {
            outlier_limit: args.outlier_limit,
            iqr_k: args.iqr_k as f32,
        };
        // Direct mode has the raw dataset on disk, so the trajectory axis is
        // available; a stateless server passes `None` instead. The cached path
        // reads the `consistency.json` sidecar when fresh (and `--refresh`
        // forces a recompute + rewrite).
        let report =
            dataset_consistency_cached(&index, Some(&dataset), &params, args.refresh).await?;
        ConsistencyReportData::from_report(
            report,
            args.dataset.clone(),
            args.outlier_limit,
            args.iqr_k,
        )
    };

    if args.json {
        print_envelope(EnvelopeKind::ConsistencyReport, &data)?;
    } else {
        print!("{}", format_consistency_report(&data));
    }
    Ok(())
}

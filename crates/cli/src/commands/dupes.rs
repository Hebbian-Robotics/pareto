//! `pareto dupes`: groups of near-duplicate episodes.

use std::path::Path;

use pareto_analytics::{SimilarityThreshold, find_duplicate_episodes};

use crate::args::DupesArgs;
use crate::commands::{open_index, print_envelope};
use crate::context::CliContext;
use crate::contract::{DuplicateGroupData, DuplicateGroupsData, EnvelopeKind};
use crate::human::format_duplicate_groups_table;

pub(crate) async fn run(args: DupesArgs, context: &CliContext) -> anyhow::Result<()> {
    let groups = if let Some(client) = context.server_client()? {
        client
            .duplicate_episodes(&args.dataset, args.threshold)
            .await?
    } else {
        // The CLI flag is f64 so the JSON payload echoes it exactly; the
        // analytics boundary works in f32 (vector-space precision).
        #[allow(clippy::cast_possible_truncation)]
        let threshold = SimilarityThreshold::parse(args.threshold as f32)?;
        let index = open_index(Path::new(&args.dataset), args.index_dir.as_deref()).await?;
        find_duplicate_episodes(&index, threshold)
            .await?
            .into_iter()
            .map(DuplicateGroupData::from)
            .collect()
    };

    let data = DuplicateGroupsData {
        dataset: args.dataset.clone(),
        threshold: args.threshold,
        groups,
    };
    if args.json {
        print_envelope(EnvelopeKind::DuplicateGroups, &data)?;
    } else {
        print!("{}", format_duplicate_groups_table(&data));
    }
    Ok(())
}

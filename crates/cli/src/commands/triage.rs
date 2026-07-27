//! `pareto triage`: the coverage gap report — for each rollout episode, its
//! nearest training episodes, and the list of rollout episodes the training
//! data does not cover.
//!
//! This is PRESENTATION-LEVEL COMPOSITION of the single-sourced similar
//! operation ([`SimilarEpisodesSource`]): triage adds episode enumeration,
//! threshold classification, and the worst-first gap ordering on top of the
//! exact lookup `pareto similar` uses — the operation logic itself is never
//! duplicated.

use crate::args::TriageArgs;
use crate::commands::similar::SimilarEpisodesSource;
use crate::commands::{open_dataset, print_envelope};
use crate::context::CliContext;
use crate::contract::{EnvelopeKind, EpisodeNeighborData, build_triage_report};
use crate::human::format_triage_report;
use crate::server_client::SimilarLookup;

pub(crate) async fn run(args: TriageArgs, context: &CliContext) -> anyhow::Result<()> {
    anyhow::ensure!(
        args.limit_neighbors >= 1,
        "--limit-neighbors must be at least 1"
    );
    if context.server_client()?.is_some() {
        anyhow::ensure!(
            args.rollouts_index_dir.is_none() && args.training_index_dir.is_none(),
            "--rollouts-index-dir/--training-index-dir cannot be used with --server: \
             the server manages its own index directories"
        );
    }

    let rollout_episode_indices = resolve_rollout_episodes(&args, context).await?;
    let source = SimilarEpisodesSource::open(
        context,
        &args.rollouts,
        Some(args.training.as_str()),
        args.rollouts_index_dir.as_deref(),
        args.training_index_dir.as_deref(),
    )
    .await?;

    let mut neighbors_by_episode: Vec<(u32, Vec<EpisodeNeighborData>)> = Vec::new();
    let mut skipped_episodes: Vec<u32> = Vec::new();
    for episode_index in rollout_episode_indices {
        match source
            .lookup(episode_index, None, args.limit_neighbors)
            .await?
        {
            SimilarLookup::Found(neighbors) => {
                neighbors_by_episode.push((episode_index, neighbors));
            }
            // Rollout episodes absent from the index (subset indexes, stale
            // annotations, sparse metadata) are tolerated and reported.
            SimilarLookup::EpisodeNotInIndex => skipped_episodes.push(episode_index),
        }
    }

    let report = build_triage_report(
        args.rollouts.clone(),
        args.training.clone(),
        args.threshold,
        args.limit_neighbors,
        neighbors_by_episode,
        skipped_episodes,
    );
    if args.json {
        print_envelope(EnvelopeKind::TriageReport, &report)?;
    } else {
        print!("{}", format_triage_report(&report));
    }
    Ok(())
}

/// The rollout episodes to triage: the `--episodes` spec verbatim, or every
/// REAL (possibly non-contiguous) episode index of the rollout dataset —
/// dataset metadata in direct mode, the server detail's `episode_indices` in
/// proxy mode. Episodes the INDEX does not know are filtered later via
/// [`SimilarLookup::EpisodeNotInIndex`].
async fn resolve_rollout_episodes(
    args: &TriageArgs,
    context: &CliContext,
) -> anyhow::Result<Vec<u32>> {
    if let Some(episodes_spec) = &args.episodes {
        return Ok(episodes_spec.0.clone());
    }
    if let Some(client) = context.server_client()? {
        client.dataset_episode_indices(&args.rollouts).await
    } else {
        let dataset = open_dataset(std::path::PathBuf::from(&args.rollouts)).await?;
        Ok(dataset
            .episodes()
            .iter()
            .map(|episode| episode.episode_index)
            .collect())
    }
}

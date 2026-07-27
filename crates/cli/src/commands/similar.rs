//! `pareto similar`: episodes nearest to one episode by pooled-vector cosine.
//!
//! [`SimilarEpisodesSource`] is the SINGLE source of truth for the similar
//! operation across both modes; `pareto triage` composes the same source
//! instead of reimplementing the lookup.

use std::path::Path;

use pareto_analytics::{AnalyticsError, similar_episodes};
use pareto_index::OpenedIndex;

use crate::args::SimilarArgs;
use crate::commands::{open_index, print_envelope};
use crate::context::CliContext;
use crate::contract::{EnvelopeKind, EpisodeNeighborData, SimilarEpisodesData};
use crate::human::format_similar_table;
use crate::server_client::{ServerClient, SimilarLookup};

/// One opened similar-episodes operation: query dataset (and optional
/// `against` dataset) resolved once, then looked up per episode. Both
/// `pareto similar` and `pareto triage` drive it.
pub(crate) enum SimilarEpisodesSource {
    Direct {
        // Boxed: `OpenedIndex` dwarfs the proxy variant, and exactly one
        // source exists per invocation.
        query_index: Box<OpenedIndex>,
        against_index: Option<Box<OpenedIndex>>,
    },
    Proxy {
        client: ServerClient,
        dataset_id: String,
        against_id: Option<String>,
    },
}

impl SimilarEpisodesSource {
    /// Resolves the datasets in the mode selected by `context`: paths and
    /// on-disk indexes in direct mode (each with its own optional index-dir
    /// override), server dataset ids in proxy mode.
    pub(crate) async fn open(
        context: &CliContext,
        dataset: &str,
        against: Option<&str>,
        index_dir_override: Option<&Path>,
        against_index_dir_override: Option<&Path>,
    ) -> anyhow::Result<Self> {
        if let Some(client) = context.server_client()? {
            return Ok(Self::Proxy {
                client,
                dataset_id: dataset.to_owned(),
                against_id: against.map(str::to_owned),
            });
        }
        let query_index = open_index(Path::new(dataset), index_dir_override).await?;
        let against_index = match against {
            Some(against_path) => Some(Box::new(
                open_index(Path::new(against_path), against_index_dir_override).await?,
            )),
            None => None,
        };
        Ok(Self::Direct {
            query_index: Box::new(query_index),
            against_index,
        })
    }

    /// Nearest neighbors of one episode. An episode absent from the index is
    /// the success-side [`SimilarLookup::EpisodeNotInIndex`] so callers can
    /// choose between erroring (`similar`) and tolerating (`triage`).
    pub(crate) async fn lookup(
        &self,
        episode_index: u32,
        camera: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<SimilarLookup> {
        match self {
            Self::Direct {
                query_index,
                against_index,
            } => {
                let lookup_result = similar_episodes(
                    query_index,
                    episode_index,
                    camera,
                    against_index.as_deref(),
                    limit,
                )
                .await;
                match lookup_result {
                    Ok(neighbors) => Ok(SimilarLookup::Found(
                        neighbors
                            .into_iter()
                            .map(EpisodeNeighborData::from)
                            .collect(),
                    )),
                    Err(AnalyticsError::EpisodeNotFound { .. }) => {
                        Ok(SimilarLookup::EpisodeNotInIndex)
                    }
                    Err(analytics_error) => Err(analytics_error.into()),
                }
            }
            Self::Proxy {
                client,
                dataset_id,
                against_id,
            } => {
                client
                    .similar_episodes(
                        dataset_id,
                        episode_index,
                        camera,
                        against_id.as_deref(),
                        limit,
                    )
                    .await
            }
        }
    }
}

pub(crate) async fn run(args: SimilarArgs, context: &CliContext) -> anyhow::Result<()> {
    let source = SimilarEpisodesSource::open(
        context,
        &args.dataset,
        args.against.as_deref(),
        args.index_dir.as_deref(),
        None,
    )
    .await?;

    let neighbors = match source
        .lookup(args.episode, args.camera.as_deref(), args.limit)
        .await?
    {
        SimilarLookup::Found(neighbors) => neighbors,
        SimilarLookup::EpisodeNotInIndex => anyhow::bail!(
            "episode {} is not in the index of {}",
            args.episode,
            args.dataset
        ),
    };

    let data = SimilarEpisodesData {
        dataset: args.dataset.clone(),
        episode_index: args.episode,
        camera: args.camera.clone(),
        against: args.against.clone(),
        neighbors,
    };
    if args.json {
        print_envelope(EnvelopeKind::SimilarEpisodes, &data)?;
    } else {
        print!("{}", format_similar_table(&data));
    }
    Ok(())
}

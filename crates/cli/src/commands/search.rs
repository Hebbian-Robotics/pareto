//! `pareto search`: semantic search over indexed datasets, ranking either
//! individual EPISODES (`--group episodes`, the default) or whole DATASETS
//! (`--group datasets`).
//!
//! Direct mode embeds the query locally and searches ONE index on disk; proxy
//! mode calls the server and can search one, several (`--dataset` repeated), or
//! every (`--all`) dataset. Episode mode produces a [`SearchResultsData`]
//! payload; dataset mode produces a [`DatasetSearchResultsData`] payload. Both
//! are identical whichever source (direct library call vs server proxy) built
//! them.

use std::path::Path;

use anyhow::{Context, bail};
use pareto_search::{DatasetSearchOptions, EpisodeSearchOptions, SearchParams, search, search_datasets};

use crate::args::{SearchArgs, SearchGroup};
use crate::commands::{announce_embedding_provider, index_assets_location, open_index, print_envelope};
use crate::context::CliContext;
use crate::contract::{DatasetSearchResultsData, EnvelopeKind, SearchResultsData};
use crate::server_client::{ProxyDatasetSearchRequest, ProxySearchRequest, ProxySearchScope};
use crate::table::{format_dataset_search_results_table, format_search_results_table};

pub(crate) async fn run(args: SearchArgs, context: &CliContext) -> anyhow::Result<()> {
    match args.group {
        SearchGroup::Episodes => run_episode_search(args, context).await,
        SearchGroup::Datasets => run_dataset_search(args, context).await,
    }
}

async fn run_episode_search(args: SearchArgs, context: &CliContext) -> anyhow::Result<()> {
    let results = if let Some(client) = context.server_client()? {
        client
            .search(ProxySearchRequest {
                scope: proxy_scope(&args),
                query: &args.query,
                limit_episodes: args.limit,
                frames_per_episode: args.frames_per_episode,
                candidate_frames: args.candidates,
                camera: args.camera.as_deref(),
                task_contains: args.task_contains.as_deref(),
                episode_indices: args
                    .episodes
                    .as_ref()
                    .map(|episodes_spec| episodes_spec.0.as_slice()),
                min_score: args.min_score,
            })
            .await?
    } else {
        let dataset_id = resolve_direct_dataset(&args.dataset, args.all)?;
        search_episodes_directly(&args, dataset_id).await?
    };

    if args.json {
        print_envelope(EnvelopeKind::SearchResults, &results)?;
    } else {
        print!("{}", format_search_results_table(&results, context.verbose));
    }
    Ok(())
}

async fn run_dataset_search(args: SearchArgs, context: &CliContext) -> anyhow::Result<()> {
    let results = if let Some(client) = context.server_client()? {
        client
            .search_datasets(ProxyDatasetSearchRequest {
                scope: proxy_scope(&args),
                query: &args.query,
                limit_datasets: args.limit,
                episodes_per_dataset: args.episodes_per_dataset,
                frames_per_episode: args.frames_per_episode,
                candidate_frames: args.candidates,
                camera: args.camera.as_deref(),
                task_contains: args.task_contains.as_deref(),
                min_score: args.min_score,
            })
            .await?
    } else {
        let dataset_id = resolve_direct_dataset(&args.dataset, args.all)?;
        search_datasets_directly(&args, dataset_id).await?
    };

    if args.json {
        print_envelope(EnvelopeKind::DatasetSearchResults, &results)?;
    } else {
        print!("{}", format_dataset_search_results_table(&results));
    }
    Ok(())
}

/// The proxied search scope from the `--all` / `--dataset` flags: the all-scope
/// when `--all` or no dataset was named, else the explicit dataset list.
fn proxy_scope(args: &SearchArgs) -> ProxySearchScope<'_> {
    if args.all || args.dataset.is_empty() {
        ProxySearchScope::All
    } else {
        ProxySearchScope::Datasets(&args.dataset)
    }
}

/// Resolves the single dataset a direct-mode search runs against, or an error
/// when the request needs the server (direct mode has no dataset registry, so
/// it can only search ONE dataset on disk) or names none. Pure, so the error
/// paths are unit-testable.
fn resolve_direct_dataset(datasets: &[String], all: bool) -> anyhow::Result<&str> {
    if all || datasets.len() > 1 {
        bail!(
            "cross-dataset search requires --server (or the PARETO_SERVER_URL environment \
             variable); direct mode can only search one dataset at a time"
        );
    }
    match datasets.first() {
        Some(dataset_id) => Ok(dataset_id.as_str()),
        None => bail!(
            "search requires a dataset: pass --dataset <path> for a local search, or --server \
             with --all / repeated --dataset to search datasets registered on a server"
        ),
    }
}

/// Direct mode, episode ranking: local provider + one on-disk index.
async fn search_episodes_directly(
    args: &SearchArgs,
    dataset_id: &str,
) -> anyhow::Result<SearchResultsData> {
    let dataset_path = Path::new(dataset_id);
    let provider = local_provider().await?;
    let candidate_frames = args
        .candidates
        .context("direct search requires --candidates because no server is available to supply the retrieval budget")?;

    let index = open_index(dataset_path, args.index_dir.as_deref()).await?;

    let params = SearchParams {
        query: args.query.clone(),
        frames_per_episode: args.frames_per_episode,
        candidate_frames,
        camera: args.camera.clone(),
        task_contains: args.task_contains.clone(),
        task_exact: None,
        min_score: args.min_score,
        ranking: EpisodeSearchOptions {
            limit_episodes: args.limit,
            episode_indices: args
                .episodes
                .as_ref()
                .map(|episodes_spec| episodes_spec.0.clone()),
            episode_indices_by_dataset: None,
        },
    };

    let results = search(&index, dataset_id, provider.as_ref(), &params)
        .await
        .context("searching index")?;

    let assets_dir = index_assets_location(&index);
    Ok(SearchResultsData::from_library_results(
        results,
        &assets_dir,
    ))
}

/// Direct mode, dataset ranking over the one local index (direct mode cannot
/// span datasets, so this ranks a single dataset — useful mainly for the
/// `--json` shape and parity with proxy mode).
async fn search_datasets_directly(
    args: &SearchArgs,
    dataset_id: &str,
) -> anyhow::Result<DatasetSearchResultsData> {
    let dataset_path = Path::new(dataset_id);
    let provider = local_provider().await?;
    let candidate_frames = args
        .candidates
        .context("direct search requires --candidates because no server is available to supply the retrieval budget")?;

    let index = open_index(dataset_path, args.index_dir.as_deref()).await?;

    let params = SearchParams {
        query: args.query.clone(),
        frames_per_episode: args.frames_per_episode,
        candidate_frames,
        camera: args.camera.clone(),
        task_contains: args.task_contains.clone(),
        task_exact: None,
        min_score: args.min_score,
        ranking: DatasetSearchOptions {
            limit_datasets: args.limit,
            episodes_per_dataset: args.episodes_per_dataset,
        },
    };

    let targets = [pareto_search::SearchTarget {
        dataset_id: dataset_id.to_owned(),
        index: &index,
    }];
    let results = search_datasets(&targets, provider.as_ref(), &params)
        .await
        .context("searching datasets")?;

    let assets_dir = index_assets_location(&index);
    Ok(DatasetSearchResultsData::from_library_results(
        results,
        &assets_dir,
    ))
}

/// Selects the local embedding provider (direct mode) and announces it.
async fn local_provider() -> anyhow::Result<std::sync::Arc<dyn pareto_embed::EmbeddingProvider>> {
    let provider = pareto_embed::provider_from_env()
        .await
        .context("selecting embedding provider")?;
    announce_embedding_provider(provider.as_ref());
    Ok(provider)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_mode_resolves_exactly_one_dataset() {
        let single = [String::from("/data/ds")];
        assert_eq!(resolve_direct_dataset(&single, false).unwrap(), "/data/ds");
    }

    #[test]
    fn direct_mode_rejects_all_and_multiple_datasets_without_a_server() {
        let two = [String::from("a"), String::from("b")];
        assert!(
            resolve_direct_dataset(&two, false)
                .unwrap_err()
                .to_string()
                .contains("cross-dataset search requires --server")
        );

        let single = [String::from("a")];
        assert!(
            resolve_direct_dataset(&single, true)
                .unwrap_err()
                .to_string()
                .contains("cross-dataset search requires --server")
        );

        assert!(
            resolve_direct_dataset(&[], false)
                .unwrap_err()
                .to_string()
                .contains("search requires a dataset")
        );
    }
}

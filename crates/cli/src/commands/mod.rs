//! One module per `pareto` subcommand, plus small shared helpers.
//!
//! Every verb that exists in both modes (direct library calls vs `--server`
//! proxy) follows one pattern: obtain the contract payload from EITHER
//! source, then render it through the SAME `--json` envelope or human
//! formatter, so the two modes cannot drift apart.

pub(crate) mod acquire;
pub(crate) mod annotations;
pub(crate) mod attach;
pub(crate) mod backfill;
pub(crate) mod capabilities;
pub(crate) mod consistency;
pub(crate) mod convert;
pub(crate) mod coverage;
pub(crate) mod datasets;
pub(crate) mod dupes;
pub(crate) mod export;
pub(crate) mod finalize;
pub(crate) mod fleet;
pub(crate) mod gc;
pub(crate) mod index;
pub(crate) mod openapi;
pub(crate) mod reindex;
pub(crate) mod rerun;
pub(crate) mod search;
pub(crate) mod serve;
pub(crate) mod similar;
pub(crate) mod triage;
pub(crate) mod worker;

use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::Serialize;
use pareto_embed::EmbeddingProvider;
use pareto_index::OpenedIndex;
use pareto_lerobot::Dataset;

use crate::contract::{EnvelopeKind, envelope_json};

/// Default index location for a dataset: `<dataset>/.pareto-index` (a local
/// path).
pub(crate) fn default_index_dir(dataset_path: &Path) -> PathBuf {
    dataset_path.join(".pareto-index")
}

/// The index location for a dataset argument, honoring an override. The
/// override (and hence the result) may be a local path or a storage URI
/// (`file://` or `gs://bucket/prefix`) — it is parsed by [`open_index_storage`].
pub(crate) fn resolve_index_dir(dataset_path: &Path, index_dir: Option<&Path>) -> PathBuf {
    index_dir.map_or_else(|| default_index_dir(dataset_path), Path::to_path_buf)
}

/// Opens a [`pareto_storage::Storage`] rooted at an index location: a local
/// path, `file://`, or `gs://bucket/prefix`. GCS auth is resolved from the
/// environment the same way the server does (a non-blank
/// `PARETO_GCP_ACCESS_TOKEN` selects a bearer token, else the default
/// credential chain), so direct-mode CLI and the server never drift.
pub(crate) fn open_index_storage(index_location: &Path) -> anyhow::Result<pareto_storage::Storage> {
    let index_uri = index_location.to_str().with_context(|| {
        format!(
            "index location {} must be valid UTF-8",
            index_location.display()
        )
    })?;
    let root = pareto_storage::parse_storage_root(index_uri)
        .with_context(|| format!("parsing index location {index_uri:?}"))?;
    pareto_storage::Storage::open(&root, &pareto_server::gcs_auth_from_env())
        .with_context(|| format!("opening index storage at {index_uri}"))
}

/// Prints the one-envelope-per-invocation machine output on stdout.
pub(crate) fn print_envelope(kind: EnvelopeKind, data: &impl Serialize) -> anyhow::Result<()> {
    let rendered = envelope_json(kind, data).context("serializing the JSON envelope")?;
    println!("{rendered}");
    Ok(())
}

/// Prints the selected embedding provider's model to stderr so users always
/// know which embedding space they are operating in.
pub(crate) fn announce_embedding_provider(provider: &dyn EmbeddingProvider) {
    eprintln!(
        "embedding provider: {} ({} dimensions)",
        provider.model_id(),
        provider.dimension()
    );
}

/// Resolves the required Postgres control-plane URL for both `serve` and
/// `worker`. An explicit CLI value wins, followed by `PARETO_DATABASE_URL` and
/// `DATABASE_URL`; blank values are treated as absent at the boundary.
pub(crate) fn required_control_plane_database_url(
    explicit_database_url: Option<String>,
) -> anyhow::Result<pareto_server::ControlPlaneDatabaseUrl> {
    let database_url = first_non_blank_database_url([
        explicit_database_url,
        pareto_server::database_url_from_env(),
    ])
    .context(
        "no control-plane database configured: pass --database-url or set \
         PARETO_DATABASE_URL (or DATABASE_URL)",
    )?;
    pareto_server::ControlPlaneDatabaseUrl::parse(database_url).map_err(anyhow::Error::msg)
}

fn first_non_blank_database_url(
    candidates_in_precedence_order: impl IntoIterator<Item = Option<String>>,
) -> Option<String> {
    candidates_in_precedence_order
        .into_iter()
        .flatten()
        .map(|candidate| candidate.trim().to_owned())
        .find(|candidate| !candidate.is_empty())
}

/// Opens a dataset. The path may be a local directory or an object-store URI
/// (`gs://bucket/prefix`); it is parsed into a [`pareto_lerobot::DatasetSource`]
/// with GCS auth resolved the same way as the index storage (via
/// `pareto_server::gcs_auth_from_env`), so direct-mode CLI and the server
/// never drift. [`Dataset::open_source`] awaits metadata downloads and parses
/// off the runtime workers.
pub(crate) async fn open_dataset(dataset_path: PathBuf) -> anyhow::Result<Dataset> {
    let display_path = dataset_path.display().to_string();
    let source_str = dataset_path.to_string_lossy();
    let source =
        pareto_lerobot::DatasetSource::parse(&source_str, &pareto_server::gcs_auth_from_env())?;
    Dataset::open_source(&source)
        .await
        .with_context(|| format!("opening dataset at {display_path}"))
}

#[cfg(test)]
mod database_url_tests {
    use super::first_non_blank_database_url;

    #[test]
    fn database_url_resolution_uses_precedence_and_skips_blank_values() {
        assert_eq!(
            first_non_blank_database_url([
                Some("  ".to_owned()),
                Some(" postgres://pareto-db/control-plane ".to_owned()),
                Some("postgres://fallback/control-plane".to_owned()),
            ])
            .as_deref(),
            Some("postgres://pareto-db/control-plane")
        );
    }

    #[test]
    fn database_url_resolution_reports_no_candidate() {
        assert!(first_non_blank_database_url([None, Some("\t".to_owned()), None]).is_none());
    }
}

/// Absolute location (local path or `gs://` URI) of an opened index's `assets/`
/// subtree, for building the direct-mode `thumb_path` / `preview_path` values a
/// co-located agent reads. `lance_table_uri` is the storage handle's key -> URI
/// resolver (despite its lance-flavored name).
pub(crate) fn index_assets_location(index: &OpenedIndex) -> PathBuf {
    PathBuf::from(index.storage().lance_table_uri("assets"))
}

/// Opens the index of a dataset argument (direct mode) over its
/// [`pareto_storage::Storage`].
pub(crate) async fn open_index(
    dataset_path: &Path,
    index_dir: Option<&Path>,
) -> anyhow::Result<OpenedIndex> {
    let index_location = resolve_index_dir(dataset_path, index_dir);
    let index_root_storage = open_index_storage(&index_location)?;
    let active_index_storage = pareto_index::resolve_active_build_storage(&index_root_storage)
        .await
        .with_context(|| {
            format!(
                "resolving the active index build at {}",
                index_location.display()
            )
        })?;
    OpenedIndex::open(active_index_storage)
        .await
        .with_context(|| format!("opening index at {}", index_location.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_index_dir_lives_inside_the_dataset() {
        assert_eq!(
            default_index_dir(Path::new("/data/ds")),
            PathBuf::from("/data/ds/.pareto-index")
        );
    }

    #[test]
    fn resolve_index_dir_prefers_the_override() {
        assert_eq!(
            resolve_index_dir(Path::new("/data/ds"), Some(Path::new("/tmp/idx"))),
            PathBuf::from("/tmp/idx")
        );
        assert_eq!(
            resolve_index_dir(Path::new("/data/ds"), None),
            PathBuf::from("/data/ds/.pareto-index")
        );
    }
}

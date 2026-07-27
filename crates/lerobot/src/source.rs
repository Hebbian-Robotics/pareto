//! Where a dataset's raw files live, parsed once at the boundary.
//!
//! A `LeRobot` v3 dataset is a tree of `meta/`, `data/`, and `videos/` files.
//! Historically that tree could only be a local directory. [`DatasetSource`]
//! generalizes it to EITHER a local path OR an object-store location
//! (`gs://…`), reusing the [`pareto_storage`] abstraction, so the same reader
//! serves a dataset on disk or in a bucket without a `GCSFuse` mount.
//!
//! Parse a source string ONCE with [`DatasetSource::parse`]; the rest of the
//! crate branches on the typed variant instead of re-inspecting a URI (parse,
//! don't validate). The local variant keeps the exact filesystem fast path;
//! the object-store variant materializes metadata (and, on demand, the video
//! and data files ffmpeg/parquet need) into a local temp cache.

use std::path::PathBuf;

use pareto_storage::{GcsAuth, Storage, StorageRoot, parse_storage_root};

use crate::error::LerobotError;

/// The parsed, validated location of a dataset's raw files.
///
/// Produced by [`DatasetSource::parse`] at the system boundary. `Local` is the
/// unchanged on-disk fast path; `ObjectStore` reads through a
/// [`pareto_storage::Storage`] handle.
#[derive(Debug, Clone)]
pub enum DatasetSource {
    /// A directory on the local filesystem (also the target of a `file://`
    /// URI). Read with plain `std::fs` — no runtime or network required.
    Local(PathBuf),
    /// A dataset whose files live in object storage (`gs://…`), read through a
    /// [`pareto_storage::Storage`] handle.
    ObjectStore(ObjectStoreDatasetSource),
}

/// An object-store-backed dataset location: a [`Storage`] handle rooted at the
/// dataset root plus the original URI (its stable identity).
///
/// Cheap to clone (the handle shares one object store via `Arc`). All reads
/// against it are async and awaited on the caller's runtime; there is no
/// synchronous download path.
#[derive(Debug, Clone)]
pub struct ObjectStoreDatasetSource {
    storage: Storage,
    /// Stable, log-safe identity such as `gs://bucket/prefix`; what the
    /// registry and index manifest record so the dataset can be reopened.
    uri: String,
}

impl ObjectStoreDatasetSource {
    /// The storage handle rooted at the dataset root.
    pub(crate) fn storage(&self) -> &Storage {
        &self.storage
    }

    /// The stable identity URI (e.g. `gs://bucket/prefix`).
    #[must_use]
    pub fn uri(&self) -> &str {
        &self.uri
    }
}

impl DatasetSource {
    /// Parses a dataset-source string into a typed [`DatasetSource`].
    ///
    /// Accepted forms mirror [`pareto_storage::parse_storage_root`]:
    /// - a bare path (`/abs/ds`, `relative/ds`) or `file:///abs/ds` — a
    ///   [`DatasetSource::Local`] (the path is canonicalized when the dataset is
    ///   opened, exactly as before);
    /// - `gs://bucket/prefix` — a [`DatasetSource::ObjectStore`], opened with
    ///   `auth` (ignored for the local forms).
    ///
    /// `s3://` is not supported yet: it is rejected with a clear error rather
    /// than being misparsed as a local path. Adding it means an S3 backend on
    /// the `pareto_storage` side (an `object_store` `aws` feature plus an
    /// `s3://` arm in `parse_storage_root`); the object-store branch here is
    /// already backend-agnostic and would carry it unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`LerobotError::Source`] when the URI is malformed, names an
    /// unsupported scheme (`s3://`), or when an object-store handle cannot be
    /// opened.
    pub fn parse(source: &str, auth: &GcsAuth) -> Result<Self, LerobotError> {
        if source.trim_start().starts_with("s3://") {
            return Err(LerobotError::Source {
                context: format!("parsing dataset source {source:?}"),
                detail: "s3:// dataset sources are not supported yet (only local paths, \
                         file://, and gs:// are)"
                    .to_owned(),
            });
        }

        let root = parse_storage_root(source).map_err(|parse_error| LerobotError::Source {
            context: format!("parsing dataset source {source:?}"),
            detail: parse_error.to_string(),
        })?;
        match root {
            StorageRoot::Local(path) => Ok(Self::Local(path)),
            gcs @ StorageRoot::Gcs { .. } => {
                let uri = gcs.describe();
                let storage =
                    Storage::open(&gcs, auth).map_err(|open_error| LerobotError::Source {
                        context: format!("opening object-store dataset source {uri}"),
                        detail: open_error.to_string(),
                    })?;
                Ok(Self::ObjectStore(ObjectStoreDatasetSource { storage, uri }))
            }
        }
    }

    /// Wraps an already-open [`Storage`] as an object-store dataset source with
    /// the stable identity `uri`.
    ///
    /// This is the seam that lets the object-store branch be exercised with a
    /// `LocalFileSystem`-backed store (no real GCS): a test opens a [`Storage`]
    /// over a temp directory laid out as a dataset and passes it here.
    /// Production code uses [`DatasetSource::parse`].
    #[must_use]
    pub fn from_storage(storage: Storage, uri: impl Into<String>) -> Self {
        Self::ObjectStore(ObjectStoreDatasetSource {
            storage,
            uri: uri.into(),
        })
    }

    /// A stable, log-safe identifier for this source: the local path or the
    /// object-store URI. This is what the registry and index manifest record so
    /// the dataset can be reopened later.
    #[must_use]
    pub fn identifier(&self) -> String {
        match self {
            Self::Local(path) => path.to_string_lossy().into_owned(),
            Self::ObjectStore(object_store) => object_store.uri.clone(),
        }
    }

    /// Human/log-friendly description (no secrets); same as [`Self::identifier`].
    #[must_use]
    pub fn describe(&self) -> String {
        self.identifier()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_bare_local_path() {
        let source =
            DatasetSource::parse("/data/ds", &GcsAuth::Default).expect("local path parses");
        assert!(
            matches!(source, DatasetSource::Local(ref path) if path == std::path::Path::new("/data/ds"))
        );
        assert_eq!(source.identifier(), "/data/ds");
    }

    #[test]
    fn parses_a_file_uri_to_local() {
        let source =
            DatasetSource::parse("file:///data/ds", &GcsAuth::Default).expect("file uri parses");
        assert!(matches!(source, DatasetSource::Local(_)));
    }

    #[test]
    fn rejects_s3_with_a_clear_error_rather_than_misparsing_it_as_local() {
        let error = DatasetSource::parse("s3://bucket/ds", &GcsAuth::Default)
            .expect_err("s3 must be rejected, not treated as a local path");
        assert!(
            matches!(error, LerobotError::Source { ref detail, .. } if detail.contains("s3://")),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn parses_a_gs_uri_to_an_object_store_source_with_its_uri_identity() {
        // Parsing only builds the client — no network and no runtime needed.
        let source = DatasetSource::parse("gs://my-bucket/datasets/acme", &GcsAuth::Default)
            .expect("gs uri parses");
        assert!(matches!(source, DatasetSource::ObjectStore(_)));
        assert_eq!(source.identifier(), "gs://my-bucket/datasets/acme");
    }
}

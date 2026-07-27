//! The storage-root location abstraction, parsed once at the boundary.

use std::path::PathBuf;

use crate::error::StorageError;

/// A parsed, validated storage root: either a local directory or a GCS
/// bucket-and-prefix. Produced by [`parse_storage_root`] at the system
/// boundary so the rest of the program branches on a typed variant instead of
/// re-inspecting a raw URI string (parse, don't validate).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageRoot {
    /// A directory on the local filesystem. All keys resolve beneath it.
    Local(PathBuf),
    /// A Google Cloud Storage bucket, optionally scoped to a key prefix.
    Gcs {
        /// Bucket name (never empty).
        bucket: String,
        /// Prefix under the bucket, normalized to no leading/trailing slash
        /// (may be empty, meaning the whole bucket).
        prefix: String,
    },
}

impl StorageRoot {
    /// Builds the URI to hand to `lancedb::connect` for a table directory under
    /// this root.
    ///
    /// - `Local`: the joined absolute filesystem path (lance opens it directly).
    /// - `Gcs`: `gs://bucket/prefix/table_dir_key` (empty prefix is skipped).
    ///
    /// The returned local path is only absolute if this root's path is; a
    /// [`Storage`](crate::Storage) opened via [`Storage::open`](crate::Storage::open)
    /// always holds an absolutized local root, so its `lance_table_uri` is
    /// absolute.
    #[must_use]
    pub fn lance_table_uri(&self, table_dir_key: &str) -> String {
        let table_dir_key = table_dir_key.trim_matches('/');
        match self {
            Self::Local(root) => root.join(table_dir_key).to_string_lossy().into_owned(),
            Self::Gcs { bucket, prefix } => {
                let joined = join_gcs_key(prefix, table_dir_key);
                format!("gs://{bucket}/{joined}")
            }
        }
    }

    /// A human/log-friendly description of this root. Contains no secrets, so
    /// it is safe to log: `"gs://bucket/prefix"` or the local path.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Local(root) => root.to_string_lossy().into_owned(),
            Self::Gcs { bucket, prefix } if prefix.is_empty() => format!("gs://{bucket}"),
            Self::Gcs { bucket, prefix } => format!("gs://{bucket}/{prefix}"),
        }
    }
}

/// Joins a GCS prefix and a key with a single slash, skipping an empty prefix.
pub(crate) fn join_gcs_key(prefix: &str, key: &str) -> String {
    let key = key.trim_start_matches('/');
    if prefix.is_empty() {
        key.to_owned()
    } else {
        format!("{prefix}/{key}")
    }
}

/// Parses a storage-root URI into a typed [`StorageRoot`].
///
/// Accepted forms:
/// - `gs://bucket` or `gs://bucket/nested/prefix` — a GCS root. The bucket is
///   required; the prefix is normalized to have no leading or trailing slash.
/// - `file:///abs/path` — a local root (host must be empty or `localhost`; the
///   path must be absolute).
/// - a bare path (`/abs/path`, `relative/path`, `.data`) — a local root, taken
///   verbatim as a [`PathBuf`].
///
/// # Errors
///
/// Returns [`StorageError::InvalidUri`] for an empty/whitespace URI, a `gs://`
/// URI without a bucket, or a `file://` URI that is not absolute.
pub fn parse_storage_root(uri: &str) -> Result<StorageRoot, StorageError> {
    if uri.trim().is_empty() {
        return Err(StorageError::InvalidUri {
            uri: uri.to_owned(),
            detail: "storage root URI must not be empty".to_owned(),
        });
    }

    if let Some(after_scheme) = uri.strip_prefix("gs://") {
        return parse_gcs_root(uri, after_scheme);
    }

    if let Some(after_scheme) = uri.strip_prefix("file://") {
        return parse_file_root(uri, after_scheme);
    }

    Ok(StorageRoot::Local(PathBuf::from(uri)))
}

fn parse_gcs_root(uri: &str, after_scheme: &str) -> Result<StorageRoot, StorageError> {
    let (bucket, prefix) = match after_scheme.split_once('/') {
        Some((bucket, rest)) => (bucket, rest),
        None => (after_scheme, ""),
    };
    if bucket.is_empty() {
        return Err(StorageError::InvalidUri {
            uri: uri.to_owned(),
            detail: "gs:// URI must include a bucket name".to_owned(),
        });
    }
    Ok(StorageRoot::Gcs {
        bucket: bucket.to_owned(),
        prefix: prefix.trim_matches('/').to_owned(),
    })
}

fn parse_file_root(uri: &str, after_scheme: &str) -> Result<StorageRoot, StorageError> {
    // Support the common `file:///abs` (empty host) and `file://localhost/abs`.
    let path = after_scheme
        .strip_prefix("localhost")
        .unwrap_or(after_scheme);
    if !path.starts_with('/') {
        return Err(StorageError::InvalidUri {
            uri: uri.to_owned(),
            detail: "file:// URI must be absolute, e.g. file:///abs/path".to_owned(),
        });
    }
    Ok(StorageRoot::Local(PathBuf::from(path)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gcs_bucket_only_with_empty_prefix() {
        let root = parse_storage_root("gs://my-bucket").expect("valid gs uri");
        assert_eq!(
            root,
            StorageRoot::Gcs {
                bucket: "my-bucket".to_owned(),
                prefix: String::new(),
            }
        );
    }

    #[test]
    fn parses_gcs_nested_prefix_and_normalizes_slashes() {
        let root = parse_storage_root("gs://my-bucket/nested/prefix/").expect("valid gs uri");
        assert_eq!(
            root,
            StorageRoot::Gcs {
                bucket: "my-bucket".to_owned(),
                prefix: "nested/prefix".to_owned(),
            }
        );
    }

    #[test]
    fn parses_file_uri_to_local_absolute_path() {
        let root = parse_storage_root("file:///abs/data").expect("valid file uri");
        assert_eq!(root, StorageRoot::Local(PathBuf::from("/abs/data")));
    }

    #[test]
    fn parses_file_uri_with_localhost_host() {
        let root = parse_storage_root("file://localhost/abs/data").expect("valid file uri");
        assert_eq!(root, StorageRoot::Local(PathBuf::from("/abs/data")));
    }

    #[test]
    fn parses_bare_absolute_path_to_local() {
        let root = parse_storage_root("/abs/data").expect("valid bare path");
        assert_eq!(root, StorageRoot::Local(PathBuf::from("/abs/data")));
    }

    #[test]
    fn parses_bare_relative_path_to_local() {
        let root = parse_storage_root(".data/index").expect("valid bare path");
        assert_eq!(root, StorageRoot::Local(PathBuf::from(".data/index")));
    }

    #[test]
    fn rejects_empty_uri() {
        let err = parse_storage_root("   ").expect_err("empty must be rejected");
        assert!(matches!(err, StorageError::InvalidUri { .. }));
    }

    #[test]
    fn rejects_gcs_uri_without_bucket() {
        let err = parse_storage_root("gs://").expect_err("bucketless gs must be rejected");
        assert!(matches!(err, StorageError::InvalidUri { .. }));
    }

    #[test]
    fn rejects_gcs_uri_with_empty_bucket_before_prefix() {
        let err = parse_storage_root("gs:///prefix").expect_err("empty bucket must be rejected");
        assert!(matches!(err, StorageError::InvalidUri { .. }));
    }

    #[test]
    fn rejects_relative_file_uri() {
        let err = parse_storage_root("file://relative/path").expect_err("must be absolute");
        assert!(matches!(err, StorageError::InvalidUri { .. }));
    }

    #[test]
    fn lance_table_uri_for_gcs_has_scheme_bucket_prefix_and_table() {
        let root = StorageRoot::Gcs {
            bucket: "bucket".to_owned(),
            prefix: "datasets/acme".to_owned(),
        };
        assert_eq!(
            root.lance_table_uri("index/frames.lance"),
            "gs://bucket/datasets/acme/index/frames.lance"
        );
    }

    #[test]
    fn lance_table_uri_for_gcs_without_prefix_omits_extra_slash() {
        let root = StorageRoot::Gcs {
            bucket: "bucket".to_owned(),
            prefix: String::new(),
        };
        assert_eq!(
            root.lance_table_uri("frames.lance"),
            "gs://bucket/frames.lance"
        );
    }

    #[test]
    fn lance_table_uri_for_local_joins_the_table_dir() {
        let root = StorageRoot::Local(PathBuf::from("/abs/root"));
        assert_eq!(
            root.lance_table_uri("index/frames.lance"),
            "/abs/root/index/frames.lance"
        );
    }

    #[test]
    fn describe_redacts_no_secrets_and_shows_the_location() {
        assert_eq!(
            StorageRoot::Gcs {
                bucket: "b".to_owned(),
                prefix: "p/q".to_owned(),
            }
            .describe(),
            "gs://b/p/q"
        );
        assert_eq!(
            StorageRoot::Local(PathBuf::from("/data")).describe(),
            "/data"
        );
    }
}

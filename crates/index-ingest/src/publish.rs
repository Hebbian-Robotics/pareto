//! Transactional index publication.
//!
//! A rebuild used to delete the live index in place before writing its
//! replacement: a failure mid-build left the dataset with neither a serving
//! version nor a rollback point. Instead, each build writes into its own
//! immutable directory under `builds/{build_id}/`, and activation is a single
//! atomic write of the [`ACTIVE_POINTER_FILE_NAME`] pointer at the index root:
//!
//! ```text
//! indexes/{dataset_id}/
//!   active.json          -> { "build_dir": "builds/{build_id}" }
//!   builds/{build_id}/   manifest.json, frames.lance/, episodes.lance/, …
//!   annotations/         USER data, at the root, shared across builds
//! ```
//!
//! Readers resolve the active build via [`resolve_active_build_storage`]. No
//! build products at the index root are considered servable.

use serde::{Deserialize, Serialize};
use pareto_storage::{ConditionalPutOutcome, PutOutcome, Storage, VersionedValue};

use crate::error::IndexError;

/// Pointer object at the index root naming the currently-served build. Its
/// atomic write is the publication commit point.
pub const ACTIVE_POINTER_FILE_NAME: &str = "active.json";
/// Directory (relative to the index root) under which each immutable build
/// lives at `builds/{build_id}/`.
pub const BUILDS_DIR_NAME: &str = "builds";

/// Names the currently-active build directory (relative to the index root),
/// e.g. `builds/00000000001752300000000000000`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveBuildPointer {
    /// Build directory key relative to the index root (`builds/{build_id}`).
    pub build_dir: String,
}

/// The active pointer observed before a build starts, including the opaque
/// object-store version needed to publish with compare-and-swap semantics.
#[derive(Debug, Clone)]
pub struct ActiveBuildSnapshot {
    /// The active build at observation time, or `None` before first publication.
    pub pointer: Option<ActiveBuildPointer>,
    versioned_pointer: Option<VersionedValue<ActiveBuildPointer>>,
}

impl ActiveBuildSnapshot {
    /// Resolves this observed active build without rereading `active.json`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::NotAnIndex`] before the first build publication.
    pub fn build_storage(&self, index_root_storage: &Storage) -> Result<Storage, IndexError> {
        self.pointer
            .as_ref()
            .map(|pointer| index_root_storage.child(&pointer.build_dir))
            .ok_or_else(|| IndexError::NotAnIndex {
                root: index_root_storage.describe(),
            })
    }

    /// Whether two observations identify the same active-pointer revision.
    #[must_use]
    pub fn represents_same_active_build(&self, other: &Self) -> bool {
        match (&self.versioned_pointer, &other.versioned_pointer) {
            (None, None) => true,
            (Some(left), Some(right)) => left.represents_same_object_version(right),
            (None, Some(_)) | (Some(_), None) => false,
        }
    }
}

/// The `builds/{build_id}` directory key for a build stamped at `unix_nanos`.
/// Zero-padded so a lexicographic listing sorts chronologically.
#[must_use]
pub fn build_dir_for_nanos(unix_nanos: u128) -> String {
    format!("{BUILDS_DIR_NAME}/{unix_nanos:029}")
}

/// Reads the active-build pointer at the index root, or `None` when no pointer
/// has been published.
///
/// # Errors
///
/// Returns [`IndexError::Storage`] when the read fails, or [`IndexError::Json`]
/// when the pointer object is present but unparseable.
pub async fn read_active_pointer(root: &Storage) -> Result<Option<ActiveBuildPointer>, IndexError> {
    Ok(root.get_json(ACTIVE_POINTER_FILE_NAME).await?)
}

/// Reads the active pointer and its object-store version for a later atomic
/// publication. Call this before starting a build and pass the unchanged
/// snapshot to [`publish_build`] when the build finishes.
///
/// # Errors
///
/// Returns [`IndexError::Storage`] when the read fails, or [`IndexError::Json`]
/// when the pointer is present but unparseable.
pub async fn read_active_snapshot(root: &Storage) -> Result<ActiveBuildSnapshot, IndexError> {
    let versioned_pointer = root
        .get_versioned_json::<ActiveBuildPointer>(ACTIVE_POINTER_FILE_NAME)
        .await?;
    let pointer = versioned_pointer
        .as_ref()
        .map(|versioned| versioned.value.clone());
    Ok(ActiveBuildSnapshot {
        pointer,
        versioned_pointer,
    })
}

/// The [`Storage`] handle rooted at the currently-active published build.
///
/// # Errors
///
/// Returns [`IndexError::Storage`] / [`IndexError::Json`] when the pointer
/// cannot be read or parsed.
pub async fn resolve_active_build_storage(root: &Storage) -> Result<Storage, IndexError> {
    read_active_snapshot(root).await?.build_storage(root)
}

/// Atomically activates `build_dir` (a `builds/{build_id}` key) by writing the
/// pointer. This is the publication commit: until it lands the previous build
/// keeps serving, so a failed build never removes the live version.
///
/// # Errors
///
/// Returns [`IndexError::Storage`] when the pointer write fails.
pub async fn publish_build(
    root: &Storage,
    build_dir: &str,
    expected_active: &ActiveBuildSnapshot,
) -> Result<ActiveBuildPointer, IndexError> {
    let pointer = ActiveBuildPointer {
        build_dir: build_dir.to_owned(),
    };
    let published = match &expected_active.versioned_pointer {
        Some(expected_pointer) => {
            root.put_json_if_version(ACTIVE_POINTER_FILE_NAME, &pointer, expected_pointer)
                .await?
                == ConditionalPutOutcome::Updated
        }
        None => {
            root.put_json_if_absent(ACTIVE_POINTER_FILE_NAME, &pointer)
                .await?
                == PutOutcome::Created
        }
    };
    if published {
        Ok(pointer)
    } else {
        Err(IndexError::PublicationConflict {
            build_dir: build_dir.to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_dir_for_nanos_zero_pads_for_chronological_sort() {
        let earlier = build_dir_for_nanos(1_752_300_000_000_000_000);
        let later = build_dir_for_nanos(1_752_300_000_000_000_001);
        assert!(earlier.starts_with("builds/"));
        assert!(earlier < later, "lexicographic order must match time order");
    }

    #[tokio::test]
    async fn publish_then_resolve_points_at_the_active_build() {
        let scratch = tempfile::tempdir().expect("tempdir");
        let root = Storage::open_local_for_tests(scratch.path());
        let build_dir = build_dir_for_nanos(42);
        root.child(&build_dir)
            .put_bytes("manifest.json", b"{}".to_vec())
            .await
            .expect("write build manifest");

        let expected_active = read_active_snapshot(&root).await.expect("snapshot");
        publish_build(&root, &build_dir, &expected_active)
            .await
            .expect("publish");

        let resolved = resolve_active_build_storage(&root).await.expect("resolve");
        assert!(
            resolved.exists("manifest.json").await.expect("exists"),
            "resolved storage must see the build's manifest"
        );
        assert_eq!(
            read_active_pointer(&root).await.expect("read").unwrap(),
            ActiveBuildPointer { build_dir }
        );
    }

    #[tokio::test]
    async fn stale_publisher_cannot_replace_a_newer_active_build() {
        let scratch = tempfile::tempdir().expect("tempdir");
        let root = Storage::open_local_for_tests(scratch.path());
        let initially_missing = read_active_snapshot(&root).await.expect("missing snapshot");
        let competing_snapshot = read_active_snapshot(&root)
            .await
            .expect("competing snapshot");

        publish_build(&root, "builds/newer", &competing_snapshot)
            .await
            .expect("newer publication");
        let stale_error = publish_build(&root, "builds/stale", &initially_missing)
            .await
            .expect_err("stale publication must lose");

        assert!(matches!(
            stale_error,
            IndexError::PublicationConflict { .. }
        ));
        assert_eq!(
            read_active_pointer(&root).await.expect("active pointer"),
            Some(ActiveBuildPointer {
                build_dir: "builds/newer".to_owned()
            })
        );
    }

    #[tokio::test]
    async fn stale_rebuild_cannot_replace_a_concurrently_published_rebuild() {
        let scratch = tempfile::tempdir().expect("tempdir");
        let root = Storage::open_local_for_tests(scratch.path());
        let initially_missing = read_active_snapshot(&root).await.expect("missing snapshot");
        publish_build(&root, "builds/original", &initially_missing)
            .await
            .expect("original publication");

        let first_rebuild = read_active_snapshot(&root).await.expect("first snapshot");
        let stale_rebuild = read_active_snapshot(&root).await.expect("stale snapshot");
        publish_build(&root, "builds/newer", &first_rebuild)
            .await
            .expect("newer publication");
        let stale_error = publish_build(&root, "builds/stale", &stale_rebuild)
            .await
            .expect_err("stale rebuild must lose");

        assert!(matches!(
            stale_error,
            IndexError::PublicationConflict { .. }
        ));
        assert_eq!(
            read_active_pointer(&root).await.expect("active pointer"),
            Some(ActiveBuildPointer {
                build_dir: "builds/newer".to_owned()
            })
        );
    }
}

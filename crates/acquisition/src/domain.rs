use std::collections::BTreeSet;

use nonempty::NonEmpty;
use serde::{Deserialize, Serialize};

use crate::AcquisitionError;

/// Current durable acquisition-manifest schema.
pub const ACQUISITION_MANIFEST_VERSION: u32 = 1;

/// Hugging Face repository namespace passed to `hf download`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, strum::IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum HuggingFaceRepoType {
    /// Model repository.
    Model,
    /// Dataset repository.
    Dataset,
    /// Space repository.
    Space,
}

impl HuggingFaceRepoType {
    #[must_use]
    pub fn as_cli_value(self) -> &'static str {
        self.into()
    }
}

/// Exact immutable source selection to acquire from one Hugging Face repo.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HuggingFaceAcquisitionRequest {
    /// Stable job/run identity used for durable checkpoint and manifest keys.
    pub acquisition_id: String,
    /// Hugging Face repository id, for example `example-org/robot-dataset`.
    pub repo_id: String,
    /// Repository namespace.
    pub repo_type: HuggingFaceRepoType,
    /// Requested branch, tag, or commit. It is resolved once and pinned in the
    /// durable state before later batches are downloaded.
    pub revision: String,
    /// Exact repository-relative files. Globs are intentionally unsupported.
    pub files: Vec<String>,
}

impl HuggingFaceAcquisitionRequest {
    /// Validates and canonicalizes an external acquisition request.
    ///
    /// # Errors
    ///
    /// Returns [`AcquisitionError::InvalidRequest`] for an unsafe identity,
    /// malformed repo id, blank revision, empty selection, duplicate path, or
    /// non-relative source path.
    pub fn normalized(
        mut self,
    ) -> Result<ValidatedHuggingFaceAcquisitionRequest, AcquisitionError> {
        let normalized_acquisition_id = self.acquisition_id.trim().to_owned();
        let normalized_repo_id = self.repo_id.trim().to_owned();
        let normalized_revision = self.revision.trim().to_owned();
        self.acquisition_id = normalized_acquisition_id;
        self.repo_id = normalized_repo_id;
        self.revision = normalized_revision;
        self.files = self
            .files
            .into_iter()
            .map(|source_path| source_path.trim().to_owned())
            .collect();
        validate_path_segment("acquisition id", &self.acquisition_id)?;
        validate_repo_id(&self.repo_id)?;
        if self.revision.is_empty() {
            return Err(AcquisitionError::InvalidRequest {
                detail: "revision must not be blank".to_owned(),
            });
        }
        let unique_files: BTreeSet<String> = self.files.iter().cloned().collect();
        if unique_files.len() != self.files.len() {
            return Err(AcquisitionError::InvalidRequest {
                detail: "source file selection contains duplicates".to_owned(),
            });
        }
        for source_path in &self.files {
            validate_source_path(source_path)?;
        }
        self.files.sort();
        let Some(files) = NonEmpty::from_vec(self.files) else {
            return Err(AcquisitionError::InvalidRequest {
                detail: "at least one exact source file is required".to_owned(),
            });
        };
        Ok(ValidatedHuggingFaceAcquisitionRequest {
            acquisition_id: self.acquisition_id,
            repo_id: self.repo_id,
            repo_type: self.repo_type,
            revision: self.revision,
            files,
        })
    }
}

/// Canonical acquisition request accepted by the downloader. Its exact file
/// selection is non-empty by construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedHuggingFaceAcquisitionRequest {
    pub(crate) acquisition_id: String,
    pub(crate) repo_id: String,
    pub(crate) repo_type: HuggingFaceRepoType,
    pub(crate) revision: String,
    pub(crate) files: NonEmpty<String>,
}

impl ValidatedHuggingFaceAcquisitionRequest {
    #[must_use]
    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    #[must_use]
    pub fn acquisition_id(&self) -> &str {
        &self.acquisition_id
    }

    #[must_use]
    pub fn repo_id(&self) -> &str {
        &self.repo_id
    }

    #[must_use]
    pub fn repo_type(&self) -> HuggingFaceRepoType {
        self.repo_type
    }

    #[must_use]
    pub fn revision(&self) -> &str {
        &self.revision
    }

    /// The canonicalized (sorted, validated) exact file selection.
    pub fn files(&self) -> impl Iterator<Item = &str> {
        self.files.iter().map(String::as_str)
    }
}

/// One source file durably materialized under an immutable storage key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcquiredObject {
    /// Repository-relative source path.
    pub source_path: String,
    /// Key relative to the configured acquisition storage root.
    pub storage_key: String,
    /// Verified object size.
    pub size_bytes: u64,
}

/// Completion marker consumed by conversion jobs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcquisitionManifest {
    pub version: u32,
    pub acquisition_id: String,
    pub repo_id: String,
    pub repo_type: HuggingFaceRepoType,
    pub requested_revision: String,
    /// Immutable commit selected by the first transfer batch.
    pub resolved_revision: String,
    /// Human-readable storage root; object keys remain relative to this root.
    pub storage_root: String,
    /// Common immutable root containing every `source_path` in this manifest.
    /// A converter that natively supports object storage may consume this URI
    /// directly instead of materializing the files first.
    pub object_root_key: String,
    pub objects: Vec<AcquiredObject>,
    pub total_bytes: u64,
}

/// Coarse progress suitable for CLI output or durable job snapshots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AcquisitionProgress {
    Started {
        total_files: usize,
        already_acquired_files: usize,
    },
    BatchDownloading {
        batch_files: usize,
        remaining_files: usize,
    },
    /// The transfer hit the Hub's request quota; the kernel waits in-process
    /// for a fresh fixed rate-limit window instead of failing the batch.
    RateLimitWaiting {
        wait_seconds: u64,
        rate_limit_waits: u32,
    },
    BatchPublished {
        acquired_files: usize,
        total_files: usize,
        acquired_bytes: u64,
    },
    Finished {
        total_files: usize,
        total_bytes: u64,
        manifest_key: String,
    },
}

/// Coarse progress emitted while a converter worker materializes an acquired
/// selection into its local scratch disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MaterializationProgress {
    Started {
        total_files: usize,
        already_materialized_files: usize,
    },
    FileMaterialized {
        materialized_files: usize,
        total_files: usize,
        materialized_bytes: u64,
    },
    Finished {
        total_files: usize,
        total_bytes: u64,
        destination: String,
    },
}

/// Completed local view of one immutable acquisition manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaterializationSummary {
    pub acquisition_id: String,
    pub resolved_revision: String,
    pub destination: String,
    pub total_files: usize,
    pub total_bytes: u64,
    pub already_materialized_files: usize,
}

pub(crate) fn validate_acquisition_manifest(
    manifest: &AcquisitionManifest,
) -> Result<(), AcquisitionError> {
    validate_path_segment("acquisition id", &manifest.acquisition_id)?;
    validate_repo_id(&manifest.repo_id)?;
    validate_source_path(&manifest.object_root_key)?;
    if manifest.version != ACQUISITION_MANIFEST_VERSION {
        return Err(AcquisitionError::InvalidRequest {
            detail: format!(
                "unsupported acquisition manifest version {}",
                manifest.version
            ),
        });
    }
    if manifest.storage_root.trim().is_empty() {
        return Err(AcquisitionError::InvalidRequest {
            detail: "acquisition manifest storage root must not be blank".to_owned(),
        });
    }
    if manifest.requested_revision.trim().is_empty() {
        return Err(AcquisitionError::InvalidRequest {
            detail: "acquisition manifest requested revision must not be blank".to_owned(),
        });
    }
    if manifest.resolved_revision.len() != 40
        || !manifest
            .resolved_revision
            .chars()
            .all(|character| character.is_ascii_hexdigit())
    {
        return Err(AcquisitionError::InvalidRequest {
            detail: "acquisition manifest revision must be a full commit hash".to_owned(),
        });
    }
    let expected_object_root_key = format!(
        "raw/hugging-face/{}/revisions/{}",
        manifest.repo_id, manifest.resolved_revision
    );
    if manifest.object_root_key != expected_object_root_key {
        return Err(AcquisitionError::InvalidRequest {
            detail: format!(
                "acquisition manifest object root must be {expected_object_root_key:?}"
            ),
        });
    }
    if manifest.objects.is_empty() {
        return Err(AcquisitionError::InvalidRequest {
            detail: "acquisition manifest must contain at least one object".to_owned(),
        });
    }

    let mut unique_source_paths = BTreeSet::new();
    let mut computed_total_bytes = 0_u64;
    let mut previous_source_path: Option<&str> = None;
    for object in &manifest.objects {
        validate_source_path(&object.source_path)?;
        if previous_source_path.is_some_and(|previous| previous > object.source_path.as_str()) {
            return Err(AcquisitionError::InvalidRequest {
                detail: "acquisition manifest objects must be sorted by source path".to_owned(),
            });
        }
        previous_source_path = Some(&object.source_path);
        let expected_storage_key = format!("{}/{}", manifest.object_root_key, object.source_path);
        if object.storage_key != expected_storage_key {
            return Err(AcquisitionError::InvalidRequest {
                detail: format!(
                    "object {:?} must be stored at {:?}, found {:?}",
                    object.source_path, expected_storage_key, object.storage_key
                ),
            });
        }
        if !unique_source_paths.insert(object.source_path.as_str()) {
            return Err(AcquisitionError::InvalidRequest {
                detail: format!(
                    "acquisition manifest repeats source file {:?}",
                    object.source_path
                ),
            });
        }
        computed_total_bytes = computed_total_bytes
            .checked_add(object.size_bytes)
            .ok_or_else(|| AcquisitionError::InvalidRequest {
                detail: "acquisition manifest byte total overflows u64".to_owned(),
            })?;
    }
    if computed_total_bytes != manifest.total_bytes {
        return Err(AcquisitionError::InvalidRequest {
            detail: format!(
                "acquisition manifest total is {} bytes but objects sum to {computed_total_bytes}",
                manifest.total_bytes
            ),
        });
    }
    Ok(())
}

fn validate_repo_id(repo_id: &str) -> Result<(), AcquisitionError> {
    let segments: Vec<&str> = repo_id.split('/').collect();
    if segments.len() != 2 {
        return Err(AcquisitionError::InvalidRequest {
            detail: format!("repo id {repo_id:?} must be namespace/name"),
        });
    }
    for segment in segments {
        validate_path_segment("repo id segment", segment)?;
    }
    Ok(())
}

pub(crate) fn validate_source_path(source_path: &str) -> Result<(), AcquisitionError> {
    if source_path.is_empty()
        || source_path.starts_with('/')
        || source_path.ends_with('/')
        || source_path.contains('\\')
        || source_path
            .chars()
            .any(|character| matches!(character, '*' | '?' | '[' | ']'))
        || source_path
            .split('/')
            .any(|segment| segment.is_empty() || matches!(segment, "." | ".."))
    {
        return Err(AcquisitionError::InvalidRequest {
            detail: format!("source file {source_path:?} must be a safe relative path"),
        });
    }
    Ok(())
}

fn validate_path_segment(label: &str, value: &str) -> Result<(), AcquisitionError> {
    if value.is_empty()
        || !value
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_'))
    {
        return Err(AcquisitionError::InvalidRequest {
            detail: format!(
                "{label} {value:?} must contain only ASCII letters, digits, '-' and '_'"
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_types_encode_their_pinned_hf_cli_values() {
        // `hf download --repo-type …` accepts exactly these values.
        assert_eq!(HuggingFaceRepoType::Model.as_cli_value(), "model");
        assert_eq!(HuggingFaceRepoType::Dataset.as_cli_value(), "dataset");
        assert_eq!(HuggingFaceRepoType::Space.as_cli_value(), "space");
    }

    fn request(files: &[&str]) -> HuggingFaceAcquisitionRequest {
        HuggingFaceAcquisitionRequest {
            acquisition_id: "robot_dataset_acquisition".to_owned(),
            repo_id: "example-org/robot-dataset".to_owned(),
            repo_type: HuggingFaceRepoType::Dataset,
            revision: "main".to_owned(),
            files: files.iter().map(|path| (*path).to_owned()).collect(),
        }
    }

    #[test]
    fn request_normalization_sorts_exact_source_files() {
        let normalized = request(&["data/train/task/episode_2/episode.mcap", "README.md"])
            .normalized()
            .expect("valid request");
        assert_eq!(
            normalized.files.iter().cloned().collect::<Vec<_>>(),
            vec![
                "README.md".to_owned(),
                "data/train/task/episode_2/episode.mcap".to_owned()
            ]
        );
    }

    #[test]
    fn request_rejects_glob_like_or_traversing_source_paths() {
        for invalid_path in [
            "../episode.mcap",
            "/data/episode.mcap",
            "data//episode.mcap",
            "data\\episode.mcap",
            "data/*/episode.mcap",
            "data/episode?.mcap",
        ] {
            assert!(
                request(&[invalid_path]).normalized().is_err(),
                "{invalid_path}"
            );
        }
    }

    #[test]
    fn request_rejects_duplicate_source_files() {
        assert!(
            request(&["data/episode.mcap", "data/episode.mcap"])
                .normalized()
                .is_err()
        );
    }
}

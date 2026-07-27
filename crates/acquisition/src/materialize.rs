use std::path::{Path, PathBuf};

use futures::{StreamExt, TryStreamExt, stream};
use pareto_storage::{FetchOutcome, Storage};

use crate::domain::validate_acquisition_manifest;
use crate::{
    AcquisitionError, AcquisitionManifest, MaterializationProgress, MaterializationSummary,
    acquisition_manifest_key,
};

const LOCAL_MANIFEST_FILENAME: &str = ".pareto-acquisition-manifest.json";

/// Materializes one completed acquisition into a converter worker's local disk.
///
/// Existing files with the expected size are reused. Missing or mismatched
/// files are streamed concurrently through [`Storage::get_to_file`], which
/// writes an atomic partial file and never buffers a complete object in memory.
/// The local manifest is published last and serves as the local completion
/// marker.
///
/// # Errors
///
/// Returns [`AcquisitionError`] when the completed manifest is absent or
/// invalid, a durable object is missing, a materialized size differs, local
/// filesystem operations fail, or storage cannot stream an object.
pub async fn materialize_acquisition(
    storage: &Storage,
    acquisition_id: &str,
    destination: &Path,
    max_concurrent_files: usize,
    report_progress: &(dyn Fn(MaterializationProgress) + Send + Sync),
) -> Result<MaterializationSummary, AcquisitionError> {
    materialize_acquisition_selection(
        storage,
        acquisition_id,
        destination,
        max_concurrent_files,
        report_progress,
        None,
    )
    .await
}

/// [`materialize_acquisition`] over a SELECTED subset of the acquisition's
/// objects (matched by source path); `None` materializes everything. A
/// selection never writes the local completion manifest — that marker means
/// "the WHOLE acquisition is here" and belongs to whole materializations
/// only.
///
/// # Errors
///
/// Same failure surface as [`materialize_acquisition`].
pub async fn materialize_acquisition_selection(
    storage: &Storage,
    acquisition_id: &str,
    destination: &Path,
    max_concurrent_files: usize,
    report_progress: &(dyn Fn(MaterializationProgress) + Send + Sync),
    selected_source_paths: Option<&(dyn Fn(&str) -> bool + Send + Sync)>,
) -> Result<MaterializationSummary, AcquisitionError> {
    if max_concurrent_files == 0 {
        return Err(AcquisitionError::InvalidRequest {
            detail: "maximum concurrent materialized files must be at least 1".to_owned(),
        });
    }
    let manifest = read_acquisition_manifest(storage, acquisition_id).await?;

    std::fs::create_dir_all(destination).map_err(|source| AcquisitionError::Io {
        context: format!(
            "creating materialization destination {}",
            destination.display()
        ),
        source,
    })?;

    let mut already_materialized_files = 0_usize;
    let mut materialized_files = 0_usize;
    let mut materialized_bytes = 0_u64;
    let mut selected_total_files = 0_usize;
    let mut pending_objects = Vec::new();
    for object in &manifest.objects {
        if selected_source_paths.is_some_and(|selected| !selected(&object.source_path)) {
            continue;
        }
        selected_total_files += 1;
        let local_path = destination.join(&object.source_path);
        if existing_file_has_size(&local_path, object.size_bytes)? {
            already_materialized_files += 1;
            materialized_files += 1;
            materialized_bytes += object.size_bytes;
        } else {
            pending_objects.push(object.clone());
        }
    }
    report_progress(MaterializationProgress::Started {
        total_files: selected_total_files,
        already_materialized_files,
    });

    let mut materializations = stream::iter(pending_objects)
        .map(|object| {
            let storage = storage.clone();
            let local_path = destination.join(&object.source_path);
            async move {
                let fetch_outcome = storage
                    .get_to_file(&object.storage_key, &local_path)
                    .await?;
                if fetch_outcome == FetchOutcome::NotFound {
                    return Err(AcquisitionError::AcquiredObjectMissing {
                        source_path: object.source_path,
                        storage_key: object.storage_key,
                    });
                }
                verify_materialized_size(&local_path, object.size_bytes)?;
                Ok(object.size_bytes)
            }
        })
        .buffer_unordered(max_concurrent_files);

    while let Some(object_size) = materializations.try_next().await? {
        materialized_files += 1;
        materialized_bytes += object_size;
        report_progress(MaterializationProgress::FileMaterialized {
            materialized_files,
            total_files: selected_total_files,
            materialized_bytes,
        });
    }

    if selected_source_paths.is_none() {
        write_local_completion_manifest(destination, &manifest)?;
    }
    let summary = MaterializationSummary {
        acquisition_id: manifest.acquisition_id,
        resolved_revision: manifest.resolved_revision,
        destination: destination.display().to_string(),
        total_files: materialized_files,
        total_bytes: materialized_bytes,
        already_materialized_files,
    };
    report_progress(MaterializationProgress::Finished {
        total_files: summary.total_files,
        total_bytes: summary.total_bytes,
        destination: summary.destination.clone(),
    });
    Ok(summary)
}

/// Loads and validates one completed acquisition's durable manifest.
///
/// This is the completion marker the acquisition job publishes last; consumers
/// (materialization, conversion planning) treat its presence as "every listed
/// object is durably stored".
///
/// # Errors
///
/// Returns [`AcquisitionError`] when the manifest is absent, invalid, or was
/// published for a different acquisition id or storage root.
pub async fn read_acquisition_manifest(
    storage: &Storage,
    acquisition_id: &str,
) -> Result<AcquisitionManifest, AcquisitionError> {
    let manifest_key = acquisition_manifest_key(acquisition_id);
    let manifest = storage
        .get_json::<AcquisitionManifest>(&manifest_key)
        .await?
        .ok_or_else(|| AcquisitionError::ManifestNotFound {
            acquisition_id: acquisition_id.to_owned(),
        })?;
    validate_acquisition_manifest(&manifest)?;
    if manifest.acquisition_id != acquisition_id {
        return Err(AcquisitionError::StateConflict {
            acquisition_id: acquisition_id.to_owned(),
            detail: format!(
                "manifest contains acquisition id {:?}",
                manifest.acquisition_id
            ),
        });
    }
    if manifest.storage_root != storage.describe() {
        return Err(AcquisitionError::StateConflict {
            acquisition_id: acquisition_id.to_owned(),
            detail: format!(
                "manifest storage root is {:?}, but materialization opened {:?}",
                manifest.storage_root,
                storage.describe()
            ),
        });
    }
    Ok(manifest)
}

fn existing_file_has_size(path: &Path, expected_size: u64) -> Result<bool, AcquisitionError> {
    match std::fs::metadata(path) {
        Ok(metadata) => Ok(metadata.is_file() && metadata.len() == expected_size),
        Err(source) if source.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(AcquisitionError::Io {
            context: format!("reading existing materialized file {}", path.display()),
            source,
        }),
    }
}

fn verify_materialized_size(path: &Path, expected_size: u64) -> Result<(), AcquisitionError> {
    let actual_size = std::fs::metadata(path)
        .map_err(|source| AcquisitionError::Io {
            context: format!("reading materialized file metadata for {}", path.display()),
            source,
        })?
        .len();
    if actual_size != expected_size {
        return Err(AcquisitionError::UnexpectedMaterializedFileSize {
            path: path.display().to_string(),
            expected_size,
            actual_size,
        });
    }
    Ok(())
}

fn write_local_completion_manifest(
    destination: &Path,
    manifest: &AcquisitionManifest,
) -> Result<(), AcquisitionError> {
    let manifest_path = destination.join(LOCAL_MANIFEST_FILENAME);
    let partial_path = PathBuf::from(format!("{}.partial", manifest_path.display()));
    let rendered = serde_json::to_vec_pretty(manifest).map_err(|source| AcquisitionError::Io {
        context: "serializing local acquisition completion manifest".to_owned(),
        source: std::io::Error::new(std::io::ErrorKind::InvalidData, source),
    })?;
    std::fs::write(&partial_path, rendered).map_err(|source| AcquisitionError::Io {
        context: format!("writing {}", partial_path.display()),
        source,
    })?;
    std::fs::rename(&partial_path, &manifest_path).map_err(|source| AcquisitionError::Io {
        context: format!("publishing {}", manifest_path.display()),
        source,
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use pareto_storage::{GcsAuth, parse_storage_root};

    use super::*;
    use crate::{ACQUISITION_MANIFEST_VERSION, AcquiredObject, HuggingFaceRepoType};

    #[tokio::test]
    async fn materialization_streams_objects_and_reuses_completed_files() {
        let storage_directory = tempfile::tempdir().expect("storage tempdir");
        let materialized_directory = tempfile::tempdir().expect("materialization tempdir");
        let storage_root = parse_storage_root(
            storage_directory
                .path()
                .to_str()
                .expect("utf-8 storage path"),
        )
        .expect("storage root");
        let storage = Storage::open(&storage_root, &GcsAuth::Default).expect("storage");
        let object_root_key =
            "raw/hugging-face/org/repo/revisions/0123456789abcdef0123456789abcdef01234567";
        let source_path = "data/train/task/episode_1/episode.mcap";
        let storage_key = format!("{object_root_key}/{source_path}");
        storage
            .put_bytes(&storage_key, b"mcap bytes".to_vec())
            .await
            .expect("source object");
        let manifest = AcquisitionManifest {
            version: ACQUISITION_MANIFEST_VERSION,
            acquisition_id: "robot_dataset_acquisition".to_owned(),
            repo_id: "org/repo".to_owned(),
            repo_type: HuggingFaceRepoType::Dataset,
            requested_revision: "main".to_owned(),
            resolved_revision: "0123456789abcdef0123456789abcdef01234567".to_owned(),
            storage_root: storage.describe(),
            object_root_key: object_root_key.to_owned(),
            objects: vec![AcquiredObject {
                source_path: source_path.to_owned(),
                storage_key,
                size_bytes: 10,
            }],
            total_bytes: 10,
        };
        storage
            .put_json(
                "acquisitions/robot_dataset_acquisition/manifest.json",
                &manifest,
            )
            .await
            .expect("manifest");

        let first = materialize_acquisition(
            &storage,
            "robot_dataset_acquisition",
            materialized_directory.path(),
            4,
            &|_| {},
        )
        .await
        .expect("first materialization");
        assert_eq!(first.already_materialized_files, 0);
        assert_eq!(
            std::fs::read(materialized_directory.path().join(source_path)).expect("materialized"),
            b"mcap bytes"
        );

        let second = materialize_acquisition(
            &storage,
            "robot_dataset_acquisition",
            materialized_directory.path(),
            4,
            &|_| {},
        )
        .await
        .expect("resumed materialization");
        assert_eq!(second.already_materialized_files, 1);
    }
}

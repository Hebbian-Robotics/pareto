//! Validated durable specifications for acquisition and dataset conversion jobs.

use std::num::NonZeroUsize;

use serde::{Deserialize, Serialize};
use pareto_acquisition::{HuggingFaceAcquisitionRequest, HuggingFaceRepoType};
use pareto_http_dto::dto::{
    CreateAcquisitionJobRequest, CreateConversionJobRequest, DatasetConverterRequest,
    HuggingFaceRepoTypeDto, PreparedCamerasRequest,
};
use pareto_storage::{StorageRoot, parse_storage_root};

const DEFAULT_ACQUISITION_BATCH_SIZE: usize = 128;
const DEFAULT_DOWNLOAD_WORKERS: usize = 32;
const DEFAULT_UPLOAD_WORKERS: usize = 8;
const DEFAULT_CONVERSION_WORKERS: usize = 8;
const DEFAULT_IMAGE_HEIGHT: u32 = 480;
const DEFAULT_IMAGE_WIDTH: u32 = 640;
const DEFAULT_GPU_CONSTANT_QUALITY: u32 = 28;
const DEFAULT_GPU_PRESET: &str = "P1";
const DEFAULT_GPU_BATCH_SIZE: usize = 64;
const DEFAULT_PREPARED_MATERIALIZATION_FILES: usize = 16;
const DEFAULT_PREPARED_PUBLISH_FILES: usize = 8;

/// Worker-independent acquisition parameters persisted in a job record.
///
/// The exact file selection is NOT persisted here for staged submissions: the
/// staged workflow copies the spec into every activity input, so a spec
/// carrying tens of thousands of paths would blow Temporal's gRPC message
/// limit the moment its chunks fan out. [`stage_acquisition_file_list`] moves
/// the list into durable storage at admission and leaves only
/// [`Self::requested_files_key`] behind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcquisitionJobSpec {
    pub acquisition_id: String,
    pub repo_id: String,
    pub repo_type: HuggingFaceRepoType,
    pub revision: String,
    /// Inline exact file selection, carried only between admission parsing
    /// and [`stage_acquisition_file_list`]. Empty once the list has been
    /// staged durably (see [`Self::requested_files_key`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
    /// Storage key (relative to `destination`) holding the staged exact file
    /// selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_files_key: Option<String>,
    pub destination: String,
    pub batch_size: usize,
    pub max_download_workers: usize,
    pub max_upload_workers: usize,
    pub xet_high_performance: bool,
}

/// Acquisition spec parsed into the domain types used by an executing worker.
/// The full request (with the file list) is assembled by the plan step once
/// the selection is loaded from its staged key; later steps work from the
/// frozen plan alone.
#[derive(Debug)]
pub struct ResolvedAcquisitionJobSpec {
    /// Path-segment-validated acquisition id.
    pub acquisition_id: String,
    pub repo_id: String,
    pub repo_type: HuggingFaceRepoType,
    pub revision: String,
    /// Storage key (relative to [`Self::destination_root`]) holding the
    /// durably staged exact file selection.
    pub requested_files_key: String,
    pub destination_root: StorageRoot,
    pub batch_size: NonZeroUsize,
    pub max_download_workers: NonZeroUsize,
    pub max_upload_workers: NonZeroUsize,
    pub xet_high_performance: bool,
}

impl AcquisitionJobSpec {
    /// Parses an HTTP request once and returns the durable normalized spec plus
    /// its target dataset id for the job-record index.
    ///
    /// # Errors
    ///
    /// Returns an error when the dataset id, acquisition request, destination,
    /// or worker limits violate the durable acquisition contract.
    pub fn parse_request(request: CreateAcquisitionJobRequest) -> Result<(String, Self), String> {
        let dataset_id = parse_pipeline_dataset_id(&request.dataset)?;
        let spec = Self {
            acquisition_id: request.acquisition_id,
            repo_id: request.repo_id,
            repo_type: map_repo_type(request.repo_type),
            revision: request.revision,
            files: request.files,
            destination: request.destination,
            batch_size: optional_positive_usize(
                request.batch_size,
                DEFAULT_ACQUISITION_BATCH_SIZE,
                "batch_size",
            )?,
            max_download_workers: optional_positive_usize(
                request.max_download_workers,
                DEFAULT_DOWNLOAD_WORKERS,
                "max_download_workers",
            )?,
            max_upload_workers: optional_positive_usize(
                request.max_upload_workers,
                DEFAULT_UPLOAD_WORKERS,
                "max_upload_workers",
            )?,
            xet_high_performance: request.xet_high_performance.unwrap_or(false),
            requested_files_key: None,
        };
        // Full request validation (id charset, repo id, path safety, dedupe)
        // happens once at the boundary while the list is still inline.
        HuggingFaceAcquisitionRequest {
            acquisition_id: spec.acquisition_id.clone(),
            repo_id: spec.repo_id.clone(),
            repo_type: spec.repo_type,
            revision: spec.revision.clone(),
            files: spec.files.clone(),
        }
        .normalized()
        .map_err(|request_error| request_error.to_string())?;
        parse_durable_gcs_root(&spec.destination, "destination")?;
        Ok((dataset_id, spec))
    }

    /// Re-parses a persisted spec at the worker boundary. The exact file
    /// selection is consumed ONLY through [`Self::requested_files_key`]:
    /// admission stages the list durably before the spec rides any workflow
    /// payload.
    ///
    /// # Errors
    ///
    /// Returns an error when persisted fields no longer satisfy the
    /// acquisition request, storage destination, staged-file-key, or positive
    /// worker-limit invariants.
    pub fn resolve(&self) -> Result<ResolvedAcquisitionJobSpec, String> {
        // A single-path probe request validates the identity fields (id
        // charset, repo id shape, non-blank revision) without requiring the
        // staged file list; the plan step re-validates the FULL request once
        // the list is loaded.
        HuggingFaceAcquisitionRequest {
            acquisition_id: self.acquisition_id.clone(),
            repo_id: self.repo_id.clone(),
            repo_type: self.repo_type,
            revision: self.revision.clone(),
            files: vec!["identity-probe".to_owned()],
        }
        .normalized()
        .map_err(|request_error| request_error.to_string())?;
        let requested_files_key = match (&self.requested_files_key, self.files.is_empty()) {
            (Some(key), true) => key.clone(),
            (Some(_), false) => {
                return Err(
                    "the spec carries both an inline file list and a staged file key".to_owned(),
                );
            }
            (None, _) => {
                return Err(
                    "the spec carries no staged file key: the exact file selection is staged \
                     durably at admission"
                        .to_owned(),
                );
            }
        };
        let destination_root = parse_durable_gcs_root(&self.destination, "destination")?;
        Ok(ResolvedAcquisitionJobSpec {
            acquisition_id: self.acquisition_id.trim().to_owned(),
            repo_id: self.repo_id.trim().to_owned(),
            repo_type: self.repo_type,
            revision: self.revision.trim().to_owned(),
            requested_files_key,
            destination_root,
            batch_size: NonZeroUsize::new(self.batch_size)
                .ok_or_else(|| "batch_size must be positive".to_owned())?,
            max_download_workers: NonZeroUsize::new(self.max_download_workers)
                .ok_or_else(|| "max_download_workers must be positive".to_owned())?,
            max_upload_workers: NonZeroUsize::new(self.max_upload_workers)
                .ok_or_else(|| "max_upload_workers must be positive".to_owned())?,
            xet_high_performance: self.xet_high_performance,
        })
    }
}

/// Moves a submission's exact file list OUT of the spec into durable storage
/// under the acquisition's destination root, returning the pointer-carrying
/// spec. Create-if-absent with an identical-content check: a resubmission of
/// the same acquisition id with a different list fails loud instead of
/// silently mixing selections. Idempotent for an already-staged spec.
///
/// # Errors
///
/// Returns an error when the destination cannot be opened, the staged list
/// conflicts with an earlier submission's, or storage fails.
pub async fn stage_acquisition_file_list(
    mut spec: AcquisitionJobSpec,
) -> Result<AcquisitionJobSpec, String> {
    if spec.requested_files_key.is_some() && spec.files.is_empty() {
        return Ok(spec);
    }
    // Canonical order so an identical reselection stages byte-identical
    // content regardless of request ordering.
    spec.files.sort();
    // Full-request validation (id charset, repo id, path safety, non-empty
    // deduped selection) keeps the id-derived storage key safe even when a
    // caller skips [`AcquisitionJobSpec::parse_request`].
    let validated_request = HuggingFaceAcquisitionRequest {
        acquisition_id: spec.acquisition_id.clone(),
        repo_id: spec.repo_id.clone(),
        repo_type: spec.repo_type,
        revision: spec.revision.clone(),
        files: spec.files.clone(),
    }
    .normalized()
    .map_err(|request_error| request_error.to_string())?;
    let destination_root = parse_durable_gcs_root(&spec.destination, "destination")?;
    let storage = pareto_storage::Storage::open(&destination_root, &crate::gcs_auth_from_env())
        .map_err(|storage_error| format!("cannot open acquisition destination: {storage_error}"))?;
    let files_key = pareto_acquisition::requested_files_key(validated_request.acquisition_id());
    storage
        .put_json_if_absent(&files_key, &spec.files)
        .await
        .map_err(|storage_error| format!("cannot stage the file list: {storage_error}"))?;
    let staged_files = storage
        .get_json::<Vec<String>>(&files_key)
        .await
        .map_err(|storage_error| format!("cannot read back the staged file list: {storage_error}"))?
        .ok_or_else(|| "the staged file list disappeared right after creation".to_owned())?;
    if staged_files != spec.files {
        return Err(format!(
            "acquisition {:?} already has a staged file list with different contents; \
             use a fresh acquisition id for a different selection",
            validated_request.acquisition_id()
        ));
    }
    spec.files = Vec::new();
    spec.requested_files_key = Some(files_key);
    Ok(spec)
}

/// Worker-independent conversion parameters persisted in a job record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversionJobSpec {
    pub acquisition_id: String,
    pub acquisition_source: String,
    pub dataset_destination: String,
    pub converter: DatasetConverterSpec,
    /// Finalize-acceptance override: seal despite up to this many skipped
    /// episodes (unsupported stations, unconformable timing). Omitted uses
    /// the 1%/floor-8 heuristic. Kept OUTSIDE [`Self::converter`] — it
    /// changes what finalize ACCEPTS, not what chunks produce, so a
    /// resubmission with a budget shares the staging namespace (and every
    /// already-sealed episode) with the default-budget run it rescues.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_skipped_episodes: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "converter", content = "parameters", rename_all = "snake_case")]
pub enum DatasetConverterSpec {
    MediaConverter(MediaConverterSpec),
    PreparedLerobotSubset(PreparedLerobotSubsetSpec),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaConverterSpec {
    pub lerobot_repo_id: String,
    pub robot_type: String,
    pub image_height: u32,
    pub image_width: u32,
    pub worker_count: usize,
    pub gpu_count: Option<usize>,
    pub gpu_constant_quality: u32,
    pub gpu_preset: String,
    pub gpu_batch_size: usize,
}

/// CPU-only normalization of a prepared packed `LeRobot` dataset: the
/// GENERIC selection spec plus worker concurrency knobs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedLerobotSubsetSpec {
    pub subset: pareto_dataset_ingestion::PreparedSubsetSpec,
    pub max_materialization_files: usize,
    pub max_publish_files: usize,
}

pub struct ResolvedConversionJobSpec {
    pub acquisition_id: String,
    pub acquisition_source_root: StorageRoot,
    pub dataset_destination_root: StorageRoot,
    pub converter: DatasetConverterSpec,
    /// See [`ConversionJobSpec::max_skipped_episodes`].
    pub max_skipped_episodes: Option<u32>,
}

impl ConversionJobSpec {
    /// Parses an HTTP request into a validated durable conversion specification.
    ///
    /// # Errors
    ///
    /// Returns an error when the dataset id, storage roots, or converter
    /// parameters violate the conversion contract.
    pub fn parse_request(request: CreateConversionJobRequest) -> Result<(String, Self), String> {
        let dataset_id = parse_pipeline_dataset_id(&request.dataset)?;
        let converter = match request.converter {
            DatasetConverterRequest::MediaConverter {
                lerobot_repo_id,
                robot_type,
                image_height,
                image_width,
                worker_count,
                gpu_count,
                gpu_constant_quality,
                gpu_preset,
                gpu_batch_size,
            } => DatasetConverterSpec::MediaConverter(MediaConverterSpec {
                lerobot_repo_id: non_blank_or_default(
                    lerobot_repo_id,
                    "example-org/robot-dataset",
                    "lerobot_repo_id",
                )?,
                robot_type: non_blank_or_default(robot_type, "yam_bimanual", "robot_type")?,
                image_height: image_height.unwrap_or(DEFAULT_IMAGE_HEIGHT),
                image_width: image_width.unwrap_or(DEFAULT_IMAGE_WIDTH),
                worker_count: optional_positive_usize(
                    worker_count,
                    DEFAULT_CONVERSION_WORKERS,
                    "worker_count",
                )?,
                gpu_count: gpu_count
                    .map(|count| positive_usize(count, "gpu_count"))
                    .transpose()?,
                gpu_constant_quality: gpu_constant_quality.unwrap_or(DEFAULT_GPU_CONSTANT_QUALITY),
                gpu_preset: non_blank_or_default(gpu_preset, DEFAULT_GPU_PRESET, "gpu_preset")?,
                gpu_batch_size: optional_positive_usize(
                    gpu_batch_size,
                    DEFAULT_GPU_BATCH_SIZE,
                    "gpu_batch_size",
                )?,
            }),
            prepared_request @ DatasetConverterRequest::PreparedLerobotSubset { .. } => {
                DatasetConverterSpec::PreparedLerobotSubset(parse_prepared_subset_request(
                    prepared_request,
                )?)
            }
        };
        let spec = Self {
            acquisition_id: request.acquisition_id,
            acquisition_source: request.acquisition_source,
            dataset_destination: request.dataset_destination,
            converter,
            max_skipped_episodes: request.max_skipped_episodes,
        };
        spec.resolve()?;
        Ok((dataset_id, spec))
    }

    /// Re-parses a persisted conversion specification at the worker boundary.
    ///
    /// # Errors
    ///
    /// Returns an error when the acquisition identity, storage roots, or
    /// converter parameters no longer satisfy the conversion contract.
    pub fn resolve(&self) -> Result<ResolvedConversionJobSpec, String> {
        if self.acquisition_id.trim().is_empty() {
            return Err("acquisition_id must not be blank".to_owned());
        }
        let acquisition_source_root =
            parse_durable_gcs_root(&self.acquisition_source, "acquisition_source")?;
        let dataset_destination_root =
            parse_durable_gcs_root(&self.dataset_destination, "dataset_destination")?;
        if acquisition_source_root == dataset_destination_root {
            return Err("dataset_destination must differ from acquisition_source".to_owned());
        }
        match &self.converter {
            DatasetConverterSpec::MediaConverter(spec) => validate_media_converter(spec)?,
            DatasetConverterSpec::PreparedLerobotSubset(spec) => {
                validate_prepared_lerobot_converter(spec)?;
            }
        }
        Ok(ResolvedConversionJobSpec {
            acquisition_id: self.acquisition_id.trim().to_owned(),
            acquisition_source_root,
            dataset_destination_root,
            converter: self.converter.clone(),
            max_skipped_episodes: self.max_skipped_episodes,
        })
    }
}

fn map_repo_type(repo_type: HuggingFaceRepoTypeDto) -> HuggingFaceRepoType {
    match repo_type {
        HuggingFaceRepoTypeDto::Model => HuggingFaceRepoType::Model,
        HuggingFaceRepoTypeDto::Dataset => HuggingFaceRepoType::Dataset,
        HuggingFaceRepoTypeDto::Space => HuggingFaceRepoType::Space,
    }
}

fn parse_pipeline_dataset_id(raw_dataset_id: &str) -> Result<String, String> {
    let dataset_id = raw_dataset_id.trim();
    let mut characters = dataset_id.chars();
    let valid_first_character = characters
        .next()
        .is_some_and(|character| character.is_ascii_lowercase() || character.is_ascii_digit());
    if !valid_first_character
        || dataset_id.len() > 128
        || !characters.all(|character| {
            character.is_ascii_lowercase()
                || character.is_ascii_digit()
                || matches!(character, '-' | '_' | '.')
        })
    {
        return Err(
            "dataset must be 1-128 lowercase ASCII letters, digits, '-', '_', or '.', and start with a letter or digit"
                .to_owned(),
        );
    }
    Ok(dataset_id.to_owned())
}

fn parse_durable_gcs_root(raw_root: &str, field_name: &str) -> Result<StorageRoot, String> {
    let root = parse_storage_root(raw_root).map_err(|parse_error| parse_error.to_string())?;
    match &root {
        StorageRoot::Gcs { prefix, .. } if !prefix.is_empty() => Ok(root),
        StorageRoot::Gcs { .. } => Err(format!("{field_name} must include a GCS prefix")),
        StorageRoot::Local(_) => Err(format!("{field_name} must be a durable gs:// URI")),
    }
}

fn validate_media_converter(spec: &MediaConverterSpec) -> Result<(), String> {
    if spec.lerobot_repo_id.trim().is_empty() || spec.robot_type.trim().is_empty() {
        return Err("LeRobot repository id and robot type must not be blank".to_owned());
    }
    for (field_name, dimension) in [
        ("image_height", spec.image_height),
        ("image_width", spec.image_width),
    ] {
        if dimension < 2 || !dimension.is_multiple_of(2) {
            return Err(format!(
                "{field_name} must be an even integer of at least 2"
            ));
        }
    }
    if spec.worker_count == 0 {
        return Err("worker_count must be positive".to_owned());
    }
    if spec.gpu_count == Some(0) {
        return Err("gpu_count must be positive".to_owned());
    }
    if spec.gpu_constant_quality > 51 {
        return Err("gpu_constant_quality must be between 0 and 51".to_owned());
    }
    if spec.gpu_preset.trim().is_empty() {
        return Err("gpu_preset must not be blank".to_owned());
    }
    if !(1..=256).contains(&spec.gpu_batch_size) {
        return Err("gpu_batch_size must be between 1 and 256".to_owned());
    }
    Ok(())
}

fn validate_prepared_lerobot_converter(spec: &PreparedLerobotSubsetSpec) -> Result<(), String> {
    if spec.max_materialization_files == 0 {
        return Err("max_materialization_files must be positive".to_owned());
    }
    if spec.max_publish_files == 0 {
        return Err("max_publish_files must be positive".to_owned());
    }
    if spec.subset.repository.trim().is_empty() {
        return Err("repository must not be blank".to_owned());
    }
    if spec.subset.revision.trim().is_empty() {
        return Err("revision must not be blank".to_owned());
    }
    match &spec.subset.episodes {
        pareto_dataset_ingestion::PreparedEpisodeSelection::Tasks { tasks } => {
            if tasks.is_empty() || tasks.iter().any(|task| task.trim().is_empty()) {
                return Err("tasks must be non-empty and contain no blank entries".to_owned());
            }
        }
        pareto_dataset_ingestion::PreparedEpisodeSelection::PerTaskCap { max_per_task } => {
            if *max_per_task == 0 {
                return Err("max_episodes_per_task must be at least 1".to_owned());
            }
        }
        pareto_dataset_ingestion::PreparedEpisodeSelection::All => {}
    }
    Ok(())
}

fn optional_positive_usize(
    value: Option<u32>,
    default: usize,
    field_name: &str,
) -> Result<usize, String> {
    value.map_or(Ok(default), |value| positive_usize(value, field_name))
}

fn positive_usize(value: u32, field_name: &str) -> Result<usize, String> {
    let value = usize::try_from(value).map_err(|_| format!("{field_name} is too large"))?;
    if value == 0 {
        return Err(format!("{field_name} must be positive"));
    }
    Ok(value)
}

fn non_blank_or_default(
    value: Option<String>,
    default: &str,
    field_name: &str,
) -> Result<String, String> {
    let value = value.unwrap_or_else(|| default.to_owned());
    let normalized = value.trim();
    if normalized.is_empty() {
        return Err(format!("{field_name} must not be blank"));
    }
    Ok(normalized.to_owned())
}

fn non_blank(value: String, field_name: &str) -> Result<String, String> {
    let normalized = value.trim();
    if normalized.is_empty() {
        return Err(format!("{field_name} must not be blank"));
    }
    Ok(normalized.to_owned())
}

/// Parses the GENERIC prepared-subset converter request into its persisted
/// spec.
fn parse_prepared_subset_request(
    request: DatasetConverterRequest,
) -> Result<PreparedLerobotSubsetSpec, String> {
    let DatasetConverterRequest::PreparedLerobotSubset {
        repository,
        revision,
        tasks,
        max_episodes_per_task,
        cameras,
        primary_camera,
        max_materialization_files,
        max_publish_files,
    } = request
    else {
        return Err("expected a prepared_lerobot_subset converter request".to_owned());
    };
    let repository = non_blank(repository, "repository")?;
    let revision = non_blank(revision, "revision")?;
    let episodes = match (tasks, max_episodes_per_task) {
        (Some(_), Some(_)) => {
            return Err("tasks and max_episodes_per_task are mutually exclusive".to_owned());
        }
        (Some(tasks), None) => {
            if tasks.iter().any(|task| task.trim().is_empty()) {
                return Err("tasks must not contain blank entries".to_owned());
            }
            pareto_dataset_ingestion::PreparedEpisodeSelection::Tasks { tasks }
        }
        (None, Some(max_per_task)) => {
            if max_per_task == 0 {
                return Err("max_episodes_per_task must be at least 1".to_owned());
            }
            pareto_dataset_ingestion::PreparedEpisodeSelection::PerTaskCap { max_per_task }
        }
        (None, None) => pareto_dataset_ingestion::PreparedEpisodeSelection::All,
    };
    let cameras = match cameras.unwrap_or(PreparedCamerasRequest::AllRgb) {
        PreparedCamerasRequest::AllRgb => pareto_dataset_ingestion::PreparedCameraSelection::AllRgb,
        PreparedCamerasRequest::AllViews => {
            pareto_dataset_ingestion::PreparedCameraSelection::AllViews
        }
    };
    Ok(PreparedLerobotSubsetSpec {
        subset: pareto_dataset_ingestion::PreparedSubsetSpec {
            repository,
            revision,
            episodes,
            cameras,
            primary_camera: primary_camera
                .filter(|primary_camera| !primary_camera.trim().is_empty()),
        },
        max_materialization_files: optional_positive_usize(
            max_materialization_files,
            DEFAULT_PREPARED_MATERIALIZATION_FILES,
            "max_materialization_files",
        )?,
        max_publish_files: optional_positive_usize(
            max_publish_files,
            DEFAULT_PREPARED_PUBLISH_FILES,
            "max_publish_files",
        )?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquisition_request_resolves_defaults_and_requires_a_staged_file_list() {
        let (dataset_id, spec) = AcquisitionJobSpec::parse_request(CreateAcquisitionJobRequest {
            dataset: "robot-dataset".to_owned(),
            acquisition_id: "robot_dataset_acquisition".to_owned(),
            repo_id: "organization/robot-dataset".to_owned(),
            repo_type: HuggingFaceRepoTypeDto::Dataset,
            revision: "0123456789abcdef0123456789abcdef01234567".to_owned(),
            files: vec!["data/train/task/episode/episode.mcap".to_owned()],
            destination: "gs://pareto-store/datasets".to_owned(),
            batch_size: None,
            max_download_workers: None,
            max_upload_workers: None,
            xet_high_performance: Some(true),
        })
        .expect("valid acquisition request");

        assert_eq!(dataset_id, "robot-dataset");
        assert_eq!(spec.batch_size, 128);
        assert_eq!(spec.max_download_workers, 32);
        assert_eq!(spec.max_upload_workers, 8);
        assert!(spec.xet_high_performance);

        // The worker boundary consumes ONLY the durably staged key: a spec
        // still carrying its inline list must fail loud.
        let unstaged_error = spec
            .resolve()
            .expect_err("an unstaged spec must not reach a worker");
        assert!(unstaged_error.contains("staged"));

        let staged_key = pareto_acquisition::requested_files_key(&spec.acquisition_id);
        let staged_spec = AcquisitionJobSpec {
            files: Vec::new(),
            requested_files_key: Some(staged_key.clone()),
            ..spec
        };
        assert_eq!(
            staged_spec.resolve().unwrap().requested_files_key,
            staged_key
        );
    }

    #[test]
    fn conversion_request_rejects_worker_local_destinations() {
        let error = ConversionJobSpec::parse_request(CreateConversionJobRequest {
            dataset: "robot-dataset".to_owned(),
            max_skipped_episodes: None,
            acquisition_id: "robot_dataset_acquisition".to_owned(),
            acquisition_source: "gs://pareto-store/datasets".to_owned(),
            dataset_destination: "/local/output".to_owned(),
            converter: DatasetConverterRequest::MediaConverter {
                lerobot_repo_id: None,
                robot_type: None,
                image_height: None,
                image_width: None,
                worker_count: None,
                gpu_count: None,
                gpu_constant_quality: None,
                gpu_preset: None,
                gpu_batch_size: None,
            },
        })
        .expect_err("worker-local output is not durable");

        assert!(error.contains("dataset_destination must be a durable gs:// URI"));
    }

    #[test]
    fn prepared_request_resolves_the_generic_selection_spec_with_defaults() {
        let (_, spec) = ConversionJobSpec::parse_request(CreateConversionJobRequest {
            dataset: "robot-dataset-full".to_owned(),
            max_skipped_episodes: None,
            acquisition_id: "robot_dataset_acquisition".to_owned(),
            acquisition_source: "gs://pareto-store/acquisitions/robot-dataset".to_owned(),
            dataset_destination: "gs://pareto-store/datasets/robot-dataset".to_owned(),
            converter: DatasetConverterRequest::PreparedLerobotSubset {
                repository: "example-org/robot-dataset".to_owned(),
                revision: "example-revision".to_owned(),
                tasks: None,
                max_episodes_per_task: None,
                cameras: None,
                primary_camera: None,
                max_materialization_files: None,
                max_publish_files: None,
            },
        })
        .expect("valid generic prepared request");

        assert_eq!(
            spec.converter,
            DatasetConverterSpec::PreparedLerobotSubset(PreparedLerobotSubsetSpec {
                subset: pareto_dataset_ingestion::PreparedSubsetSpec {
                    repository: "example-org/robot-dataset".to_owned(),
                    revision: "example-revision".to_owned(),
                    episodes: pareto_dataset_ingestion::PreparedEpisodeSelection::All,
                    cameras: pareto_dataset_ingestion::PreparedCameraSelection::AllRgb,
                    primary_camera: None,
                },
                max_materialization_files: 16,
                max_publish_files: 8,
            })
        );
    }

    #[test]
    fn prepared_request_rejects_conflicting_or_blank_selection_knobs() {
        let base_request = |converter| CreateConversionJobRequest {
            dataset: "robot-dataset-full".to_owned(),
            max_skipped_episodes: None,
            acquisition_id: "robot_dataset_acquisition".to_owned(),
            acquisition_source: "gs://pareto-store/acquisitions/robot-dataset".to_owned(),
            dataset_destination: "gs://pareto-store/datasets/robot-dataset".to_owned(),
            converter,
        };
        let conflicting = ConversionJobSpec::parse_request(base_request(
            DatasetConverterRequest::PreparedLerobotSubset {
                repository: "example-org/robot-dataset".to_owned(),
                revision: "example-revision".to_owned(),
                tasks: Some(vec!["fold_the_cloth".to_owned()]),
                max_episodes_per_task: Some(5),
                cameras: None,
                primary_camera: None,
                max_materialization_files: None,
                max_publish_files: None,
            },
        ))
        .expect_err("tasks and per-task cap are mutually exclusive");
        assert!(conflicting.contains("mutually exclusive"));

        let blank_revision = ConversionJobSpec::parse_request(base_request(
            DatasetConverterRequest::PreparedLerobotSubset {
                repository: "example-org/robot-dataset".to_owned(),
                revision: "  ".to_owned(),
                tasks: None,
                max_episodes_per_task: None,
                cameras: None,
                primary_camera: None,
                max_materialization_files: None,
                max_publish_files: None,
            },
        ))
        .expect_err("blank revision must fail");
        assert!(blank_revision.contains("revision"));
    }
}

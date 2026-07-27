use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use futures::{StreamExt, TryStreamExt, stream};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use pareto_storage::{ConditionalPutOutcome, PutOutcome, Storage, VersionedValue};

use crate::domain::validate_acquisition_manifest;
use crate::{
    ACQUISITION_MANIFEST_VERSION, AcquiredObject, AcquisitionError, AcquisitionManifest,
    AcquisitionProgress, HuggingFaceRepoType, ValidatedHuggingFaceAcquisitionRequest,
};

pub const DEFAULT_HUGGING_FACE_COMMAND: &str = "hf";

/// Kill a transfer subprocess that has written no bytes to scratch for this
/// long. The hf/xet downloader can deadlock silently mid-batch (observed
/// 2026-07-16: 0-byte `.incomplete` targets, all threads sleeping, forever);
/// killing surfaces a transient [`AcquisitionError::TransferStalled`], the
/// activity is redelivered, and the batch resumes from what already landed.
pub const DEFAULT_TRANSFER_STALL_TIMEOUT: std::time::Duration = std::time::Duration::from_mins(5);

/// One Hub rate-limit accounting window. Request quotas are enforced over
/// fixed 5-minute windows (<https://huggingface.co/docs/hub/rate-limits>).
/// Waits escalate toward one full window, at which point crossing a window
/// boundary — and receiving a fresh quota — is guaranteed.
const RATE_LIMIT_WINDOW: std::time::Duration = std::time::Duration::from_mins(5);

/// In-process waits granted to one batch before its rate-limit failure
/// surfaces to the caller (in workers: burns one delivery attempt and
/// re-bursts the whole batch's metadata calls). Six escalating waits cross
/// several quota windows — enough to outlive a synchronized fleet-wide burst
/// without wedging a genuinely broken transfer.
const MAX_RATE_LIMIT_WAITS: u32 = 6;

/// Total in-process rate-limit sleeping allowed across ALL batches of one
/// `acquire_hugging_face` call. Bounds what pacing can add to a delivery so
/// sleeps cannot eat the activity's start-to-close budget: 30 min of waits
/// leaves ~90 min of transfer inside the 2h chunk step limit (COORDINATE:
/// `STAGED_CHUNK_START_TO_CLOSE` in crates/temporal/src/lib.rs). When the
/// budget is spent, the failure surfaces as transient and Temporal-level
/// redelivery takes over.
const MAX_RATE_LIMIT_WAIT_BUDGET: std::time::Duration = std::time::Duration::from_mins(30);

/// Progress-report cadence while waiting out a rate-limit window. Liveness
/// does not depend on these reports (the worker heartbeats unconditionally
/// every 10s); they keep the job's live progress view showing the countdown
/// instead of a frozen `batch_downloading`.
const RATE_LIMIT_REPORT_INTERVAL: std::time::Duration = std::time::Duration::from_secs(25);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HuggingFaceAcquisitionSettings {
    pub scratch_dir: PathBuf,
    pub command: String,
    pub batch_size: usize,
    pub max_download_workers: usize,
    pub max_upload_workers: usize,
    pub xet_high_performance: bool,
    pub keep_staging_files: bool,
    /// No-progress budget for one transfer subprocess; see
    /// [`DEFAULT_TRANSFER_STALL_TIMEOUT`].
    pub transfer_stall_timeout: std::time::Duration,
}

impl HuggingFaceAcquisitionSettings {
    /// Validates settings that otherwise cause empty batches or invalid CLI
    /// worker counts.
    fn validate(&self) -> Result<(), AcquisitionError> {
        if self.batch_size == 0 {
            return Err(AcquisitionError::InvalidRequest {
                detail: "download batch size must be at least 1".to_owned(),
            });
        }
        if self.max_download_workers == 0 {
            return Err(AcquisitionError::InvalidRequest {
                detail: "maximum download workers must be at least 1".to_owned(),
            });
        }
        if self.max_upload_workers == 0 {
            return Err(AcquisitionError::InvalidRequest {
                detail: "maximum upload workers must be at least 1".to_owned(),
            });
        }
        if self.command.trim().is_empty() {
            return Err(AcquisitionError::InvalidRequest {
                detail: "Hugging Face command must not be blank".to_owned(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct AcquisitionState {
    version: u32,
    acquisition_id: String,
    repo_id: String,
    repo_type: HuggingFaceRepoType,
    requested_revision: String,
    requested_files: Vec<String>,
    #[serde(flatten)]
    revision_state: AcquisitionRevisionState,
}

/// Revision pinning and its dependent durable objects as one monotonic state.
/// An object key always embeds the immutable revision, so acquired objects
/// cannot exist until that revision has been resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
enum AcquisitionRevisionState {
    Resolving,
    Pinned {
        resolved_revision: String,
        acquired_objects_by_source_path: BTreeMap<String, AcquiredObject>,
    },
}

#[derive(Serialize, Deserialize)]
struct AcquisitionRevisionStateWire {
    resolved_revision: Option<String>,
    acquired_objects_by_source_path: BTreeMap<String, AcquiredObject>,
}

#[derive(Serialize)]
struct AcquisitionRevisionStateWireRef<'state> {
    resolved_revision: Option<&'state str>,
    acquired_objects_by_source_path: &'state BTreeMap<String, AcquiredObject>,
}

impl Serialize for AcquisitionRevisionState {
    fn serialize<StateSerializer>(
        &self,
        serializer: StateSerializer,
    ) -> Result<StateSerializer::Ok, StateSerializer::Error>
    where
        StateSerializer: Serializer,
    {
        let empty_acquired_objects = BTreeMap::new();
        let (resolved_revision, acquired_objects_by_source_path) = match self {
            Self::Resolving => (None, &empty_acquired_objects),
            Self::Pinned {
                resolved_revision,
                acquired_objects_by_source_path,
            } => (
                Some(resolved_revision.as_str()),
                acquired_objects_by_source_path,
            ),
        };
        AcquisitionRevisionStateWireRef {
            resolved_revision,
            acquired_objects_by_source_path,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for AcquisitionRevisionState {
    fn deserialize<StateDeserializer>(
        deserializer: StateDeserializer,
    ) -> Result<Self, StateDeserializer::Error>
    where
        StateDeserializer: Deserializer<'de>,
    {
        let wire_state = AcquisitionRevisionStateWire::deserialize(deserializer)?;
        match (
            wire_state.resolved_revision,
            wire_state.acquired_objects_by_source_path,
        ) {
            (None, acquired_objects_by_source_path)
                if acquired_objects_by_source_path.is_empty() =>
            {
                Ok(Self::Resolving)
            }
            (Some(resolved_revision), acquired_objects_by_source_path) => Ok(Self::Pinned {
                resolved_revision,
                acquired_objects_by_source_path,
            }),
            (None, _) => Err(StateDeserializer::Error::custom(
                "acquired objects require a resolved immutable revision",
            )),
        }
    }
}

impl AcquisitionState {
    fn new(request: &ValidatedHuggingFaceAcquisitionRequest) -> Self {
        Self {
            version: ACQUISITION_MANIFEST_VERSION,
            acquisition_id: request.acquisition_id.clone(),
            repo_id: request.repo_id.clone(),
            repo_type: request.repo_type,
            requested_revision: request.revision.clone(),
            requested_files: request.files.clone().into(),
            revision_state: immutable_commit(&request.revision).map_or(
                AcquisitionRevisionState::Resolving,
                |resolved_revision| AcquisitionRevisionState::Pinned {
                    resolved_revision,
                    acquired_objects_by_source_path: BTreeMap::new(),
                },
            ),
        }
    }

    fn validate_request(
        &self,
        request: &ValidatedHuggingFaceAcquisitionRequest,
    ) -> Result<(), AcquisitionError> {
        if self.version != ACQUISITION_MANIFEST_VERSION
            || self.acquisition_id != request.acquisition_id
            || self.repo_id != request.repo_id
            || self.repo_type != request.repo_type
            || self.requested_revision != request.revision
            || self.requested_files.iter().ne(request.files.iter())
        {
            return Err(AcquisitionError::StateConflict {
                acquisition_id: request.acquisition_id.clone(),
                detail: "the source, revision, or exact file selection changed".to_owned(),
            });
        }
        Ok(())
    }

    fn resolved_revision(&self) -> Option<&str> {
        match &self.revision_state {
            AcquisitionRevisionState::Resolving => None,
            AcquisitionRevisionState::Pinned {
                resolved_revision, ..
            } => Some(resolved_revision),
        }
    }

    fn acquired_object_count(&self) -> usize {
        match &self.revision_state {
            AcquisitionRevisionState::Resolving => 0,
            AcquisitionRevisionState::Pinned {
                acquired_objects_by_source_path,
                ..
            } => acquired_objects_by_source_path.len(),
        }
    }

    fn has_acquired_object(&self, source_path: &str) -> bool {
        match &self.revision_state {
            AcquisitionRevisionState::Resolving => false,
            AcquisitionRevisionState::Pinned {
                acquired_objects_by_source_path,
                ..
            } => acquired_objects_by_source_path.contains_key(source_path),
        }
    }

    fn pin_revision(&mut self, resolved_revision: String) -> Result<(), AcquisitionError> {
        match &mut self.revision_state {
            revision_state @ AcquisitionRevisionState::Resolving => {
                *revision_state = AcquisitionRevisionState::Pinned {
                    resolved_revision,
                    acquired_objects_by_source_path: BTreeMap::new(),
                };
                Ok(())
            }
            AcquisitionRevisionState::Pinned {
                resolved_revision: existing_revision,
                ..
            } if existing_revision == &resolved_revision => Ok(()),
            AcquisitionRevisionState::Pinned {
                resolved_revision: existing_revision,
                ..
            } => Err(AcquisitionError::StateConflict {
                acquisition_id: self.acquisition_id.clone(),
                detail: format!(
                    "cannot change resolved revision from {existing_revision} to {resolved_revision}"
                ),
            }),
        }
    }

    fn record_acquired_object(
        &mut self,
        acquired_object: AcquiredObject,
    ) -> Result<(), AcquisitionError> {
        match &mut self.revision_state {
            AcquisitionRevisionState::Pinned {
                acquired_objects_by_source_path,
                ..
            } => {
                acquired_objects_by_source_path
                    .insert(acquired_object.source_path.clone(), acquired_object);
                Ok(())
            }
            AcquisitionRevisionState::Resolving => Err(AcquisitionError::StateConflict {
                acquisition_id: self.acquisition_id.clone(),
                detail: "cannot record an acquired object before resolving the revision".to_owned(),
            }),
        }
    }

    fn pinned_revision_and_objects(&self) -> Option<(&str, &BTreeMap<String, AcquiredObject>)> {
        match &self.revision_state {
            AcquisitionRevisionState::Resolving => None,
            AcquisitionRevisionState::Pinned {
                resolved_revision,
                acquired_objects_by_source_path,
            } => Some((resolved_revision, acquired_objects_by_source_path)),
        }
    }
}

/// Acquires exact Hugging Face files into immutable object-storage keys.
///
/// The transfer command is intentionally an external capability: the official
/// `hf` CLI owns authentication and Xet tuning, while this Rust layer owns
/// revision pinning, resumability, storage publication, and the durable
/// manifest consumed by converters.
///
/// # Errors
///
/// Returns [`AcquisitionError`] for invalid input, conflicting durable state,
/// transfer failures, malformed client metadata, local I/O, or storage errors.
pub async fn acquire_hugging_face(
    request: ValidatedHuggingFaceAcquisitionRequest,
    storage: &Storage,
    settings: &HuggingFaceAcquisitionSettings,
    report_progress: &(dyn Fn(AcquisitionProgress) + Send + Sync),
) -> Result<AcquisitionManifest, AcquisitionError> {
    settings.validate()?;
    let manifest_key = acquisition_manifest_key(&request.acquisition_id);
    if let Some(existing_manifest) = storage
        .get_json::<AcquisitionManifest>(&manifest_key)
        .await?
    {
        validate_completed_manifest(&request, &existing_manifest)?;
        report_progress(AcquisitionProgress::Finished {
            total_files: existing_manifest.objects.len(),
            total_bytes: existing_manifest.total_bytes,
            manifest_key,
        });
        return Ok(existing_manifest);
    }

    let state_key = state_key(&request.acquisition_id);
    let mut state = load_or_create_state(storage, &state_key, &request).await?;
    let total_files = request.files.len();
    report_progress(AcquisitionProgress::Started {
        total_files,
        already_acquired_files: state.value.acquired_object_count(),
    });

    let acquisition_scratch_dir = settings.scratch_dir.join(&request.acquisition_id);
    std::fs::create_dir_all(&acquisition_scratch_dir).map_err(|source| AcquisitionError::Io {
        context: format!(
            "creating acquisition scratch at {}",
            acquisition_scratch_dir.display()
        ),
        source,
    })?;

    let mut chunk_wait_budget = MAX_RATE_LIMIT_WAIT_BUDGET;
    while state.value.acquired_object_count() < total_files {
        acquire_next_batch(
            &request,
            storage,
            &acquisition_scratch_dir,
            settings,
            &mut state,
            &mut chunk_wait_budget,
            report_progress,
        )
        .await?;
    }

    let manifest = build_completion_manifest(&request, storage, &state.value)?;
    validate_acquisition_manifest(&manifest)?;
    publish_completion_manifest(storage, &manifest_key, &manifest).await?;
    report_progress(AcquisitionProgress::Finished {
        total_files,
        total_bytes: manifest.total_bytes,
        manifest_key,
    });
    Ok(manifest)
}

async fn load_or_create_state(
    storage: &Storage,
    state_key: &str,
    request: &ValidatedHuggingFaceAcquisitionRequest,
) -> Result<VersionedValue<AcquisitionState>, AcquisitionError> {
    if let Some(existing_state) = storage
        .get_versioned_json::<AcquisitionState>(state_key)
        .await?
    {
        existing_state.value.validate_request(request)?;
        return Ok(existing_state);
    }
    // Create-if-absent: a concurrent worker may freeze the initial state
    // first, in which case its object is adopted by the read below.
    let initial_state = AcquisitionState::new(request);
    storage
        .put_json_if_absent(state_key, &initial_state)
        .await?;
    let created_state = storage
        .get_versioned_json::<AcquisitionState>(state_key)
        .await?
        .ok_or_else(|| AcquisitionError::StateConflict {
            acquisition_id: request.acquisition_id.clone(),
            detail: "the acquisition state disappeared right after creation".to_owned(),
        })?;
    created_state.value.validate_request(request)?;
    Ok(created_state)
}

/// Persists the in-memory acquisition state with compare-and-swap semantics.
///
/// State writes are monotonic — acquired objects are only ever added and the
/// resolved revision is frozen once — so a lost version race means another
/// live worker advanced the same acquisition. Its progress is absorbed and the
/// write retries; a delayed zombie attempt can therefore never regress durable
/// progress recorded by a newer attempt.
async fn persist_acquisition_state(
    storage: &Storage,
    state_key: &str,
    tracked_state: &mut VersionedValue<AcquisitionState>,
) -> Result<(), AcquisitionError> {
    loop {
        let outcome = storage
            .put_json_if_version(state_key, &tracked_state.value, tracked_state)
            .await?;
        // Refresh the version token after every attempt; any progress that
        // landed concurrently (between our write and this read, or the write
        // that beat us) is merged so the next write never erases it.
        let mut latest_state = storage
            .get_versioned_json::<AcquisitionState>(state_key)
            .await?
            .ok_or_else(|| AcquisitionError::StateConflict {
                acquisition_id: tracked_state.value.acquisition_id.clone(),
                detail: "the acquisition state disappeared mid-acquisition".to_owned(),
            })?;
        absorb_concurrent_acquisition_progress(&mut latest_state.value, &tracked_state.value)?;
        *tracked_state = latest_state;
        if outcome == ConditionalPutOutcome::Updated {
            return Ok(());
        }
    }
}

/// Merges one worker's acquisition progress into another's view of the same
/// acquisition. Acquired objects union (durable uploads are create-if-absent,
/// so records for the same source path describe the same object); a revision
/// resolved by either worker is kept, and two DIFFERENT resolved revisions
/// mean the requested branch moved between workers — a conflict that must
/// abort rather than mix commits.
fn absorb_concurrent_acquisition_progress(
    target_state: &mut AcquisitionState,
    from_state: &AcquisitionState,
) -> Result<(), AcquisitionError> {
    let acquisition_id = target_state.acquisition_id.clone();
    match (&mut target_state.revision_state, &from_state.revision_state) {
        (
            AcquisitionRevisionState::Resolving | AcquisitionRevisionState::Pinned { .. },
            AcquisitionRevisionState::Resolving,
        ) => {}
        (
            target_revision_state @ AcquisitionRevisionState::Resolving,
            pinned_from_state @ AcquisitionRevisionState::Pinned { .. },
        ) => {
            *target_revision_state = pinned_from_state.clone();
        }
        (
            AcquisitionRevisionState::Pinned {
                resolved_revision: target_revision,
                ..
            },
            AcquisitionRevisionState::Pinned {
                resolved_revision: from_revision,
                ..
            },
        ) if target_revision != from_revision => {
            return Err(AcquisitionError::StateConflict {
                acquisition_id,
                detail: format!(
                    "concurrent workers resolved different revisions ({target_revision} vs {from_revision})"
                ),
            });
        }
        (
            AcquisitionRevisionState::Pinned {
                acquired_objects_by_source_path: target_objects,
                ..
            },
            AcquisitionRevisionState::Pinned {
                acquired_objects_by_source_path: from_objects,
                ..
            },
        ) => {
            for (source_path, durable_object) in from_objects {
                target_objects
                    .entry(source_path.clone())
                    .or_insert_with(|| durable_object.clone());
            }
        }
    }
    Ok(())
}

async fn acquire_next_batch(
    request: &ValidatedHuggingFaceAcquisitionRequest,
    storage: &Storage,
    acquisition_scratch_dir: &Path,
    settings: &HuggingFaceAcquisitionSettings,
    state: &mut VersionedValue<AcquisitionState>,
    chunk_wait_budget: &mut std::time::Duration,
    report_progress: &(dyn Fn(AcquisitionProgress) + Send + Sync),
) -> Result<(), AcquisitionError> {
    let state_key = state_key(&request.acquisition_id);
    let state_key = state_key.as_str();
    let total_files = request.files.len();
    let batch: Vec<String> = request
        .files
        .iter()
        .filter(|source_path| !state.value.has_acquired_object(source_path))
        .take(settings.batch_size)
        .cloned()
        .collect();
    report_progress(AcquisitionProgress::BatchDownloading {
        batch_files: batch.len(),
        remaining_files: total_files - state.value.acquired_object_count(),
    });
    let transfer_revision = state
        .value
        .resolved_revision()
        .unwrap_or(&state.value.requested_revision)
        .to_owned();
    run_paced_hugging_face_download(
        request,
        &batch,
        &transfer_revision,
        acquisition_scratch_dir,
        settings,
        chunk_wait_budget,
        report_progress,
    )
    .await?;

    if state.value.resolved_revision().is_none() {
        state
            .value
            .pin_revision(resolve_downloaded_commit(acquisition_scratch_dir, &batch)?)?;
        persist_acquisition_state(storage, state_key, state).await?;
    }
    let resolved_revision = state
        .value
        .resolved_revision()
        .ok_or_else(|| AcquisitionError::StateConflict {
            acquisition_id: request.acquisition_id.clone(),
            detail: "download completed without resolving an immutable revision".to_owned(),
        })?
        .to_owned();
    let durable_objects = upload_downloaded_batch(
        request,
        storage,
        acquisition_scratch_dir,
        settings.max_upload_workers,
        &resolved_revision,
        &batch,
    )
    .await?;
    for (durable_object, local_path) in durable_objects {
        state.value.record_acquired_object(durable_object)?;
        if !settings.keep_staging_files {
            std::fs::remove_file(&local_path).map_err(|source| AcquisitionError::Io {
                context: format!("removing staged source file {}", local_path.display()),
                source,
            })?;
        }
    }
    persist_acquisition_state(storage, state_key, state).await?;
    report_progress(AcquisitionProgress::BatchPublished {
        acquired_files: state.value.acquired_object_count(),
        total_files,
        acquired_bytes: acquired_bytes(&state.value),
    });
    Ok(())
}

async fn upload_downloaded_batch(
    request: &ValidatedHuggingFaceAcquisitionRequest,
    storage: &Storage,
    acquisition_scratch_dir: &Path,
    max_upload_workers: usize,
    resolved_revision: &str,
    batch: &[String],
) -> Result<Vec<(AcquiredObject, PathBuf)>, AcquisitionError> {
    stream::iter(batch.iter().cloned())
        .map(|source_path| {
            let storage = storage.clone();
            let local_path = acquisition_scratch_dir.join(&source_path);
            let storage_key = raw_object_key(&request.repo_id, resolved_revision, &source_path);
            async move {
                let size_bytes = std::fs::metadata(&local_path)
                    .map_err(|source| AcquisitionError::Io {
                        context: format!(
                            "reading downloaded file metadata for {}",
                            local_path.display()
                        ),
                        source,
                    })?
                    .len();
                match storage
                    .put_file_if_absent(&storage_key, &local_path)
                    .await?
                {
                    PutOutcome::Created | PutOutcome::AlreadyExists => {}
                }
                Ok::<_, AcquisitionError>((
                    AcquiredObject {
                        source_path,
                        storage_key,
                        size_bytes,
                    },
                    local_path,
                ))
            }
        })
        .buffer_unordered(max_upload_workers)
        .try_collect()
        .await
}

fn acquired_bytes(state: &AcquisitionState) -> u64 {
    state
        .pinned_revision_and_objects()
        .map_or(0, |(_, objects)| {
            objects.values().map(|object| object.size_bytes).sum()
        })
}

fn build_completion_manifest(
    request: &ValidatedHuggingFaceAcquisitionRequest,
    storage: &Storage,
    state: &AcquisitionState,
) -> Result<AcquisitionManifest, AcquisitionError> {
    let (resolved_revision, acquired_objects_by_source_path) = state
        .pinned_revision_and_objects()
        .ok_or_else(|| AcquisitionError::StateConflict {
            acquisition_id: request.acquisition_id.clone(),
            detail: "cannot complete an acquisition before resolving its immutable revision"
                .to_owned(),
        })?;
    let objects: Vec<AcquiredObject> = acquired_objects_by_source_path.values().cloned().collect();
    Ok(AcquisitionManifest {
        version: ACQUISITION_MANIFEST_VERSION,
        acquisition_id: request.acquisition_id.clone(),
        repo_id: request.repo_id.clone(),
        repo_type: request.repo_type,
        requested_revision: request.revision.clone(),
        object_root_key: raw_object_root_key(&request.repo_id, resolved_revision),
        resolved_revision: resolved_revision.to_owned(),
        storage_root: storage.describe(),
        total_bytes: objects.iter().map(|object| object.size_bytes).sum(),
        objects,
    })
}

pub(crate) async fn publish_completion_manifest(
    storage: &Storage,
    manifest_key: &str,
    manifest: &AcquisitionManifest,
) -> Result<(), AcquisitionError> {
    if storage.put_json_if_absent(manifest_key, manifest).await? == PutOutcome::Created {
        return Ok(());
    }
    let existing_manifest = storage
        .get_json::<AcquisitionManifest>(manifest_key)
        .await?
        .ok_or_else(|| AcquisitionError::StateConflict {
            acquisition_id: manifest.acquisition_id.clone(),
            detail: "completion manifest disappeared after a create race".to_owned(),
        })?;
    if existing_manifest != *manifest {
        return Err(AcquisitionError::StateConflict {
            acquisition_id: manifest.acquisition_id.clone(),
            detail: "a different completion manifest won the publication race".to_owned(),
        });
    }
    Ok(())
}

async fn run_hugging_face_download(
    request: &ValidatedHuggingFaceAcquisitionRequest,
    batch: &[String],
    revision: &str,
    scratch_dir: &Path,
    settings: &HuggingFaceAcquisitionSettings,
) -> Result<(), AcquisitionError> {
    let mut command = tokio::process::Command::new(&settings.command);
    command
        .arg("download")
        .arg(&request.repo_id)
        .args(batch)
        .arg("--repo-type")
        .arg(request.repo_type.as_cli_value())
        .arg("--revision")
        .arg(revision)
        .arg("--local-dir")
        .arg(scratch_dir)
        .arg("--max-workers")
        .arg(settings.max_download_workers.to_string())
        .arg("--format")
        .arg("quiet");
    if settings.xet_high_performance {
        command.env("HF_XET_HIGH_PERFORMANCE", "1");
    }
    // xet-mode hf writes in-flight chunks to the HF cache and materializes
    // files into --local-dir only on COMPLETION, so a wide concurrent batch of
    // large files shows ZERO local-dir bytes until the first completion wave —
    // observed livelocking the stall watchdog on 128×~460MB batches (every
    // attempt killed at 300s while downloading at full speed). Rooting HF_HOME
    // under the WATCHED scratch dir makes cache growth count as transfer
    // progress, and keeps batch-sized caches on the scratch disk instead of
    // the worker's boot disk.
    command.env("HF_HOME", scratch_dir.join(".hf-home"));
    command
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = command
        .spawn()
        .map_err(|source| AcquisitionError::TransferLaunch {
            program: settings.command.clone(),
            source,
        })?;
    let stderr_handle = child
        .stderr
        .take()
        .map(|stderr| tokio::spawn(stream_transfer_stderr(stderr)));

    // Watchdog: the hf/xet downloader can deadlock without exiting. Any byte
    // written under the scratch dir counts as progress; killing on a stall is
    // safe because completed and partially-downloaded files resume.
    let scratch_dir_owned = scratch_dir.to_path_buf();
    let stall_timeout = settings.transfer_stall_timeout;
    let poll_interval = std::time::Duration::from_secs(15).min(stall_timeout);
    let mut last_observed_bytes = 0u64;
    let mut last_progress_at = tokio::time::Instant::now();
    let exit_status = loop {
        tokio::select! {
            wait_result = child.wait() => {
                break wait_result.map_err(|source| AcquisitionError::TransferLaunch {
                    program: settings.command.clone(),
                    source,
                })?;
            }
            () = tokio::time::sleep(poll_interval) => {
                let observation_dir = scratch_dir_owned.clone();
                let observed_bytes =
                    tokio::task::spawn_blocking(move || directory_bytes(&observation_dir))
                        .await
                        .unwrap_or(last_observed_bytes);
                if observed_bytes != last_observed_bytes {
                    last_observed_bytes = observed_bytes;
                    last_progress_at = tokio::time::Instant::now();
                } else if last_progress_at.elapsed() >= stall_timeout {
                    let stalled_seconds = last_progress_at.elapsed().as_secs();
                    let _ = child.kill().await;
                    // Surface the subprocess's own words: a genuine stall, an
                    // auth wall, and a cache-invisible download all look
                    // identical from byte counts alone (#152).
                    let collected_stderr = match stderr_handle {
                        Some(handle) => handle.await.unwrap_or_default(),
                        None => String::new(),
                    };
                    tracing::warn!(
                        stalled_seconds,
                        stderr_tail = utf8_tail(&collected_stderr, 2000),
                        "killed stalled Hugging Face transfer subprocess"
                    );
                    return Err(AcquisitionError::TransferStalled { stalled_seconds });
                }
            }
        }
    };
    if !exit_status.success() {
        let stderr = match stderr_handle {
            Some(handle) => handle.await.unwrap_or_default(),
            None => String::new(),
        };
        return Err(AcquisitionError::TransferFailed {
            status: exit_status.to_string(),
            stderr,
        });
    }
    Ok(())
}

/// Relays each transfer-subprocess stderr line into the worker log AS IT
/// ARRIVES — a healthy transfer's rate-limit warnings and auth prompts were
/// previously invisible until the process died (#152) — and returns a bounded
/// tail of what was said for failure classification.
async fn stream_transfer_stderr(stderr: tokio::process::ChildStderr) -> String {
    use tokio::io::AsyncBufReadExt;
    let mut reader = tokio::io::BufReader::new(stderr);
    let mut raw_line = Vec::new();
    let mut retained_tail = BoundedLineTail::new(TRANSFER_STDERR_TAIL_BYTES);
    loop {
        raw_line.clear();
        // read_until instead of lines(): invalid UTF-8 from the subprocess
        // must keep the pipe drained, not abort the reader and block the
        // child on a full pipe buffer.
        match reader.read_until(b'\n', &mut raw_line).await {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let decoded_line = String::from_utf8_lossy(&raw_line);
        let line = decoded_line.trim_end();
        if line.is_empty() {
            continue;
        }
        tracing::info!(line = utf8_tail(line, 2000), "transfer subprocess stderr");
        retained_tail.push(line);
    }
    retained_tail.into_joined()
}

/// Retained transfer stderr is bounded so a spewing subprocess can never grow
/// worker memory with the transfer; rate-limit signatures and failure
/// diagnostics sit at the end of the stream, so a tail keeps what
/// [`transfer_failure_is_rate_limited`] needs.
const TRANSFER_STDERR_TAIL_BYTES: usize = 64 * 1024;

/// The most recent lines of a stream, bounded by a total byte budget. The
/// newest line always survives (truncated to the budget if it alone exceeds
/// it), so a failure's final message is never evicted by its own length.
struct BoundedLineTail {
    lines: std::collections::VecDeque<String>,
    retained_bytes: usize,
    byte_budget: usize,
}

impl BoundedLineTail {
    fn new(byte_budget: usize) -> Self {
        Self {
            lines: std::collections::VecDeque::new(),
            retained_bytes: 0,
            byte_budget,
        }
    }

    fn push(&mut self, line: &str) {
        let bounded_line = utf8_tail(line, self.byte_budget);
        self.retained_bytes += bounded_line.len();
        self.lines.push_back(bounded_line.to_owned());
        while self.retained_bytes > self.byte_budget && self.lines.len() > 1 {
            if let Some(evicted_line) = self.lines.pop_front() {
                self.retained_bytes -= evicted_line.len();
            }
        }
    }

    fn into_joined(self) -> String {
        Vec::from(self.lines).join("\n")
    }
}

/// Runs one batch transfer, waiting out Hub rate-limit storms in-process.
///
/// A recognized rate-limit failure sleeps (escalating, jittered, bounded by
/// the chunk-wide `chunk_wait_budget`) and reruns the same batch instead of
/// surfacing — a surfaced failure burns a Temporal delivery attempt and
/// re-bursts the batch's metadata calls, re-synchronizing the fleet herd.
async fn run_paced_hugging_face_download(
    request: &ValidatedHuggingFaceAcquisitionRequest,
    batch: &[String],
    transfer_revision: &str,
    acquisition_scratch_dir: &Path,
    settings: &HuggingFaceAcquisitionSettings,
    chunk_wait_budget: &mut std::time::Duration,
    report_progress: &(dyn Fn(AcquisitionProgress) + Send + Sync),
) -> Result<(), AcquisitionError> {
    let mut rate_limit_waits = 0u32;
    let mut batch_saw_rate_limiting = false;
    loop {
        let failure = match run_hugging_face_download(
            request,
            batch,
            transfer_revision,
            acquisition_scratch_dir,
            settings,
        )
        .await
        {
            Ok(()) => return Ok(()),
            Err(failure) => failure,
        };
        // A fully rate-limited run can also write zero bytes until the stall
        // watchdog kills it; once this batch has shown a rate-limit
        // signature, a stall is treated as the same storm.
        let rate_limited = match &failure {
            AcquisitionError::TransferFailed { stderr, .. } => {
                transfer_failure_is_rate_limited(stderr)
            }
            AcquisitionError::TransferStalled { .. } => batch_saw_rate_limiting,
            _ => false,
        };
        if !rate_limited {
            return Err(failure);
        }
        batch_saw_rate_limiting = true;
        let Some(wait) = next_rate_limit_wait(
            rate_limit_waits,
            *chunk_wait_budget,
            &request.acquisition_id,
        ) else {
            return Err(failure);
        };
        rate_limit_waits += 1;
        *chunk_wait_budget = chunk_wait_budget.saturating_sub(wait);
        let failure_tail = match &failure {
            AcquisitionError::TransferFailed { stderr, .. } => utf8_tail(stderr, 200),
            _ => "transfer stalled with zero bytes after earlier rate limiting",
        };
        tracing::warn!(
            rate_limit_waits,
            wait_seconds = wait.as_secs(),
            remaining_wait_budget_seconds = chunk_wait_budget.as_secs(),
            failure_tail,
            "Hugging Face transfer hit the Hub rate limit; \
             waiting in-process for a fresh quota window"
        );
        wait_out_rate_limit_window(wait, rate_limit_waits, report_progress).await;
    }
}

/// Recognizes Hub rate limiting in `hf` CLI stderr.
///
/// The Hub enforces per-account request quotas in fixed 5-minute windows;
/// once `huggingface_hub`'s bounded internal retries exhaust, the 429 from the
/// per-file metadata call surfaces as `LocalEntryNotFoundError` ("Local entry
/// not found"), while other client layers print the status directly.
/// Retrying such a failure immediately re-spends one quota-bucket call per
/// file in the batch, so recognized failures wait in-process instead of
/// surfacing (which would burn a delivery attempt and re-burst the herd).
fn transfer_failure_is_rate_limited(stderr: &str) -> bool {
    let stderr = stderr.to_ascii_lowercase();
    [
        "local entry not found",
        "too many requests",
        "rate limit",
        "rate-limit",
        // Contextual 429 renderings only — a bare "429" substring would also
        // match file names and byte counts in unrelated failures.
        "http error 429",
        "status code: 429",
        "429 client error",
    ]
    .iter()
    .any(|signature| stderr.contains(signature))
}

/// Next in-process wait for a rate-limited batch, or `None` once the batch's
/// wait count or the chunk's shared wait budget is exhausted — the failure
/// then surfaces to the caller (transient in workers, so Temporal-level
/// redelivery takes over with the chunk's durable batch state intact).
fn next_rate_limit_wait(
    rate_limit_waits: u32,
    remaining_budget: std::time::Duration,
    jitter_key: &str,
) -> Option<std::time::Duration> {
    if rate_limit_waits >= MAX_RATE_LIMIT_WAITS || remaining_budget.is_zero() {
        return None;
    }
    Some(rate_limit_wait_duration(rate_limit_waits + 1, jitter_key).min(remaining_budget))
}

/// Escalating wait before retrying a rate-limited batch: one minute per wait
/// up to a full quota window, plus per-acquisition jitter so a fleet of
/// chunks that failed together retries spread across the window instead of
/// waking at the same reset instant.
fn rate_limit_wait_duration(rate_limit_waits: u32, jitter_key: &str) -> std::time::Duration {
    let escalation = std::time::Duration::from_secs(60 * u64::from(rate_limit_waits.max(1)));
    escalation.min(RATE_LIMIT_WINDOW) + rate_limit_jitter(jitter_key, rate_limit_waits)
}

/// Deterministic 0–90s jitter keyed on (acquisition id, wait number).
/// Chunk-scoped acquisition ids differ across a fleet, which is what
/// desynchronizes a herd; determinism keeps it testable and RNG-free.
fn rate_limit_jitter(jitter_key: &str, rate_limit_waits: u32) -> std::time::Duration {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    jitter_key.hash(&mut hasher);
    rate_limit_waits.hash(&mut hasher);
    std::time::Duration::from_secs(hasher.finish() % 91)
}

/// Sleeps out one rate-limit wait, reporting
/// [`AcquisitionProgress::RateLimitWaiting`] each slice so the job's live
/// progress view shows the countdown (worker liveness itself rides the
/// unconditional heartbeat task, not these reports).
async fn wait_out_rate_limit_window(
    wait: std::time::Duration,
    rate_limit_waits: u32,
    report_progress: &(dyn Fn(AcquisitionProgress) + Send + Sync),
) {
    let mut remaining = wait;
    while remaining > std::time::Duration::ZERO {
        report_progress(AcquisitionProgress::RateLimitWaiting {
            wait_seconds: remaining.as_secs(),
            rate_limit_waits,
        });
        let slice = remaining.min(RATE_LIMIT_REPORT_INTERVAL);
        tokio::time::sleep(slice).await;
        remaining = remaining.saturating_sub(slice);
    }
}

/// Longest suffix of `text` that fits in `max_bytes` and starts on a char
/// boundary.
fn utf8_tail(text: &str, max_bytes: usize) -> &str {
    let mut start = text.len().saturating_sub(max_bytes);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

/// Total bytes of regular files under `root`, tolerating files disappearing
/// mid-walk (the downloader renames `.incomplete` targets as they finish).
fn directory_bytes(root: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(root) else {
        return 0;
    };
    let mut total_bytes = 0u64;
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            total_bytes += directory_bytes(&entry.path());
        } else if let Ok(metadata) = entry.metadata() {
            total_bytes += metadata.len();
        }
    }
    total_bytes
}

fn resolve_downloaded_commit(
    scratch_dir: &Path,
    downloaded_files: &[String],
) -> Result<String, AcquisitionError> {
    let mut resolved_commit: Option<String> = None;
    for source_path in downloaded_files {
        let metadata_path = scratch_dir
            .join(".cache/huggingface/download")
            .join(format!("{source_path}.metadata"));
        let metadata = std::fs::read_to_string(&metadata_path).map_err(|source| {
            AcquisitionError::InvalidDownloadMetadata {
                source_path: source_path.clone(),
                detail: format!("cannot read {}: {source}", metadata_path.display()),
            }
        })?;
        let commit = metadata.lines().next().unwrap_or_default().trim();
        if immutable_commit(commit).is_none() {
            return Err(AcquisitionError::InvalidDownloadMetadata {
                source_path: source_path.clone(),
                detail: format!("first line is not a full commit hash: {commit:?}"),
            });
        }
        if let Some(previous_commit) = &resolved_commit {
            if previous_commit != commit {
                return Err(AcquisitionError::InvalidDownloadMetadata {
                    source_path: source_path.clone(),
                    detail: format!("batch mixed revisions {previous_commit:?} and {commit:?}"),
                });
            }
        } else {
            resolved_commit = Some(commit.to_owned());
        }
    }
    resolved_commit.ok_or_else(|| AcquisitionError::InvalidRequest {
        detail: "cannot resolve a revision from an empty download batch".to_owned(),
    })
}

fn immutable_commit(revision: &str) -> Option<String> {
    let revision = revision.trim();
    (revision.len() == 40
        && revision
            .chars()
            .all(|character| character.is_ascii_hexdigit()))
    .then(|| revision.to_ascii_lowercase())
}

fn raw_object_key(repo_id: &str, resolved_revision: &str, source_path: &str) -> String {
    format!(
        "{}/{source_path}",
        raw_object_root_key(repo_id, resolved_revision)
    )
}

pub(crate) fn raw_object_root_key(repo_id: &str, resolved_revision: &str) -> String {
    format!("raw/hugging-face/{repo_id}/revisions/{resolved_revision}")
}

fn state_key(acquisition_id: &str) -> String {
    format!("acquisitions/{acquisition_id}/state.json")
}

/// Returns the durable completion-manifest key for an acquisition id.
#[must_use]
pub fn acquisition_manifest_key(acquisition_id: &str) -> String {
    format!("acquisitions/{acquisition_id}/manifest.json")
}

pub(crate) fn validate_completed_manifest(
    request: &ValidatedHuggingFaceAcquisitionRequest,
    manifest: &AcquisitionManifest,
) -> Result<(), AcquisitionError> {
    validate_acquisition_manifest(manifest)?;
    let manifest_files: Vec<&str> = manifest
        .objects
        .iter()
        .map(|object| object.source_path.as_str())
        .collect();
    let requested_files: Vec<&str> = request.files.iter().map(String::as_str).collect();
    if manifest.version != ACQUISITION_MANIFEST_VERSION
        || manifest.acquisition_id != request.acquisition_id
        || manifest.repo_id != request.repo_id
        || manifest.repo_type != request.repo_type
        || manifest.requested_revision != request.revision
        || manifest_files != requested_files
    {
        return Err(AcquisitionError::StateConflict {
            acquisition_id: request.acquisition_id.clone(),
            detail: "the completed manifest belongs to a different request".to_owned(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::HuggingFaceAcquisitionRequest;

    use super::*;

    #[test]
    fn immutable_raw_key_preserves_repo_revision_and_source_path() {
        assert_eq!(
            raw_object_key(
                "example-org/robot-dataset",
                "0123456789abcdef0123456789abcdef01234567",
                "data/train/task/episode_1/episode.mcap"
            ),
            "raw/hugging-face/example-org/robot-dataset/revisions/\
             0123456789abcdef0123456789abcdef01234567/\
             data/train/task/episode_1/episode.mcap"
                .replace(' ', "")
        );
    }

    #[test]
    fn rate_limit_signatures_are_recognized_and_other_failures_are_not() {
        assert!(transfer_failure_is_rate_limited(
            "Error: Local entry not found. (Request ID: Root=1-6a5db8f6-4a3dd772)"
        ));
        assert!(transfer_failure_is_rate_limited(
            "HTTP Error 429: Too Many Requests"
        ));
        assert!(transfer_failure_is_rate_limited(
            "You are being rate limited"
        ));
        assert!(!transfer_failure_is_rate_limited("No space left on device"));
        assert!(!transfer_failure_is_rate_limited(
            "Repository Not Found for url"
        ));
        assert!(!transfer_failure_is_rate_limited(
            "Connection reset by peer"
        ));
        // Bare "429" inside file names or sizes must not trigger pacing.
        assert!(!transfer_failure_is_rate_limited(
            "downloading videos/chunk-047/file-4290.mp4 failed: No space left on device"
        ));
    }

    #[test]
    fn rate_limit_waiting_stops_when_the_count_or_shared_budget_is_exhausted() {
        let generous_budget = std::time::Duration::from_mins(30);
        assert!(next_rate_limit_wait(0, generous_budget, "chunk-a").is_some());
        assert!(
            next_rate_limit_wait(MAX_RATE_LIMIT_WAITS, generous_budget, "chunk-a").is_none(),
            "the per-batch wait count must stop pacing"
        );
        assert!(
            next_rate_limit_wait(0, std::time::Duration::ZERO, "chunk-a").is_none(),
            "an exhausted chunk-wide budget must stop pacing"
        );
        let tiny_budget = std::time::Duration::from_secs(10);
        assert_eq!(
            next_rate_limit_wait(0, tiny_budget, "chunk-a"),
            Some(tiny_budget),
            "the final wait is clamped to whatever budget remains"
        );
    }

    #[test]
    fn rate_limit_waits_escalate_to_one_window_and_spread_sibling_chunks_apart() {
        let window_jitter_budget = std::time::Duration::from_secs(90);
        let first = rate_limit_wait_duration(1, "robot_dataset--chunk-00001");
        assert!(first >= std::time::Duration::from_mins(1));
        assert!(first <= std::time::Duration::from_mins(1) + window_jitter_budget);
        let sixth = rate_limit_wait_duration(6, "robot_dataset--chunk-00001");
        assert!(sixth >= RATE_LIMIT_WINDOW);
        assert!(sixth <= RATE_LIMIT_WINDOW + window_jitter_budget);
        // Sibling chunks that failed together must not wake at the same
        // instant — distinct ids yield distinct jitter.
        let sibling = rate_limit_wait_duration(1, "robot_dataset--chunk-00002");
        assert_ne!(first, sibling);
    }

    #[test]
    fn stderr_tail_respects_utf8_char_boundaries() {
        assert_eq!(utf8_tail("abcdef", 3), "def");
        assert_eq!(utf8_tail("abc", 10), "abc");
        // 'é' is two bytes; a cut landing mid-char moves forward past it.
        assert_eq!(utf8_tail("aé", 1), "");
        assert_eq!(utf8_tail("aé", 2), "é");
    }

    #[test]
    fn bounded_line_tail_keeps_newest_lines_within_budget() {
        let mut tail = BoundedLineTail::new(10);
        tail.push("aaaa");
        tail.push("bbbb");
        assert_eq!(tail.into_joined(), "aaaa\nbbbb");

        // Old lines evict to make room for new ones.
        let mut tail = BoundedLineTail::new(10);
        tail.push("aaaa");
        tail.push("bbbb");
        tail.push("cccc");
        assert_eq!(tail.into_joined(), "bbbb\ncccc");

        // A single line larger than the whole budget survives, truncated,
        // rather than leaving the tail empty.
        let mut tail = BoundedLineTail::new(4);
        tail.push("rate limited: everything above scrolls away");
        assert_eq!(tail.into_joined(), "away");
    }

    #[test]
    fn only_full_commit_hashes_are_treated_as_immutable() {
        assert!(immutable_commit("main").is_none());
        assert!(immutable_commit("0123456").is_none());
        assert_eq!(
            immutable_commit("0123456789ABCDEF0123456789ABCDEF01234567").as_deref(),
            Some("0123456789abcdef0123456789abcdef01234567")
        );
    }

    fn test_request(files: Vec<&str>) -> HuggingFaceAcquisitionRequest {
        HuggingFaceAcquisitionRequest {
            acquisition_id: "robot_dataset_acquisition".to_owned(),
            repo_id: "org/repo".to_owned(),
            repo_type: HuggingFaceRepoType::Dataset,
            revision: "0123456789abcdef0123456789abcdef01234567".to_owned(),
            files: files.into_iter().map(str::to_owned).collect(),
        }
    }

    fn acquired_object(source_path: &str) -> AcquiredObject {
        AcquiredObject {
            source_path: source_path.to_owned(),
            storage_key: format!("raw/{source_path}"),
            size_bytes: 1,
        }
    }

    #[test]
    fn revision_states_preserve_the_existing_acquisition_state_fields() {
        let request = HuggingFaceAcquisitionRequest {
            revision: "main".to_owned(),
            ..test_request(vec!["a.mcap"])
        }
        .normalized()
        .expect("valid request");
        let mut acquisition_state = AcquisitionState::new(&request);

        let resolving_value = serde_json::to_value(&acquisition_state).unwrap();
        assert!(resolving_value["resolved_revision"].is_null());
        assert_eq!(
            resolving_value["acquired_objects_by_source_path"],
            serde_json::json!({})
        );
        assert_eq!(
            serde_json::from_value::<AcquisitionState>(resolving_value).unwrap(),
            acquisition_state
        );

        acquisition_state
            .pin_revision("1111111111111111111111111111111111111111".to_owned())
            .expect("pin revision");
        acquisition_state
            .record_acquired_object(acquired_object("a.mcap"))
            .expect("record pinned object");
        let pinned_value = serde_json::to_value(&acquisition_state).unwrap();
        assert_eq!(
            pinned_value["resolved_revision"],
            "1111111111111111111111111111111111111111"
        );
        assert!(pinned_value["acquired_objects_by_source_path"]["a.mcap"].is_object());
        assert_eq!(
            serde_json::from_value::<AcquisitionState>(pinned_value).unwrap(),
            acquisition_state
        );
    }

    #[test]
    fn legacy_acquisition_objects_without_a_revision_are_rejected() {
        let request = HuggingFaceAcquisitionRequest {
            revision: "main".to_owned(),
            ..test_request(vec!["a.mcap"])
        }
        .normalized()
        .expect("valid request");
        let mut invalid_value = serde_json::to_value(AcquisitionState::new(&request)).unwrap();
        invalid_value["acquired_objects_by_source_path"] = serde_json::json!({
            "a.mcap": acquired_object("a.mcap")
        });

        let error = serde_json::from_value::<AcquisitionState>(invalid_value)
            .expect_err("objects without a pinned revision must be rejected");
        assert!(
            error
                .to_string()
                .contains("acquired objects require a resolved immutable revision")
        );
    }

    #[tokio::test]
    async fn stale_state_writer_absorbs_newer_progress_instead_of_regressing_it() {
        let storage_directory = tempfile::tempdir().expect("storage tempdir");
        let storage = Storage::open_local_for_tests(storage_directory.path());
        let request = test_request(vec!["a.mcap", "b.mcap"])
            .normalized()
            .expect("valid request");
        let state_key = state_key(&request.acquisition_id);

        // Two workers load the same freshly-created state.
        let mut newer_worker_state = load_or_create_state(&storage, &state_key, &request)
            .await
            .expect("first load");
        let mut zombie_worker_state = load_or_create_state(&storage, &state_key, &request)
            .await
            .expect("second load");

        // The newer worker records episode `a` first.
        newer_worker_state
            .value
            .record_acquired_object(acquired_object("a.mcap"))
            .expect("immutable request starts pinned");
        persist_acquisition_state(&storage, &state_key, &mut newer_worker_state)
            .await
            .expect("newer worker persists");

        // The zombie worker still holds the pre-`a` version; its write must
        // absorb `a` rather than erase it.
        zombie_worker_state
            .value
            .record_acquired_object(acquired_object("b.mcap"))
            .expect("immutable request starts pinned");
        persist_acquisition_state(&storage, &state_key, &mut zombie_worker_state)
            .await
            .expect("zombie worker persists");

        let durable_state = storage
            .get_json::<AcquisitionState>(&state_key)
            .await
            .expect("read state")
            .expect("state exists");
        assert_eq!(
            durable_state
                .pinned_revision_and_objects()
                .expect("immutable request is pinned")
                .1
                .keys()
                .collect::<Vec<_>>(),
            vec!["a.mcap", "b.mcap"],
            "both workers' progress must survive the version race"
        );
        assert_eq!(
            zombie_worker_state.value.acquired_object_count(),
            2,
            "the stale writer's in-memory view absorbs the newer progress"
        );
    }

    #[tokio::test]
    async fn conflicting_resolved_revisions_abort_instead_of_mixing_commits() {
        let storage_directory = tempfile::tempdir().expect("storage tempdir");
        let storage = Storage::open_local_for_tests(storage_directory.path());
        let request = HuggingFaceAcquisitionRequest {
            // A branch revision resolves at download time, so two workers can
            // legitimately observe different commits if the branch moves.
            revision: "main".to_owned(),
            ..test_request(vec!["a.mcap"])
        }
        .normalized()
        .expect("valid request");
        let state_key = state_key(&request.acquisition_id);

        let mut first_worker_state = load_or_create_state(&storage, &state_key, &request)
            .await
            .expect("first load");
        let mut second_worker_state = load_or_create_state(&storage, &state_key, &request)
            .await
            .expect("second load");

        first_worker_state
            .value
            .pin_revision("1111111111111111111111111111111111111111".to_owned())
            .expect("first worker pins revision");
        persist_acquisition_state(&storage, &state_key, &mut first_worker_state)
            .await
            .expect("first resolution persists");

        second_worker_state
            .value
            .pin_revision("2222222222222222222222222222222222222222".to_owned())
            .expect("second worker pins revision");
        let conflict = persist_acquisition_state(&storage, &state_key, &mut second_worker_state)
            .await
            .expect_err("conflicting resolutions must abort");
        assert!(
            matches!(conflict, AcquisitionError::StateConflict { .. }),
            "unexpected error: {conflict:?}"
        );
    }
}

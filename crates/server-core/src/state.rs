//! Shared server state: dataset catalog, the job control plane, per-dataset
//! runtime status, and the opened-index cache.
//!
//! All INDEX state lives on one [`pareto_storage::Storage`] rooted at the data
//! root; per-index handles (`indexes/{id}`) are carved out with
//! [`Storage::child`], sharing the base object store and its resolved auth. Raw
//! datasets stay path-based (opened with [`Dataset::open`]).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use futures::future::{BoxFuture, FutureExt, Shared};
use moka::future::Cache;
use pareto_api_types::{DataScope, ScopedDatasetId};
use pareto_embed::EmbeddingProvider;
use pareto_http_dto::dto::EpisodeBrowseRankingDto;
use pareto_index::{
    EpisodeCurationFlag, IndexError, IndexManifest, IndexProgress, OpenedIndex, OrderingMethod,
    read_episode_ordering,
};
use pareto_jobs::{
    Catalog, DatasetRecord, DatasetRegistrationOutcome, DatasetTag, InMemoryCatalog,
    InMemoryJobControlPlane, JobControlPlane, JobId, JobKind, JobListFilter, JobStartOutcome,
    JobStatus, JobSubmission, JobView, JobsError, ProjectedJobLifecycle,
};
use pareto_lerobot::Dataset;
use pareto_storage::{ObjectRevision, Storage, StorageError, VersionedValue, parse_storage_root};
use tokio::sync::broadcast;

use crate::auth::{AuthenticationOutcome, BearerAuthenticator, WriteAccess};
use crate::catalog::{allocate_dataset_id, now_unix_secs};
use crate::episode_clusters::{EpisodeClusterGroup, hdbscan_cluster_overview};
use crate::error::ApiError;
use crate::events::{EventBody, EventBus, EventEnvelope};

/// Capacity of each dataset's progress broadcast channel. SSE subscribers
/// that fall further behind than this lag and skip ahead.
const PROGRESS_CHANNEL_CAPACITY: usize = 256;

/// Storage key whose presence marks a complete index (mirrors the documented
/// `pareto-index` layout; the manifest is written last).
pub const MANIFEST_FILE_NAME: &str = "manifest.json";
/// Atomic publication pointer at an index root.
const ACTIVE_POINTER_FILE_NAME: &str = "active.json";
#[cfg(test)]
const INDEXES_DIR_NAME: &str = "indexes";
/// Key-prefix component under the data root that holds every index:
/// `indexes/{dataset_id}`.
/// Cross-request reuse window for the logical curation-flag snapshot. Local
/// writes invalidate immediately; the short expiry also adopts writes made by
/// another server replica without returning to a full object-prefix scan on
/// every browse/search request.
const CURATION_FLAG_CACHE_TTL: Duration = Duration::from_secs(5);
/// This is a performance cache only. Bound it so many historical datasets do
/// not retain their annotation maps indefinitely in one server process.
const CURATION_FLAG_CACHE_MAX_ENTRIES: u64 = 1_024;

fn default_backfill_execution_concurrency() -> usize {
    std::thread::available_parallelism()
        .map_or(2, |available_cores| (available_cores.get() / 2).max(2))
}

/// Message broadcast to the SSE subscribers of one dataset's indexing run.
#[derive(Debug, Clone)]
pub enum ProgressEvent {
    /// A `build_index` progress event, forwarded verbatim.
    Progress(IndexProgress),
    /// The indexing task failed; terminal.
    BuildFailed { error: String },
}

/// Live handle onto one running indexing task: the broadcast channel plus a
/// latest-event snapshot for late subscribers and status polling.
#[derive(Debug, Clone)]
pub struct IndexingHandle {
    execution_identity: IngestExecutionIdentity,
    pub progress_sender: broadcast::Sender<ProgressEvent>,
    latest_snapshot: Arc<Mutex<Option<IndexProgress>>>,
}

impl IndexingHandle {
    fn new(execution_identity: IngestExecutionIdentity) -> Self {
        let (progress_sender, _initial_receiver) = broadcast::channel(PROGRESS_CHANNEL_CAPACITY);
        Self {
            execution_identity,
            progress_sender,
            latest_snapshot: Arc::new(Mutex::new(None)),
        }
    }

    pub fn latest_snapshot(&self) -> Option<IndexProgress> {
        self.latest_snapshot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Folds `progress` into the snapshot and broadcasts it. A send error
    /// only means nobody is subscribed right now.
    pub fn record_progress(&self, progress: IndexProgress) {
        *self
            .latest_snapshot
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(progress.clone());
        let _ = self.progress_sender.send(ProgressEvent::Progress(progress));
    }
}

/// Identity of one ingest execution. The RUN id distinguishes resubmissions of
/// a dataset's singleton ingest id (each rebuild is a fresh run); the attempt
/// number distinguishes crash/redelivery attempts within one run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestExecutionIdentity {
    run_id: String,
    attempt_number: NonZeroU32,
}

impl IngestExecutionIdentity {
    /// The identity of the delivery described by `request`.
    #[must_use]
    pub fn from_execution_request(request: &pareto_jobs::JobExecutionRequest) -> Self {
        Self {
            run_id: request.run_id.clone(),
            attempt_number: request.attempt_number,
        }
    }

    fn corresponds_to(&self, job: &JobView) -> bool {
        job.run_id.as_deref() == Some(self.run_id.as_str())
            && self.attempt_number.get() == job.attempts()
    }

    #[doc(hidden)]
    pub fn for_test_first_attempt(run_id: &str) -> Self {
        Self {
            run_id: run_id.to_owned(),
            attempt_number: NonZeroU32::MIN,
        }
    }
}

/// In-memory (non-storage) status of one dataset. Absence of an entry means the
/// status derives purely from storage (indexed when a manifest exists).
#[derive(Debug, Clone)]
pub enum DatasetRuntime {
    Indexing(IndexingHandle),
    Failed {
        execution_identity: IngestExecutionIdentity,
        error: String,
    },
}

impl DatasetRuntime {
    fn execution_identity(&self) -> &IngestExecutionIdentity {
        match self {
            Self::Indexing(indexing_handle) => &indexing_handle.execution_identity,
            Self::Failed {
                execution_identity, ..
            } => execution_identity,
        }
    }
}

/// Point-in-time status of a dataset, combining runtime and stored state.
pub enum DerivedDatasetStatus {
    Unindexed,
    Indexing {
        snapshot: Option<IndexProgress>,
        /// Metadata for the index that remains servable during this build: a
        /// newly published checkpoint for a first ingest, or the previous
        /// complete index while a rebuild prepares its replacement.
        servable_manifest: Option<IndexManifest>,
    },
    Indexed {
        manifest: IndexManifest,
    },
    Failed {
        error: String,
    },
}

/// Whether the raw `LeRobot` dataset backing an index is reachable on THIS
/// deployment. A stateless `gs://`-backed pod hosts only the derived index (the
/// lance tables, assets, and the per-episode metadata sidecar), never the raw
/// dataset files, so opening the raw dataset is a tolerated success-side
/// outcome the serve path degrades around — `Unavailable` is a NORMAL state,
/// not an error. Endpoints that genuinely need the raw files (episode detail
/// enrichment, the consistency trajectory axis) branch on it rather than
/// failing with a 500.
// A single instance lives in a per-index OnceCell (never in a collection), and
// `Available` is the hot path, so boxing the `Dataset` to equalize variant size
// would only add an allocation for no practical benefit.
#[allow(clippy::large_enum_variant)]
pub enum RawDatasetAvailability {
    Available(Dataset),
    Unavailable { reason: String },
}

/// Expected availability of a registered dataset in an all-dataset read.
///
/// A dataset that has not published a readable index yet is an ordinary
/// catalog state, so callers that intentionally scan the whole catalog may
/// skip it. Storage, parsing, and control-plane failures remain on the error
/// channel and must not be mistaken for an empty result set.
pub enum OptionalDatasetOpenOutcome {
    Available(Arc<OpenedDataset>),
    Unavailable,
}

/// Recoverable result of attaching an existing index to the dataset catalog.
pub enum DatasetAttachmentOutcome {
    Attached { dataset_id: String },
    IndexMissing { dataset_id: String },
}

/// A cached opened index plus a LAZILY-opened, missing-file-tolerant handle to
/// its raw dataset. `OpenedIndex` holds live lance connections, so instances
/// are cached after first open and invalidated on re-index. The raw dataset is
/// opened at most once per instance and only when an endpoint actually needs it
/// — search, browse, and most analytics read the index and its episode-metadata
/// sidecar, so a stateless index-only pod never opens it at all.
pub struct OpenedDataset {
    pub index: OpenedIndex,
    /// The raw dataset root recorded in the index manifest, used to lazily open
    /// [`Self::raw_dataset`].
    dataset_root: PathBuf,
    raw_dataset: tokio::sync::OnceCell<RawDatasetAvailability>,
    episode_representativeness: tokio::sync::OnceCell<Option<CachedEpisodeRepresentativeness>>,
    /// The complete, UNFILTERED cluster overview — a pure function of the
    /// index metadata and representativeness sidecar, both fixed for this
    /// instance's lifetime, so it is computed at most once.
    episode_cluster_overview: tokio::sync::OnceCell<Option<Arc<Vec<EpisodeClusterGroup>>>>,
    task_facets: DatasetTaskFacets,
}

/// Validated, immutable representativeness data derived once per opened index.
#[derive(Debug)]
pub struct CachedEpisodeRepresentativeness {
    method: OrderingMethod,
    rankings_by_episode_index: HashMap<u32, EpisodeBrowseRankingDto>,
    episode_indices_in_sequence: Vec<u32>,
}

impl CachedEpisodeRepresentativeness {
    #[must_use]
    pub const fn method(&self) -> OrderingMethod {
        self.method
    }

    #[must_use]
    pub fn ranking_for_episode(&self, episode_index: u32) -> Option<EpisodeBrowseRankingDto> {
        self.rankings_by_episode_index.get(&episode_index).copied()
    }

    #[must_use]
    pub fn episode_indices_in_sequence(&self) -> &[u32] {
        &self.episode_indices_in_sequence
    }

    fn parse(
        opened_index: &OpenedIndex,
        ordering_sidecar: &pareto_index::OrderingSidecar,
    ) -> Result<Self, String> {
        let indexed_episode_count = opened_index
            .indexed_episode_metadata_count()
            .unwrap_or_default();
        if usize::try_from(ordering_sidecar.episode_count).ok() != Some(indexed_episode_count)
            || ordering_sidecar.episodes.len() != indexed_episode_count
        {
            return Err(format!(
                "episode count mismatch: declared={}, entries={}, indexed={indexed_episode_count}",
                ordering_sidecar.episode_count,
                ordering_sidecar.episodes.len(),
            ));
        }

        let indexed_episode_indices: HashSet<u32> = (0..indexed_episode_count)
            .filter_map(|ordered_position| {
                opened_index
                    .indexed_episode_metadata_at_ordered_position(ordered_position)
                    .map(|episode_metadata| episode_metadata.episode_index)
            })
            .collect();
        let mut rankings_by_episode_index = HashMap::with_capacity(indexed_episode_count);
        let mut episode_index_by_sequence_position = vec![None; indexed_episode_count];

        for episode_order in &ordering_sidecar.episodes {
            let episode_index = u32::try_from(episode_order.episode_index).map_err(|_error| {
                format!(
                    "episode index {} is outside u32",
                    episode_order.episode_index
                )
            })?;
            if !indexed_episode_indices.contains(&episode_index) {
                return Err(format!(
                    "episode {episode_index} is not in the opened index"
                ));
            }
            let ranking = EpisodeBrowseRankingDto::parse_episode_order(
                ordering_sidecar.method,
                episode_order,
            )
            .ok_or_else(|| {
                format!("episode {episode_index} has invalid method-specific ranking fields")
            })?;
            if rankings_by_episode_index
                .insert(episode_index, ranking)
                .is_some()
            {
                return Err(format!("episode {episode_index} appears more than once"));
            }
            let sequence_position =
                usize::try_from(episode_order.order_index).map_err(|_error| {
                    format!(
                        "sequence index {} is outside the {indexed_episode_count}-episode sequence",
                        episode_order.order_index
                    )
                })?;
            let Some(sequence_position_slot) =
                episode_index_by_sequence_position.get_mut(sequence_position)
            else {
                return Err(format!(
                    "sequence index {} is outside the {indexed_episode_count}-episode sequence",
                    episode_order.order_index
                ));
            };
            if sequence_position_slot.replace(episode_index).is_some() {
                return Err(format!(
                    "sequence index {} appears more than once",
                    episode_order.order_index
                ));
            }
        }

        let episode_indices_in_sequence = episode_index_by_sequence_position
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| "representativeness sequence has a missing position".to_owned())?;
        Ok(Self {
            method: ordering_sidecar.method,
            rankings_by_episode_index,
            episode_indices_in_sequence,
        })
    }
}

/// Exact per-task episode counts derived once from immutable index metadata.
#[derive(Debug)]
pub struct DatasetTaskFacets {
    total_episodes: usize,
    episode_count_by_task: BTreeMap<String, usize>,
}

impl DatasetTaskFacets {
    fn from_index(opened_index: &OpenedIndex) -> Self {
        let total_episodes = opened_index
            .indexed_episode_metadata_count()
            .unwrap_or_default();
        let mut episode_count_by_task: BTreeMap<String, usize> = BTreeMap::new();
        for ordered_position in 0..total_episodes {
            let Some(episode_metadata) =
                opened_index.indexed_episode_metadata_at_ordered_position(ordered_position)
            else {
                continue;
            };
            let distinct_episode_tasks: HashSet<&str> = episode_metadata
                .tasks
                .iter()
                .map(String::as_str)
                .filter(|task| !task.trim().is_empty())
                .collect();
            for task in distinct_episode_tasks {
                let episode_count = episode_count_by_task.entry(task.to_owned()).or_default();
                *episode_count = episode_count.saturating_add(1);
            }
        }
        Self {
            total_episodes,
            episode_count_by_task,
        }
    }

    #[must_use]
    pub const fn total_episodes(&self) -> usize {
        self.total_episodes
    }

    pub fn episode_counts_by_task(&self) -> impl Iterator<Item = (&str, usize)> {
        self.episode_count_by_task
            .iter()
            .map(|(task, episode_count)| (task.as_str(), *episode_count))
    }
}

/// Everything that can change the read-only view held by an opened-index cache
/// entry. Deferred metadata jobs bump a small revision marker.
#[derive(Clone)]
struct ActiveIndexCacheIdentity {
    publication: VersionedValue<pareto_index::ActiveBuildPointer>,
    episode_metadata_revision: Option<ObjectRevision>,
}

impl ActiveIndexCacheIdentity {
    fn represents_same_cached_view(&self, other: &Self) -> bool {
        let represents_same_publication = self
            .publication
            .represents_same_object_version(&other.publication);
        represents_same_publication
            && self.episode_metadata_revision == other.episode_metadata_revision
    }
}

struct ActiveIndexSnapshot {
    storage: Storage,
    cache_identity: Option<ActiveIndexCacheIdentity>,
}

async fn episode_metadata_revision(
    storage: &Storage,
) -> Result<Option<ObjectRevision>, pareto_storage::StorageError> {
    storage
        .object_revision(pareto_index::EPISODE_METADATA_REVISION_FILE_NAME)
        .await
}

struct CachedOpenedDataset {
    opened_dataset: Arc<OpenedDataset>,
    active_index_identity: ActiveIndexCacheIdentity,
    /// The latest successful check of `active.json` plus the episode-metadata
    /// revision marker. Completed builds are immutable, so a short bounded
    /// window avoids remote object-store reads on every query while local
    /// rebuilds still invalidate immediately.
    active_index_identity_checked_at: Instant,
}

#[derive(Clone)]
struct OpenedDatasetCacheOperationOutcome {
    opened_dataset: Arc<OpenedDataset>,
    ready_cache_entry: Option<Arc<CachedOpenedDataset>>,
}

type SharedOpenedDatasetCacheOperation =
    Shared<BoxFuture<'static, Result<OpenedDatasetCacheOperationOutcome, ApiError>>>;

struct OpeningIndexCacheEntry {
    operation_id: u64,
    invalidation_generation: u64,
    operation: SharedOpenedDatasetCacheOperation,
}

enum IndexCacheEntry {
    Ready(Arc<CachedOpenedDataset>),
    Opening(OpeningIndexCacheEntry),
}

#[derive(Default)]
struct IndexCacheState {
    entries: HashMap<String, IndexCacheEntry>,
    invalidation_generations: HashMap<String, u64>,
    next_operation_id: u64,
}

/// Cross-request reuse window for one dataset's latest-ingest-job lookup.
/// Progress freshness is bounded by the control plane's heartbeat cadence
/// anyway, so a short TTL costs no visible staleness.
const INGEST_STATUS_CACHE_TTL: Duration = Duration::from_secs(5);
/// The status cache is also best-effort; it must never become an unbounded
/// catalogue of every dataset the process has ever served.
const INGEST_STATUS_CACHE_MAX_ENTRIES: u64 = 4_096;
/// Completed-index cache entries may skip their active-build object-store
/// revalidation for this bounded interval. A local rebuild calls
/// [`AppState::invalidate_index_cache`] immediately; a remote publication is
/// discovered on the next bounded revalidation.
const COMPLETE_INDEX_CACHE_FRESHNESS_TTL: Duration = Duration::from_secs(5);

fn complete_index_cache_entry_is_fresh(
    active_index_identity_checked_at: Instant,
    current_time: Instant,
) -> bool {
    current_time.saturating_duration_since(active_index_identity_checked_at)
        < COMPLETE_INDEX_CACHE_FRESHNESS_TTL
}

impl IndexCacheState {
    fn invalidation_generation(&self, dataset_id: &str) -> u64 {
        self.invalidation_generations
            .get(dataset_id)
            .copied()
            .unwrap_or_default()
    }

    fn invalidate(&mut self, dataset_id: &str) {
        self.entries.remove(dataset_id);
        let invalidation_generation = self
            .invalidation_generations
            .entry(dataset_id.to_owned())
            .or_default();
        *invalidation_generation = invalidation_generation.wrapping_add(1);
    }

    fn allocate_operation_id(&mut self) -> u64 {
        let operation_id = self.next_operation_id;
        self.next_operation_id = self.next_operation_id.wrapping_add(1);
        operation_id
    }
}

impl OpenedDataset {
    /// Loads, validates, and caches the immutable representativeness sidecar.
    /// Missing or invalid sidecars preserve the stable episode-order fallback;
    /// transient storage failures are returned and retried by the next call.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] when the sidecar cannot be read from storage.
    pub async fn episode_representativeness(
        &self,
        dataset_id: &str,
    ) -> Result<Option<&CachedEpisodeRepresentativeness>, ApiError> {
        let cached_representativeness = self
            .episode_representativeness
            .get_or_try_init(|| async {
                let ordering_sidecar = match read_episode_ordering(&self.index).await {
                    Ok(ordering_sidecar) => ordering_sidecar,
                    Err(IndexError::MissingRequiredArtifact { .. }) => return Ok(None),
                    Err(index_error) => {
                        return Err(ApiError::internal(format!(
                            "failed to read episode ordering sidecar for dataset {dataset_id:?}: {index_error}"
                        )));
                    }
                };
                match CachedEpisodeRepresentativeness::parse(&self.index, &ordering_sidecar) {
                    Ok(representativeness) => Ok(Some(representativeness)),
                    Err(invalid_reason) => {
                        tracing::warn!(
                            dataset_id,
                            reason = invalid_reason,
                            "episode representativeness sidecar is incomplete or invalid; using stable episode order"
                        );
                        Ok(None)
                    }
                }
            })
            .await?;
        Ok(cached_representativeness.as_ref())
    }

    /// The dataset's complete, UNFILTERED HDBSCAN cluster overview, computed
    /// once per opened index and shared across requests. `None` when the
    /// dataset has no valid HDBSCAN representativeness sidecar. Task/flag
    /// filtered overviews must not land here — they go through
    /// [`hdbscan_cluster_overview`] per request instead.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] when the representativeness sidecar cannot be
    /// read from storage.
    pub async fn episode_cluster_overview(
        &self,
        dataset_id: &str,
    ) -> Result<Option<Arc<Vec<EpisodeClusterGroup>>>, ApiError> {
        let cached_overview = self
            .episode_cluster_overview
            .get_or_try_init(|| async {
                let Some(representativeness) = self.episode_representativeness(dataset_id).await?
                else {
                    return Ok(None);
                };
                let indexed_episode_count = self
                    .index
                    .indexed_episode_metadata_count()
                    .unwrap_or_default();
                let ordered_episode_metadata =
                    (0..indexed_episode_count).filter_map(|ordered_position| {
                        self.index
                            .indexed_episode_metadata_at_ordered_position(ordered_position)
                    });
                Ok(hdbscan_cluster_overview(
                    dataset_id,
                    ordered_episode_metadata,
                    representativeness,
                )
                .map(Arc::new))
            })
            .await?;
        Ok(cached_overview.clone())
    }

    #[must_use]
    pub const fn task_facets(&self) -> &DatasetTaskFacets {
        &self.task_facets
    }

    /// Lazily opens (once, then caches) the raw dataset rooted at the manifest's
    /// `dataset_root`, tolerating missing files: a pod hosting only the `gs://`
    /// index resolves this as [`RawDatasetAvailability::Unavailable`] with the
    /// open error as its reason, rather than erroring.
    pub async fn raw_dataset(&self) -> &RawDatasetAvailability {
        self.raw_dataset
            .get_or_init(|| async {
                match crate::open_registered_dataset(&self.dataset_root).await {
                    Ok(dataset) => RawDatasetAvailability::Available(dataset),
                    Err(open_error) => RawDatasetAvailability::Unavailable {
                        reason: open_error.to_string(),
                    },
                }
            })
            .await
    }
}

struct AppStateInner {
    /// Base storage rooted at the data root. Per-index handles are carved out
    /// with `child("indexes/{id}")`, which reuses this handle's object store AND
    /// its resolved `GcsAuth`, so every index storage authenticates identically
    /// (no separately stored auth needed).
    base_storage: Storage,
    provider: Arc<dyn EmbeddingProvider>,
    write_access: WriteAccess,
    bearer_authenticator: Arc<dyn BearerAuthenticator>,
    /// The dataset catalog behind the configured [`Catalog`] port.
    catalog: Arc<dyn Catalog>,
    /// Avoids unnecessary slug conflicts between registrations handled by this
    /// process. The catalog's atomic registration operation enforces identity
    /// across separate API replicas.
    registration_lock: tokio::sync::Mutex<()>,
    /// Serializes the check-then-create of [`AppState::admit_ingest_job`], so
    /// two concurrent registrations cannot both pass the admission gates.
    ingest_admission_lock: tokio::sync::Mutex<()>,
    runtime: RwLock<HashMap<String, DatasetRuntime>>,
    index_cache: tokio::sync::RwLock<IndexCacheState>,
    curation_flags_cache: Cache<String, Arc<HashMap<u32, EpisodeCurationFlag>>>,
    /// The job control plane behind the configured [`JobControlPlane`] port —
    /// delivery, execution state, progress, and results in one backend
    /// (Temporal in production, the in-memory fake in tests).
    job_control_plane: Arc<dyn JobControlPlane>,
    /// Short-TTL cache of each dataset's latest ingest job view, bounding the
    /// per-request control-plane lookups the dataset status derivation makes
    /// (GET /api/datasets hits it once per dataset).
    ingest_status_cache: Cache<String, Option<JobView>>,
    /// Bounds CPU-heavy post-publication work across worker processes. Jobs
    /// wait before being claimed, so queued status remains an honest signal
    /// while capacity is unavailable.
    backfill_execution_semaphore: Arc<tokio::sync::Semaphore>,
    event_bus: EventBus,
}

/// Cloneable handle to all shared server state. Integration tests construct it
/// with the explicitly named test helpers; production startup injects Postgres
/// adapters through [`crate::serve`] or [`crate::run_worker`].
#[derive(Clone)]
pub struct AppState {
    inner: Arc<AppStateInner>,
}

impl AppState {
    /// Creates explicitly ephemeral state for tests, backed by
    /// [`InMemoryCatalog`] and a non-executing [`InMemoryJobControlPlane`]
    /// (started jobs sit `Queued` unless a test drives them). Production
    /// [`crate::serve`] never uses this constructor: it always injects the
    /// Postgres catalog and the Temporal control plane. GCS auth for the index
    /// data root is resolved from [`crate::gcs_auth_from_env`].
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when the data-root URI cannot be parsed or the
    /// base storage cannot be opened.
    #[doc(hidden)]
    pub async fn with_test_defaults(
        data_root: impl Into<String>,
        provider: Arc<dyn EmbeddingProvider>,
    ) -> Result<Self, StorageError> {
        Self::with_test_write_access(data_root, provider, WriteAccess::Open).await
    }

    /// Creates ephemeral test state with an explicit write-access mode. A
    /// [`WriteAccess::Gated`] mode requires the legacy CLI operator bearer
    /// credential for privileged capabilities (see [`crate::auth`]).
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when the data-root URI cannot be parsed or the
    /// base storage cannot be opened.
    #[doc(hidden)]
    pub async fn with_test_write_access(
        data_root: impl Into<String>,
        provider: Arc<dyn EmbeddingProvider>,
        write_access: WriteAccess,
    ) -> Result<Self, StorageError> {
        Self::with_control_plane(
            data_root,
            provider,
            write_access,
            Arc::new(InMemoryCatalog::new()),
            InMemoryJobControlPlane::new(),
        )
        .await
    }

    /// Creates state over explicit catalog and job-control-plane adapters.
    /// Production wires the Postgres catalog and the Temporal control plane;
    /// tests wire the in-memory doubles (optionally with a bound executor so
    /// started jobs actually run).
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when the data-root URI cannot be parsed or its
    /// storage backend cannot be opened.
    #[allow(
        clippy::unused_async,
        reason = "keep AppState construction uniform while control-plane adapters initialize before this boundary"
    )]
    pub async fn with_control_plane(
        data_root: impl Into<String>,
        provider: Arc<dyn EmbeddingProvider>,
        write_access: WriteAccess,
        catalog: Arc<dyn Catalog>,
        job_control_plane: Arc<dyn JobControlPlane>,
    ) -> Result<Self, StorageError> {
        let bearer_authenticator: Arc<dyn BearerAuthenticator> = Arc::new(write_access.clone());
        Self::with_control_plane_and_authenticator(
            data_root,
            provider,
            write_access,
            bearer_authenticator,
            catalog,
            job_control_plane,
        )
        .await
    }

    /// Creates state with an injectable bearer-authentication adapter. This is
    /// the seam a later WorkOS JWT/JWKS verifier will use.
    #[doc(hidden)]
    #[allow(
        clippy::unused_async,
        reason = "keep AppState construction uniform while control-plane adapters initialize before this boundary"
    )]
    pub async fn with_control_plane_and_authenticator(
        data_root: impl Into<String>,
        provider: Arc<dyn EmbeddingProvider>,
        write_access: WriteAccess,
        bearer_authenticator: Arc<dyn BearerAuthenticator>,
        catalog: Arc<dyn Catalog>,
        job_control_plane: Arc<dyn JobControlPlane>,
    ) -> Result<Self, StorageError> {
        let data_root = data_root.into();
        let root = parse_storage_root(&data_root)?;
        let base_storage = Storage::open(&root, &crate::gcs_auth_from_env())?;
        Ok(Self {
            inner: Arc::new(AppStateInner {
                base_storage,
                provider,
                write_access,
                bearer_authenticator,
                catalog,
                registration_lock: tokio::sync::Mutex::new(()),
                ingest_admission_lock: tokio::sync::Mutex::new(()),
                runtime: RwLock::new(HashMap::new()),
                index_cache: tokio::sync::RwLock::new(IndexCacheState::default()),
                curation_flags_cache: Cache::builder()
                    .max_capacity(CURATION_FLAG_CACHE_MAX_ENTRIES)
                    .time_to_live(CURATION_FLAG_CACHE_TTL)
                    .build(),
                job_control_plane,
                ingest_status_cache: Cache::builder()
                    .max_capacity(INGEST_STATUS_CACHE_MAX_ENTRIES)
                    .time_to_live(INGEST_STATUS_CACHE_TTL)
                    .build(),
                backfill_execution_semaphore: Arc::new(tokio::sync::Semaphore::new(
                    default_backfill_execution_concurrency(),
                )),
                event_bus: EventBus::new(),
            }),
        })
    }

    /// The server's deployment access policy. Read by capability extractors
    /// and `GET /api/access`.
    pub fn write_access(&self) -> &WriteAccess {
        &self.inner.write_access
    }

    pub fn authenticate_bearer(&self, presented_bearer: Option<&str>) -> AuthenticationOutcome {
        self.inner
            .bearer_authenticator
            .authenticate_bearer(presented_bearer)
    }

    /// Emits one event onto the global bus (see [`crate::events`]).
    pub fn emit_event(&self, scope: &DataScope, actor: &str, event: EventBody) {
        self.inner.event_bus.emit(scope.clone(), actor, event);
    }

    pub async fn cached_curation_flags(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Option<HashMap<u32, EpisodeCurationFlag>> {
        let scoped_dataset_key = dataset.durable_key();
        self.inner
            .curation_flags_cache
            .get(&scoped_dataset_key)
            .await
            .map(|flags_by_episode_index| (*flags_by_episode_index).clone())
    }

    pub async fn cache_curation_flags(
        &self,
        dataset: &ScopedDatasetId,
        flags_by_episode_index: &HashMap<u32, EpisodeCurationFlag>,
    ) {
        self.inner
            .curation_flags_cache
            .insert(
                dataset.durable_key(),
                Arc::new(flags_by_episode_index.clone()),
            )
            .await;
    }

    pub async fn invalidate_cached_curation_flags(&self, dataset: &ScopedDatasetId) {
        self.inner
            .curation_flags_cache
            .invalidate(&dataset.durable_key())
            .await;
    }

    /// Subscribes to the global event bus. No replay: only events emitted
    /// after this call are received.
    pub fn subscribe_events(&self) -> broadcast::Receiver<EventEnvelope> {
        self.inner.event_bus.subscribe()
    }

    pub fn provider(&self) -> Arc<dyn EmbeddingProvider> {
        Arc::clone(&self.inner.provider)
    }

    /// The [`Storage`] handle rooted at the index of `dataset_id`
    /// (`indexes/{id}` under the data root), sharing the base object store and
    /// resolved auth via [`Storage::child`]. Assets are read from this handle at
    /// the key `assets/{rel_path}`.
    pub fn index_storage(&self, dataset: &ScopedDatasetId) -> Storage {
        self.inner
            .base_storage
            .child(&dataset.index_storage_prefix())
    }

    /// The [`Storage`] handle rooted at the currently-ACTIVE build of
    /// `dataset_id`, resolved from the `active.json` pointer at the index root
    /// Every serve-path read (manifest, lance tables, assets) goes through here
    /// so a rebuild's new
    /// build directory is served only once its pointer is published.
    ///
    /// # Errors
    ///
    /// Returns an internal [`ApiError`] when the pointer cannot be read.
    pub async fn active_index_storage(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Result<Storage, ApiError> {
        pareto_index::resolve_active_build_storage(&self.index_storage(dataset))
            .await
            .map_err(|error| {
                ApiError::internal(format!(
                    "resolving the active build for {:?}: {error}",
                    dataset.dataset_id.as_str()
                ))
            })
    }

    /// Returns the storage already held by the opened-index cache when it is
    /// the exact build named by an asset URL's `?v=` value. Browse/detail APIs
    /// generate that value from the opened manifest, so their subsequent burst
    /// of thumbnail/video requests can reuse the same resolved build without
    /// rereading `active.json` for every asset.
    ///
    /// A missing/mismatched version deliberately returns `None`; the asset
    /// handler then resolves the current pointer normally, preserving direct
    /// unversioned URLs and cross-replica publication freshness.
    pub async fn cached_index_storage_for_asset_version(
        &self,
        dataset: &ScopedDatasetId,
        asset_version: Option<u64>,
    ) -> Option<Storage> {
        let asset_version = asset_version?;
        let scoped_dataset_key = dataset.durable_key();
        let cache_state = self.inner.index_cache.read().await;
        let IndexCacheEntry::Ready(cached_entry) = cache_state.entries.get(&scoped_dataset_key)?
        else {
            return None;
        };
        (cached_entry
            .opened_dataset
            .index
            .manifest()
            .created_at_unix_secs
            == asset_version)
            .then(|| cached_entry.opened_dataset.index.storage().clone())
    }

    /// All registered datasets, in registration order.
    ///
    /// # Errors
    ///
    /// Returns an internal [`ApiError`] when the catalog backend fails.
    pub async fn dataset_records(&self, scope: &DataScope) -> Result<Vec<DatasetRecord>, ApiError> {
        self.inner
            .catalog
            .list_datasets(scope)
            .await
            .map_err(control_plane_error)
    }

    /// Every catalog record across scopes, used only for startup cache warmup.
    /// Lists catalog records across every scope for startup-only cache warmup.
    ///
    /// # Errors
    ///
    /// Returns an internal API error when the catalog backend cannot be read.
    pub async fn all_dataset_records(&self) -> Result<Vec<DatasetRecord>, ApiError> {
        self.inner
            .catalog
            .list_all_datasets()
            .await
            .map_err(control_plane_error)
    }

    /// The registered dataset with `dataset_id`, or `None`.
    ///
    /// # Errors
    ///
    /// Returns an internal [`ApiError`] when the catalog backend fails.
    pub async fn dataset_record(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Result<Option<DatasetRecord>, ApiError> {
        self.inner
            .catalog
            .get_dataset(dataset)
            .await
            .map_err(control_plane_error)
    }

    /// The registered dataset with `dataset_id`, or a 404 [`ApiError`] — the
    /// shared boundary check of every dataset-scoped route.
    ///
    /// # Errors
    ///
    /// Returns a not-found [`ApiError`] for an unknown id or an internal error
    /// when the catalog backend fails.
    pub async fn require_dataset(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Result<DatasetRecord, ApiError> {
        self.dataset_record(dataset)
            .await?
            .ok_or_else(|| ApiError::dataset_not_found(dataset.dataset_id.as_str()))
    }

    /// Registers `dataset_root` (idempotent per canonical root): reuses the
    /// existing id when the root is already registered, otherwise allocates a
    /// slug id — from `requested_name` when given, else from the root's last
    /// segment — and atomically claims it through the [`Catalog`] port. A claim
    /// lost to another API replica retries with the next deterministic suffix.
    ///
    /// # Errors
    ///
    /// Returns an internal [`ApiError`] when the catalog backend fails.
    pub async fn register_dataset_root(
        &self,
        scope: &DataScope,
        dataset_root: &Path,
        requested_name: Option<&str>,
    ) -> Result<String, ApiError> {
        let dataset_root = dataset_root.to_string_lossy().into_owned();
        let _registration_guard = self.inner.registration_lock.lock().await;
        let mut existing_records = self
            .inner
            .catalog
            .list_datasets(scope)
            .await
            .map_err(control_plane_error)?;
        let registration_timestamp = now_unix_secs();
        loop {
            let proposed_dataset_id =
                allocate_dataset_id(&existing_records, &dataset_root, requested_name);
            let registration_outcome = self
                .inner
                .catalog
                .register_dataset(DatasetRecord {
                    scope: scope.clone(),
                    id: proposed_dataset_id,
                    dataset_root: dataset_root.clone(),
                    created_at_unix_secs: registration_timestamp,
                    tags: std::collections::BTreeSet::default(),
                })
                .await
                .map_err(control_plane_error)?;
            match registration_outcome {
                DatasetRegistrationOutcome::Registered(registered_record) => {
                    return Ok(registered_record.id);
                }
                DatasetRegistrationOutcome::DatasetIdConflict { existing_record } => {
                    existing_records.push(existing_record);
                }
            }
        }
    }

    /// Attaches a dataset root only after its deterministically allocated index
    /// has been proven complete and readable. A missing index is a recoverable
    /// outcome and leaves the catalog unchanged.
    ///
    /// # Errors
    ///
    /// Returns an internal [`ApiError`] when the catalog or index storage
    /// cannot be read.
    pub async fn attach_dataset_root(
        &self,
        scope: &DataScope,
        dataset_root: &Path,
    ) -> Result<DatasetAttachmentOutcome, ApiError> {
        let dataset_root = dataset_root.to_string_lossy().into_owned();
        let _registration_guard = self.inner.registration_lock.lock().await;
        let mut existing_records = self
            .inner
            .catalog
            .list_datasets(scope)
            .await
            .map_err(control_plane_error)?;

        if let Some(existing_record) = existing_records
            .iter()
            .find(|record| record.dataset_root == dataset_root)
        {
            let existing_dataset = scoped_dataset_id(scope.clone(), existing_record.id.clone())?;
            return self
                .attachment_outcome_for_dataset_id(existing_dataset)
                .await;
        }

        let registration_timestamp = now_unix_secs();
        loop {
            let proposed_dataset_id = allocate_dataset_id(&existing_records, &dataset_root, None);
            let proposed_dataset = scoped_dataset_id(scope.clone(), proposed_dataset_id.clone())?;
            if !self.manifest_exists(&proposed_dataset).await? {
                return Ok(DatasetAttachmentOutcome::IndexMissing {
                    dataset_id: proposed_dataset_id,
                });
            }
            self.opened_dataset(&proposed_dataset).await?;

            let registration_outcome = self
                .inner
                .catalog
                .register_dataset(DatasetRecord {
                    scope: scope.clone(),
                    id: proposed_dataset_id,
                    dataset_root: dataset_root.clone(),
                    created_at_unix_secs: registration_timestamp,
                    tags: std::collections::BTreeSet::default(),
                })
                .await
                .map_err(control_plane_error)?;
            match registration_outcome {
                DatasetRegistrationOutcome::Registered(registered_record) => {
                    let registered_dataset =
                        scoped_dataset_id(scope.clone(), registered_record.id)?;
                    return self
                        .attachment_outcome_for_dataset_id(registered_dataset)
                        .await;
                }
                DatasetRegistrationOutcome::DatasetIdConflict { existing_record } => {
                    existing_records.push(existing_record);
                }
            }
        }
    }

    async fn attachment_outcome_for_dataset_id(
        &self,
        dataset: ScopedDatasetId,
    ) -> Result<DatasetAttachmentOutcome, ApiError> {
        if !self.manifest_exists(&dataset).await? {
            let dataset_id = dataset.dataset_id.into_inner();
            return Ok(DatasetAttachmentOutcome::IndexMissing { dataset_id });
        }
        self.opened_dataset(&dataset).await?;
        let dataset_id = dataset.dataset_id.into_inner();
        Ok(DatasetAttachmentOutcome::Attached { dataset_id })
    }

    /// Atomically replaces one registered dataset's sorted curation-tag set
    /// without changing its id-to-root identity.
    ///
    /// # Errors
    ///
    /// Returns a not-found [`ApiError`] for an unknown id or an internal error
    /// when the catalog backend fails.
    pub async fn replace_dataset_tags(
        &self,
        dataset: &ScopedDatasetId,
        tags: std::collections::BTreeSet<DatasetTag>,
    ) -> Result<DatasetRecord, ApiError> {
        self.inner
            .catalog
            .replace_dataset_tags(dataset, tags)
            .await
            .map_err(control_plane_error)?
            .ok_or_else(|| ApiError::dataset_not_found(dataset.dataset_id.as_str()))
    }

    /// Removes one dataset's catalog registration. The id-to-root mapping is
    /// the ONLY thing deleted: index builds and dataset artifacts on storage
    /// are untouched (`pareto index gc` owns storage cleanup, and a surviving
    /// complete index can be re-adopted via attachment). Refused while an
    /// ingest job is queued or running so a mid-build dataset cannot silently
    /// lose its registration.
    ///
    /// # Errors
    ///
    /// Returns a conflict [`ApiError`] while an ingest job is live, a
    /// not-found error for an unknown id, or an internal error when a backend
    /// fails.
    pub async fn delete_dataset(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Result<DatasetRecord, ApiError> {
        if self.live_ingest_job(dataset).await?.is_some() {
            return Err(ApiError::conflict(
                "dataset_ingest_live",
                format!(
                    "dataset {:?} has a queued or running ingest job; \
                     cancel it before deleting the registration",
                    dataset.dataset_id.as_str()
                ),
            ));
        }
        let deleted_record = self
            .inner
            .catalog
            .delete_dataset(dataset)
            .await
            .map_err(control_plane_error)?
            .ok_or_else(|| ApiError::dataset_not_found(dataset.dataset_id.as_str()))?;
        self.inner
            .runtime
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&dataset.durable_key());
        self.invalidate_cached_ingest_status(dataset).await;
        Ok(deleted_record)
    }

    pub fn runtime_of(&self, dataset: &ScopedDatasetId) -> Option<DatasetRuntime> {
        self.inner
            .runtime
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&dataset.durable_key())
            .cloned()
    }

    /// Whether the index of `dataset_id` is complete (its `manifest.json` key
    /// exists on the index storage).
    ///
    /// # Errors
    ///
    /// Returns an internal [`ApiError`] when the existence check fails.
    pub async fn manifest_exists(&self, dataset: &ScopedDatasetId) -> Result<bool, ApiError> {
        let index_root_storage = self.index_storage(dataset);
        let active_snapshot = pareto_index::read_active_snapshot(&index_root_storage)
            .await
            .map_err(|error| {
                ApiError::internal(format!(
                    "reading the active build for {:?}: {error}",
                    dataset.dataset_id.as_str()
                ))
            })?;
        let Some(active_pointer) = active_snapshot.pointer else {
            return Ok(false);
        };
        index_root_storage
            .child(&active_pointer.build_dir)
            .exists(MANIFEST_FILE_NAME)
            .await
            .map_err(|error| {
                ApiError::internal(format!(
                    "checking index manifest for {:?}: {error}",
                    dataset.dataset_id.as_str()
                ))
            })
    }

    /// Enforces the ingest-admission gates (409 while a build is live
    /// anywhere; 409 when already indexed without `overwrite`) and STARTS the
    /// durable ingest job — starting is atomic, there is no separate dispatch.
    /// The manifest gate is serialized behind an admission mutex; the live
    /// singleton itself is the deterministic workflow id (`ingest-{dataset}`),
    /// enforced by the control plane across all processes.
    ///
    /// The in-memory runtime map is deliberately NOT touched here: it is
    /// owned by the EXECUTOR (whichever process runs the job), which marks
    /// the dataset Indexing when its delivery starts. Until then the queued
    /// job itself reports the dataset as indexing.
    ///
    /// # Errors
    ///
    /// Returns a 409 [`ApiError`] when a build is already queued/running or
    /// the dataset is already indexed without `overwrite_requested`, or an
    /// internal error when the manifest or control-plane access fails.
    pub async fn admit_ingest_job(
        &self,
        dataset: ScopedDatasetId,
        overwrite_requested: bool,
        spec: serde_json::Value,
        actor: String,
    ) -> Result<JobId, ApiError> {
        let _admission_guard = self.inner.ingest_admission_lock.lock().await;
        if self.manifest_exists(&dataset).await? && !overwrite_requested {
            return Err(ApiError::conflict(
                "already_indexed",
                format!(
                    "dataset {:?} is already indexed; set overwrite=true to rebuild",
                    dataset.dataset_id.as_str()
                ),
            ));
        }
        let submission = JobSubmission {
            dataset: dataset.clone(),
            kind: JobKind::Ingest,
            spec,
            actor,
        };
        // Every ingest is one staged job; its chunk activities fan across
        // the fleet through the class task queue, so there is no ingest
        // fan-out coordinator anymore.
        let start_outcome = self.start_job(submission).await?;
        match start_outcome {
            JobStartOutcome::Started(job_id) => {
                self.invalidate_cached_ingest_status(&dataset).await;
                Ok(job_id)
            }
            JobStartOutcome::AlreadyExists { .. } => Err(ApiError::conflict(
                "already_indexing",
                format!(
                    "dataset {:?} is already being indexed",
                    dataset.dataset_id.as_str()
                ),
            )),
        }
    }

    /// Clears the runtime entry so the status derives from storage again
    /// (indexed, now that the manifest exists).
    pub fn finish_indexing_success(
        &self,
        dataset: &ScopedDatasetId,
        indexing_handle: &IndexingHandle,
    ) {
        let scoped_dataset_key = dataset.durable_key();
        let mut runtime = self
            .inner
            .runtime
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let finishing_execution_is_current =
            runtime.get(&scoped_dataset_key).is_some_and(|current| {
                current.execution_identity() == &indexing_handle.execution_identity
            });
        if finishing_execution_is_current {
            runtime.remove(&scoped_dataset_key);
        }
    }

    pub fn finish_indexing_failure(
        &self,
        dataset: &ScopedDatasetId,
        indexing_handle: &IndexingHandle,
        error: String,
    ) {
        let scoped_dataset_key = dataset.durable_key();
        let mut runtime = self
            .inner
            .runtime
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let failing_execution_is_current =
            runtime.get(&scoped_dataset_key).is_some_and(|current| {
                current.execution_identity() == &indexing_handle.execution_identity
            });
        if failing_execution_is_current {
            runtime.insert(
                scoped_dataset_key,
                DatasetRuntime::Failed {
                    execution_identity: indexing_handle.execution_identity.clone(),
                    error,
                },
            );
        }
    }

    /// Combines the in-memory runtime state, the control plane's latest ingest
    /// job, and the on-storage manifest. A live ingest job with no local
    /// runtime entry (a build owned by a remote worker process) still reports
    /// as Indexing, with its latest heartbeat progress snapshot.
    pub async fn derive_dataset_status(&self, dataset: &ScopedDatasetId) -> DerivedDatasetStatus {
        let local_runtime = self.runtime_of(dataset);
        let latest_ingest_job = match self.latest_ingest_job(dataset).await {
            Ok(latest_ingest_job) => latest_ingest_job,
            Err(control_plane_error) => {
                tracing::warn!(
                    dataset_id = dataset.dataset_id.as_str(),
                    error = %control_plane_error.body.message,
                    "cannot read the latest ingest job; deriving status from local runtime and storage"
                );
                return self
                    .derive_dataset_status_without_durable_job(dataset, local_runtime)
                    .await;
            }
        };
        if let Some(live_job) = latest_ingest_job
            .as_ref()
            .filter(|job| matches!(job.status(), JobStatus::Queued | JobStatus::Running))
        {
            if live_job.status() == JobStatus::Running
                && let Some(matching_local_runtime) = local_runtime
                    .filter(|runtime| runtime.execution_identity().corresponds_to(live_job))
            {
                return match matching_local_runtime {
                    DatasetRuntime::Indexing(indexing_handle) => DerivedDatasetStatus::Indexing {
                        snapshot: indexing_handle.latest_snapshot(),
                        servable_manifest: self.read_active_manifest(dataset).await,
                    },
                    DatasetRuntime::Failed { error, .. } => DerivedDatasetStatus::Failed { error },
                };
            }
            return DerivedDatasetStatus::Indexing {
                snapshot: parse_progress_snapshot(live_job.progress_or_result()),
                servable_manifest: self.read_active_manifest(dataset).await,
            };
        }

        let Some(latest_job) = latest_ingest_job else {
            return self
                .derive_dataset_status_without_durable_job(dataset, local_runtime)
                .await;
        };

        // Any terminal durable outcome outranks a leftover process-local
        // runtime entry. This is what lets another worker retry or complete a
        // job without a stale replica continuing to report its old failure.
        let latest_failed_ingest_error = match &latest_job.lifecycle {
            ProjectedJobLifecycle::Failed { error, .. } => Some(
                error
                    .clone()
                    .unwrap_or_else(|| "index build failed".to_owned()),
            ),
            ProjectedJobLifecycle::Queued
            | ProjectedJobLifecycle::Running { .. }
            | ProjectedJobLifecycle::Succeeded { .. }
            | ProjectedJobLifecycle::Cancelled { .. } => None,
        };
        match (
            self.read_active_manifest(dataset).await,
            latest_failed_ingest_error,
        ) {
            (Some(manifest), _) if manifest.is_complete() => {
                DerivedDatasetStatus::Indexed { manifest }
            }
            (_, Some(error)) => DerivedDatasetStatus::Failed { error },
            // An INCOMPLETE active manifest is a checkpoint of a build still in
            // flight (a retry-backoff gap or a remote worker between attempts) —
            // it must never present as Indexed, or the public picker offers a
            // partially built (possibly empty) dataset as browsable.
            (Some(manifest), None) => DerivedDatasetStatus::Indexing {
                snapshot: None,
                servable_manifest: Some(manifest),
            },
            (None, None) => DerivedDatasetStatus::Unindexed,
        }
    }

    async fn derive_dataset_status_without_durable_job(
        &self,
        dataset: &ScopedDatasetId,
        local_runtime: Option<DatasetRuntime>,
    ) -> DerivedDatasetStatus {
        match local_runtime {
            Some(DatasetRuntime::Indexing(indexing_handle)) => DerivedDatasetStatus::Indexing {
                snapshot: indexing_handle.latest_snapshot(),
                servable_manifest: self.read_active_manifest(dataset).await,
            },
            Some(DatasetRuntime::Failed { error, .. }) => DerivedDatasetStatus::Failed { error },
            None => match self.read_active_manifest(dataset).await {
                Some(manifest) if manifest.is_complete() => {
                    DerivedDatasetStatus::Indexed { manifest }
                }
                // A partial checkpoint without a readable job record still
                // means "a build is (or was) in flight" — never Indexed.
                Some(manifest) => DerivedDatasetStatus::Indexing {
                    snapshot: None,
                    servable_manifest: Some(manifest),
                },
                None => DerivedDatasetStatus::Unindexed,
            },
        }
    }

    /// Reads and parses the active complete or checkpoint manifest; `None` when
    /// absent or unparseable, tolerating a corrupt object with a warning.
    async fn read_active_manifest(&self, dataset: &ScopedDatasetId) -> Option<IndexManifest> {
        let storage =
            match pareto_index::resolve_active_build_storage(&self.index_storage(dataset)).await {
                Ok(storage) => storage,
                Err(resolve_error) => {
                    tracing::warn!(
                        dataset_id = dataset.dataset_id.as_str(),
                        error = %resolve_error,
                        "cannot resolve the active build; treating dataset as unindexed"
                    );
                    return None;
                }
            };
        let manifest_bytes = match storage.get_bytes(MANIFEST_FILE_NAME).await {
            Ok(Some(manifest_bytes)) => manifest_bytes,
            Ok(None) => return None,
            Err(read_error) => {
                tracing::warn!(
                    dataset_id = dataset.dataset_id.as_str(),
                    error = %read_error,
                    "cannot read manifest.json; treating dataset as unindexed"
                );
                return None;
            }
        };
        match serde_json::from_slice::<IndexManifest>(&manifest_bytes) {
            Ok(manifest) => Some(manifest),
            Err(parse_error) => {
                tracing::warn!(
                    dataset_id = dataset.dataset_id.as_str(),
                    error = %parse_error,
                    "unparseable manifest.json; treating dataset as unindexed"
                );
                None
            }
        }
    }

    pub async fn invalidate_index_cache(&self, dataset: &ScopedDatasetId) {
        self.inner
            .index_cache
            .write()
            .await
            .invalidate(&dataset.durable_key());
    }

    /// Resolves the active build and captures the object-store revision that
    /// selected it. The identity is absent before the first publication.
    async fn active_index_snapshot(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Result<ActiveIndexSnapshot, ApiError> {
        let index_root_storage = self.index_storage(dataset);
        let versioned_active_pointer = index_root_storage
            .get_versioned_json::<pareto_index::ActiveBuildPointer>(ACTIVE_POINTER_FILE_NAME)
            .await
            .map_err(|error| {
                ApiError::internal(format!(
                    "reading active index identity for {:?}: {error}",
                    dataset.dataset_id.as_str()
                ))
            })?;
        if let Some(versioned_active_pointer) = versioned_active_pointer {
            let active_build_storage =
                index_root_storage.child(&versioned_active_pointer.value.build_dir);
            let episode_metadata_revision = episode_metadata_revision(&active_build_storage)
                .await
                .map_err(|error| {
                    ApiError::internal(format!(
                        "reading episode metadata identity for {:?}: {error}",
                        dataset.dataset_id.as_str()
                    ))
                })?;
            return Ok(ActiveIndexSnapshot {
                storage: active_build_storage,
                cache_identity: Some(ActiveIndexCacheIdentity {
                    publication: versioned_active_pointer,
                    episode_metadata_revision,
                }),
            });
        }

        Ok(ActiveIndexSnapshot {
            storage: index_root_storage,
            cache_identity: None,
        })
    }

    /// Joins the current per-dataset cache operation or installs one that owns
    /// the complete freshness-check/open sequence. The cache lock protects
    /// only this state transition; storage reads happen inside the shared
    /// future after the lock has been released.
    async fn opened_dataset_cache_operation(
        &self,
        dataset: &ScopedDatasetId,
        indexing_in_progress: bool,
    ) -> (u64, u64, SharedOpenedDatasetCacheOperation) {
        let scoped_dataset_key = dataset.durable_key();
        let mut cache_state = self.inner.index_cache.write().await;
        if let Some(IndexCacheEntry::Opening(opening_entry)) =
            cache_state.entries.get(&scoped_dataset_key)
        {
            return (
                opening_entry.operation_id,
                opening_entry.invalidation_generation,
                opening_entry.operation.clone(),
            );
        }

        let fresh_cached_entry = match cache_state.entries.get(&scoped_dataset_key) {
            Some(IndexCacheEntry::Ready(cached_entry))
                if !indexing_in_progress
                    && complete_index_cache_entry_is_fresh(
                        cached_entry.active_index_identity_checked_at,
                        Instant::now(),
                    ) =>
            {
                Some(Arc::clone(cached_entry))
            }
            Some(IndexCacheEntry::Ready(_)) | None => None,
            Some(IndexCacheEntry::Opening(_)) => unreachable!(
                "the opening cache entry was returned before testing ready-cache freshness"
            ),
        };
        if let Some(fresh_cached_entry) = fresh_cached_entry {
            let operation_id = cache_state.allocate_operation_id();
            let invalidation_generation = cache_state.invalidation_generation(&scoped_dataset_key);
            let operation = futures::future::ready(Ok(OpenedDatasetCacheOperationOutcome {
                opened_dataset: Arc::clone(&fresh_cached_entry.opened_dataset),
                ready_cache_entry: Some(fresh_cached_entry),
            }))
            .boxed()
            .shared();
            return (operation_id, invalidation_generation, operation);
        }

        let cached_entry = match cache_state.entries.remove(&scoped_dataset_key) {
            Some(IndexCacheEntry::Ready(cached_entry)) => Some(cached_entry),
            Some(IndexCacheEntry::Opening(_)) => {
                unreachable!("the opening cache entry was returned above")
            }
            None => None,
        };
        let operation_id = cache_state.allocate_operation_id();
        let invalidation_generation = cache_state.invalidation_generation(&scoped_dataset_key);
        let state = self.clone();
        let owned_dataset = dataset.clone();
        let operation = async move {
            state
                .resolve_opened_dataset_cache_operation(
                    &owned_dataset,
                    indexing_in_progress,
                    cached_entry,
                )
                .await
        }
        .boxed()
        .shared();
        cache_state.entries.insert(
            scoped_dataset_key,
            IndexCacheEntry::Opening(OpeningIndexCacheEntry {
                operation_id,
                invalidation_generation,
                operation: operation.clone(),
            }),
        );
        (operation_id, invalidation_generation, operation)
    }

    async fn resolve_opened_dataset_cache_operation(
        &self,
        dataset: &ScopedDatasetId,
        indexing_in_progress: bool,
        cached_entry: Option<Arc<CachedOpenedDataset>>,
    ) -> Result<OpenedDatasetCacheOperationOutcome, ApiError> {
        let active_index_snapshot = self.active_index_snapshot(dataset).await?;
        if let Some(cached_entry) = cached_entry
            && let Some(current_identity) = active_index_snapshot.cache_identity.as_ref()
            && cached_entry
                .active_index_identity
                .represents_same_cached_view(current_identity)
        {
            return Ok(OpenedDatasetCacheOperationOutcome {
                opened_dataset: Arc::clone(&cached_entry.opened_dataset),
                ready_cache_entry: Some(Arc::new(CachedOpenedDataset {
                    opened_dataset: Arc::clone(&cached_entry.opened_dataset),
                    active_index_identity: current_identity.clone(),
                    active_index_identity_checked_at: Instant::now(),
                })),
            });
        }

        let ActiveIndexSnapshot {
            storage,
            cache_identity: observed_active_index_identity,
        } = active_index_snapshot;
        let index = match OpenedIndex::open(storage).await {
            Ok(index) => index,
            Err(open_error @ pareto_index::IndexError::NotAnIndex { .. }) => {
                let remotely_indexing = if indexing_in_progress {
                    false
                } else {
                    self.live_ingest_job(dataset).await?.is_some()
                };
                if indexing_in_progress || remotely_indexing {
                    return Err(ApiError::conflict(
                        "indexing_in_progress",
                        format!(
                            "dataset {:?} is currently being indexed; retry after its first checkpoint",
                            dataset.dataset_id.as_str()
                        ),
                    ));
                }
                return Err(ApiError::from_index_open_error(open_error));
            }
            Err(open_error) => return Err(ApiError::from_index_open_error(open_error)),
        };
        let dataset_root = index.manifest().dataset_root.clone();
        let task_facets = DatasetTaskFacets::from_index(&index);
        let opened_dataset = Arc::new(OpenedDataset {
            index,
            dataset_root,
            raw_dataset: tokio::sync::OnceCell::new(),
            episode_representativeness: tokio::sync::OnceCell::new(),
            episode_cluster_overview: tokio::sync::OnceCell::new(),
            task_facets,
        });

        // A PARTIAL index (a checkpoint-publishing build still running) is
        // served but never kept ready: a fresh open is what exposes appended
        // episodes on the next request.
        let ready_cache_entry = if opened_dataset.index.manifest().is_complete() {
            if let Some(observed_active_index_identity) = observed_active_index_identity {
                let current_identity = self.active_index_snapshot(dataset).await?.cache_identity;
                current_identity
                    .as_ref()
                    .is_some_and(|current_identity| {
                        observed_active_index_identity.represents_same_cached_view(current_identity)
                    })
                    .then(|| {
                        Arc::new(CachedOpenedDataset {
                            opened_dataset: Arc::clone(&opened_dataset),
                            active_index_identity: observed_active_index_identity,
                            active_index_identity_checked_at: Instant::now(),
                        })
                    })
            } else {
                None
            }
        } else {
            None
        };

        Ok(OpenedDatasetCacheOperationOutcome {
            opened_dataset,
            ready_cache_entry,
        })
    }

    async fn finish_opened_dataset_cache_operation(
        &self,
        dataset: &ScopedDatasetId,
        operation_id: u64,
        invalidation_generation: u64,
        operation_result: &Result<OpenedDatasetCacheOperationOutcome, ApiError>,
    ) {
        let scoped_dataset_key = dataset.durable_key();
        let mut cache_state = self.inner.index_cache.write().await;
        let operation_is_still_current = matches!(
            cache_state.entries.get(&scoped_dataset_key),
            Some(IndexCacheEntry::Opening(opening_entry))
                if opening_entry.operation_id == operation_id
        );
        if !operation_is_still_current {
            return;
        }

        let ready_cache_entry = operation_result
            .as_ref()
            .ok()
            .and_then(|outcome| outcome.ready_cache_entry.clone())
            .filter(|_| {
                cache_state.invalidation_generation(&scoped_dataset_key) == invalidation_generation
            });
        match ready_cache_entry {
            Some(ready_cache_entry) => {
                cache_state.entries.insert(
                    scoped_dataset_key.clone(),
                    IndexCacheEntry::Ready(ready_cache_entry),
                );
            }
            None => {
                cache_state.entries.remove(&scoped_dataset_key);
            }
        }
    }

    /// Returns the cached [`OpenedDataset`] for `dataset_id`, opening and
    /// caching the INDEX on first use. An indexing dataset is readable after
    /// its first checkpoint has published a partial manifest; before that it
    /// returns `indexing_in_progress`. Failed and unindexed datasets return
    /// 409.
    ///
    /// Only the index is opened here (from [`Storage`]); the raw dataset is
    /// opened lazily and tolerantly via [`OpenedDataset::raw_dataset`], so a
    /// stateless pod that hosts only the `gs://` index can still serve search,
    /// browse, and most analytics.
    ///
    /// # Errors
    ///
    /// Returns [`ApiError`] when the dataset is not servable or the index
    /// cannot be opened.
    pub async fn opened_dataset(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Result<Arc<OpenedDataset>, ApiError> {
        let indexing_in_progress = match self.derive_dataset_status(dataset).await {
            DerivedDatasetStatus::Indexing { .. } => true,
            DerivedDatasetStatus::Failed { error } => {
                return Err(ApiError::conflict(
                    "index_failed",
                    format!(
                        "the last indexing run for dataset {:?} failed: {error}",
                        dataset.dataset_id.as_str()
                    ),
                ));
            }
            DerivedDatasetStatus::Indexed { .. } | DerivedDatasetStatus::Unindexed => false,
        };

        let (operation_id, invalidation_generation, operation) = self
            .opened_dataset_cache_operation(dataset, indexing_in_progress)
            .await;
        let operation_result = operation.await;
        self.finish_opened_dataset_cache_operation(
            dataset,
            operation_id,
            invalidation_generation,
            &operation_result,
        )
        .await;
        operation_result.map(|outcome| outcome.opened_dataset)
    }

    /// Opens a dataset for an all-dataset read, representing expected
    /// not-yet-servable catalog states on the success side while preserving
    /// genuine failures on the error channel.
    ///
    /// # Errors
    ///
    /// Returns an internal [`ApiError`] when storage, index parsing, or the
    /// control plane fails.
    pub async fn opened_dataset_if_available(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Result<OptionalDatasetOpenOutcome, ApiError> {
        match self.opened_dataset(dataset).await {
            Ok(opened_dataset) => Ok(OptionalDatasetOpenOutcome::Available(opened_dataset)),
            Err(error) if error.status == axum::http::StatusCode::CONFLICT => {
                Ok(OptionalDatasetOpenOutcome::Unavailable)
            }
            Err(error) => Err(error),
        }
    }

    /// The configured job control plane — production Temporal, in-memory in
    /// tests. The executor's fan-out and the HTTP layer both go through the
    /// [`AppState`] wrappers below; this accessor exists for wiring.
    pub fn job_control_plane(&self) -> Arc<dyn JobControlPlane> {
        Arc::clone(&self.inner.job_control_plane)
    }

    pub async fn acquire_backfill_execution_permit(&self) -> tokio::sync::OwnedSemaphorePermit {
        Arc::clone(&self.inner.backfill_execution_semaphore)
            .acquire_owned()
            .await
            .expect("the backfill execution semaphore is never closed")
    }

    #[cfg(test)]
    pub fn available_backfill_execution_permits(&self) -> usize {
        self.inner.backfill_execution_semaphore.available_permits()
    }

    /// Starts one durable job — a single atomic operation covering both
    /// acceptance and delivery (no create-then-dispatch edge to reconcile).
    ///
    /// # Errors
    ///
    /// Returns an internal [`ApiError`] when the control plane fails.
    pub async fn start_job(&self, submission: JobSubmission) -> Result<JobStartOutcome, ApiError> {
        self.inner
            .job_control_plane
            .start_job(submission)
            .await
            .map_err(control_plane_error)
    }

    /// The latest view of the job with `job_id`, or `None`.
    ///
    /// # Errors
    ///
    /// Returns an internal [`ApiError`] when the control plane fails.
    pub async fn job_view(
        &self,
        scope: &DataScope,
        job_id: &str,
    ) -> Result<Option<JobView>, ApiError> {
        let job_view = self
            .inner
            .job_control_plane
            .get_job(job_id)
            .await
            .map_err(control_plane_error)?;
        Ok(job_view.filter(|job| &job.dataset.scope == scope))
    }

    /// Job views matching `filter`, newest first (bounded by the control
    /// plane's retention window).
    ///
    /// # Errors
    ///
    /// Returns an internal [`ApiError`] when the control plane fails.
    pub async fn job_views(&self, filter: JobListFilter) -> Result<Vec<JobView>, ApiError> {
        self.inner
            .job_control_plane
            .list_jobs(filter)
            .await
            .map_err(control_plane_error)
    }

    /// The id of a live backfill that would put a second writer on the episode
    /// metadata rows `submission` intends to update, if one exists.
    ///
    /// Those rows are written whole, so two live writers on one row silently
    /// drop each other's entries — and the loser cannot detect it, because the
    /// clobbering write carries a row the clobberer read before the victim
    /// committed. Admission is therefore the only place the overlap can be
    /// stopped; see the writer concurrency contract on the preview backfill's
    /// `flush_pending_preview_records`.
    ///
    /// A live job with the SAME id is not contention: backfill ids are
    /// deterministic per (dataset, spec), so an identical resubmission adopts
    /// that execution instead of racing it — the dedupe the post-ingest
    /// fan-out relies on.
    ///
    /// # Errors
    ///
    /// Returns an internal [`ApiError`] when the control plane fails.
    pub async fn live_backfill_contending_for_episode_metadata(
        &self,
        dataset: &ScopedDatasetId,
        submission: &JobSubmission,
        operation: &pareto_index::BackfillSpec,
    ) -> Result<Option<JobId>, ApiError> {
        if !operation.writes_episode_metadata_rows() {
            return Ok(None);
        }
        let submission_job_id = pareto_jobs::workflow_id_for_submission(submission);
        let live_backfills = self
            .job_views(JobListFilter {
                dataset_selection: pareto_jobs::JobDatasetSelection::One(dataset.clone()),
                kind: Some(JobKind::Backfill),
                status: None,
            })
            .await?;
        Ok(live_backfills
            .into_iter()
            .filter(|job| matches!(job.status(), JobStatus::Queued | JobStatus::Running))
            .filter(|job| job.id != submission_job_id)
            .find(|job| {
                serde_json::from_value::<crate::backfill::BackfillJobSpec>(job.spec.clone())
                    .is_ok_and(|live_spec| {
                        operation.contends_for_episode_metadata_with(&live_spec.operation)
                    })
            })
            .map(|job| job.id))
    }

    /// Requests cancellation of a live job.
    ///
    /// # Errors
    ///
    /// Returns 404 for an unknown job id, or an internal [`ApiError`] when the
    /// control plane fails.
    pub async fn cancel_job(&self, scope: &DataScope, job_id: &str) -> Result<(), ApiError> {
        if self.job_view(scope, job_id).await?.is_none() {
            return Err(ApiError::not_found(
                "job_not_found",
                format!("no job with id {job_id:?}"),
            ));
        }
        match self.inner.job_control_plane.cancel_job(job_id).await {
            Ok(()) => Ok(()),
            Err(JobsError::JobNotFound(_)) => Err(ApiError::not_found(
                "job_not_found",
                format!("no job with id {job_id:?}"),
            )),
            Err(control_plane_failure) => Err(control_plane_error(control_plane_failure)),
        }
    }

    /// Newest ingest job view for `dataset_id` through a short-TTL cache. The
    /// deterministic singleton id (`ingest-{dataset}`) makes this ONE
    /// control-plane lookup; dataset browse/detail call it per dataset.
    ///
    /// # Errors
    ///
    /// Returns an internal [`ApiError`] when the control plane fails.
    pub async fn latest_ingest_job(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Result<Option<JobView>, ApiError> {
        let ingest_job_id = pareto_jobs::workflow_id_for_submission(&JobSubmission {
            dataset: dataset.clone(),
            kind: JobKind::Ingest,
            spec: serde_json::Value::Null,
            actor: String::new(),
        });
        let state = self.clone();
        let owned_scope = dataset.scope.clone();
        let scoped_dataset_key = dataset.durable_key();
        self.inner
            .ingest_status_cache
            .try_get_with_by_ref(&scoped_dataset_key, async move {
                state.job_view(&owned_scope, &ingest_job_id).await
            })
            .await
            .map_err(|error| (*error).clone())
    }

    /// Drops the cached latest-ingest lookup so the next status derivation
    /// observes a just-started or just-finished job immediately.
    pub async fn invalidate_cached_ingest_status(&self, dataset: &ScopedDatasetId) {
        self.inner
            .ingest_status_cache
            .invalidate(&dataset.durable_key())
            .await;
    }

    /// The live (queued or running) INGEST job of `dataset_id`, if any — how a
    /// serving process observes a build owned by another process (a remote
    /// worker), where the in-memory runtime map is empty.
    ///
    /// # Errors
    ///
    /// Returns an internal [`ApiError`] when the control plane fails.
    pub async fn live_ingest_job(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Result<Option<JobView>, ApiError> {
        Ok(self
            .latest_ingest_job(dataset)
            .await?
            .filter(|job| matches!(job.status(), JobStatus::Queued | JobStatus::Running)))
    }

    /// Returns the live [`IndexingHandle`] of `dataset_id`, creating and
    /// registering one when this exact durable attempt has no handle. Every
    /// worker calls this after claiming an ingest job so local SSE subscribers
    /// receive per-frame events without letting an older attempt impersonate
    /// a later retry.
    pub fn ensure_indexing_handle(
        &self,
        dataset: &ScopedDatasetId,
        execution_identity: IngestExecutionIdentity,
    ) -> IndexingHandle {
        let scoped_dataset_key = dataset.durable_key();
        let mut runtime = self
            .inner
            .runtime
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(DatasetRuntime::Indexing(existing_handle)) = runtime.get(&scoped_dataset_key)
            && existing_handle.execution_identity == execution_identity
        {
            return existing_handle.clone();
        }
        let indexing_handle = IndexingHandle::new(execution_identity);
        runtime.insert(
            scoped_dataset_key,
            DatasetRuntime::Indexing(indexing_handle.clone()),
        );
        indexing_handle
    }

    /// Returns the local runtime only when it belongs to this exact run and
    /// attempt. A runtime left by an older attempt or run is stale.
    pub fn runtime_for_ingest_job(&self, job: &JobView) -> Option<DatasetRuntime> {
        if job.kind != JobKind::Ingest {
            return None;
        }
        self.runtime_of(&job.dataset)
            .filter(|runtime| runtime.execution_identity().corresponds_to(job))
    }
}

/// Maps a control-plane backend failure ([`JobsError`]) onto the API error
/// channel. These are unrecoverable propagation, not caller-branching outcomes
/// (conflicts are the `AlreadyExists` start outcome, handled by callers).
fn control_plane_error(error: JobsError) -> ApiError {
    ApiError::internal(format!("control-plane backend error: {error}"))
}

fn scoped_dataset_id(
    scope: DataScope,
    dataset_id: impl Into<String>,
) -> Result<ScopedDatasetId, ApiError> {
    ScopedDatasetId::parse(scope, dataset_id).map_err(|error| {
        ApiError::internal(format!("catalog contains an invalid dataset id: {error}"))
    })
}

/// Parses the [`IndexProgress`] snapshot persisted on a job record; `None`
/// when no progress was reported yet or the snapshot has a foreign shape.
fn parse_progress_snapshot(progress: Option<&serde_json::Value>) -> Option<IndexProgress> {
    progress.and_then(|snapshot| serde_json::from_value(snapshot.clone()).ok())
}

#[cfg(test)]
mod tests {
    use arrow_schema::{DataType, Field, Schema};
    use axum::http::StatusCode;
    use pareto_embed::MockEmbedder;
    use tokio::sync::Barrier;

    use super::*;

    async fn test_state(data_dir: &Path) -> AppState {
        AppState::with_test_defaults(
            data_dir.to_str().expect("utf-8 data dir"),
            Arc::new(MockEmbedder::new()),
        )
        .await
        .expect("open app state")
    }

    fn public_dataset(dataset_id: &str) -> ScopedDatasetId {
        ScopedDatasetId::parse(DataScope::Public, dataset_id).expect("valid test dataset id")
    }

    #[tokio::test]
    async fn optional_dataset_open_skips_expected_absence_but_propagates_corruption() {
        let data_directory = tempfile::tempdir().expect("temporary data directory");
        let state = test_state(data_directory.path()).await;
        state
            .register_dataset_root(&DataScope::Public, Path::new("/datasets/unindexed"), None)
            .await
            .expect("register unindexed dataset");

        assert!(matches!(
            state
                .opened_dataset_if_available(&public_dataset("unindexed"))
                .await
                .expect("an absent index is an expected availability outcome"),
            OptionalDatasetOpenOutcome::Unavailable
        ));

        let corrupt_index_directory = data_directory.path().join("indexes/corrupt");
        std::fs::create_dir_all(&corrupt_index_directory).expect("create corrupt index directory");
        std::fs::write(
            corrupt_index_directory.join(MANIFEST_FILE_NAME),
            b"not valid JSON",
        )
        .expect("write corrupt manifest");
        state
            .register_dataset_root(&DataScope::Public, Path::new("/datasets/corrupt"), None)
            .await
            .expect("register corrupt dataset");

        let Err(corruption_error) = state
            .opened_dataset_if_available(&public_dataset("corrupt"))
            .await
        else {
            panic!("index corruption must not be converted into an unavailable outcome");
        };
        assert_eq!(corruption_error.status, StatusCode::INTERNAL_SERVER_ERROR);
    }

    /// Like [`test_state`], but keeps a handle onto the in-memory control
    /// plane so a test can fabricate durable job states through its
    /// `#[doc(hidden)]` mutators (no executor is bound; started jobs sit
    /// Queued).
    async fn test_state_with_control_plane(
        data_dir: &Path,
    ) -> (AppState, Arc<InMemoryJobControlPlane>) {
        let job_control_plane = InMemoryJobControlPlane::new();
        let state = AppState::with_control_plane(
            data_dir.to_str().expect("utf-8 data dir"),
            Arc::new(MockEmbedder::new()),
            WriteAccess::Open,
            Arc::new(InMemoryCatalog::new()),
            Arc::clone(&job_control_plane) as Arc<dyn JobControlPlane>,
        )
        .await
        .expect("open app state");
        (state, job_control_plane)
    }

    /// A fabricated ingest job view under the deterministic singleton id
    /// (`ingest-{dataset}`) — the only id [`AppState::latest_ingest_job`]
    /// describes.
    fn fabricated_ingest_job_view(
        dataset_id: &str,
        status: JobStatus,
        run_id: &str,
        attempts: u32,
    ) -> JobView {
        fabricated_ingest_job_view_for_dataset(public_dataset(dataset_id), status, run_id, attempts)
    }

    fn fabricated_ingest_job_view_for_dataset(
        dataset: ScopedDatasetId,
        status: JobStatus,
        run_id: &str,
        attempts: u32,
    ) -> JobView {
        let lifecycle = match status {
            JobStatus::Queued => ProjectedJobLifecycle::Queued,
            JobStatus::Running => ProjectedJobLifecycle::Running {
                attempts,
                progress: None,
                last_attempt_failure: None,
            },
            JobStatus::Succeeded => ProjectedJobLifecycle::Succeeded {
                attempts,
                result: None,
            },
            JobStatus::Failed => ProjectedJobLifecycle::Failed {
                attempts,
                error: None,
            },
            JobStatus::Cancelled => ProjectedJobLifecycle::Cancelled { attempts },
        };
        let job_id = format!("ingest-{}", dataset.durable_key());
        JobView {
            dataset,
            id: job_id,
            kind: JobKind::Ingest,
            spec: serde_json::json!({}),
            lifecycle,
            run_id: Some(run_id.to_owned()),
            build_dir: None,
            actor: "tester".to_owned(),
            created_at_unix_secs: 1,
            updated_at_unix_secs: 1,
        }
    }

    fn fabricated_previews_backfill_view(
        dataset: &ScopedDatasetId,
        job_id: &str,
        status: JobStatus,
        scope: pareto_index::EpisodeBackfillScope,
    ) -> JobView {
        let job_spec = crate::backfill::BackfillJobSpec {
            origin: crate::backfill::BackfillOrigin::Manual,
            dataset_root: "gs://raw/folding".to_owned(),
            target: crate::backfill::BackfillIndexTarget::PublishedBuild {
                build_dir: "builds/abc".to_owned(),
            },
            operation: pareto_index::BackfillSpec::Previews {
                scope,
                preview_heights: vec![480],
                preview_crf: 20,
            },
            run_label: None,
        };
        JobView {
            dataset: dataset.clone(),
            id: job_id.to_owned(),
            kind: JobKind::Backfill,
            spec: serde_json::to_value(&job_spec).expect("serialize backfill spec"),
            lifecycle: match status {
                JobStatus::Queued => ProjectedJobLifecycle::Queued,
                JobStatus::Running => ProjectedJobLifecycle::Running {
                    attempts: 1,
                    progress: None,
                    last_attempt_failure: None,
                },
                _ => ProjectedJobLifecycle::Succeeded {
                    attempts: 1,
                    result: None,
                },
            },
            run_id: Some("run-1".to_owned()),
            build_dir: None,
            actor: "tester".to_owned(),
            created_at_unix_secs: 1,
            updated_at_unix_secs: 1,
        }
    }

    fn previews_submission(
        dataset: &ScopedDatasetId,
        scope: pareto_index::EpisodeBackfillScope,
    ) -> (JobSubmission, pareto_index::BackfillSpec) {
        let operation = pareto_index::BackfillSpec::Previews {
            scope,
            preview_heights: vec![480],
            preview_crf: 20,
        };
        let job_spec = crate::backfill::BackfillJobSpec {
            origin: crate::backfill::BackfillOrigin::Manual,
            dataset_root: "gs://raw/folding".to_owned(),
            target: crate::backfill::BackfillIndexTarget::PublishedBuild {
                build_dir: "builds/abc".to_owned(),
            },
            operation: operation.clone(),
            run_label: None,
        };
        (
            job_spec
                .to_submission(dataset, "tester")
                .expect("serialize submission"),
            operation,
        )
    }

    /// Two live previews backfills over overlapping episodes would put two
    /// writers on one whole-row-written metadata row, silently dropping each
    /// other's renditions. Admission must reject the second — while leaving
    /// disjoint shards, terminal jobs, and identical (adopting) resubmissions
    /// alone.
    #[tokio::test]
    async fn admission_rejects_only_a_live_previews_backfill_that_overlaps() {
        use pareto_index::EpisodeBackfillScope;

        let data_directory = tempfile::tempdir().expect("temporary data directory");
        let (state, control_plane) = test_state_with_control_plane(data_directory.path()).await;
        let dataset = public_dataset("folding");

        let (submission, operation) = previews_submission(
            &dataset,
            EpisodeBackfillScope::EpisodeRange {
                start_episode_index: 0,
                end_episode_index: 99,
            },
        );
        let contending = async || {
            state
                .live_backfill_contending_for_episode_metadata(&dataset, &submission, &operation)
                .await
                .expect("control plane readable")
        };

        // Nothing live: admitted.
        assert_eq!(contending().await, None);

        // A live shard covering LATER episodes partitions the dataset with
        // this one — the fan-out grain must keep working.
        control_plane.upsert_view(fabricated_previews_backfill_view(
            &dataset,
            "backfill-folding-disjoint",
            JobStatus::Running,
            EpisodeBackfillScope::EpisodeRange {
                start_episode_index: 100,
                end_episode_index: 199,
            },
        ));
        assert_eq!(contending().await, None);

        // A terminal job over the very same episodes is not a live writer.
        control_plane.upsert_view(fabricated_previews_backfill_view(
            &dataset,
            "backfill-folding-finished",
            JobStatus::Succeeded,
            EpisodeBackfillScope::All,
        ));
        assert_eq!(contending().await, None);

        // The identical submission already live is ADOPTED by deterministic id,
        // not contention — the post-ingest fan-out re-proposes these.
        control_plane.upsert_view(fabricated_previews_backfill_view(
            &dataset,
            &pareto_jobs::workflow_id_for_submission(&submission),
            JobStatus::Running,
            EpisodeBackfillScope::EpisodeRange {
                start_episode_index: 0,
                end_episode_index: 99,
            },
        ));
        assert_eq!(contending().await, None);

        // A DIFFERENT live job whose episodes overlap is real contention.
        control_plane.upsert_view(fabricated_previews_backfill_view(
            &dataset,
            "backfill-folding-overlapping",
            JobStatus::Running,
            EpisodeBackfillScope::EpisodeRange {
                start_episode_index: 50,
                end_episode_index: 149,
            },
        ));
        assert_eq!(
            contending().await,
            Some("backfill-folding-overlapping".to_owned())
        );
    }

    #[tokio::test]
    async fn job_inspection_and_cancellation_hide_cross_scope_resources() {
        let data_directory = tempfile::tempdir().expect("temporary data directory");
        let (state, control_plane) = test_state_with_control_plane(data_directory.path()).await;
        let organization_scope = DataScope::Organization {
            organization_id: pareto_api_types::OrganizationId::parse("org_robotics")
                .expect("valid organization"),
        };
        let organization_dataset =
            ScopedDatasetId::parse(organization_scope.clone(), "folding").expect("valid dataset");
        let organization_job = fabricated_ingest_job_view_for_dataset(
            organization_dataset,
            JobStatus::Running,
            "run-1",
            1,
        );
        let organization_job_id = organization_job.id.clone();
        control_plane.upsert_view(organization_job);

        assert!(
            state
                .job_view(&DataScope::Public, &organization_job_id)
                .await
                .expect("public lookup")
                .is_none()
        );
        let cross_scope_cancellation = state
            .cancel_job(&DataScope::Public, &organization_job_id)
            .await
            .expect_err("cross-scope cancellation must look absent");
        assert_eq!(cross_scope_cancellation.status, StatusCode::NOT_FOUND);
        assert_eq!(
            control_plane
                .get_job(&organization_job_id)
                .await
                .expect("control-plane lookup")
                .expect("organization job")
                .status(),
            JobStatus::Running
        );

        assert!(
            state
                .job_view(&organization_scope, &organization_job_id)
                .await
                .expect("organization lookup")
                .is_some()
        );
        state
            .cancel_job(&organization_scope, &organization_job_id)
            .await
            .expect("same-scope cancellation");
        assert_eq!(
            control_plane
                .get_job(&organization_job_id)
                .await
                .expect("control-plane lookup")
                .expect("organization job")
                .status(),
            JobStatus::Cancelled
        );
    }

    fn checkpoint_manifest() -> IndexManifest {
        IndexManifest {
            version: pareto_index::SUPPORTED_MANIFEST_VERSION,
            dataset_root: PathBuf::from("/datasets/folding"),
            embedding_model_id: "mock/deterministic-v1".to_owned(),
            embedding_dimension: 32,
            sample_fps: 1.0,
            frame_max_dim: 512,
            preview_height: 480,
            cameras_indexed: vec!["observation.images.front".to_owned()],
            total_episodes: 27,
            total_frames_indexed: 540,
            created_at_unix_secs: 2,
            publication_state: pareto_index::IndexPublicationState::Checkpoint {
                target_total_episodes: 130,
            },
        }
    }

    async fn publish_test_manifest(
        index_root_storage: &Storage,
        build_dir: &str,
        manifest: &IndexManifest,
    ) {
        index_root_storage
            .child(build_dir)
            .put_json(MANIFEST_FILE_NAME, manifest)
            .await
            .expect("write test manifest");
        index_root_storage
            .put_json(
                ACTIVE_POINTER_FILE_NAME,
                &pareto_index::ActiveBuildPointer {
                    build_dir: build_dir.to_owned(),
                },
            )
            .await
            .expect("publish test build");
    }

    async fn fabricate_openable_index(
        index_storage: &Storage,
        local_index_path: &Path,
        created_at_unix_secs: u64,
    ) {
        fabricate_openable_index_with_metadata(
            index_storage,
            local_index_path,
            created_at_unix_secs,
            &pareto_index::IndexEpisodeMeta {
                fps: 30.0,
                episodes: Vec::new(),
            },
        )
        .await;
    }

    async fn fabricate_openable_index_with_metadata(
        index_storage: &Storage,
        local_index_path: &Path,
        created_at_unix_secs: u64,
        episode_metadata: &pareto_index::IndexEpisodeMeta,
    ) {
        std::fs::create_dir_all(local_index_path).expect("create local index directory");
        let mut manifest = checkpoint_manifest();
        manifest.publication_state = pareto_index::IndexPublicationState::Complete;
        manifest.created_at_unix_secs = created_at_unix_secs;
        index_storage
            .put_json(MANIFEST_FILE_NAME, &manifest)
            .await
            .expect("write complete manifest");
        let connection = lancedb::connect(local_index_path.to_str().expect("utf-8 index path"))
            .execute()
            .await
            .expect("connect to fabricated index");
        let metadata_batch = pareto_index::episode_metadata_record_batch(episode_metadata)
            .expect("encode episode metadata");
        connection
            .create_table(pareto_index::EPISODE_METADATA_TABLE, vec![metadata_batch])
            .execute()
            .await
            .expect("create episode metadata table");
        connection
            .create_empty_table(
                pareto_index::FRAMES_TABLE,
                Arc::new(Schema::new(vec![Field::new("id", DataType::Utf8, false)])),
            )
            .execute()
            .await
            .expect("create frames table");
    }

    async fn fabricate_and_publish_openable_index(
        index_root_storage: &Storage,
        local_index_root_path: &Path,
        created_at_unix_secs: u64,
    ) {
        let build_dir = format!("builds/test-{created_at_unix_secs}");
        fabricate_openable_index(
            &index_root_storage.child(&build_dir),
            &local_index_root_path.join(&build_dir),
            created_at_unix_secs,
        )
        .await;
        index_root_storage
            .put_json(
                ACTIVE_POINTER_FILE_NAME,
                &pareto_index::ActiveBuildPointer { build_dir },
            )
            .await
            .expect("publish fabricated index");
    }

    fn clustered_test_episode(episode_index: u32, task: &str) -> pareto_index::EpisodeMeta {
        pareto_index::EpisodeMeta {
            episode_index,
            tasks: vec![task.to_owned()],
            length_frames: 100,
            cameras: vec!["observation.images.front".to_owned()],
            depth_cameras: Vec::new(),
            preview_renditions: BTreeMap::new(),
            representative_preview_frames: Vec::new(),
        }
    }

    /// A complete HDBSCAN ordering sidecar from `(episode_index, order_index,
    /// cluster_id)` triples; `cluster_id` -1 is the noise bucket.
    fn hdbscan_ordering_sidecar(
        ranked_episodes: &[(u32, u32, i32)],
    ) -> pareto_index::OrderingSidecar {
        pareto_index::OrderingSidecar {
            method: OrderingMethod::HdbscanV1,
            k_neighbors: 32,
            episode_count: u32::try_from(ranked_episodes.len()).expect("test sidecar fits u32"),
            cluster_histogram: None,
            noise_fraction: None,
            episodes: ranked_episodes
                .iter()
                .map(
                    |(episode_index, order_index, cluster_id)| pareto_index::EpisodeOrder {
                        episode_index: i64::from(*episode_index),
                        order_index: *order_index,
                        mean_knn_distance: 0.1,
                        cluster_id: Some(*cluster_id),
                        dist_to_midpoint: Some(0.2),
                    },
                )
                .collect(),
        }
    }

    #[tokio::test]
    async fn unfiltered_cluster_overview_is_computed_once_and_shared_across_reads() {
        let data_dir = tempfile::tempdir().expect("temporary data directory");
        let state = test_state(data_dir.path()).await;
        let build_dir = "builds/test-9";
        let index_storage = state.index_storage(&public_dataset("clustered"));
        fabricate_openable_index_with_metadata(
            &index_storage.child(build_dir),
            &data_dir
                .path()
                .join(INDEXES_DIR_NAME)
                .join("clustered")
                .join(build_dir),
            9,
            &pareto_index::IndexEpisodeMeta {
                fps: 30.0,
                episodes: vec![
                    clustered_test_episode(0, "fold shirt"),
                    clustered_test_episode(1, "fold shirt"),
                    clustered_test_episode(2, "stack cups"),
                ],
            },
        )
        .await;
        index_storage
            .child(build_dir)
            .put_json(
                pareto_index::EPISODE_ORDERING_FILE_NAME,
                &hdbscan_ordering_sidecar(&[(0, 0, 0), (1, 2, 0), (2, 1, -1)]),
            )
            .await
            .expect("write ordering sidecar");
        index_storage
            .put_json(
                ACTIVE_POINTER_FILE_NAME,
                &pareto_index::ActiveBuildPointer {
                    build_dir: build_dir.to_owned(),
                },
            )
            .await
            .expect("publish fabricated index");

        let opened_dataset = state
            .opened_dataset(&public_dataset("clustered"))
            .await
            .expect("open fabricated index");
        let first_overview = opened_dataset
            .episode_cluster_overview("clustered")
            .await
            .expect("read cluster overview")
            .expect("an HDBSCAN sidecar yields an overview");
        let second_overview = opened_dataset
            .episode_cluster_overview("clustered")
            .await
            .expect("read cluster overview")
            .expect("an HDBSCAN sidecar yields an overview");

        assert!(
            Arc::ptr_eq(&first_overview, &second_overview),
            "the second unfiltered read must reuse the cached overview"
        );
        assert_eq!(
            *first_overview,
            vec![
                EpisodeClusterGroup::Cluster {
                    dataset_id: "clustered".to_owned(),
                    cluster_id: 0,
                    episode_count: 2,
                    representative_episode_index: 0,
                    task: Some("fold shirt".to_owned()),
                },
                EpisodeClusterGroup::Noise {
                    dataset_id: "clustered".to_owned(),
                    episode_count: 1,
                    representative_episode_index: 2,
                },
            ]
        );
    }

    #[tokio::test]
    async fn a_dataset_without_an_ordering_sidecar_has_no_cluster_overview() {
        let data_dir = tempfile::tempdir().expect("temporary data directory");
        let state = test_state(data_dir.path()).await;
        fabricate_and_publish_openable_index(
            &state.index_storage(&public_dataset("plain")),
            &data_dir.path().join(INDEXES_DIR_NAME).join("plain"),
            5,
        )
        .await;

        let opened_dataset = state
            .opened_dataset(&public_dataset("plain"))
            .await
            .expect("open fabricated index");
        assert!(
            opened_dataset
                .episode_cluster_overview("plain")
                .await
                .expect("read cluster overview")
                .is_none()
        );
    }

    /// Advances a ready entry beyond the bounded revalidation window without
    /// making this deterministic cache-behavior test wait on wall-clock time.
    async fn expire_complete_index_cache_entry(state: &AppState, dataset_id: &str) {
        let mut cache_state = state.inner.index_cache.write().await;
        let Some(IndexCacheEntry::Ready(cached_entry)) = cache_state.entries.remove(dataset_id)
        else {
            panic!("expected a ready cache entry for {dataset_id:?}");
        };
        let expired_at = Instant::now()
            .checked_sub(COMPLETE_INDEX_CACHE_FRESHNESS_TTL + Duration::from_millis(1))
            .expect("test cache expiry is representable");
        cache_state.entries.insert(
            dataset_id.to_owned(),
            IndexCacheEntry::Ready(Arc::new(CachedOpenedDataset {
                opened_dataset: cached_entry.opened_dataset.clone(),
                active_index_identity: cached_entry.active_index_identity.clone(),
                active_index_identity_checked_at: expired_at,
            })),
        );
    }

    /// Note: `test_state` binds no executor, so the first admission's job
    /// sits Queued — the live singleton state the control plane must refuse
    /// to double-book.
    #[tokio::test]
    async fn admitting_a_second_live_ingest_is_a_conflict() {
        let data_dir = tempfile::tempdir().unwrap();
        let state = test_state(data_dir.path()).await;
        state
            .admit_ingest_job(
                public_dataset("my-set"),
                false,
                serde_json::json!({}),
                "tester".to_owned(),
            )
            .await
            .expect("first admission");
        let second_attempt = state
            .admit_ingest_job(
                public_dataset("my-set"),
                false,
                serde_json::json!({}),
                "tester".to_owned(),
            )
            .await
            .unwrap_err();
        assert_eq!(second_attempt.status, StatusCode::CONFLICT);
        assert_eq!(second_attempt.body.code, "already_indexing");
    }

    /// Admission is purely control-plane: a live `ingest-{dataset}` job
    /// started by ANOTHER process (fabricated here, so this process never
    /// admitted it) still blocks a new admission.
    #[tokio::test]
    async fn a_live_ingest_job_started_elsewhere_blocks_admission() {
        let data_dir = tempfile::tempdir().unwrap();
        let (state, control_plane) = test_state_with_control_plane(data_dir.path()).await;
        control_plane.upsert_view(fabricated_ingest_job_view(
            "my-set",
            JobStatus::Running,
            "run-1",
            1,
        ));
        let refused = state
            .admit_ingest_job(
                public_dataset("my-set"),
                false,
                serde_json::json!({}),
                "tester".to_owned(),
            )
            .await
            .unwrap_err();
        assert_eq!(refused.status, StatusCode::CONFLICT);
        assert_eq!(refused.body.code, "already_indexing");
    }

    #[tokio::test]
    async fn deleting_a_dataset_removes_only_its_registration() {
        let data_dir = tempfile::tempdir().unwrap();
        let state = test_state(data_dir.path()).await;
        state
            .register_dataset_root(&DataScope::Public, Path::new("/data/alpha"), None)
            .await
            .expect("register alpha");
        state
            .register_dataset_root(&DataScope::Public, Path::new("/data/beta"), None)
            .await
            .expect("register beta");

        let deleted_record = state
            .delete_dataset(&public_dataset("alpha"))
            .await
            .expect("delete alpha");
        assert_eq!(deleted_record.id, "alpha");

        let remaining_ids: Vec<String> = state
            .dataset_records(&DataScope::Public)
            .await
            .expect("list datasets")
            .into_iter()
            .map(|record| record.id)
            .collect();
        assert_eq!(remaining_ids, vec!["beta".to_owned()]);

        let repeat_delete = state
            .delete_dataset(&public_dataset("alpha"))
            .await
            .unwrap_err();
        assert_eq!(repeat_delete.status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn deleting_a_dataset_with_a_live_ingest_is_a_conflict() {
        let data_dir = tempfile::tempdir().unwrap();
        let (state, control_plane) = test_state_with_control_plane(data_dir.path()).await;
        state
            .register_dataset_root(&DataScope::Public, Path::new("/data/my-set"), None)
            .await
            .expect("register my-set");
        control_plane.upsert_view(fabricated_ingest_job_view(
            "my-set",
            JobStatus::Running,
            "run-1",
            1,
        ));

        let refused = state
            .delete_dataset(&public_dataset("my-set"))
            .await
            .unwrap_err();
        assert_eq!(refused.status, StatusCode::CONFLICT);
        assert_eq!(refused.body.code, "dataset_ingest_live");

        control_plane.upsert_view(fabricated_ingest_job_view(
            "my-set",
            JobStatus::Succeeded,
            "run-1",
            1,
        ));
        state
            .invalidate_cached_ingest_status(&public_dataset("my-set"))
            .await;
        let deleted_record = state
            .delete_dataset(&public_dataset("my-set"))
            .await
            .expect("delete after the ingest finished");
        assert_eq!(deleted_record.id, "my-set");
    }

    #[tokio::test]
    async fn admission_over_a_complete_index_requires_overwrite() {
        let data_dir = tempfile::tempdir().unwrap();
        let state = test_state(data_dir.path()).await;
        publish_test_manifest(
            &state.index_storage(&public_dataset("my-set")),
            "builds/complete",
            &checkpoint_manifest(),
        )
        .await;

        let refused = state
            .admit_ingest_job(
                public_dataset("my-set"),
                false,
                serde_json::json!({}),
                "tester".to_owned(),
            )
            .await
            .unwrap_err();
        assert_eq!(refused.status, StatusCode::CONFLICT);
        assert_eq!(refused.body.code, "already_indexed");

        assert!(
            state
                .admit_ingest_job(
                    public_dataset("my-set"),
                    true,
                    serde_json::json!({}),
                    "tester".to_owned(),
                )
                .await
                .is_ok()
        );
    }

    #[tokio::test]
    async fn finished_indexing_clears_the_runtime_entry() {
        let data_dir = tempfile::tempdir().unwrap();
        let state = test_state(data_dir.path()).await;
        let indexing_handle = state.ensure_indexing_handle(
            &public_dataset("my-set"),
            IngestExecutionIdentity::for_test_first_attempt("run-1"),
        );
        assert!(state.runtime_of(&public_dataset("my-set")).is_some());
        state.finish_indexing_success(&public_dataset("my-set"), &indexing_handle);
        assert!(state.runtime_of(&public_dataset("my-set")).is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_registrations_both_remain_visible() {
        let data_dir = tempfile::tempdir().unwrap();
        let state = test_state(data_dir.path()).await;

        let alpha_state = state.clone();
        let beta_state = state.clone();
        let alpha = tokio::spawn(async move {
            alpha_state
                .register_dataset_root(&DataScope::Public, Path::new("/data/alpha"), None)
                .await
        });
        let beta = tokio::spawn(async move {
            beta_state
                .register_dataset_root(&DataScope::Public, Path::new("/data/beta"), None)
                .await
        });
        alpha.await.unwrap().expect("register alpha");
        beta.await.unwrap().expect("register beta");

        let registered_datasets = state
            .dataset_records(&DataScope::Public)
            .await
            .expect("list datasets");
        assert_eq!(
            registered_datasets.len(),
            2,
            "both concurrent registrations must remain in the catalog"
        );
        assert!(
            registered_datasets
                .iter()
                .any(|entry| entry.dataset_root == "/data/alpha")
        );
        assert!(
            registered_datasets
                .iter()
                .any(|entry| entry.dataset_root == "/data/beta")
        );
    }

    #[tokio::test]
    async fn re_registering_an_existing_root_preserves_dataset_tags() {
        let data_dir = tempfile::tempdir().unwrap();
        let state = test_state(data_dir.path()).await;
        let dataset_root = Path::new("/data/tagged");
        let dataset_id = state
            .register_dataset_root(&DataScope::Public, dataset_root, None)
            .await
            .expect("register dataset");
        state
            .replace_dataset_tags(
                &public_dataset(&dataset_id),
                [DatasetTag::parse("policy-checkpoint").expect("valid tag")]
                    .into_iter()
                    .collect(),
            )
            .await
            .expect("set tag");

        let repeated_dataset_id = state
            .register_dataset_root(&DataScope::Public, dataset_root, None)
            .await
            .expect("repeat registration");
        let record = state
            .require_dataset(&public_dataset(&repeated_dataset_id))
            .await
            .expect("dataset remains registered");
        assert_eq!(repeated_dataset_id, dataset_id);
        assert!(
            record
                .tags
                .contains(&DatasetTag::parse("policy-checkpoint").expect("valid tag"))
        );
        let catalog_record = state
            .dataset_record(&public_dataset(&dataset_id))
            .await
            .expect("catalog readable")
            .expect("registered dataset");
        assert_eq!(catalog_record.tags, record.tags);
    }

    #[tokio::test]
    async fn a_live_ingest_job_reports_the_dataset_as_indexing() {
        let data_dir = tempfile::tempdir().unwrap();
        let (state, control_plane) = test_state_with_control_plane(data_dir.path()).await;
        let ingest_job_id = "ingest-my-set";

        // No runtime entry and no job: unindexed.
        assert!(matches!(
            state.derive_dataset_status(&public_dataset("my-set")).await,
            DerivedDatasetStatus::Unindexed
        ));

        // A queued ingest job owned by (say) a remote worker process — no
        // in-memory runtime entry — must surface as Indexing.
        control_plane.upsert_view(fabricated_ingest_job_view(
            "my-set",
            JobStatus::Queued,
            "run-1",
            0,
        ));
        state
            .invalidate_cached_ingest_status(&public_dataset("my-set"))
            .await;
        assert!(matches!(
            state.derive_dataset_status(&public_dataset("my-set")).await,
            DerivedDatasetStatus::Indexing {
                snapshot: None,
                servable_manifest: None,
            }
        ));

        // Progress recorded on the durable view becomes the status snapshot.
        control_plane.set_running(ingest_job_id, 1);
        control_plane.record_progress(
            ingest_job_id,
            serde_json::json!({ "type": "episode_started", "episode_index": 3 }),
        );
        state
            .invalidate_cached_ingest_status(&public_dataset("my-set"))
            .await;
        assert!(matches!(
            state.derive_dataset_status(&public_dataset("my-set")).await,
            DerivedDatasetStatus::Indexing {
                snapshot: Some(IndexProgress::EpisodeStarted { episode_index: 3 }),
                servable_manifest: None,
            }
        ));

        // A failed first ingest remains durably visible even though the remote
        // worker's private runtime map is not shared with this process.
        control_plane.fail(ingest_job_id, "boom");
        state
            .invalidate_cached_ingest_status(&public_dataset("my-set"))
            .await;
        assert!(matches!(
            state.derive_dataset_status(&public_dataset("my-set")).await,
            DerivedDatasetStatus::Failed { error } if error == "boom"
        ));

        // A failed rebuild does not hide the complete predecessor it left
        // serving; its error remains available from the job endpoint.
        let mut complete_manifest = checkpoint_manifest();
        complete_manifest.publication_state = pareto_index::IndexPublicationState::Complete;
        publish_test_manifest(
            &state.index_storage(&public_dataset("my-set")),
            "builds/complete-predecessor",
            &complete_manifest,
        )
        .await;
        state
            .invalidate_cached_ingest_status(&public_dataset("my-set"))
            .await;
        assert!(matches!(
            state.derive_dataset_status(&public_dataset("my-set")).await,
            DerivedDatasetStatus::Indexed { manifest } if manifest.is_complete()
        ));
    }

    #[tokio::test]
    async fn a_later_durable_attempt_overrides_a_stale_local_failure() {
        let data_dir = tempfile::tempdir().expect("temporary data directory");
        let (state, control_plane) = test_state_with_control_plane(data_dir.path()).await;
        let ingest_job_id = "ingest-my-set";

        // First delivery of run-1 runs in THIS process and fails locally; the
        // durable view stays Running (the control plane will redeliver).
        control_plane.upsert_view(fabricated_ingest_job_view(
            "my-set",
            JobStatus::Running,
            "run-1",
            1,
        ));
        let first_attempt_handle = state.ensure_indexing_handle(
            &public_dataset("my-set"),
            IngestExecutionIdentity::for_test_first_attempt("run-1"),
        );
        state.finish_indexing_failure(
            &public_dataset("my-set"),
            &first_attempt_handle,
            "first worker lost its database connection".to_owned(),
        );
        state
            .invalidate_cached_ingest_status(&public_dataset("my-set"))
            .await;

        assert!(matches!(
            state.derive_dataset_status(&public_dataset("my-set")).await,
            DerivedDatasetStatus::Failed { error }
                if error == "first worker lost its database connection"
        ));

        // Another worker receives the run's second attempt. Its incremented
        // attempt number is newer than this process's failed runtime identity.
        control_plane.set_running(ingest_job_id, 2);
        control_plane.record_progress(
            ingest_job_id,
            serde_json::json!({ "type": "episode_started", "episode_index": 8 }),
        );
        state
            .invalidate_cached_ingest_status(&public_dataset("my-set"))
            .await;
        assert!(matches!(
            state.derive_dataset_status(&public_dataset("my-set")).await,
            DerivedDatasetStatus::Indexing {
                snapshot: Some(IndexProgress::EpisodeStarted { episode_index: 8 }),
                ..
            }
        ));

        let local_index_path = data_dir.path().join(INDEXES_DIR_NAME).join("my-set");
        fabricate_and_publish_openable_index(
            &state.index_storage(&public_dataset("my-set")),
            &local_index_path,
            7,
        )
        .await;
        control_plane.complete(
            ingest_job_id,
            serde_json::json!({ "type": "finished", "frames_indexed": 540 }),
        );
        state
            .invalidate_cached_ingest_status(&public_dataset("my-set"))
            .await;

        assert!(matches!(
            state.runtime_of(&public_dataset("my-set")),
            Some(DatasetRuntime::Failed { .. })
        ));
        assert!(matches!(
            state.derive_dataset_status(&public_dataset("my-set")).await,
            DerivedDatasetStatus::Indexed { manifest } if manifest.is_complete()
        ));
        state
            .opened_dataset(&public_dataset("my-set"))
            .await
            .expect("durably completed retry must be openable despite stale local failure");
    }

    #[tokio::test]
    async fn a_fresh_run_overrides_a_stale_local_failure_from_the_previous_run() {
        let data_dir = tempfile::tempdir().expect("temporary data directory");
        let (state, control_plane) = test_state_with_control_plane(data_dir.path()).await;
        let ingest_job_id = "ingest-my-set";

        control_plane.upsert_view(fabricated_ingest_job_view(
            "my-set",
            JobStatus::Running,
            "run-1",
            1,
        ));
        let first_run_handle = state.ensure_indexing_handle(
            &public_dataset("my-set"),
            IngestExecutionIdentity::for_test_first_attempt("run-1"),
        );
        state.finish_indexing_failure(
            &public_dataset("my-set"),
            &first_run_handle,
            "run-1 failed".to_owned(),
        );
        control_plane.fail(ingest_job_id, "run-1 failed");
        state
            .invalidate_cached_ingest_status(&public_dataset("my-set"))
            .await;
        assert!(matches!(
            state.derive_dataset_status(&public_dataset("my-set")).await,
            DerivedDatasetStatus::Failed { error } if error == "run-1 failed"
        ));

        // Resubmitting the terminal singleton id starts a FRESH run; the
        // stale local failure is scoped to run-1 and must not mask it.
        control_plane.upsert_view(fabricated_ingest_job_view(
            "my-set",
            JobStatus::Running,
            "run-2",
            1,
        ));
        state
            .invalidate_cached_ingest_status(&public_dataset("my-set"))
            .await;
        assert!(matches!(
            state.derive_dataset_status(&public_dataset("my-set")).await,
            DerivedDatasetStatus::Indexing { .. }
        ));
    }

    #[tokio::test]
    async fn a_live_remote_ingest_exposes_its_browsable_checkpoint_manifest() {
        let data_dir = tempfile::tempdir().unwrap();
        let (state, control_plane) = test_state_with_control_plane(data_dir.path()).await;
        control_plane.upsert_view(fabricated_ingest_job_view(
            "folding",
            JobStatus::Queued,
            "run-1",
            0,
        ));
        state
            .invalidate_cached_ingest_status(&public_dataset("folding"))
            .await;

        let Err(before_checkpoint_error) = state.opened_dataset(&public_dataset("folding")).await
        else {
            panic!("an empty build must not open before its first checkpoint");
        };
        assert_eq!(
            before_checkpoint_error.body.code, "indexing_in_progress",
            "a remote live job should get the same pre-checkpoint outcome as a local build"
        );

        publish_test_manifest(
            &state.index_storage(&public_dataset("folding")),
            "builds/checkpoint",
            &checkpoint_manifest(),
        )
        .await;
        let derived_status = state
            .derive_dataset_status(&public_dataset("folding"))
            .await;
        let DerivedDatasetStatus::Indexing {
            servable_manifest: Some(manifest),
            ..
        } = derived_status
        else {
            panic!("a live job with a checkpoint should remain indexing and expose its manifest");
        };
        assert_eq!(manifest.total_episodes, 27);
        assert_eq!(manifest.target_total_episodes(), Some(130));
        assert!(!manifest.is_complete());
    }

    #[tokio::test]
    async fn derive_status_prefers_runtime_over_disk() {
        let data_dir = tempfile::tempdir().unwrap();
        let state = test_state(data_dir.path()).await;
        assert!(matches!(
            state.derive_dataset_status(&public_dataset("my-set")).await,
            DerivedDatasetStatus::Unindexed
        ));
        let handle = state.ensure_indexing_handle(
            &public_dataset("my-set"),
            IngestExecutionIdentity::for_test_first_attempt("run-1"),
        );
        handle.record_progress(IndexProgress::Started {
            total_episodes: 1,
            cameras: vec![],
        });
        assert!(matches!(
            state.derive_dataset_status(&public_dataset("my-set")).await,
            DerivedDatasetStatus::Indexing {
                snapshot: Some(_),
                servable_manifest: None,
            }
        ));
        state.finish_indexing_failure(&public_dataset("my-set"), &handle, "boom".to_owned());
        assert!(matches!(
            state.derive_dataset_status(&public_dataset("my-set")).await,
            DerivedDatasetStatus::Failed { .. }
        ));
    }

    #[tokio::test]
    async fn concurrent_opens_share_one_opened_dataset_instance() {
        const CONCURRENT_CALL_COUNT: usize = 32;

        let data_dir = tempfile::tempdir().expect("data directory");
        let state = test_state(data_dir.path()).await;
        let local_index_path = data_dir.path().join(INDEXES_DIR_NAME).join("folding");
        fabricate_and_publish_openable_index(
            &state.index_storage(&public_dataset("folding")),
            &local_index_path,
            10,
        )
        .await;

        let start_barrier = Arc::new(Barrier::new(CONCURRENT_CALL_COUNT));
        let opening_tasks = (0..CONCURRENT_CALL_COUNT).map(|_| {
            let state = state.clone();
            let start_barrier = Arc::clone(&start_barrier);
            tokio::spawn(async move {
                start_barrier.wait().await;
                state
                    .opened_dataset(&public_dataset("folding"))
                    .await
                    .expect("open fabricated dataset")
            })
        });
        let opened_datasets = futures::future::join_all(opening_tasks)
            .await
            .into_iter()
            .map(|task_result| task_result.expect("opening task completes"))
            .collect::<Vec<_>>();

        let first_opened_dataset = opened_datasets.first().expect("at least one result");
        assert!(
            opened_datasets
                .iter()
                .all(|opened_dataset| Arc::ptr_eq(first_opened_dataset, opened_dataset)),
            "concurrent callers should receive the same opened index instance"
        );
        assert!(
            state
                .cached_index_storage_for_asset_version(&public_dataset("folding"), Some(10))
                .await
                .is_some(),
            "a matching versioned asset should reuse the opened build storage"
        );
        assert!(
            state
                .cached_index_storage_for_asset_version(&public_dataset("folding"), Some(11))
                .await
                .is_none(),
            "a mismatched asset version must resolve the active pointer afresh"
        );
    }

    #[tokio::test]
    async fn local_invalidation_replaces_a_cached_open_immediately() {
        let data_dir = tempfile::tempdir().expect("data directory");
        let state = test_state(data_dir.path()).await;
        let index_root_storage = state.index_storage(&public_dataset("folding"));

        let first_build_dir = "builds/first";
        fabricate_openable_index(
            &index_root_storage.child(first_build_dir),
            &data_dir
                .path()
                .join(INDEXES_DIR_NAME)
                .join("folding")
                .join(first_build_dir),
            10,
        )
        .await;
        index_root_storage
            .put_json(
                ACTIVE_POINTER_FILE_NAME,
                &pareto_index::ActiveBuildPointer {
                    build_dir: first_build_dir.to_owned(),
                },
            )
            .await
            .expect("publish first build");
        let first_opened_dataset = state
            .opened_dataset(&public_dataset("folding"))
            .await
            .expect("open first build");

        let replacement_build_dir = "builds/replacement";
        fabricate_openable_index(
            &index_root_storage.child(replacement_build_dir),
            &data_dir
                .path()
                .join(INDEXES_DIR_NAME)
                .join("folding")
                .join(replacement_build_dir),
            20,
        )
        .await;
        index_root_storage
            .put_json(
                ACTIVE_POINTER_FILE_NAME,
                &pareto_index::ActiveBuildPointer {
                    build_dir: replacement_build_dir.to_owned(),
                },
            )
            .await
            .expect("publish replacement build");
        state
            .invalidate_index_cache(&public_dataset("folding"))
            .await;
        let replacement_opened_dataset = state
            .opened_dataset(&public_dataset("folding"))
            .await
            .expect("open replacement build");

        assert_eq!(
            first_opened_dataset.index.manifest().created_at_unix_secs,
            10
        );
        assert_eq!(
            replacement_opened_dataset
                .index
                .manifest()
                .created_at_unix_secs,
            20
        );
        assert!(!Arc::ptr_eq(
            &first_opened_dataset,
            &replacement_opened_dataset
        ));
    }

    #[tokio::test]
    async fn remote_publication_is_adopted_after_the_bounded_cache_window() {
        let data_dir = tempfile::tempdir().expect("data directory");
        let state = test_state(data_dir.path()).await;
        let index_root_storage = state.index_storage(&public_dataset("folding"));

        let first_build_dir = "builds/first";
        fabricate_openable_index(
            &index_root_storage.child(first_build_dir),
            &data_dir
                .path()
                .join(INDEXES_DIR_NAME)
                .join("folding")
                .join(first_build_dir),
            10,
        )
        .await;
        index_root_storage
            .put_json(
                ACTIVE_POINTER_FILE_NAME,
                &pareto_index::ActiveBuildPointer {
                    build_dir: first_build_dir.to_owned(),
                },
            )
            .await
            .expect("publish first build");
        let first_opened_dataset = state
            .opened_dataset(&public_dataset("folding"))
            .await
            .expect("open first build");

        let replacement_build_dir = "builds/replacement";
        fabricate_openable_index(
            &index_root_storage.child(replacement_build_dir),
            &data_dir
                .path()
                .join(INDEXES_DIR_NAME)
                .join("folding")
                .join(replacement_build_dir),
            20,
        )
        .await;
        index_root_storage
            .put_json(
                ACTIVE_POINTER_FILE_NAME,
                &pareto_index::ActiveBuildPointer {
                    build_dir: replacement_build_dir.to_owned(),
                },
            )
            .await
            .expect("publish replacement build");

        let still_cached_opened_dataset = state
            .opened_dataset(&public_dataset("folding"))
            .await
            .expect("reuse the bounded-fresh cached build");
        assert!(Arc::ptr_eq(
            &first_opened_dataset,
            &still_cached_opened_dataset
        ));

        expire_complete_index_cache_entry(&state, "folding").await;
        let replacement_opened_dataset = state
            .opened_dataset(&public_dataset("folding"))
            .await
            .expect("adopt the remotely published build after cache expiry");
        assert_eq!(
            replacement_opened_dataset
                .index
                .manifest()
                .created_at_unix_secs,
            20
        );
        assert!(!Arc::ptr_eq(
            &first_opened_dataset,
            &replacement_opened_dataset
        ));
    }

    #[tokio::test]
    async fn cache_identity_changes_when_another_build_is_published() {
        let data_dir = tempfile::tempdir().expect("data directory");
        let state = test_state(data_dir.path()).await;
        let index_root_storage = state.index_storage(&public_dataset("folding"));
        index_root_storage
            .put_json(
                ACTIVE_POINTER_FILE_NAME,
                &pareto_index::ActiveBuildPointer {
                    build_dir: "builds/first".to_owned(),
                },
            )
            .await
            .expect("publish first build");
        let first_identity = state
            .active_index_snapshot(&public_dataset("folding"))
            .await
            .expect("read first identity")
            .cache_identity
            .expect("published identity");

        index_root_storage
            .put_json(
                ACTIVE_POINTER_FILE_NAME,
                &pareto_index::ActiveBuildPointer {
                    build_dir: "builds/replacement".to_owned(),
                },
            )
            .await
            .expect("publish replacement build");
        let replacement_identity = state
            .active_index_snapshot(&public_dataset("folding"))
            .await
            .expect("read replacement identity")
            .cache_identity
            .expect("replacement published identity");

        assert!(!first_identity.represents_same_cached_view(&replacement_identity));
    }

    #[tokio::test]
    async fn cache_identity_changes_when_deferred_preview_metadata_is_updated() {
        let data_dir = tempfile::tempdir().expect("data directory");
        let state = test_state(data_dir.path()).await;
        let index_root_storage = state.index_storage(&public_dataset("folding"));
        let build_dir = "builds/active";
        index_root_storage
            .put_json(
                ACTIVE_POINTER_FILE_NAME,
                &pareto_index::ActiveBuildPointer {
                    build_dir: build_dir.to_owned(),
                },
            )
            .await
            .expect("publish build");
        let active_build_storage = index_root_storage.child(build_dir);
        active_build_storage
            .put_bytes(
                pareto_index::EPISODE_METADATA_REVISION_FILE_NAME,
                b"native-only".to_vec(),
            )
            .await
            .expect("write native-only metadata");
        let native_only_identity = state
            .active_index_snapshot(&public_dataset("folding"))
            .await
            .expect("read native-only identity")
            .cache_identity
            .expect("published identity");

        active_build_storage
            .put_bytes(
                pareto_index::EPISODE_METADATA_REVISION_FILE_NAME,
                b"native-plus-downscaled".to_vec(),
            )
            .await
            .expect("write backfilled metadata");
        let backfilled_identity = state
            .active_index_snapshot(&public_dataset("folding"))
            .await
            .expect("read backfilled identity")
            .cache_identity
            .expect("backfilled identity");

        assert!(!native_only_identity.represents_same_cached_view(&backfilled_identity));
    }
}

use std::path::PathBuf;

/// Why a configured GPU decode sidecar call failed, decided at the decode
/// client boundary where the HTTP outcome is still typed. The job layer maps
/// [`Self::SidecarUnavailable`] to a redeliverable (transient) job failure and
/// [`Self::RequestRejected`] to a terminal one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuDecodeFailureKind {
    /// The sidecar could not be reached or answered like an unavailable
    /// service (transport error, failed health handshake, HTTP 408/429/5xx,
    /// opened availability circuit). A crashed sidecar restarts in seconds,
    /// so a redelivered build attempt is expected to outlive it.
    SidecarUnavailable,
    /// The sidecar deterministically rejected or mis-answered a well-formed
    /// request (other HTTP 4xx, request/response contract violations).
    /// Retrying replays the same bytes and fails the same way.
    RequestRejected,
}

/// Errors returned by the pareto indexing pipeline.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum IndexError {
    /// The index location already contains an index (a `manifest.json`).
    /// Set [`crate::IndexConfig::overwrite`] to rebuild.
    #[error(
        "index location {root} already contains an index (manifest.json); set overwrite to rebuild"
    )]
    AlreadyExists { root: String },

    /// Another builder changed `active.json` after this build started, so this
    /// stale build was not allowed to replace the newer active index.
    #[error("active index changed while publishing build {build_dir:?}")]
    PublicationConflict { build_dir: String },

    /// The location has no `manifest.json`, so it is not a complete index.
    /// A partial location left behind by an aborted build also reports this;
    /// such locations are invalid and safe to delete or overwrite.
    #[error("{root} is not a pareto index (missing manifest.json)")]
    NotAnIndex { root: String },

    /// A complete manifest was published without an artifact required by the
    /// current index format.
    #[error("complete index at {root} is missing required artifact {artifact}")]
    MissingRequiredArtifact { root: String, artifact: String },

    /// The manifest declares a version this build does not understand.
    #[error(
        "unsupported index manifest version {found}; this build supports only version {}",
        crate::manifest::SUPPORTED_MANIFEST_VERSION
    )]
    UnsupportedManifestVersion { found: u32 },

    /// A storage-backend operation failed (reading/writing manifest, assets,
    /// annotations, or lock markers).
    #[error("storage error: {0}")]
    Storage(#[from] pareto_storage::StorageError),

    /// A `LanceDB` operation failed.
    #[error("lancedb error: {0}")]
    Lance(#[from] lancedb::Error),

    /// Arrow data construction or conversion failed.
    #[error("arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),

    /// The embedding provider failed.
    #[error("embedding provider error: {0}")]
    Embed(#[from] pareto_embed::EmbedError),

    /// An ffmpeg-backed media operation failed.
    #[error("media error: {0}")]
    Media(#[from] pareto_media::MediaError),

    /// A configured GPU decode sidecar failed its health, transport, request,
    /// or response contract. The build always aborts (decode failures never
    /// silently degrade to CPU decoding); `kind` tells the job layer whether
    /// the aborted build should be redelivered or failed for good.
    #[error("GPU decode error: {detail}")]
    GpuDecode {
        detail: String,
        kind: GpuDecodeFailureKind,
    },

    /// Required episode clustering failed its configuration, transport, or
    /// response contract before the index could be published.
    #[error("episode clustering error: {detail}")]
    Clustering { detail: String },

    /// Reading the `LeRobot` dataset failed.
    #[error("lerobot error: {0}")]
    Lerobot(#[from] pareto_lerobot::LerobotError),

    /// A local filesystem operation failed. The index itself lives on
    /// [`pareto_storage::Storage`]; this covers the LOCAL temp files ffmpeg
    /// writes preview clips into before their bytes are put onto storage.
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// Serializing or deserializing JSON (the manifest) failed.
    #[error("JSON error in {context}: {source}")]
    Json {
        context: String,
        #[source]
        source: serde_json::Error,
    },

    /// The [`crate::IndexConfig`] was rejected before any work started.
    /// The merged frames table's row count does not equal the sum of the
    /// chunk completion markers — a partial merge or rows landed by a
    /// concurrent (zombie) finalize attempt. Transient: a retry re-runs the
    /// convergent merge (overwrite + re-append from the immutable chunk
    /// tables), which succeeds once no concurrent writer remains.
    #[error("merged frames table holds {actual} rows; chunk markers sum to {expected}")]
    MergedFrameCountMismatch {
        /// Row count the chunk markers sum to.
        expected: u64,
        /// Row count the merged table actually holds.
        actual: u64,
    },

    #[error("invalid index configuration: {detail}")]
    InvalidConfig { detail: String },

    /// A requested episode index does not exist in the dataset.
    #[error("episode {index} not found in the dataset")]
    EpisodeNotFound { index: u32 },

    /// A requested camera is not a video key of the dataset.
    #[error("camera {camera:?} is not a video key of the dataset")]
    UnknownCamera { camera: String },

    /// An episode's metadata is missing a segment for a selected camera.
    #[error("episode {episode_index} has no video segment for camera {camera:?}")]
    MissingCameraSegment { episode_index: u32, camera: String },

    /// A `spawn_blocking` worker panicked or was cancelled.
    #[error("background task failed: {detail}")]
    TaskJoin { detail: String },

    /// A bounded build step (an object-store/Lance commit, snapshot
    /// publication, or thumbnail upload) exceeded its configured deadline. The
    /// step is named so a wedged operation fails fast with a specific culprit
    /// and the activity retries from its checkpoint instead of stalling until
    /// the heartbeat timeout. Tune the deadline with `PARETO_INGEST_STEP_TIMEOUT_SECS`
    /// rather than treating a legitimately slow host as a bug.
    #[error("build step {step:?} for {context} exceeded its {timeout_secs}s deadline")]
    StepTimeout {
        step: &'static str,
        context: String,
        timeout_secs: u64,
    },

    /// An artifact backfill could not read its source state, generate
    /// the artifact, or publish the resulting metadata.
    #[error("artifact backfill failed: {detail}")]
    ArtifactBackfill { detail: String },

    /// The `episodes` table does not exist in a complete index.
    #[error("complete index at {root} has no episodes table; rebuild the index")]
    EpisodesNotMaterialized { root: String },

    /// An existing `episodes` table disagrees with a complete manifest. Serving
    /// paths report this without modifying the table; repair or rebuild must be
    /// an explicit operation so concurrent readers cannot destroy live data.
    #[error(
        "episodes table at {root} is inconsistent with the complete manifest: expected \
         {expected_pooled_rows} all-camera episode rows but found {actual_pooled_rows}; \
         run an explicit index repair or rebuild"
    )]
    EpisodesTableInconsistent {
        root: String,
        expected_pooled_rows: u64,
        actual_pooled_rows: u64,
    },

    /// An annotation key failed the `namespace/key` shape check (see
    /// [`crate::AnnotationKey::parse`]).
    #[error("invalid annotation key: {detail}")]
    InvalidAnnotationKey { detail: String },

    /// An annotation value was not a scalar (string | number | bool).
    #[error("invalid annotation value: {detail}")]
    InvalidAnnotationValue { detail: String },

    /// Every generated annotation id collided with an existing object across
    /// the bounded retry budget. Astronomically unlikely (ids carry a random
    /// component); a persistent failure points at a storage fault.
    #[error("could not allocate a unique annotation id after {attempts} attempts")]
    AnnotationIdCollision { attempts: usize },
}

//! Error type for the storage abstraction.

/// Failures that can occur while parsing a storage root or performing an
/// object operation.
///
/// These are propagation-channel errors (in the style-guide sense): callers
/// bubble them up rather than branching on individual variants. `#[from]`
/// conversions keep call sites terse. Recoverable, expected outcomes — a
/// missing key, a create that lost the race — are modelled on the SUCCESS side
/// instead (see [`crate::Storage::get_bytes`] returning `Option` and
/// [`crate::PutOutcome`]), never as errors here.
///
/// `#[non_exhaustive]` so future backends (e.g. an S3 auth mode) can add
/// variants without breaking downstream `match`es.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StorageError {
    /// A storage-root URI could not be parsed at the boundary.
    #[error("invalid storage URI {uri:?}: {detail}")]
    InvalidUri {
        /// The offending URI, echoed back for diagnostics.
        uri: String,
        /// Why it was rejected.
        detail: String,
    },

    /// An underlying `object_store` operation failed. A missing key is NOT
    /// surfaced here — [`crate::Storage::get_bytes`] maps not-found to `None`.
    #[error("object store error: {0}")]
    ObjectStore(#[from] object_store::Error),

    /// A streamed download produced no bytes for the inactivity window on
    /// every re-issue — a dead connection the request-level timeout cannot
    /// catch (it only covers up to the response headers).
    #[error(
        "download of {key:?} stalled mid-stream on {attempts} attempts \
         (last attempt received {last_attempt_bytes} bytes)"
    )]
    StreamStalled {
        /// The object key whose stream went silent.
        key: String,
        /// Full download attempts made before giving up.
        attempts: u32,
        /// Bytes received on the final attempt before it went silent.
        last_attempt_bytes: u64,
    },

    /// One storage operation ran past the per-operation deadline
    /// ([`crate::limits::OPERATION_DEADLINE`]) — a wedged RPC (connection
    /// established, response never completing) that neither the request-level
    /// timeout (headers only) nor the retry envelope surfaced. Enforced inside
    /// [`crate::Storage`] so no caller can forget to bound a round-trip.
    #[error("storage operation {operation} on {key:?} exceeded its {deadline_secs}s deadline")]
    OperationDeadlineExceeded {
        /// Which operation wedged (e.g. `get`, `put_if_absent`, `list_page`).
        operation: &'static str,
        /// The object key or prefix the operation targeted.
        key: String,
        /// The deadline that fired, in seconds.
        deadline_secs: u64,
    },

    /// JSON (de)serialization failed for a `*_json` helper.
    #[error("json {context}: {source}")]
    Json {
        /// What was being (de)serialized, for context.
        context: String,
        /// The underlying serde error.
        #[source]
        source: serde_json::Error,
    },

    /// GCS credentials could not be established.
    #[error("gcs authentication error: {detail}")]
    Auth {
        /// Human-readable cause.
        detail: String,
    },

    /// A local filesystem operation failed while opening a local root
    /// (creating or canonicalizing the directory). Object-level failures on an
    /// open store surface as [`StorageError::ObjectStore`] instead.
    #[error("filesystem error {context}: {source}")]
    Io {
        /// What was being attempted, for context.
        context: String,
        /// The underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// An immutable object already existed, but its size did not match the
    /// source file the caller intended to publish at that key.
    #[error("stored object {key:?} has {actual_size} bytes; expected {expected_size} bytes")]
    UnexpectedObjectSize {
        /// Storage-relative object key.
        key: String,
        /// Size of the local source file.
        expected_size: u64,
        /// Size reported by the storage backend.
        actual_size: u64,
    },

    /// An immutable object disappeared immediately after a successful publish
    /// operation, so its durability could not be verified.
    #[error("stored object {key:?} disappeared immediately after publication")]
    PublishedObjectMissing {
        /// Storage-relative object key.
        key: String,
    },
}

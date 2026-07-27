//! The [`Storage`] handle: one async object API over a local dir or a GCS
//! bucket/prefix.

use std::sync::Arc;
use std::{fs::OpenOptions, io::Write};

use bytes::Bytes;
use futures::stream::{BoxStream, StreamExt, TryStreamExt};
use object_store::gcp::{GcpCredential, GoogleCloudStorageBuilder};
use object_store::local::LocalFileSystem;
use object_store::path::Path as ObjectPath;
use object_store::{
    CredentialProvider, GetOptions, GetRange, ObjectStore, ObjectStoreExt, PutMode, PutOptions,
    UpdateVersion, WriteMultipart,
};
use serde::Serialize;
use serde::de::DeserializeOwned;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::auth::{BearerTokenCredentialProvider, GcsAuth};
use crate::error::StorageError;
use crate::limits::{
    GCS_MAX_RETRIES, GCS_RETRY_TIMEOUT, OPERATION_DEADLINE, PREFIX_DELETE_CONCURRENCY,
    STREAM_CHUNK_INACTIVITY_TIMEOUT, STREAM_DOWNLOAD_ATTEMPTS,
};

/// Outcome of one streamed-download attempt: a stalled stream is retried by
/// the caller; a storage error propagates immediately.
enum StreamAttemptError {
    Stalled { bytes_received: u64 },
    Storage(StorageError),
}

impl From<StorageError> for StreamAttemptError {
    fn from(storage_error: StorageError) -> Self {
        Self::Storage(storage_error)
    }
}
use crate::root::{StorageRoot, join_gcs_key};

/// The result of an atomic create-if-absent write. A create that lost the race
/// is an expected OUTCOME the caller branches on, not an error — this is the
/// basis for cross-process locks (a lockfile is a `put_if_absent` of a marker
/// key).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PutOutcome {
    /// The object did not exist and was written by this call.
    Created,
    /// An object already existed at the key; nothing was written.
    AlreadyExists,
}

/// The result of a compare-and-swap write using an object's backend version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConditionalPutOutcome {
    /// The expected version was current and the replacement was written.
    Updated,
    /// Another writer changed the object first; nothing was written.
    VersionMismatch,
}

/// A deserialized object together with the opaque backend version required for
/// an atomic compare-and-swap update. Preserve the whole value: different
/// object stores use different combinations of `ETag` and generation/version.
#[derive(Debug, Clone)]
pub struct VersionedValue<T> {
    /// The deserialized object value.
    pub value: T,
    version: UpdateVersion,
    serialized_bytes: Vec<u8>,
}

/// Lightweight identity of one stored object revision, obtained without
/// downloading its contents. This is for cache freshness checks; compare-and-
/// swap writers must use [`VersionedValue`] instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectRevision {
    e_tag: Option<String>,
    version: Option<String>,
    last_modified: String,
    size: u64,
}

impl<T> VersionedValue<T> {
    /// Whether `other` identifies the same backend object revision.
    ///
    /// The token deliberately compares both `ETag` and generation/version: each
    /// object-store backend chooses which fields carry its concurrency
    /// identity, and callers must preserve that combination intact.
    #[must_use]
    pub fn represents_same_object_version<Other>(&self, other: &VersionedValue<Other>) -> bool {
        self.version == other.version && self.serialized_bytes == other.serialized_bytes
    }
}

impl ObjectRevision {
    /// Size of this object revision in bytes.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }
}

/// One direct child object of a [`Storage::list_dir`] listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirObject {
    /// Key relative to the root (like [`Storage::list`] entries).
    pub key: String,
    /// Backend last-modified time of the current object revision.
    pub last_modified: std::time::SystemTime,
}

/// One level of a hierarchy: the direct child objects and direct child
/// "directories" (common prefixes) under one prefix, from [`Storage::list_dir`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DirListing {
    /// Direct child directory names: single path segments, no trailing slash.
    pub directories: Vec<String>,
    /// Direct child objects.
    pub objects: Vec<DirObject>,
}

/// The result of a streaming fetch-to-file ([`Storage::get_to_file`]). A missing
/// key is an expected OUTCOME the caller branches on (mirroring
/// [`Storage::get_bytes`] returning `Option`), not an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchOutcome {
    /// The object existed and was streamed to the destination file.
    Fetched,
    /// No object existed at the key; nothing was written.
    NotFound,
}

/// A byte range requested by an HTTP `Range` header, BEFORE resolution against
/// the object's actual size. Mirrors the three `bytes=` forms; the storage layer
/// resolves it against the object size (clamping the end, rejecting a start past
/// the end) so callers never re-implement range arithmetic per backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteRangeSpec {
    /// `bytes=start-end` — both bounds inclusive.
    Inclusive { start: u64, end: u64 },
    /// `bytes=start-` — from `start` to the end of the object.
    From { start: u64 },
    /// `bytes=-length` — the final `length` bytes of the object.
    Suffix { length: u64 },
}

/// A readable object range: its stream plus the metadata needed to build an
/// HTTP `200`/`206` response (total object size and the inclusive byte range
/// actually returned). The stream yields the bytes WITHOUT buffering the whole
/// object in memory.
pub struct ObjectRangeRead {
    /// Total size of the object in bytes.
    pub total_size: u64,
    /// First byte offset returned (inclusive).
    pub start: u64,
    /// Last byte offset returned (inclusive). For a whole-object read this is
    /// `total_size - 1` (and `0` for an empty object, which streams no bytes).
    pub end: u64,
    /// The returned bytes, streamed chunk by chunk.
    pub stream: BoxStream<'static, Result<Bytes, StorageError>>,
}

/// Outcome of [`Storage::get_range`]. A missing key and an unsatisfiable range
/// are success-side OUTCOMES the caller branches on (mapping to `404` and `416`
/// respectively), not errors.
pub enum RangeReadOutcome {
    /// The object exists; `read` streams the requested (or whole) range.
    Read(ObjectRangeRead),
    /// No object exists at the key.
    NotFound,
    /// The requested range cannot be satisfied against the object (`start` past
    /// the end, or a zero-length suffix). Carries the total size so the caller
    /// can send `416` with a `Content-Range: bytes */{total_size}` header.
    Unsatisfiable { total_size: u64 },
}

/// A handle to a storage backend, backed by an `object_store` implementation.
///
/// All keys are forward-slash paths relative to the root/prefix; the handle
/// prepends the GCS prefix (a local root is handled by the underlying
/// `LocalFileSystem`, so its keys are already root-relative). Construct one
/// with [`Storage::open`].
///
/// Cloning is cheap: the underlying object store is shared via `Arc` (the same
/// sharing [`Storage::child`] relies on), so a clone talks to the same backend.
#[derive(Clone)]
pub struct Storage {
    store: Arc<dyn ObjectStore>,
    // The single source of truth for the location: describe(), lance_table_uri()
    // and key/prefix computation all derive from this. For a local root it holds
    // the CANONICAL absolute path (so lance URIs are absolute).
    root: StorageRoot,
    // The auth mode this handle was opened with, retained so [`Storage::child`]
    // can share it and [`Storage::lance_storage_options`] can surface the bearer
    // token to lancedb. Ignored for a local root.
    auth: GcsAuth,
    // An extra key prefix layered on top of the root, set by [`Storage::child`]
    // and empty for a directly-opened handle. Keys, listings, lance URIs and
    // descriptions are all computed relative to root + this prefix, so a child
    // behaves exactly like a handle rooted one level deeper while sharing the
    // parent's underlying object store.
    key_prefix: String,
}

impl Storage {
    /// Opens a [`Storage`] for `root`, authenticating to GCS with `auth`.
    ///
    /// A local root is created (recursively) if it does not exist. `auth` is
    /// ignored for a local root.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Io`] if a local root cannot be created or
    /// canonicalized, [`StorageError::Auth`] if a bearer token is empty, and
    /// [`StorageError::ObjectStore`] if the GCS client cannot be built.
    pub fn open(root: &StorageRoot, auth: &GcsAuth) -> Result<Self, StorageError> {
        match root {
            StorageRoot::Local(path) => open_local(path, auth),
            StorageRoot::Gcs { bucket, prefix } => open_gcs(bucket, prefix, auth),
        }
    }

    /// Opens a [`Storage`] rooted at a local directory, panicking on any
    /// failure — the one shared constructor for tests across the workspace
    /// (enable the `test-util` feature from a dev-dependency). Gated out of
    /// production builds so no non-test caller can reach the panics.
    #[cfg(any(test, feature = "test-util"))]
    #[must_use]
    pub fn open_local_for_tests(path: &std::path::Path) -> Self {
        let root = crate::parse_storage_root(path.to_str().expect("utf-8 path"))
            .expect("local root parses");
        Self::open(&root, &GcsAuth::Default).expect("open local storage")
    }

    /// Returns a handle for a subtree of this root, sharing the same underlying
    /// object store and auth with `subkey` appended to the key prefix.
    ///
    /// A child behaves exactly like a handle rooted at `<this>/<subkey>`: its
    /// keys, listings, [`Storage::lance_table_uri`] and [`Storage::describe`]
    /// are all relative to the deeper location. This is how a per-index handle
    /// (`indexes/<dataset>`) is carved out of a data-root handle without opening
    /// a second object store.
    #[must_use]
    pub fn child(&self, subkey: &str) -> Self {
        let subkey = subkey.trim_matches('/');
        let key_prefix = join_relative_key(&self.key_prefix, subkey);
        Self {
            store: Arc::clone(&self.store),
            root: self.root.clone(),
            auth: self.auth.clone(),
            key_prefix,
        }
    }

    /// The `storage_option` pairs to pass to `lancedb::connect` for this root.
    ///
    /// Returns `[("google_storage_token", <token>)]` ONLY when the root is GCS
    /// AND the auth is a [`GcsAuth::BearerToken`]; otherwise empty (a local root
    /// needs none, and `GcsAuth::Default` lets lance resolve Workload Identity /
    /// ADC itself). Parse-at-the-boundary: callers pass these straight through
    /// without re-inspecting the auth mode.
    #[must_use]
    pub fn lance_storage_options(&self) -> Vec<(String, String)> {
        match (&self.root, &self.auth) {
            (StorageRoot::Gcs { .. }, GcsAuth::BearerToken(token)) => {
                vec![("google_storage_token".to_owned(), token.clone())]
            }
            _ => Vec::new(),
        }
    }

    /// Runs one storage operation under [`OPERATION_DEADLINE`], mapping an
    /// elapsed deadline to [`StorageError::OperationDeadlineExceeded`].
    ///
    /// Enforced here — not at call sites — so no caller can forget to bound a
    /// round-trip. Only a GCS root is bounded: a local filesystem has no
    /// wedged-RPC failure mode, and dropping the future would not cancel its
    /// blocking I/O anyway.
    async fn bounded<T, Work>(
        &self,
        operation: &'static str,
        key: &str,
        work: Work,
    ) -> Result<T, StorageError>
    where
        Work: std::future::Future<Output = Result<T, StorageError>>,
    {
        if matches!(self.root, StorageRoot::Local(_)) {
            return work.await;
        }
        match tokio::time::timeout(OPERATION_DEADLINE, work).await {
            Ok(result) => result,
            Err(_elapsed) => Err(StorageError::OperationDeadlineExceeded {
                operation,
                key: key.to_owned(),
                deadline_secs: OPERATION_DEADLINE.as_secs(),
            }),
        }
    }

    /// [`Self::bounded`] for a raw `object_store` call whose error the caller
    /// still needs to inspect (e.g. to branch on `NotFound` or a losing create
    /// race). The outer `Result` carries only the deadline failure; the inner
    /// one is the operation's own outcome.
    async fn bounded_store<T, Work>(
        &self,
        operation: &'static str,
        key: &str,
        work: Work,
    ) -> Result<object_store::Result<T>, StorageError>
    where
        Work: std::future::Future<Output = object_store::Result<T>>,
    {
        self.bounded(operation, key, async { Ok(work.await) }).await
    }

    /// Reads the object at `key`, returning `None` if it does not exist.
    ///
    /// A missing key is a success-side outcome, not an error.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] for any failure other than
    /// not-found.
    pub async fn get_bytes(&self, key: &str) -> Result<Option<Vec<u8>>, StorageError> {
        let path = self.object_path(key);
        let raw_result = self
            .bounded_store("get_bytes", key, async {
                self.store.get(&path).await?.bytes().await
            })
            .await?;
        match raw_result {
            Ok(bytes) => Ok(Some(bytes.to_vec())),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(other) => Err(other.into()),
        }
    }

    /// STREAMS the object at `key`, optionally a byte sub-range, WITHOUT
    /// buffering it in memory — the basis for range-capable, low-memory media
    /// serving (video scrubbing, large previews) across every backend, since
    /// `object_store` maps this to a native range GET on GCS/S3/Azure and a
    /// bounded read on local files.
    ///
    /// Pass `None` to stream the whole object (an HTTP `200`); pass `Some(spec)`
    /// to stream a sub-range (an HTTP `206`). The returned [`ObjectRangeRead`]
    /// carries the total size and the inclusive range actually returned so the
    /// caller can build the response headers. A missing key yields
    /// [`RangeReadOutcome::NotFound`] and an unsatisfiable range yields
    /// [`RangeReadOutcome::Unsatisfiable`] rather than an error.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] for a read failure other than
    /// not-found.
    pub async fn get_range(
        &self,
        key: &str,
        requested: Option<ByteRangeSpec>,
    ) -> Result<RangeReadOutcome, StorageError> {
        let path = self.object_path(key);

        // A whole-object read needs no size probe: a single GET streams the body
        // and its metadata carries the total size. The deadline bounds only the
        // request (up to the response headers): the returned body stream is
        // consumer-paced — a browser scrubbing a video legitimately holds it
        // open far longer than any RPC deadline.
        let Some(spec) = requested else {
            return match self
                .bounded_store("get_range", key, self.store.get(&path))
                .await?
            {
                Ok(result) => {
                    let total_size = result.meta.size;
                    Ok(RangeReadOutcome::Read(ObjectRangeRead {
                        total_size,
                        start: 0,
                        end: total_size.saturating_sub(1),
                        stream: result.into_stream().map_err(StorageError::from).boxed(),
                    }))
                }
                Err(object_store::Error::NotFound { .. }) => Ok(RangeReadOutcome::NotFound),
                Err(other) => Err(other.into()),
            };
        };

        // Issue the native range GET directly. `GetResult` already carries the
        // object's total size and the exact returned range, so a preliminary
        // HEAD would only double object-store traffic. That amplification is
        // especially harmful when a browser mounts dozens of video previews at
        // once (each media request otherwise becomes HEAD + GET).
        let requested_object_store_range = match spec {
            ByteRangeSpec::Inclusive { start, end } if end == u64::MAX => GetRange::Offset(start),
            ByteRangeSpec::Inclusive { start, end } => GetRange::Bounded(start..end + 1),
            ByteRangeSpec::From { start } => GetRange::Offset(start),
            ByteRangeSpec::Suffix { length } => GetRange::Suffix(length),
        };
        let options = GetOptions {
            range: Some(requested_object_store_range),
            ..GetOptions::default()
        };
        match self
            .bounded_store("get_range", key, self.store.get_opts(&path, options))
            .await?
        {
            Ok(result) => {
                let total_size = result.meta.size;
                let start = result.range.start;
                if start >= result.range.end {
                    return Ok(RangeReadOutcome::Unsatisfiable { total_size });
                }
                let end = result.range.end - 1;
                Ok(RangeReadOutcome::Read(ObjectRangeRead {
                    total_size,
                    start,
                    end,
                    stream: result.into_stream().map_err(StorageError::from).boxed(),
                }))
            }
            Err(object_store::Error::NotFound { .. }) => Ok(RangeReadOutcome::NotFound),
            Err(range_read_error) => {
                // Object-store implementations report an invalid range through
                // backend-specific error variants. Probe only on this failure
                // path so an actual out-of-bounds request still becomes the
                // HTTP-friendly success outcome carrying the total size. A
                // satisfiable range preserves the original read error.
                match self
                    .bounded_store("head", key, self.store.head(&path))
                    .await?
                {
                    Ok(meta) if resolve_byte_range(spec, meta.size).is_none() => {
                        Ok(RangeReadOutcome::Unsatisfiable {
                            total_size: meta.size,
                        })
                    }
                    Err(object_store::Error::NotFound { .. }) => Ok(RangeReadOutcome::NotFound),
                    Ok(_) | Err(_) => Err(range_read_error.into()),
                }
            }
        }
    }

    /// STREAMS the object at `key` to `dest_path`, creating parent directories,
    /// WITHOUT buffering the whole object in memory (unlike [`Self::get_bytes`]).
    /// A missing key returns [`FetchOutcome::NotFound`] (a success-side outcome,
    /// like [`Self::get_bytes`] returning `None`), not an error.
    ///
    /// Use this for large objects — e.g. `LeRobot` video chunk files that can be
    /// hundreds of MB — where holding the entire payload in a `Vec` would spike
    /// memory (multiplied by download concurrency). The bytes are streamed to a
    /// `<dest>.partial` sibling and atomically renamed on success, so a
    /// mid-stream failure never leaves a truncated file that later looks
    /// complete.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] for a get/stream failure other than
    /// not-found, and [`StorageError::Io`] for a local filesystem failure.
    pub async fn get_to_file(
        &self,
        key: &str,
        dest_path: &std::path::Path,
    ) -> Result<FetchOutcome, StorageError> {
        let mut last_attempt_bytes = 0;
        for attempt in 1..=STREAM_DOWNLOAD_ATTEMPTS {
            match self.stream_object_to_partial_file(key, dest_path).await {
                Ok(outcome) => return Ok(outcome),
                // A silent stream is re-issued from scratch: the dead
                // connection is dropped with its attempt, and the next
                // attempt opens a fresh one. Only exhaustion is an error.
                Err(StreamAttemptError::Stalled { bytes_received }) => {
                    last_attempt_bytes = bytes_received;
                    tracing::warn!(
                        key,
                        attempt,
                        bytes_received,
                        inactivity = ?STREAM_CHUNK_INACTIVITY_TIMEOUT,
                        "streamed download went silent; re-issuing"
                    );
                }
                Err(StreamAttemptError::Storage(storage_error)) => return Err(storage_error),
            }
        }
        Err(StorageError::StreamStalled {
            key: key.to_owned(),
            attempts: STREAM_DOWNLOAD_ATTEMPTS,
            last_attempt_bytes,
        })
    }

    /// One [`Self::get_to_file`] attempt: stream the object into
    /// `<dest>.partial` and atomically rename, bounding every network chunk wait
    /// by [`STREAM_CHUNK_INACTIVITY_TIMEOUT`]. Disk operations use Tokio's file
    /// API so a slow filesystem does not occupy the runtime worker polling this
    /// future.
    async fn stream_object_to_partial_file(
        &self,
        key: &str,
        dest_path: &std::path::Path,
    ) -> Result<FetchOutcome, StreamAttemptError> {
        let path = self.object_path(key);
        // The deadline bounds the request (headers); the body is guarded
        // per-chunk by the inactivity watchdog below.
        let raw_get = self
            .bounded_store("get_to_file", key, self.store.get(&path))
            .await
            .map_err(StreamAttemptError::Storage)?;
        let get_result = match raw_get {
            Ok(result) => result,
            Err(object_store::Error::NotFound { .. }) => return Ok(FetchOutcome::NotFound),
            Err(other) => return Err(StreamAttemptError::Storage(other.into())),
        };

        if let Some(parent) = dest_path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|source| StorageError::Io {
                    context: format!("creating parent directory for {}", dest_path.display()),
                    source,
                })?;
        }
        let mut partial_os = dest_path.as_os_str().to_owned();
        partial_os.push(".partial");
        let partial_path = std::path::PathBuf::from(partial_os);
        let mut file = tokio::fs::File::create(&partial_path)
            .await
            .map_err(|source| StorageError::Io {
                context: format!("creating {}", partial_path.display()),
                source,
            })?;

        let mut bytes_received = 0_u64;
        let mut stream = get_result.into_stream();
        loop {
            let next_chunk = match tokio::time::timeout(
                STREAM_CHUNK_INACTIVITY_TIMEOUT,
                stream.try_next(),
            )
            .await
            {
                Ok(chunk_result) => chunk_result,
                Err(_inactivity) => {
                    return Err(StreamAttemptError::Stalled { bytes_received });
                }
            };
            let Some(chunk) = next_chunk.map_err(StorageError::from)? else {
                break;
            };
            bytes_received += chunk.len() as u64;
            file.write_all(&chunk)
                .await
                .map_err(|source| StorageError::Io {
                    context: format!("writing {}", partial_path.display()),
                    source,
                })?;
        }
        file.flush().await.map_err(|source| StorageError::Io {
            context: format!("flushing {}", partial_path.display()),
            source,
        })?;
        drop(file);
        tokio::fs::rename(&partial_path, dest_path)
            .await
            .map_err(|source| StorageError::Io {
                context: format!(
                    "renaming {} -> {}",
                    partial_path.display(),
                    dest_path.display()
                ),
                source,
            })?;
        Ok(FetchOutcome::Fetched)
    }

    /// Writes `bytes` to `key`, overwriting any existing object.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] if the write fails.
    pub async fn put_bytes(&self, key: &str, bytes: Vec<u8>) -> Result<(), StorageError> {
        let path = self.object_path(key);
        self.bounded_store("put", key, self.store.put(&path, bytes.into()))
            .await??;
        Ok(())
    }

    /// Atomically writes `bytes` to `key` only if no object exists there.
    ///
    /// Uses `object_store`'s `PutMode::Create`, an atomic create supported by
    /// both `LocalFileSystem` (hard-link create) and GCS
    /// (`x-goog-if-generation-match: 0`). This is the primitive for
    /// cross-process locks.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] for any failure other than a
    /// losing create race (which returns [`PutOutcome::AlreadyExists`]).
    pub async fn put_if_absent(
        &self,
        key: &str,
        bytes: Vec<u8>,
    ) -> Result<PutOutcome, StorageError> {
        let path = self.object_path(key);
        let options = PutOptions {
            mode: PutMode::Create,
            ..PutOptions::default()
        };
        match self
            .bounded_store(
                "put_if_absent",
                key,
                self.store.put_opts(&path, bytes.into(), options),
            )
            .await?
        {
            Ok(_) => Ok(PutOutcome::Created),
            Err(object_store::Error::AlreadyExists { .. }) => Ok(PutOutcome::AlreadyExists),
            Err(other) => Err(other.into()),
        }
    }

    /// Streams a local file into storage and publishes it at `key` only when
    /// that immutable object is absent.
    ///
    /// The source is read in bounded chunks and uploaded to a unique temporary
    /// object. A backend-side `copy_if_not_exists` then atomically publishes the
    /// final key. Concurrent publishers of the same immutable object converge:
    /// one creates it and the others receive [`PutOutcome::AlreadyExists`]. An
    /// existing object with a different size is rejected instead of silently
    /// treating corrupt or conflicting content as a cache hit.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Io`] when the source file cannot be read,
    /// [`StorageError::ObjectStore`] when upload or publication fails, and
    /// [`StorageError::UnexpectedObjectSize`] when `key` already exists with a
    /// different size.
    pub async fn put_file_if_absent(
        &self,
        key: &str,
        source_path: &std::path::Path,
    ) -> Result<PutOutcome, StorageError> {
        const UPLOAD_CHUNK_SIZE: usize = 8 * 1024 * 1024;
        const MAX_CONCURRENT_UPLOAD_PARTS: usize = 8;

        let expected_size = tokio::fs::metadata(source_path)
            .await
            .map_err(|source| StorageError::Io {
                context: format!("reading metadata for {}", source_path.display()),
                source,
            })?
            .len();
        if let Some(existing_revision) = self.object_revision(key).await? {
            return validate_existing_file_size(key, expected_size, existing_revision.size());
        }
        if expected_size == 0 {
            return self.put_if_absent(key, Vec::new()).await;
        }

        let temporary_key = format!("{key}.upload-{}", uuid::Uuid::new_v4());
        let temporary_path = self.object_path(&temporary_key);
        // A multipart upload's total duration scales with file size, so the
        // whole operation is not deadline-bounded; instead every network await
        // (start, per-part capacity, finish, publish) is bounded individually —
        // a progress-based bound that a wedged RPC cannot satisfy.
        let multipart_upload = self
            .bounded_store(
                "multipart_start",
                key,
                self.store.put_multipart(&temporary_path),
            )
            .await??;
        let mut multipart_writer =
            WriteMultipart::new_with_chunk_size(multipart_upload, UPLOAD_CHUNK_SIZE);
        let mut source_file =
            tokio::fs::File::open(source_path)
                .await
                .map_err(|source| StorageError::Io {
                    context: format!("opening {} for upload", source_path.display()),
                    source,
                })?;
        let mut read_buffer = vec![0_u8; UPLOAD_CHUNK_SIZE];

        loop {
            let bytes_read = match source_file.read(&mut read_buffer).await {
                Ok(bytes_read) => bytes_read,
                Err(source) => {
                    let _ = multipart_writer.abort().await;
                    return Err(StorageError::Io {
                        context: format!("reading {} for upload", source_path.display()),
                        source,
                    });
                }
            };
            if bytes_read == 0 {
                break;
            }
            self.bounded_store(
                "multipart_part",
                key,
                multipart_writer.wait_for_capacity(MAX_CONCURRENT_UPLOAD_PARTS),
            )
            .await??;
            multipart_writer.write(&read_buffer[..bytes_read]);
        }
        self.bounded_store("multipart_finish", key, multipart_writer.finish())
            .await??;

        let final_path = self.object_path(key);
        let copy_result = self
            .bounded_store(
                "publish_copy",
                key,
                self.store.copy_if_not_exists(&temporary_path, &final_path),
            )
            .await?;
        let cleanup_result = self
            .bounded_store("delete", &temporary_key, self.store.delete(&temporary_path))
            .await?;
        let outcome = match copy_result {
            Ok(()) => PutOutcome::Created,
            Err(object_store::Error::AlreadyExists { .. }) => PutOutcome::AlreadyExists,
            Err(other) => return Err(other.into()),
        };
        match cleanup_result {
            Ok(()) | Err(object_store::Error::NotFound { .. }) => {}
            Err(other) => return Err(other.into()),
        }

        let published_revision = self.object_revision(key).await?.ok_or_else(|| {
            StorageError::PublishedObjectMissing {
                key: key.to_owned(),
            }
        })?;
        validate_existing_file_size(key, expected_size, published_revision.size())?;
        Ok(outcome)
    }

    /// Server-side-copies the object at `source_key` to `destination_key`
    /// only when the destination is absent, without moving bytes through this
    /// process.
    ///
    /// GCS performs this as an object rewrite and `LocalFileSystem` as an
    /// atomic link/copy, so concurrent copiers of the same immutable object
    /// converge: one creates it and the others receive
    /// [`PutOutcome::AlreadyExists`].
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] when the source is missing or the
    /// copy fails for any reason other than a losing create race.
    pub async fn copy_if_absent(
        &self,
        source_key: &str,
        destination_key: &str,
    ) -> Result<PutOutcome, StorageError> {
        let source_path = self.object_path(source_key);
        let destination_path = self.object_path(destination_key);
        match self
            .bounded_store(
                "copy_if_absent",
                destination_key,
                self.store
                    .copy_if_not_exists(&source_path, &destination_path),
            )
            .await?
        {
            Ok(()) => Ok(PutOutcome::Created),
            Err(object_store::Error::AlreadyExists { .. }) => Ok(PutOutcome::AlreadyExists),
            Err(other) => Err(other.into()),
        }
    }

    /// Deletes the object at `key`. Deleting a missing key is a no-op success
    /// (idempotent).
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] for any failure other than
    /// not-found.
    pub async fn delete(&self, key: &str) -> Result<(), StorageError> {
        let path = self.object_path(key);
        match self
            .bounded_store("delete", key, self.store.delete(&path))
            .await?
        {
            Ok(()) | Err(object_store::Error::NotFound { .. }) => Ok(()),
            Err(other) => Err(other.into()),
        }
    }

    /// Deletes every object under `key_prefix` and returns how many were
    /// deleted. Used to overwrite an index directory.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] if listing or a delete fails.
    pub async fn delete_prefix(&self, key_prefix: &str) -> Result<u64, StorageError> {
        let prefix_path = ObjectPath::from(self.full_key(key_prefix));
        // A full listing's duration scales with object count, so the deadline
        // bounds each stream element (one page of results at most), not the
        // whole traversal.
        let mut object_stream = self.store.list(Some(&prefix_path));
        let mut locations = Vec::new();
        loop {
            let next_object = self
                .bounded_store("list_page", key_prefix, object_stream.try_next())
                .await??;
            let Some(object_metadata) = next_object else {
                break;
            };
            locations.push(object_metadata.location);
        }
        drop(object_stream);

        // Deletes are independent and idempotent, so a bounded fan-out keeps a
        // large prefix removal from serializing on per-object round-trips
        // without flooding the backend.
        let mut deleted: u64 = 0;
        let mut delete_outcomes =
            futures::stream::iter(locations.into_iter().map(|location| async move {
                match self
                    .bounded_store("delete", location.as_ref(), self.store.delete(&location))
                    .await?
                {
                    Ok(()) => Ok(true),
                    Err(object_store::Error::NotFound { .. }) => Ok(false),
                    Err(other) => Err(StorageError::from(other)),
                }
            }))
            .buffer_unordered(PREFIX_DELETE_CONCURRENCY);
        while let Some(outcome) = delete_outcomes.next().await {
            if outcome? {
                deleted += 1;
            }
        }
        Ok(deleted)
    }

    /// Lists ONE level under `key_prefix`: direct child objects and direct
    /// child directories (a delimiter listing). Unlike [`Storage::list`], the
    /// cost scales with the number of DIRECT children — the backend aggregates
    /// everything below each child directory server-side — so this is safe on
    /// prefixes whose subtrees hold millions of objects.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] if the listing fails.
    pub async fn list_dir(&self, key_prefix: &str) -> Result<DirListing, StorageError> {
        let prefix_path = ObjectPath::from(self.full_key(key_prefix));
        let list_result = self
            .bounded_store(
                "list_dir",
                key_prefix,
                self.store.list_with_delimiter(Some(&prefix_path)),
            )
            .await??;
        let mut directories: Vec<String> = list_result
            .common_prefixes
            .iter()
            .filter_map(|common_prefix| {
                common_prefix
                    .parts()
                    .next_back()
                    .map(|last_segment| last_segment.as_ref().to_owned())
            })
            .collect();
        directories.sort();
        let mut objects: Vec<DirObject> = list_result
            .objects
            .into_iter()
            .map(|object_metadata| DirObject {
                key: self.relative_key(&object_metadata.location),
                last_modified: object_metadata.last_modified.into(),
            })
            .collect();
        objects.sort_by(|left, right| left.key.cmp(&right.key));
        Ok(DirListing {
            directories,
            objects,
        })
    }

    /// Lists all keys under `key_prefix`, relative to the root (sorted).
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] if listing fails.
    pub async fn list(&self, key_prefix: &str) -> Result<Vec<String>, StorageError> {
        self.list_with_progress(key_prefix, |_| {}).await
    }

    /// Lists sorted keys under `key_prefix` while reporting every object the
    /// backend stream yields. The count advances before the full listing is
    /// collected, so callers can distinguish a slow healthy listing from a
    /// stalled one without manufacturing timer-based progress.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] if listing fails.
    pub async fn list_with_progress<ReportProgress>(
        &self,
        key_prefix: &str,
        mut report_progress: ReportProgress,
    ) -> Result<Vec<String>, StorageError>
    where
        ReportProgress: FnMut(u64),
    {
        let prefix_path = ObjectPath::from(self.full_key(key_prefix));
        // Per-element deadline (one page of results at most): the whole
        // listing legitimately scales with object count, one wait does not.
        let mut object_stream = self.store.list(Some(&prefix_path));
        let mut keys = Vec::new();
        let mut objects_discovered = 0_u64;
        loop {
            let next_object = self
                .bounded_store("list_page", key_prefix, object_stream.try_next())
                .await??;
            let Some(object_metadata) = next_object else {
                break;
            };
            keys.push(self.relative_key(&object_metadata.location));
            objects_discovered = objects_discovered.saturating_add(1);
            report_progress(objects_discovered);
        }
        keys.sort();
        Ok(keys)
    }

    /// Reports whether at least one object exists under `key_prefix`, stopping
    /// after the first matching object instead of materializing and sorting the
    /// complete prefix listing.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] when the prefix listing fails.
    pub async fn contains_any_key_with_prefix(
        &self,
        key_prefix: &str,
    ) -> Result<bool, StorageError> {
        let prefix_path = ObjectPath::from(self.full_key(key_prefix));
        let mut matching_objects = self.store.list(Some(&prefix_path));
        match self
            .bounded("list_first", key_prefix, async {
                Ok(matching_objects.next().await)
            })
            .await?
        {
            Some(Ok(_)) => Ok(true),
            Some(Err(error)) => Err(error.into()),
            None => Ok(false),
        }
    }

    /// Reports whether an object exists at `key`.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] for any failure other than
    /// not-found.
    pub async fn exists(&self, key: &str) -> Result<bool, StorageError> {
        let path = self.object_path(key);
        match self
            .bounded_store("head", key, self.store.head(&path))
            .await?
        {
            Ok(_) => Ok(true),
            Err(object_store::Error::NotFound { .. }) => Ok(false),
            Err(other) => Err(other.into()),
        }
    }

    /// Returns the current revision of `key` without downloading its contents,
    /// or `None` when the object is missing.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] for any failure other than
    /// not-found.
    pub async fn object_revision(&self, key: &str) -> Result<Option<ObjectRevision>, StorageError> {
        let path = self.object_path(key);
        match self
            .bounded_store("head", key, self.store.head(&path))
            .await?
        {
            Ok(metadata) => Ok(Some(ObjectRevision {
                e_tag: metadata.e_tag,
                version: metadata.version,
                last_modified: metadata.last_modified.to_string(),
                size: metadata.size,
            })),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(other) => Err(other.into()),
        }
    }

    /// Reads and JSON-deserializes the object at `key`, or `None` if missing.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Json`] if the bytes are not valid JSON for `T`,
    /// or [`StorageError::ObjectStore`] if the read fails.
    pub async fn get_json<T: DeserializeOwned>(
        &self,
        key: &str,
    ) -> Result<Option<T>, StorageError> {
        match self.get_bytes(key).await? {
            Some(bytes) => {
                let value =
                    serde_json::from_slice(&bytes).map_err(|source| StorageError::Json {
                        context: format!("deserialize {key}"),
                        source,
                    })?;
                Ok(Some(value))
            }
            None => Ok(None),
        }
    }

    /// Reads and JSON-deserializes an object together with the version token
    /// accepted by [`Self::put_json_if_version`], or returns `None` when the
    /// object is missing.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Json`] if the bytes are not valid JSON for `T`,
    /// or [`StorageError::ObjectStore`] if the read fails.
    pub async fn get_versioned_json<T: DeserializeOwned>(
        &self,
        key: &str,
    ) -> Result<Option<VersionedValue<T>>, StorageError> {
        let Some(versioned_bytes) = self.get_versioned_bytes(key).await? else {
            return Ok(None);
        };
        let value = serde_json::from_slice(&versioned_bytes.value).map_err(|source| {
            StorageError::Json {
                context: format!("deserialize {key}"),
                source,
            }
        })?;
        Ok(Some(VersionedValue {
            value,
            version: versioned_bytes.version,
            serialized_bytes: versioned_bytes.serialized_bytes,
        }))
    }

    /// Reads an object together with the version token accepted by
    /// [`Self::put_json_if_version`], or returns `None` when it is missing.
    /// Unlike [`Self::get_versioned_json`], this can atomically replace a
    /// malformed legacy JSON object without first decoding it.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::ObjectStore`] if the read fails.
    pub async fn get_versioned_bytes(
        &self,
        key: &str,
    ) -> Result<Option<VersionedValue<Vec<u8>>>, StorageError> {
        let path = self.object_path(key);
        let raw_result = self
            .bounded_store("get_versioned", key, async {
                let get_result = self.store.get(&path).await?;
                let version = UpdateVersion {
                    e_tag: get_result.meta.e_tag.clone(),
                    version: get_result.meta.version.clone(),
                };
                let bytes = get_result.bytes().await?;
                Ok((version, bytes))
            })
            .await?;
        match raw_result {
            Ok((version, bytes)) => Ok(Some(VersionedValue {
                value: bytes.to_vec(),
                version,
                serialized_bytes: bytes.to_vec(),
            })),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(other) => Err(other.into()),
        }
    }

    /// JSON-serializes `value` and writes it to `key`, overwriting.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Json`] if `value` cannot be serialized, or
    /// [`StorageError::ObjectStore`] if the write fails.
    pub async fn put_json<T: Serialize>(&self, key: &str, value: &T) -> Result<(), StorageError> {
        let bytes = serde_json::to_vec(value).map_err(|source| StorageError::Json {
            context: format!("serialize {key}"),
            source,
        })?;
        self.put_bytes(key, bytes).await
    }

    /// JSON-serializes `value` and atomically creates or replaces `key`.
    ///
    /// Creation uses the backend's create-if-absent primitive. Replacement
    /// uses compare-and-swap against the version that was read, retrying if a
    /// concurrent writer wins. This matters for local storage, where the CAS
    /// implementation publishes a fully-written sibling with `rename`; cloud
    /// object puts are already object-atomic but retain the same concurrency
    /// contract here.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Json`] if `value` cannot be serialized and
    /// [`StorageError::ObjectStore`] for storage failures.
    pub async fn put_json_atomically<T: Serialize>(
        &self,
        key: &str,
        value: &T,
    ) -> Result<(), StorageError> {
        loop {
            match self.get_versioned_bytes(key).await? {
                Some(previous_value) => {
                    if self
                        .put_json_if_version(key, value, &previous_value)
                        .await?
                        == ConditionalPutOutcome::Updated
                    {
                        return Ok(());
                    }
                }
                None => {
                    if self.put_json_if_absent(key, value).await? == PutOutcome::Created {
                        return Ok(());
                    }
                }
            }
        }
    }

    /// JSON-serializes `value` and atomically writes it to `key` ONLY if no
    /// object exists there (see [`Storage::put_if_absent`]). A losing create
    /// race is the [`PutOutcome::AlreadyExists`] success-side outcome, not an
    /// error.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Json`] if `value` cannot be serialized, or
    /// [`StorageError::ObjectStore`] for any write failure other than a losing
    /// create race.
    pub async fn put_json_if_absent<T: Serialize>(
        &self,
        key: &str,
        value: &T,
    ) -> Result<PutOutcome, StorageError> {
        let bytes = serde_json::to_vec(value).map_err(|source| StorageError::Json {
            context: format!("serialize {key}"),
            source,
        })?;
        self.put_if_absent(key, bytes).await
    }

    /// JSON-serializes `value` and atomically replaces `key` only when its
    /// current backend version matches `expected.version`.
    ///
    /// This delegates the compare-and-swap to `object_store::PutMode::Update`
    /// (ETag/generation preconditions on cloud stores and the corresponding
    /// atomic primitive locally). A stale writer receives
    /// [`ConditionalPutOutcome::VersionMismatch`] without changing the object.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Json`] if `value` cannot be serialized, or
    /// [`StorageError::ObjectStore`] for failures other than a version mismatch.
    pub async fn put_json_if_version<T: Serialize, PreviousValue>(
        &self,
        key: &str,
        value: &T,
        expected: &VersionedValue<PreviousValue>,
    ) -> Result<ConditionalPutOutcome, StorageError> {
        let bytes = serde_json::to_vec(value).map_err(|source| StorageError::Json {
            context: format!("serialize {key}"),
            source,
        })?;
        if matches!(&self.root, StorageRoot::Local(_)) {
            let storage = self.clone();
            let owned_key = key.to_owned();
            let task_key = owned_key.clone();
            let expected_serialized_bytes = expected.serialized_bytes.clone();
            return tokio::task::spawn_blocking(move || {
                storage.put_local_json_if_version(&task_key, bytes, &expected_serialized_bytes)
            })
            .await
            .map_err(|join_error| StorageError::Io {
                context: format!("run local compare-and-swap for {owned_key}"),
                source: std::io::Error::other(join_error),
            })?;
        }
        let path = self.object_path(key);
        let options = PutOptions {
            mode: PutMode::Update(expected.version.clone()),
            ..PutOptions::default()
        };
        match self
            .bounded_store(
                "cas_put",
                key,
                self.store.put_opts(&path, bytes.into(), options),
            )
            .await?
        {
            Ok(_) => Ok(ConditionalPutOutcome::Updated),
            Err(
                object_store::Error::Precondition { .. } | object_store::Error::NotFound { .. },
            ) => Ok(ConditionalPutOutcome::VersionMismatch),
            Err(other) => Err(other.into()),
        }
    }

    fn put_local_json_if_version(
        &self,
        key: &str,
        replacement_bytes: Vec<u8>,
        expected_serialized_bytes: &[u8],
    ) -> Result<ConditionalPutOutcome, StorageError> {
        use fs2::FileExt;

        let StorageRoot::Local(root_path) = &self.root else {
            unreachable!("local compare-and-swap is called only for a local root");
        };
        let relative_path = join_relative_key(&self.key_prefix, key.trim_start_matches('/'));
        let object_path = root_path.join(relative_path);
        let parent_path = object_path.parent().ok_or_else(|| StorageError::Io {
            context: format!(
                "locate parent for local compare-and-swap at {}",
                object_path.display()
            ),
            source: std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "object path has no parent",
            ),
        })?;
        std::fs::create_dir_all(parent_path).map_err(|source| StorageError::Io {
            context: format!(
                "create local compare-and-swap directory {}",
                parent_path.display()
            ),
            source,
        })?;

        let lock_path = object_path.with_extension("json.cas-lock");
        let lock_file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|source| StorageError::Io {
                context: format!("open local compare-and-swap lock {}", lock_path.display()),
                source,
            })?;
        lock_file
            .lock_exclusive()
            .map_err(|source| StorageError::Io {
                context: format!("lock local compare-and-swap file {}", lock_path.display()),
                source,
            })?;

        let current_bytes = match std::fs::read(&object_path) {
            Ok(bytes) => bytes,
            Err(source) if source.kind() == std::io::ErrorKind::NotFound => {
                return Ok(ConditionalPutOutcome::VersionMismatch);
            }
            Err(source) => {
                return Err(StorageError::Io {
                    context: format!(
                        "read local compare-and-swap object {}",
                        object_path.display()
                    ),
                    source,
                });
            }
        };
        if current_bytes != expected_serialized_bytes {
            return Ok(ConditionalPutOutcome::VersionMismatch);
        }

        let mut replacement_file =
            tempfile::NamedTempFile::new_in(parent_path).map_err(|source| StorageError::Io {
                context: format!(
                    "create temporary replacement beside {}",
                    object_path.display()
                ),
                source,
            })?;
        replacement_file
            .write_all(&replacement_bytes)
            .and_then(|()| replacement_file.flush())
            .map_err(|source| StorageError::Io {
                context: format!("write temporary replacement for {}", object_path.display()),
                source,
            })?;
        replacement_file
            .persist(&object_path)
            .map_err(|persist_error| StorageError::Io {
                context: format!(
                    "publish local compare-and-swap object {}",
                    object_path.display()
                ),
                source: persist_error.error,
            })?;
        Ok(ConditionalPutOutcome::Updated)
    }

    /// The URI to hand to `lancedb::connect` for a table directory under this
    /// root: an absolute filesystem path (local) or `gs://bucket/prefix/key`.
    /// A child handle's prefix is folded in, so the URI points at the deeper
    /// location.
    #[must_use]
    pub fn lance_table_uri(&self, table_dir_key: &str) -> String {
        let child_relative_key =
            join_relative_key(&self.key_prefix, table_dir_key.trim_matches('/'));
        self.root.lance_table_uri(&child_relative_key)
    }

    /// A human/log-friendly description of this root (contains no secrets). A
    /// child handle appends its key prefix so logs point at the subtree.
    #[must_use]
    pub fn describe(&self) -> String {
        if self.key_prefix.is_empty() {
            self.root.describe()
        } else {
            format!("{}/{}", self.root.describe(), self.key_prefix)
        }
    }

    /// The typed root this handle was opened for (local root is canonicalized).
    #[must_use]
    pub fn root(&self) -> &StorageRoot {
        &self.root
    }

    fn object_path(&self, key: &str) -> ObjectPath {
        ObjectPath::from(self.full_key(key))
    }

    /// The full object-store key for `key`: the child prefix is folded in first,
    /// then the result is prefix-joined for GCS or leading-slash-trimmed for a
    /// local (already-rooted) store.
    fn full_key(&self, key: &str) -> String {
        let child_relative_key = join_relative_key(&self.key_prefix, key.trim_start_matches('/'));
        match &self.root {
            StorageRoot::Local(_) => child_relative_key,
            StorageRoot::Gcs { prefix, .. } => join_gcs_key(prefix, &child_relative_key),
        }
    }

    /// The (child-relative) key for a full object-store location (inverse of
    /// [`Self::full_key`]): strips the GCS prefix, then this handle's child
    /// prefix, so `list` results are relative to the child.
    fn relative_key(&self, location: &ObjectPath) -> String {
        let full: &str = location.as_ref();
        let after_root = match &self.root {
            StorageRoot::Local(_) => full,
            StorageRoot::Gcs { prefix, .. } if prefix.is_empty() => full,
            StorageRoot::Gcs { prefix, .. } => full
                .strip_prefix(prefix)
                .map_or(full, |rest| rest.trim_start_matches('/')),
        };
        if self.key_prefix.is_empty() {
            after_root.to_owned()
        } else {
            after_root
                .strip_prefix(&self.key_prefix)
                .map_or(after_root, |rest| rest.trim_start_matches('/'))
                .to_owned()
        }
    }
}

/// Joins two forward-slash key fragments, skipping either when empty (the
/// single source of truth for how a child prefix is layered onto a key).
fn validate_existing_file_size(
    key: &str,
    expected_size: u64,
    actual_size: u64,
) -> Result<PutOutcome, StorageError> {
    if actual_size == expected_size {
        Ok(PutOutcome::AlreadyExists)
    } else {
        Err(StorageError::UnexpectedObjectSize {
            key: key.to_owned(),
            expected_size,
            actual_size,
        })
    }
}

fn join_relative_key(prefix: &str, key: &str) -> String {
    match (prefix.is_empty(), key.is_empty()) {
        (true, _) => key.to_owned(),
        (false, true) => prefix.to_owned(),
        (false, false) => format!("{prefix}/{key}"),
    }
}

/// Resolves a [`ByteRangeSpec`] against an object of `total_size` bytes into the
/// inclusive `(start, end)` byte offsets to return, or `None` when the range is
/// unsatisfiable (empty object, start at/after the end, or a zero-length
/// suffix). The end is clamped to the last byte, matching HTTP `Range`
/// semantics.
fn resolve_byte_range(spec: ByteRangeSpec, total_size: u64) -> Option<(u64, u64)> {
    if total_size == 0 {
        return None;
    }
    let last_byte = total_size - 1;
    match spec {
        ByteRangeSpec::Inclusive { start, end } => {
            if start > last_byte || end < start {
                return None;
            }
            Some((start, end.min(last_byte)))
        }
        ByteRangeSpec::From { start } => {
            if start > last_byte {
                return None;
            }
            Some((start, last_byte))
        }
        ByteRangeSpec::Suffix { length } => {
            if length == 0 {
                return None;
            }
            let start = total_size.saturating_sub(length);
            Some((start, last_byte))
        }
    }
}

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storage")
            .field("root", &self.describe())
            .finish()
    }
}

fn open_local(path: &std::path::Path, auth: &GcsAuth) -> Result<Storage, StorageError> {
    // LocalFileSystem::new_with_prefix canonicalizes, which requires the root
    // to exist; create it first so opening a fresh data dir just works.
    std::fs::create_dir_all(path).map_err(|source| StorageError::Io {
        context: format!("create local storage root {}", path.display()),
        source,
    })?;
    let canonical = std::fs::canonicalize(path).map_err(|source| StorageError::Io {
        context: format!("canonicalize local storage root {}", path.display()),
        source,
    })?;
    let store = LocalFileSystem::new_with_prefix(&canonical)?;
    Ok(Storage {
        store: Arc::new(store),
        root: StorageRoot::Local(canonical),
        // Retained for API symmetry with GCS; a local root never consults it.
        auth: auth.clone(),
        key_prefix: String::new(),
    })
}

fn open_gcs(bucket: &str, prefix: &str, auth: &GcsAuth) -> Result<Storage, StorageError> {
    // The retry envelope must exhaust INSIDE the per-operation deadline so a
    // failing operation surfaces its REAL error instead of being cut off
    // mid-retry — see the inequality in [`crate::limits`]. (A previous 15-min
    // window outlived every liveness bound above it and turned retryable
    // blips into wedged workers.) Transient pressure beyond this window is
    // absorbed by the caller's retry of the whole idempotent operation, not
    // by one very patient request.
    let retry_config = object_store::RetryConfig {
        max_retries: GCS_MAX_RETRIES,
        retry_timeout: GCS_RETRY_TIMEOUT,
        ..object_store::RetryConfig::default()
    };
    let mut builder = GoogleCloudStorageBuilder::new()
        .with_bucket_name(bucket)
        .with_retry(retry_config);
    match auth {
        // Default credential chain: Workload Identity / metadata / ADC. Nothing
        // to wire — the builder resolves it at request time.
        GcsAuth::Default => {}
        GcsAuth::BearerToken(token) => {
            // Trim at the boundary and store the trimmed token: a trailing
            // newline (typical of `$(gcloud ... print-access-token)`) is sent to
            // GCS verbatim otherwise (→ 401).
            let trimmed_token = token.trim();
            if trimmed_token.is_empty() {
                return Err(StorageError::Auth {
                    detail: "bearer token must not be empty".to_owned(),
                });
            }
            let provider: Arc<dyn CredentialProvider<Credential = GcpCredential>> =
                Arc::new(BearerTokenCredentialProvider::new(trimmed_token.to_owned()));
            builder = builder.with_credentials(provider);
        }
    }
    let store = builder.build()?;
    Ok(Storage {
        store: Arc::new(store),
        root: StorageRoot::Gcs {
            bucket: bucket.to_owned(),
            prefix: prefix.to_owned(),
        },
        auth: auth.clone(),
        key_prefix: String::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An object store whose GET body yields one chunk and then pends forever
    /// — a connection that died without a FIN. Only `get` is reachable from
    /// [`Storage::get_to_file`].
    #[derive(Debug)]
    struct StallingStore;

    impl std::fmt::Display for StallingStore {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "StallingStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for StallingStore {
        async fn get_opts(
            &self,
            location: &ObjectPath,
            _options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            let first_chunk = Bytes::from_static(b"the first and only chunk");
            let silent_after_one_chunk = futures::stream::once(async move { Ok(first_chunk) })
                .chain(futures::stream::pending());
            Ok(object_store::GetResult {
                payload: object_store::GetResultPayload::Stream(Box::pin(silent_after_one_chunk)),
                meta: object_store::ObjectMeta {
                    location: location.clone(),
                    last_modified: std::time::SystemTime::UNIX_EPOCH.into(),
                    size: u64::MAX,
                    e_tag: None,
                    version: None,
                },
                range: 0..u64::MAX,
                attributes: object_store::Attributes::default(),
            })
        }

        async fn put_opts(
            &self,
            _location: &ObjectPath,
            _payload: object_store::PutPayload,
            _options: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            unreachable!("get_to_file never writes objects")
        }

        async fn put_multipart_opts(
            &self,
            _location: &ObjectPath,
            _options: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            unreachable!("get_to_file never writes objects")
        }

        fn delete_stream(
            &self,
            _locations: BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> BoxStream<'static, object_store::Result<ObjectPath>> {
            unreachable!("get_to_file never deletes objects")
        }

        fn list(
            &self,
            _prefix: Option<&ObjectPath>,
        ) -> BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
            unreachable!("get_to_file never lists objects")
        }

        async fn list_with_delimiter(
            &self,
            _prefix: Option<&ObjectPath>,
        ) -> object_store::Result<object_store::ListResult> {
            unreachable!("get_to_file never lists objects")
        }

        async fn copy_opts(
            &self,
            _from: &ObjectPath,
            _to: &ObjectPath,
            _options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            unreachable!("get_to_file never copies objects")
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_silent_download_stream_is_reissued_then_fails_loud_instead_of_pending_forever() {
        let scratch_dir = tempfile::tempdir().expect("scratch dir");
        let mut storage = Storage::open_local_for_tests(scratch_dir.path());
        storage.store = Arc::new(StallingStore);

        let destination = scratch_dir.path().join("video.mp4");
        let outcome = storage.get_to_file("videos/video.mp4", &destination).await;

        match outcome {
            Err(StorageError::StreamStalled {
                key,
                attempts,
                last_attempt_bytes,
            }) => {
                assert_eq!(key, "videos/video.mp4");
                assert_eq!(attempts, STREAM_DOWNLOAD_ATTEMPTS);
                assert_eq!(last_attempt_bytes, b"the first and only chunk".len() as u64);
            }
            other => panic!("expected StreamStalled, got {other:?}"),
        }
        assert!(
            !destination.exists(),
            "a stalled download must never leave a completed-looking file"
        );
    }

    /// An object store whose GET never completes — a wedged RPC (connection
    /// established, response never arriving). Only `get_opts` is reachable
    /// from [`Storage::get_bytes`].
    #[derive(Debug)]
    struct WedgedStore;

    impl std::fmt::Display for WedgedStore {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "WedgedStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for WedgedStore {
        async fn get_opts(
            &self,
            _location: &ObjectPath,
            _options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            std::future::pending().await
        }

        async fn put_opts(
            &self,
            _location: &ObjectPath,
            _payload: object_store::PutPayload,
            _options: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            unreachable!("get_bytes never writes objects")
        }

        async fn put_multipart_opts(
            &self,
            _location: &ObjectPath,
            _options: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            unreachable!("get_bytes never writes objects")
        }

        fn delete_stream(
            &self,
            _locations: BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> BoxStream<'static, object_store::Result<ObjectPath>> {
            unreachable!("get_bytes never deletes objects")
        }

        fn list(
            &self,
            _prefix: Option<&ObjectPath>,
        ) -> BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
            unreachable!("get_bytes never lists objects")
        }

        async fn list_with_delimiter(
            &self,
            _prefix: Option<&ObjectPath>,
        ) -> object_store::Result<object_store::ListResult> {
            unreachable!("get_bytes never lists objects")
        }

        async fn copy_opts(
            &self,
            _from: &ObjectPath,
            _to: &ObjectPath,
            _options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            unreachable!("get_bytes never copies objects")
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_wedged_rpc_fails_with_a_named_deadline_instead_of_pending_forever() {
        let root = crate::parse_storage_root("gs://test-bucket/prefix").expect("gcs root parses");
        let mut storage = Storage::open(&root, &GcsAuth::Default).expect("open gcs storage");
        storage.store = Arc::new(WedgedStore);

        let outcome = storage.get_bytes("markers/chunks/00001.json").await;

        match outcome {
            Err(StorageError::OperationDeadlineExceeded {
                operation,
                key,
                deadline_secs,
            }) => {
                assert_eq!(operation, "get_bytes");
                assert_eq!(key, "markers/chunks/00001.json");
                assert_eq!(deadline_secs, OPERATION_DEADLINE.as_secs());
            }
            other => panic!("expected OperationDeadlineExceeded, got {other:?}"),
        }
    }

    #[test]
    fn object_revision_comparison_falls_back_to_content_without_backend_tokens() {
        let first_revision = VersionedValue {
            value: serde_json::json!({ "build": "first" }),
            version: UpdateVersion {
                e_tag: None,
                version: None,
            },
            serialized_bytes: br#"{"build":"first"}"#.to_vec(),
        };
        let same_revision_with_another_value_type = VersionedValue {
            value: "the decoded value does not define identity",
            version: UpdateVersion {
                e_tag: None,
                version: None,
            },
            serialized_bytes: br#"{"build":"first"}"#.to_vec(),
        };
        let replaced_revision = VersionedValue {
            value: serde_json::json!({ "build": "second" }),
            version: UpdateVersion {
                e_tag: None,
                version: None,
            },
            serialized_bytes: br#"{"build":"second"}"#.to_vec(),
        };

        assert!(
            first_revision.represents_same_object_version(&same_revision_with_another_value_type)
        );
        assert!(!first_revision.represents_same_object_version(&replaced_revision));
    }

    #[tokio::test]
    async fn object_revision_changes_when_local_object_contents_change() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open_local_for_tests(temp_dir.path());
        assert!(
            storage
                .object_revision("artifact.json")
                .await
                .expect("read missing revision")
                .is_none()
        );

        storage
            .put_bytes("artifact.json", b"first".to_vec())
            .await
            .expect("write first revision");
        let first_revision = storage
            .object_revision("artifact.json")
            .await
            .expect("read first revision")
            .expect("first revision exists");
        assert_eq!(
            storage
                .object_revision("artifact.json")
                .await
                .expect("reread first revision")
                .expect("first revision still exists"),
            first_revision
        );

        storage
            .put_bytes("artifact.json", b"replacement contents".to_vec())
            .await
            .expect("write replacement revision");
        let replacement_revision = storage
            .object_revision("artifact.json")
            .await
            .expect("read replacement revision")
            .expect("replacement revision exists");
        assert_ne!(first_revision, replacement_revision);
    }

    #[tokio::test]
    async fn atomic_json_write_replaces_malformed_existing_object() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open_local_for_tests(temp_dir.path());
        storage
            .put_bytes("manifest.json", b"{truncated".to_vec())
            .await
            .expect("seed malformed object");

        let replacement = serde_json::json!({ "complete": true });
        storage
            .put_json_atomically("manifest.json", &replacement)
            .await
            .expect("atomically replace malformed object");

        assert_eq!(
            storage
                .get_json::<serde_json::Value>("manifest.json")
                .await
                .expect("read replacement"),
            Some(replacement)
        );
    }

    #[test]
    fn resolve_byte_range_clamps_and_rejects_per_http_semantics() {
        // total = 10 bytes -> valid offsets 0..=9.
        assert_eq!(
            resolve_byte_range(ByteRangeSpec::Inclusive { start: 2, end: 5 }, 10),
            Some((2, 5))
        );
        // End past the last byte is clamped, not rejected.
        assert_eq!(
            resolve_byte_range(ByteRangeSpec::Inclusive { start: 8, end: 99 }, 10),
            Some((8, 9))
        );
        assert_eq!(
            resolve_byte_range(ByteRangeSpec::From { start: 7 }, 10),
            Some((7, 9))
        );
        assert_eq!(
            resolve_byte_range(ByteRangeSpec::Suffix { length: 3 }, 10),
            Some((7, 9))
        );
        // Suffix longer than the object returns the whole object.
        assert_eq!(
            resolve_byte_range(ByteRangeSpec::Suffix { length: 99 }, 10),
            Some((0, 9))
        );
        // Start at/after the end, reversed bounds, empty object, and a
        // zero-length suffix are all unsatisfiable.
        assert_eq!(
            resolve_byte_range(ByteRangeSpec::Inclusive { start: 10, end: 12 }, 10),
            None
        );
        assert_eq!(
            resolve_byte_range(ByteRangeSpec::Inclusive { start: 5, end: 4 }, 10),
            None
        );
        assert_eq!(
            resolve_byte_range(ByteRangeSpec::From { start: 0 }, 0),
            None
        );
        assert_eq!(
            resolve_byte_range(ByteRangeSpec::Suffix { length: 0 }, 10),
            None
        );
    }

    #[tokio::test]
    async fn get_range_streams_whole_object_and_sub_ranges() {
        let scratch = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open_local_for_tests(scratch.path());
        storage
            .put_bytes("clip.bin", b"0123456789".to_vec())
            .await
            .expect("write object");

        // Whole object.
        let RangeReadOutcome::Read(full) = storage.get_range("clip.bin", None).await.expect("full")
        else {
            panic!("expected a full read");
        };
        assert_eq!((full.total_size, full.start, full.end), (10, 0, 9));
        let full_bytes = collect_stream(full.stream).await;
        assert_eq!(full_bytes, b"0123456789");

        // Sub-range bytes=2-5.
        let RangeReadOutcome::Read(part) = storage
            .get_range(
                "clip.bin",
                Some(ByteRangeSpec::Inclusive { start: 2, end: 5 }),
            )
            .await
            .expect("range")
        else {
            panic!("expected a ranged read");
        };
        assert_eq!((part.total_size, part.start, part.end), (10, 2, 5));
        let part_bytes = collect_stream(part.stream).await;
        assert_eq!(part_bytes, b"2345");

        let RangeReadOutcome::Read(open_ended) = storage
            .get_range("clip.bin", Some(ByteRangeSpec::From { start: 7 }))
            .await
            .expect("open-ended range")
        else {
            panic!("expected an open-ended ranged read");
        };
        assert_eq!(
            (open_ended.total_size, open_ended.start, open_ended.end),
            (10, 7, 9)
        );
        let open_ended_bytes = collect_stream(open_ended.stream).await;
        assert_eq!(open_ended_bytes, b"789");

        let RangeReadOutcome::Read(suffix) = storage
            .get_range("clip.bin", Some(ByteRangeSpec::Suffix { length: 3 }))
            .await
            .expect("suffix range")
        else {
            panic!("expected a suffix ranged read");
        };
        assert_eq!((suffix.total_size, suffix.start, suffix.end), (10, 7, 9));
        let suffix_bytes = collect_stream(suffix.stream).await;
        assert_eq!(suffix_bytes, b"789");

        let RangeReadOutcome::Read(clamped) = storage
            .get_range(
                "clip.bin",
                Some(ByteRangeSpec::Inclusive { start: 8, end: 99 }),
            )
            .await
            .expect("range with an end beyond the object")
        else {
            panic!("expected a clamped ranged read");
        };
        assert_eq!((clamped.total_size, clamped.start, clamped.end), (10, 8, 9));
        let clamped_bytes = collect_stream(clamped.stream).await;
        assert_eq!(clamped_bytes, b"89");
    }

    /// Drains a byte stream into one buffer (`Bytes` is not `Extend`, so we fold
    /// chunk slices into a `Vec`).
    async fn collect_stream(stream: BoxStream<'static, Result<Bytes, StorageError>>) -> Vec<u8> {
        stream
            .try_fold(Vec::new(), |mut buffer, chunk| async move {
                buffer.extend_from_slice(&chunk);
                Ok(buffer)
            })
            .await
            .expect("collect stream")
    }

    #[tokio::test]
    async fn get_range_reports_missing_and_unsatisfiable_outcomes() {
        let scratch = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open_local_for_tests(scratch.path());
        storage
            .put_bytes("clip.bin", b"0123456789".to_vec())
            .await
            .expect("write object");

        assert!(matches!(
            storage
                .get_range("missing.bin", None)
                .await
                .expect("missing"),
            RangeReadOutcome::NotFound
        ));
        assert!(matches!(
            storage
                .get_range("clip.bin", Some(ByteRangeSpec::From { start: 999 }))
                .await
                .expect("oob"),
            RangeReadOutcome::Unsatisfiable { total_size: 10 }
        ));
        assert!(matches!(
            storage
                .get_range("clip.bin", Some(ByteRangeSpec::Suffix { length: 0 }))
                .await
                .expect("empty suffix"),
            RangeReadOutcome::Unsatisfiable { total_size: 10 }
        ));
    }
}

//! Storage abstraction for pareto: one async object API over either a local
//! directory or a Google Cloud Storage bucket/prefix, so a cloud deployment can
//! be stateless and keep datasets and indexes in a bucket.
//!
//! # Boundary parsing
//!
//! A root URI is parsed ONCE at the boundary into a typed [`StorageRoot`]
//! ([`parse_storage_root`]); the rest of the program branches on the variant
//! instead of re-inspecting a string. [`Storage::open`] turns a root plus a
//! [`GcsAuth`] mode into a handle whose keys are forward-slash paths relative to
//! the root/prefix.
//!
//! ```no_run
//! use pareto_storage::{parse_storage_root, GcsAuth, Storage};
//!
//! # async fn run() -> Result<(), pareto_storage::StorageError> {
//! // Local in dev; `gs://bucket/prefix` in prod — same API either way.
//! let root = parse_storage_root("gs://my-bucket/datasets")?;
//! let storage = Storage::open(&root, &GcsAuth::Default)?;
//! storage.put_bytes("acme/manifest.json", b"{}".to_vec()).await?;
//! let manifest = storage.get_bytes("acme/manifest.json").await?; // Some(bytes)
//! # let _ = manifest;
//! # Ok(())
//! # }
//! ```
//!
//! # `LanceDB` tables
//!
//! [`Storage::lance_table_uri`] returns the URI to hand to `lancedb::connect`
//! for a table directory under the root. For GCS, connect with the
//! `google_storage_token` storage option carrying a bearer token (see the
//! crate tests for the exact wiring) — that is what routes lance through the
//! same bucket this abstraction writes to.

mod auth;
mod error;
pub mod limits;
mod root;
mod storage;

pub use auth::{GCP_ACCESS_TOKEN_ENV_VAR, GcsAuth, gcs_auth_from_env};
pub use error::StorageError;
pub use root::{StorageRoot, parse_storage_root};
pub use storage::{
    ByteRangeSpec, ConditionalPutOutcome, DirListing, DirObject, FetchOutcome, ObjectRangeRead,
    ObjectRevision, PutOutcome, RangeReadOutcome, Storage, VersionedValue,
};

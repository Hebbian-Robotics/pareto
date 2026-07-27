//! The single coordination point for every deadline and retry budget in the
//! storage stack.
//!
//! Historically the pareto GCS retry window, lance's internal client retries,
//! caller-side step timeouts, and activity-level timeouts were tuned
//! independently and raced one another: a failing operation could be chopped
//! mid-retry (masking its real error) or retry far past every liveness bound
//! (wedging a worker). Every bound below exists in one inequality, enforced
//! together:
//!
//! ```text
//! GCS_RETRY_TIMEOUT < OPERATION_DEADLINE < lance step timeout < activity start-to-close
//!      (120 s)            (180 s)             (>= 240 s)          (hours, per activity)
//! ```
//!
//! - A pareto GCS operation exhausts its retries — surfacing the REAL error —
//!   before [`OPERATION_DEADLINE`] cuts it off mid-retry.
//! - lance builds its own internal `object_store` client that this crate's
//!   configuration cannot reach; it keeps the `object_store` crate's default
//!   retry envelope (~180 s total). Every caller-side bound around a lance
//!   round-trip must EXCEED that envelope, or a retried-then-failed lance RPC
//!   reports a bare timeout instead of its cause.
//!   COORDINATE: `crates/index-ingest/src/step_limits.rs`
//!   (`DEFAULT_STEP_TIMEOUT`).
//! - The per-activity start-to-close (`crates/temporal`) is the final backstop
//!   and must exceed every per-step bound.
//!
//! The per-operation deadline is enforced INSIDE [`crate::Storage`] (not at
//! call sites) so no caller can forget to bound a storage round-trip — an
//! unbounded listing left in one caller is exactly how a wedged RPC once held
//! a worker for hours.

use std::time::Duration;

/// Deadline for one storage operation (a get, a put, a copy, a head, one page
/// of a listing). Guards a wedged RPC — connection established, response never
/// completes — which request-level timeouts (headers only) and the retry
/// envelope cannot catch on their own. Enforced inside [`crate::Storage`] for
/// GCS roots; local roots have no wedged-RPC failure mode and are exempt.
pub const OPERATION_DEADLINE: Duration = Duration::from_mins(3);

/// Retries for one logical GCS operation before it fails with its real error.
/// Sized with [`GCS_RETRY_TIMEOUT`] so exhaustion happens INSIDE
/// [`OPERATION_DEADLINE`].
pub(crate) const GCS_MAX_RETRIES: usize = 8;

/// Total retry window for one logical GCS operation. Must stay below
/// [`OPERATION_DEADLINE`] — see the module inequality.
pub(crate) const GCS_RETRY_TIMEOUT: Duration = Duration::from_mins(2);

/// Concurrent object deletes inside one [`crate::Storage::delete_prefix`].
/// Deletes are independent and idempotent; this bounds backend fan-out while
/// keeping a multi-hundred-thousand-object prefix removal from serializing on
/// per-object round-trips. Each delete still runs under
/// [`OPERATION_DEADLINE`].
pub(crate) const PREFIX_DELETE_CONCURRENCY: usize = 32;

/// No bytes for this long on one streamed download = a dead connection.
/// `object_store`'s request timeout only covers up to the response HEADERS;
/// the body stream can otherwise pend forever on a connection that died
/// without a FIN (observed wedging whole ingest shards). The stalled attempt
/// is dropped and the download re-issued.
pub(crate) const STREAM_CHUNK_INACTIVITY_TIMEOUT: Duration = Duration::from_mins(1);

/// Full re-issues of one streamed download before
/// [`crate::StorageError::StreamStalled`].
pub(crate) const STREAM_DOWNLOAD_ATTEMPTS: u32 = 5;

#[cfg(test)]
mod tests {
    use super::*;

    /// The module-doc inequality, executable: retries exhaust inside the
    /// per-operation deadline.
    #[test]
    fn gcs_retry_envelope_fits_inside_the_operation_deadline() {
        assert!(GCS_RETRY_TIMEOUT < OPERATION_DEADLINE);
    }
}

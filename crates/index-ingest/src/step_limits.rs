//! Deadlines for individual object-store/Lance build steps.
//!
//! A dead connection inside one storage round trip has wedged whole workers
//! for hours (idle CPU, no progress, nothing obviously stuck), burning the
//! activity's heartbeat budget instead of failing fast with a named culprit.
//! Every bounded step here fails as [`IndexError::StepTimeout`] carrying the
//! step name and context, which the worker classifies as transient.
//!
//! Long data-movement steps (multi-million-row shard appends, ANN index
//! builds) are deliberately NOT bounded here: their legitimate duration is
//! unbounded in table size, and a genuinely wedged one is killed by the
//! activity heartbeat-liveness mechanism instead.

use std::future::Future;
use std::sync::OnceLock;
use std::time::Duration;

use crate::error::IndexError;

/// Deadline for a single object-store/Lance build step (a commit, an object
/// put, a table open). Generous so a legitimately slow GCS moment never fails
/// a healthy build, yet far below the activity-level timeouts so a genuinely
/// wedged step fails fast and the activity retries from its durable state
/// instead of stalling. Override with `PARETO_INGEST_STEP_TIMEOUT_SECS`.
///
/// Must EXCEED lance's internal `object_store` retry envelope (~180 s crate
/// default — lance builds its own client that pareto's storage configuration
/// cannot reach), or a retried-then-failed lance RPC reports a bare step
/// timeout instead of its real error.
/// COORDINATE: `crates/storage/src/limits.rs` (the storage-stack inequality).
const DEFAULT_STEP_TIMEOUT: Duration = Duration::from_mins(4);
const STEP_TIMEOUT_ENV_VAR: &str = "PARETO_INGEST_STEP_TIMEOUT_SECS";

pub(crate) fn step_timeout() -> Duration {
    static STEP_TIMEOUT: OnceLock<Duration> = OnceLock::new();
    *STEP_TIMEOUT.get_or_init(|| {
        std::env::var(STEP_TIMEOUT_ENV_VAR)
            .ok()
            .and_then(|raw| raw.parse::<u64>().ok())
            .filter(|secs| *secs > 0)
            .map_or(DEFAULT_STEP_TIMEOUT, Duration::from_secs)
    })
}

/// Runs one object-store/Lance build step under [`step_timeout`], mapping an
/// elapsed deadline to a named [`IndexError::StepTimeout`]. A wedged commit
/// then fails fast with its culprit (step + context) instead of silently
/// stalling the whole build until the heartbeat timeout fires.
pub(crate) async fn with_step_timeout<F, T>(
    step: &'static str,
    context: impl FnOnce() -> String,
    operation: F,
) -> Result<T, IndexError>
where
    F: Future<Output = Result<T, IndexError>>,
{
    with_step_deadline(step, context, step_timeout(), operation).await
}

/// [`with_step_timeout`] with an explicit deadline, for steps whose legitimate
/// duration scales with table size (e.g. preparing/resuming the frames table
/// of a tens-of-millions-row build) rather than with one object-store round
/// trip.
pub(crate) async fn with_step_deadline<F, T>(
    step: &'static str,
    context: impl FnOnce() -> String,
    deadline: Duration,
    operation: F,
) -> Result<T, IndexError>
where
    F: Future<Output = Result<T, IndexError>>,
{
    // Boxed so every bounded step contributes a pointer (not its whole state
    // machine) to the caller's future — build_index wraps a dozen of these.
    match tokio::time::timeout(deadline, Box::pin(operation)).await {
        Ok(result) => result,
        Err(_elapsed) => Err(IndexError::StepTimeout {
            step,
            context: context(),
            timeout_secs: deadline.as_secs(),
        }),
    }
}

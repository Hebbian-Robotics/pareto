//! `GET /api/datasets/{id}/progress` — SSE stream of indexing progress.
//!
//! Two sources back the stream: the in-memory broadcast channel when this
//! process runs the build (low latency, per-frame events), and a poll over
//! the control plane's job view when another process (a remote worker) runs
//! it — the SSE surface is then a view over the job's episode-grained
//! heartbeat snapshots (refreshed at the heartbeat-recording cadence, roughly
//! every 24 seconds).

use std::convert::Infallible;
use std::time::Duration;

use axum::extract::{Path, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::stream::{self, BoxStream, Stream, StreamExt};
use pareto_index::IndexProgress;
use pareto_jobs::{JobStatus, ProjectedJobLifecycle};
use tokio::sync::broadcast;
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::wrappers::errors::BroadcastStreamRecvError;
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;

use crate::auth::{Authorized, ViewData};
use crate::dto::{ApiErrorBody, ProgressControlPayload};
use crate::error::ApiError;
use crate::events::PUBLIC_INDEXING_FAILURE_MESSAGE;
use crate::state::{AppState, DatasetRuntime, DerivedDatasetStatus, ProgressEvent};

/// Poll cadence of the job-view fallback stream. Progress freshness is bounded
/// by the control plane's heartbeat-recording cadence, so polling faster than
/// this buys nothing.
const JOB_VIEW_POLL_INTERVAL: Duration = Duration::from_secs(3);

type SseEventStream = BoxStream<'static, Result<Event, Infallible>>;

pub(crate) fn api_routes() -> OpenApiRouter<AppState> {
    OpenApiRouter::new().routes(routes!(dataset_progress))
}

/// SSE stream of indexing progress for one dataset.
///
/// While indexing runs, the latest progress snapshot is replayed first and
/// every `IndexProgress` event follows verbatim as JSON, with the SSE event
/// name set to the progress `type` (`started`, `episode_started`,
/// `frames_embedded`, `episode_finished`, `finished`). The stream closes
/// after a terminal `finished` or `failed` event. When the dataset is not
/// indexing, a single `status` event is sent and the stream closes.
#[utoipa::path(
    get,
    path = "/api/datasets/{id}/progress",
    params(("id" = String, Path, description = "Dataset id")),
    responses(
        (
            status = 200,
            description = "Server-sent events: `IndexProgress` JSON payloads named by their `type`, \
                           a terminal `failed` event on build failure, or one `status` event when not indexing",
            content_type = "text/event-stream"
        ),
        (status = 404, description = "Unknown dataset id", body = ApiErrorBody)
    ),
    tag = "datasets"
)]
pub(crate) async fn dataset_progress(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    Path(dataset_id): Path<String>,
) -> Result<Response, ApiError> {
    let scope = authorization.scope();
    let dataset = authorization.scoped_dataset_id(&dataset_id)?;
    state.require_dataset(&dataset).await?;

    let latest_ingest_job = match state.latest_ingest_job(&dataset).await {
        Ok(latest_ingest_job) => latest_ingest_job,
        Err(job_store_error) => {
            // A local channel is still useful during a control-plane outage.
            // Once the store is readable again, attempt-aware reconciliation
            // below prevents an old local terminal state from taking over.
            match state.runtime_of(&dataset) {
                Some(DatasetRuntime::Indexing(indexing_handle)) => {
                    let receiver = indexing_handle.progress_sender.subscribe();
                    let snapshot = indexing_handle.latest_snapshot();
                    return Ok(Sse::new(indexing_progress_stream(snapshot, receiver))
                        .keep_alive(KeepAlive::default())
                        .into_response());
                }
                Some(DatasetRuntime::Failed { .. }) => {
                    return Ok(Sse::new(single_status_stream(
                        "failed",
                        Some(PUBLIC_INDEXING_FAILURE_MESSAGE.to_owned()),
                    ))
                    .keep_alive(KeepAlive::default())
                    .into_response());
                }
                None => return Err(job_store_error),
            }
        }
    };

    let event_stream: SseEventStream = if let Some(live_job) = latest_ingest_job
        .filter(|job| matches!(job.status(), JobStatus::Queued | JobStatus::Running))
    {
        match state.runtime_for_ingest_job(&live_job) {
            Some(DatasetRuntime::Indexing(indexing_handle)) => {
                let receiver = indexing_handle.progress_sender.subscribe();
                let snapshot = indexing_handle.latest_snapshot();
                indexing_progress_stream(snapshot, receiver).boxed()
            }
            Some(DatasetRuntime::Failed { .. }) => {
                single_status_stream("failed", Some(PUBLIC_INDEXING_FAILURE_MESSAGE.to_owned()))
                    .boxed()
            }
            None => {
                // The build belongs to another process, or this process only
                // has a stale runtime from an older attempt. Poll the control
                // plane instead of exposing that stale runtime.
                job_view_progress_stream(state.clone(), scope.clone(), live_job.id).boxed()
            }
        }
    } else {
        match state.derive_dataset_status(&dataset).await {
            DerivedDatasetStatus::Failed { .. } => {
                single_status_stream("failed", Some(PUBLIC_INDEXING_FAILURE_MESSAGE.to_owned()))
                    .boxed()
            }
            DerivedDatasetStatus::Indexed { .. } => single_status_stream("indexed", None).boxed(),
            DerivedDatasetStatus::Unindexed => single_status_stream("unindexed", None).boxed(),
            DerivedDatasetStatus::Indexing { .. } => {
                // A job can be admitted between the first durable read and
                // the derived-status read. Re-resolve its id once; otherwise
                // send a finite status event and let polling reconnect.
                if let Some(live_job) = state.live_ingest_job(&dataset).await? {
                    job_view_progress_stream(state.clone(), scope.clone(), live_job.id).boxed()
                } else {
                    single_status_stream("indexing", None).boxed()
                }
            }
        }
    };
    Ok(Sse::new(event_stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// The live progress stream: replay the snapshot, then forward broadcast
/// events until (and including) a terminal one.
fn indexing_progress_stream(
    snapshot: Option<IndexProgress>,
    receiver: broadcast::Receiver<ProgressEvent>,
) -> impl Stream<Item = Result<Event, Infallible>> + Send {
    let replayed_snapshot = stream::iter(snapshot.map(ProgressEvent::Progress));
    let live_events = BroadcastStream::new(receiver).filter_map(|received| async move {
        match received {
            Ok(progress_event) => Some(progress_event),
            Err(BroadcastStreamRecvError::Lagged(skipped_events)) => {
                tracing::warn!(
                    skipped_events,
                    "SSE subscriber lagged behind indexing progress; skipping ahead"
                );
                None
            }
        }
    });
    replayed_snapshot
        .chain(live_events)
        // A terminal event must be DELIVERED and then close the stream, so a
        // plain (exclusive) `take_while` on the event itself would swallow
        // it: follow each terminal event with a `None` marker and stop there,
        // never polling the broadcast again.
        .flat_map(|progress_event| {
            let closes_stream = progress_event_is_terminal(&progress_event);
            stream::iter(std::iter::once(Some(progress_event)).chain(closes_stream.then_some(None)))
        })
        .take_while(|marker| futures::future::ready(marker.is_some()))
        .filter_map(|marker| async move {
            marker.map(|progress_event| match progress_event {
                ProgressEvent::Progress(progress) => Ok(progress_sse_event(&progress)),
                ProgressEvent::BuildFailed { error: _ } => Ok(failed_sse_event()),
            })
        })
}

fn progress_event_is_terminal(progress_event: &ProgressEvent) -> bool {
    match progress_event {
        ProgressEvent::Progress(progress) => matches!(progress, IndexProgress::Finished { .. }),
        ProgressEvent::BuildFailed { error: _ } => true,
    }
}

/// State carried between polls of the job-view fallback stream.
struct JobViewPoll {
    state: AppState,
    scope: pareto_api_types::DataScope,
    job_id: String,
    /// The last snapshot already sent, so an unchanged view emits nothing.
    last_snapshot: Option<serde_json::Value>,
}

/// Streams a remote build's progress by polling its control-plane view every
/// [`JOB_VIEW_POLL_INTERVAL`]: each NEW episode-grained snapshot becomes one
/// SSE event, a failed/cancelled terminal state becomes a `failed` event, and
/// the stream closes once the job is terminal.
fn job_view_progress_stream(
    state: AppState,
    scope: pareto_api_types::DataScope,
    job_id: String,
) -> impl Stream<Item = Result<Event, Infallible>> + Send {
    let initial_poll = Some(JobViewPoll {
        state,
        scope,
        job_id,
        last_snapshot: None,
    });
    stream::unfold(initial_poll, |poll_state| async move {
        let mut poll = poll_state?;
        loop {
            // A vanished job or a control-plane failure ends the stream; the
            // client reconnects and lands on the plain status branch.
            let Ok(Some(job)) = poll.state.job_view(&poll.scope, &poll.job_id).await else {
                return None;
            };
            let fresh_snapshot = job
                .progress_or_result()
                .cloned()
                .filter(|snapshot| poll.last_snapshot.as_ref() != Some(snapshot));

            match &job.lifecycle {
                ProjectedJobLifecycle::Failed { .. } | ProjectedJobLifecycle::Cancelled { .. } => {
                    return Some((Ok(failed_sse_event()), None));
                }
                ProjectedJobLifecycle::Succeeded { .. } => {
                    let final_event = fresh_snapshot.as_ref().map_or_else(
                        || {
                            Event::default()
                                .event("status")
                                .data(r#"{"type":"status","status":"indexed"}"#)
                        },
                        snapshot_sse_event,
                    );
                    return Some((Ok(final_event), None));
                }
                ProjectedJobLifecycle::Queued | ProjectedJobLifecycle::Running { .. } => {
                    if let Some(snapshot) = fresh_snapshot {
                        let event = snapshot_sse_event(&snapshot);
                        poll.last_snapshot = Some(snapshot);
                        return Some((Ok(event), Some(poll)));
                    }
                }
            }
            tokio::time::sleep(JOB_VIEW_POLL_INTERVAL).await;
        }
    })
}

/// Renders a persisted progress snapshot as an SSE event: a parseable
/// [`IndexProgress`] gets its usual typed event, anything else falls back to
/// a generic `progress` event carrying the raw JSON.
fn snapshot_sse_event(snapshot: &serde_json::Value) -> Event {
    match serde_json::from_value::<IndexProgress>(snapshot.clone()) {
        Ok(progress) => progress_sse_event(&progress),
        Err(_) => Event::default()
            .event("progress")
            .data(snapshot.to_string()),
    }
}

/// The `IndexProgress` JSON verbatim, with the SSE event name set to the
/// progress `type` tag.
fn progress_sse_event(progress: &IndexProgress) -> Event {
    let payload = serde_json::to_string(progress).expect("IndexProgress serializes to JSON");
    Event::default()
        .event(progress_event_name(progress))
        .data(payload)
}

fn progress_event_name(progress: &IndexProgress) -> &'static str {
    match progress {
        IndexProgress::Started { .. } => "started",
        IndexProgress::EpisodeStarted { .. } => "episode_started",
        IndexProgress::FramesEmbedded { .. } => "frames_embedded",
        IndexProgress::EpisodeFinished { .. } => "episode_finished",
        IndexProgress::Finished { .. } => "finished",
    }
}

fn failed_sse_event() -> Event {
    let payload = ProgressControlPayload::Failed {
        error: PUBLIC_INDEXING_FAILURE_MESSAGE.to_owned(),
    };
    Event::default()
        .event("failed")
        .data(serde_json::to_string(&payload).expect("progress control payload serializes"))
}

/// One `status` event (`indexed` | `unindexed` | `indexing` | `failed`) and
/// then EOF.
fn single_status_stream(
    status: &'static str,
    error: Option<String>,
) -> impl Stream<Item = Result<Event, Infallible>> + Send {
    let payload = ProgressControlPayload::Status {
        status: status.to_owned(),
        error,
    };
    let event = Event::default()
        .event("status")
        .data(serde_json::to_string(&payload).expect("progress control payload serializes"));
    stream::iter([Ok(event)])
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::body::to_bytes;
    use pareto_embed::MockEmbedder;
    use pareto_jobs::{
        InMemoryCatalog, InMemoryJobControlPlane, JobControlPlane, JobKind, JobStatus, JobView,
        ProjectedJobLifecycle,
    };

    use super::*;

    fn public_dataset(dataset_id: &str) -> pareto_api_types::ScopedDatasetId {
        super::super::scoped_dataset_id(&pareto_api_types::DataScope::Public, dataset_id)
            .expect("valid test dataset id")
    }
    use crate::WriteAccess;
    use crate::state::IngestExecutionIdentity;

    /// Builds test state while keeping a handle onto the in-memory control
    /// plane so tests can fabricate durable job states through its
    /// `#[doc(hidden)]` mutators (no executor is bound; started jobs sit
    /// Queued).
    async fn test_state_with_control_plane(
        data_dir: &std::path::Path,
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
    /// (`ingest-{dataset}`) — the only id `AppState::latest_ingest_job`
    /// describes.
    fn fabricated_ingest_job_view(
        dataset_id: &str,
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
        JobView {
            dataset: public_dataset(dataset_id),
            id: format!("ingest-{dataset_id}"),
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

    #[test]
    fn progress_event_names_match_the_serialized_type_tag() {
        let progress_events = [
            IndexProgress::Started {
                total_episodes: 1,
                cameras: vec!["observation.images.up".to_owned()],
            },
            IndexProgress::EpisodeStarted { episode_index: 0 },
            IndexProgress::FramesEmbedded {
                frames_done: 1,
                frames_total_estimate: 8,
            },
            IndexProgress::EpisodeFinished {
                episode_index: 0,
                frames: 8,
            },
            IndexProgress::Finished { frames_indexed: 8 },
        ];
        for progress in &progress_events {
            let serialized = serde_json::to_value(progress).unwrap();
            assert_eq!(
                serialized["type"].as_str().unwrap(),
                progress_event_name(progress),
                "event name must equal the serde type tag"
            );
        }
    }

    #[tokio::test]
    async fn a_remote_failed_ingest_is_returned_by_the_progress_endpoint() {
        let data_directory = tempfile::tempdir().expect("temporary data directory");
        let (state, control_plane) = test_state_with_control_plane(data_directory.path()).await;
        let dataset_id = state
            .register_dataset_root(
                &pareto_api_types::DataScope::Public,
                std::path::Path::new("/datasets/folding"),
                None,
            )
            .await
            .expect("register dataset");
        let mut failed_job = fabricated_ingest_job_view(&dataset_id, JobStatus::Failed, "run-1", 1);
        failed_job.lifecycle = ProjectedJobLifecycle::Failed {
            attempts: 1,
            error: Some("remote build failed".to_owned()),
        };
        control_plane.upsert_view(failed_job);
        state
            .invalidate_cached_ingest_status(&public_dataset(&dataset_id))
            .await;

        let response = dataset_progress(
            Authorized::<ViewData>::for_test(),
            State(state),
            Path(dataset_id),
        )
        .await
        .expect("open progress response");
        let response_body = to_bytes(response.into_body(), 4096)
            .await
            .expect("read finite status event");
        let response_text = String::from_utf8(response_body.to_vec()).expect("utf-8 SSE");
        assert!(response_text.contains("event: status"));
        assert!(response_text.contains(r#""status":"failed""#));
        assert!(response_text.contains(PUBLIC_INDEXING_FAILURE_MESSAGE));
        assert!(!response_text.contains("remote build failed"));
    }

    #[tokio::test]
    async fn a_remote_cancelled_ingest_stream_emits_failed_instead_of_indexed() {
        let data_directory = tempfile::tempdir().expect("temporary data directory");
        let (state, control_plane) = test_state_with_control_plane(data_directory.path()).await;
        let dataset_id = state
            .register_dataset_root(
                &pareto_api_types::DataScope::Public,
                std::path::Path::new("/datasets/folding"),
                None,
            )
            .await
            .expect("register dataset");
        let job_id = format!("ingest-{dataset_id}");
        control_plane.upsert_view(fabricated_ingest_job_view(
            &dataset_id,
            JobStatus::Running,
            "run-1",
            1,
        ));
        control_plane
            .cancel_job(&job_id)
            .await
            .expect("cancel remote ingest");

        let response = Sse::new(job_view_progress_stream(
            state,
            pareto_api_types::DataScope::Public,
            job_id,
        ))
        .into_response();
        let response_body = to_bytes(response.into_body(), 4096)
            .await
            .expect("read finite cancelled event");
        let response_text = String::from_utf8(response_body.to_vec()).expect("utf-8 SSE");
        assert!(response_text.contains("event: failed"));
        assert!(response_text.contains(PUBLIC_INDEXING_FAILURE_MESSAGE));
        assert!(!response_text.contains(r#""status":"indexed""#));
    }

    #[tokio::test]
    async fn a_durable_retry_failure_hides_both_durable_and_stale_error_details() {
        let data_directory = tempfile::tempdir().expect("temporary data directory");
        let (state, control_plane) = test_state_with_control_plane(data_directory.path()).await;
        let dataset_id = state
            .register_dataset_root(
                &pareto_api_types::DataScope::Public,
                std::path::Path::new("/datasets/folding"),
                None,
            )
            .await
            .expect("register dataset");
        let ingest_job_id = format!("ingest-{dataset_id}");

        // First attempt: a local build that fails, leaving a stale Failed
        // runtime entry carrying its raw error.
        control_plane.upsert_view(fabricated_ingest_job_view(
            &dataset_id,
            JobStatus::Running,
            "run-1",
            1,
        ));
        let first_attempt_handle = state.ensure_indexing_handle(
            &public_dataset(&dataset_id),
            IngestExecutionIdentity::for_test_first_attempt("run-1"),
        );
        state.finish_indexing_failure(
            &public_dataset(&dataset_id),
            &first_attempt_handle,
            "stale local failure".to_owned(),
        );

        // Retry delivery (attempt 2) fails durably with its own error.
        control_plane.set_running(&ingest_job_id, 2);
        control_plane.fail(&ingest_job_id, "authoritative retry failure");
        state
            .invalidate_cached_ingest_status(&public_dataset(&dataset_id))
            .await;

        let response = dataset_progress(
            Authorized::<ViewData>::for_test(),
            State(state),
            Path(dataset_id),
        )
        .await
        .expect("open progress response");
        let response_body = to_bytes(response.into_body(), 4096)
            .await
            .expect("read finite status event");
        let response_text = String::from_utf8(response_body.to_vec()).expect("utf-8 SSE");
        assert!(response_text.contains(r#""status":"failed""#));
        assert!(response_text.contains(PUBLIC_INDEXING_FAILURE_MESSAGE));
        assert!(!response_text.contains("authoritative retry failure"));
        assert!(!response_text.contains("stale local failure"));
    }
}

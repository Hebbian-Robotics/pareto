//! Global activity event bus: every mutating or notable operation emits one
//! [`EventEnvelope`] onto a process-wide broadcast channel, which
//! `GET /api/events` streams as SSE.
//!
//! # Delivery contract
//!
//! - `seq` is a per-process counter starting at 1 and strictly increasing in
//!   emission order (envelopes arrive on the stream in `seq` order).
//! - There is NO replay: subscribers only see events emitted after they
//!   subscribed, so agents must subscribe BEFORE acting.
//! - Slow subscribers that fall more than [`EVENT_CHANNEL_CAPACITY`] events
//!   behind skip ahead (a warning is logged); they never block emitters.
//! - Events do not survive a server restart (`seq` resets).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::FromRequestParts;
use axum::http::request::Parts;
use nutype::nutype;
use serde::Serialize;
use pareto_api_types::DataScope;
use tokio::sync::broadcast;
use utoipa::ToSchema;

/// Stable message for public indexing failure surfaces. Detailed executor
/// errors remain available in admin-gated job records and server logs.
pub const PUBLIC_INDEXING_FAILURE_MESSAGE: &str =
    "Indexing failed. An administrator can inspect the job record for details.";

/// Stable message for public export activity. Detailed executor errors remain
/// available in admin-gated export/job records and server logs.
pub const PUBLIC_EXPORT_FAILURE_MESSAGE: &str =
    "Export failed. An administrator can inspect the job record for details.";

use crate::dto::{AnnotationDto, EpisodeScoreDto, IndexProgressDto};

/// Version of the [`EventEnvelope`] wire format; bumped on breaking changes.
pub const EVENT_SCHEMA_VERSION: u32 = 2;

/// Capacity of the global event broadcast channel. Subscribers that fall
/// further behind than this lag and skip ahead.
const EVENT_CHANNEL_CAPACITY: usize = 1024;

/// Request header naming the acting agent/user; sanitized by
/// [`sanitize_actor`] and stamped onto every event the request emits.
pub const ACTOR_HEADER_NAME: &str = "x-pareto-actor";

/// Actor recorded when no `X-Pareto-Actor` header was sent.
const DEFAULT_ACTOR: &str = "api";

/// Longest actor string kept after sanitization.
const MAX_ACTOR_LENGTH: usize = 64;

/// One event on the global bus, as streamed by `GET /api/events` (the SSE
/// event name is the payload's `type` tag; the SSE data is this whole
/// envelope as JSON).
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct EventEnvelope {
    /// Envelope wire-format version; currently always `2`.
    pub schema_version: u32,
    /// Per-process sequence number, starting at 1 and strictly increasing in
    /// emission order. Resets when the server restarts.
    pub seq: u64,
    /// Unix timestamp in milliseconds when the event was emitted.
    pub unix_ms: u64,
    /// Sanitized `X-Pareto-Actor` header of the request that caused the
    /// event (`"api"` when the header was absent or blank).
    pub actor: String,
    /// Tenant scope in which the event occurred.
    pub scope: DataScope,
    /// The event payload, discriminated by its `type` tag.
    pub event: EventBody,
}

/// The typed payload of one [`EventEnvelope`], tagged by `type`.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventBody {
    /// A dataset root was registered (idempotent: re-registering an existing
    /// root emits this again with the same id).
    DatasetRegistered {
        /// Dataset id.
        id: String,
    },
    /// An indexing build was accepted and is starting.
    DatasetIndexStarted {
        /// Dataset id.
        id: String,
    },
    /// One indexing progress step (mirrors the per-dataset progress SSE).
    IndexProgress {
        /// Dataset id.
        id: String,
        progress: IndexProgressDto,
    },
    /// An indexing build finished; the dataset is searchable.
    DatasetIndexed {
        /// Dataset id.
        id: String,
        frames_indexed: u64,
    },
    /// An indexing build failed.
    DatasetIndexFailed {
        /// Dataset id.
        id: String,
        error: String,
    },
    /// A search completed successfully.
    SearchExecuted {
        dataset: String,
        query: String,
        camera: Option<String>,
        task_contains: Option<String>,
        task_exact: Option<String>,
        flagged_only: bool,
        /// Episodes returned by the search.
        episode_count: usize,
        /// Up to five best episodes with their scores, best first.
        top: Vec<EpisodeScoreDto>,
    },
    /// A dataset-level search completed successfully.
    DatasetSearchExecuted {
        query: String,
        /// Datasets returned by the search.
        dataset_count: usize,
    },
    /// An export job was created and queued.
    ExportCreated {
        export_id: String,
        dataset: String,
        episode_count: usize,
    },
    /// An export job finished successfully.
    ExportFinished { export_id: String },
    /// An export job failed.
    ExportFailed { export_id: String, error: String },
    /// An annotation was added to an episode.
    AnnotationAdded {
        dataset: String,
        annotation: AnnotationDto,
    },
    /// An annotation was removed (only emitted for an actual removal, not
    /// for a not-found no-op).
    AnnotationRemoved {
        dataset: String,
        /// Id of the removed annotation.
        id: String,
    },
    /// An analytics endpoint completed successfully.
    AnalyticsExecuted {
        verb: AnalyticsVerb,
        dataset: String,
        /// Small verb-specific result digest (counts / headline scores).
        summary: serde_json::Value,
    },
}

impl EventBody {
    /// The `type` tag of this payload, used as the SSE event name. Kept in
    /// lockstep with the serde tag (asserted by a test).
    #[must_use]
    pub fn event_name(&self) -> &'static str {
        match self {
            Self::DatasetRegistered { .. } => "dataset_registered",
            Self::DatasetIndexStarted { .. } => "dataset_index_started",
            Self::IndexProgress { .. } => "index_progress",
            Self::DatasetIndexed { .. } => "dataset_indexed",
            Self::DatasetIndexFailed { .. } => "dataset_index_failed",
            Self::SearchExecuted { .. } => "search_executed",
            Self::DatasetSearchExecuted { .. } => "dataset_search_executed",
            Self::ExportCreated { .. } => "export_created",
            Self::ExportFinished { .. } => "export_finished",
            Self::ExportFailed { .. } => "export_failed",
            Self::AnnotationAdded { .. } => "annotation_added",
            Self::AnnotationRemoved { .. } => "annotation_removed",
            Self::AnalyticsExecuted { .. } => "analytics_executed",
        }
    }
}

/// The analytics operation named by an `analytics_executed` event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum AnalyticsVerb {
    Similar,
    Dupes,
    Coverage,
    Consistency,
    ContactSheet,
}

/// The process-wide event bus: a broadcast channel plus the sequence
/// counter. Owned by `AppState`.
pub struct EventBus {
    sender: broadcast::Sender<EventEnvelope>,
    next_sequence_number: AtomicU64,
    /// Serializes seq assignment and send so subscribers observe envelopes
    /// in strict `seq` order even when handlers emit concurrently.
    emit_order_lock: Mutex<()>,
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new()
    }
}

impl EventBus {
    pub fn new() -> Self {
        let (sender, _initial_receiver) = broadcast::channel(EVENT_CHANNEL_CAPACITY);
        Self {
            sender,
            next_sequence_number: AtomicU64::new(0),
            emit_order_lock: Mutex::new(()),
        }
    }

    /// Stamps `seq`/`unix_ms` and broadcasts the envelope. A send error only
    /// means nobody is subscribed right now.
    pub fn emit(&self, scope: DataScope, actor: &str, event: EventBody) {
        let _emit_order_guard = self
            .emit_order_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let seq = self.next_sequence_number.fetch_add(1, Ordering::Relaxed) + 1;
        let envelope = EventEnvelope {
            schema_version: EVENT_SCHEMA_VERSION,
            seq,
            unix_ms: unix_timestamp_ms(),
            actor: actor.to_owned(),
            scope,
            event,
        };
        let _ = self.sender.send(envelope);
    }

    pub fn subscribe(&self) -> broadcast::Receiver<EventEnvelope> {
        self.sender.subscribe()
    }
}

fn unix_timestamp_ms() -> u64 {
    let millis_since_epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    u64::try_from(millis_since_epoch).unwrap_or(u64::MAX)
}

/// Cleans a raw `X-Pareto-Actor` header value: control characters are
/// dropped, the result is capped at [`MAX_ACTOR_LENGTH`] characters and
/// trimmed; a missing/blank/non-UTF-8 header becomes [`DEFAULT_ACTOR`].
pub fn sanitize_actor(raw_actor: Option<&str>) -> String {
    let Some(raw_actor) = raw_actor else {
        return DEFAULT_ACTOR.to_owned();
    };
    let printable_prefix: String = raw_actor
        .chars()
        .filter(|character| !character.is_control())
        .take(MAX_ACTOR_LENGTH)
        .collect();
    let trimmed_actor = printable_prefix.trim();
    if trimmed_actor.is_empty() {
        DEFAULT_ACTOR.to_owned()
    } else {
        trimmed_actor.to_owned()
    }
}

/// Extractor yielding the sanitized actor of the current request (from the
/// `X-Pareto-Actor` header, default `"api"`). Never rejects.
#[nutype(
    sanitize(with = |raw_actor: String| sanitize_actor(Some(&raw_actor))),
    derive(Debug, Clone)
)]
pub struct RequestActor(String);

impl<S> FromRequestParts<S> for RequestActor
where
    S: Send + Sync,
{
    type Rejection = std::convert::Infallible;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Self::Rejection> {
        let raw_actor = parts
            .headers
            .get(ACTOR_HEADER_NAME)
            .and_then(|header_value| header_value.to_str().ok());
        Ok(Self::new(raw_actor.unwrap_or_default().to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_event_body_variant() -> Vec<EventBody> {
        vec![
            EventBody::DatasetRegistered {
                id: "my-set".to_owned(),
            },
            EventBody::DatasetIndexStarted {
                id: "my-set".to_owned(),
            },
            EventBody::IndexProgress {
                id: "my-set".to_owned(),
                progress: IndexProgressDto::Finished { frames_indexed: 8 },
            },
            EventBody::DatasetIndexed {
                id: "my-set".to_owned(),
                frames_indexed: 8,
            },
            EventBody::DatasetIndexFailed {
                id: "my-set".to_owned(),
                error: "boom".to_owned(),
            },
            EventBody::SearchExecuted {
                dataset: "my-set".to_owned(),
                query: "red brick".to_owned(),
                camera: None,
                task_contains: None,
                task_exact: None,
                flagged_only: false,
                episode_count: 1,
                top: vec![EpisodeScoreDto {
                    episode_index: 0,
                    score: 0.5,
                }],
            },
            EventBody::DatasetSearchExecuted {
                query: "red brick".to_owned(),
                dataset_count: 2,
            },
            EventBody::ExportCreated {
                export_id: "export-1".to_owned(),
                dataset: "my-set".to_owned(),
                episode_count: 2,
            },
            EventBody::ExportFinished {
                export_id: "export-1".to_owned(),
            },
            EventBody::ExportFailed {
                export_id: "export-1".to_owned(),
                error: "boom".to_owned(),
            },
            EventBody::AnnotationAdded {
                dataset: "my-set".to_owned(),
                annotation: AnnotationDto {
                    id: "ann-1-deadbeef".to_owned(),
                    created_unix_secs: 1_760_000_000,
                    actor: "api".to_owned(),
                    key: "quality/blur".to_owned(),
                    value: serde_json::json!(true),
                    episode_index: 0,
                    note: None,
                },
            },
            EventBody::AnnotationRemoved {
                dataset: "my-set".to_owned(),
                id: "ann-1-deadbeef".to_owned(),
            },
            EventBody::AnalyticsExecuted {
                verb: AnalyticsVerb::Similar,
                dataset: "my-set".to_owned(),
                summary: serde_json::json!({ "neighbor_count": 3 }),
            },
        ]
    }

    #[test]
    fn event_names_match_the_serialized_type_tag_for_every_variant() {
        for event_body in every_event_body_variant() {
            let serialized = serde_json::to_value(&event_body).expect("event body serializes");
            assert_eq!(
                serialized["type"].as_str().expect("type tag"),
                event_body.event_name(),
                "SSE event name must equal the serde type tag"
            );
        }
    }

    #[test]
    fn analytics_verbs_serialize_snake_case() {
        for (verb, expected_tag) in [
            (AnalyticsVerb::Similar, "similar"),
            (AnalyticsVerb::Dupes, "dupes"),
            (AnalyticsVerb::Coverage, "coverage"),
            (AnalyticsVerb::Consistency, "consistency"),
        ] {
            assert_eq!(
                serde_json::to_value(verb).expect("verb serializes"),
                serde_json::json!(expected_tag)
            );
        }
    }

    #[test]
    fn emitted_envelopes_carry_increasing_seq_and_the_schema_version() {
        let event_bus = EventBus::new();
        let mut receiver = event_bus.subscribe();
        event_bus.emit(
            DataScope::Public,
            "agent-a",
            EventBody::DatasetRegistered {
                id: "my-set".to_owned(),
            },
        );
        event_bus.emit(
            DataScope::Public,
            "agent-b",
            EventBody::DatasetIndexStarted {
                id: "my-set".to_owned(),
            },
        );

        let first = receiver.try_recv().expect("first envelope");
        let second = receiver.try_recv().expect("second envelope");
        assert_eq!(first.schema_version, EVENT_SCHEMA_VERSION);
        assert_eq!(first.seq, 1);
        assert_eq!(second.seq, 2);
        assert!(first.unix_ms > 0);
        assert_eq!(first.actor, "agent-a");
        assert_eq!(second.actor, "agent-b");
    }

    #[test]
    fn emitting_without_subscribers_does_not_panic() {
        let event_bus = EventBus::new();
        event_bus.emit(
            DataScope::Public,
            "api",
            EventBody::ExportFinished {
                export_id: "export-1".to_owned(),
            },
        );
    }

    #[test]
    fn actor_sanitization_defaults_trims_and_caps() {
        assert_eq!(sanitize_actor(None), "api");
        assert_eq!(sanitize_actor(Some("")), "api");
        assert_eq!(sanitize_actor(Some("   ")), "api");
        assert_eq!(sanitize_actor(Some("agent-7")), "agent-7");
        assert_eq!(sanitize_actor(Some("  padded  ")), "padded");
        assert_eq!(sanitize_actor(Some("evil\r\nheader")), "evilheader");
        assert_eq!(sanitize_actor(Some("\t\x07")), "api");
        let overlong_actor = "a".repeat(200);
        assert_eq!(sanitize_actor(Some(&overlong_actor)).len(), 64);
    }
}

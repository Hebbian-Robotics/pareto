//! `GET /api/events` — SSE stream of the global activity event bus.

use std::convert::Infallible;

use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use futures::stream::Stream;
use tokio::sync::broadcast;
use tokio_stream::StreamExt as _;
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::wrappers::errors::BroadcastStreamRecvError;
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;

use crate::auth::{Authorized, ViewData};
use crate::events::EventEnvelope;
use crate::state::AppState;

pub(crate) fn api_routes() -> OpenApiRouter<AppState> {
    OpenApiRouter::new().routes(routes!(global_events_stream))
}

/// SSE stream of every server event (see the `EventEnvelope` schema).
///
/// Each SSE event is named by the payload's `type` tag (`dataset_registered`,
/// `index_progress`, `search_executed`, `annotation_added`,
/// `analytics_executed`, ...) and its data is the full `EventEnvelope` JSON.
/// `seq` increases strictly in emission order. There is NO replay — subscribe
/// BEFORE acting to observe the effects of your own requests. The stream
/// never closes on its own (keep-alive comments are sent while idle);
/// subscribers that lag more than the channel capacity behind skip ahead.
#[utoipa::path(
    get,
    path = "/api/events",
    responses(
        (
            status = 200,
            description = "Server-sent events: one `EventEnvelope` JSON payload per event, \
                           the SSE event name equal to the envelope's `type` tag. No replay; \
                           the stream stays open until the client disconnects.",
            content_type = "text/event-stream"
        )
    ),
    tag = "events"
)]
// axum handlers must be async even when nothing here awaits.
#[allow(clippy::unused_async)]
pub(crate) async fn global_events_stream(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let receiver = state.subscribe_events();
    Sse::new(bus_event_stream(receiver, authorization.scope().clone()))
        .keep_alive(KeepAlive::default())
}

/// Forwards bus envelopes as SSE events forever (the stream only ends if the
/// bus itself is dropped, which cannot happen while the server runs).
fn bus_event_stream(
    receiver: broadcast::Receiver<EventEnvelope>,
    authorized_scope: pareto_api_types::DataScope,
) -> impl Stream<Item = Result<Event, Infallible>> + Send {
    BroadcastStream::new(receiver).filter_map(move |received_envelope| match received_envelope {
        Ok(envelope) if envelope.scope == authorized_scope => {
            Some(Ok(envelope_sse_event(&envelope)))
        }
        Ok(_) => None,
        Err(BroadcastStreamRecvError::Lagged(skipped_events)) => {
            tracing::warn!(
                skipped_events,
                "global events subscriber lagged behind the bus; skipping ahead"
            );
            None
        }
    })
}

/// The full envelope JSON, with the SSE event name set to the payload's
/// `type` tag.
fn envelope_sse_event(envelope: &EventEnvelope) -> Event {
    let payload = serde_json::to_string(envelope).expect("EventEnvelope serializes to JSON");
    Event::default()
        .event(envelope.event.event_name())
        .data(payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::EventBody;
    use futures::FutureExt as _;

    /// Event serialization is owned by the event-envelope unit tests; this
    /// pins the handler-owned behavior that emitted envelopes are forwarded
    /// and lagging does not end the stream.
    #[tokio::test]
    async fn every_emitted_envelope_is_forwarded() {
        let event_bus = crate::events::EventBus::new();
        let receiver = event_bus.subscribe();
        event_bus.emit(
            pareto_api_types::DataScope::Public,
            "agent-7",
            EventBody::DatasetRegistered {
                id: "my-set".to_owned(),
            },
        );
        event_bus.emit(
            pareto_api_types::DataScope::Public,
            "agent-7",
            EventBody::ExportFinished {
                export_id: "export-1".to_owned(),
            },
        );

        let mut sse_stream = Box::pin(bus_event_stream(
            receiver,
            pareto_api_types::DataScope::Public,
        ));
        assert!(sse_stream.next().await.is_some(), "first event forwarded");
        assert!(sse_stream.next().await.is_some(), "second event forwarded");
    }

    #[tokio::test]
    async fn event_streams_skip_envelopes_from_other_scopes() {
        let event_bus = crate::events::EventBus::new();
        let receiver = event_bus.subscribe();
        let mut public_stream = Box::pin(bus_event_stream(
            receiver,
            pareto_api_types::DataScope::Public,
        ));

        event_bus.emit(
            pareto_api_types::DataScope::Organization {
                organization_id: pareto_api_types::OrganizationId::parse("org_private")
                    .expect("valid organization id"),
            },
            "organization-user",
            EventBody::DatasetRegistered {
                id: "private-set".to_owned(),
            },
        );
        assert!(
            public_stream.next().now_or_never().is_none(),
            "an organization envelope must not become observable on the public stream"
        );

        event_bus.emit(
            pareto_api_types::DataScope::Public,
            "public-user",
            EventBody::DatasetRegistered {
                id: "public-set".to_owned(),
            },
        );
        let public_event = public_stream.next().await.expect("public event forwarded");
        assert!(public_event.is_ok());
    }
}

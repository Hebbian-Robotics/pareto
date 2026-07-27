import { type QueryClient, useQueryClient } from "@tanstack/react-query";
import {
	createContext,
	type ReactNode,
	useCallback,
	useContext,
	useEffect,
	useMemo,
	useRef,
	useState,
} from "react";
import {
	browseEpisodesInfiniteQueryKey,
	getDatasetDetailQueryKey,
	getExportStatusQueryKey,
	listAnnotationsQueryKey,
	listDatasetsQueryKey,
} from "../client/@tanstack/react-query.gen";
import type { EventBody, EventEnvelope } from "../client/types.gen";
import { assertUnreachableVariant } from "../lib/assertUnreachable";
import { apiUrl } from "./apiUrl";

export type EventBusConnectionState = "connecting" | "live" | "reconnecting";

export type BusEventListener = (envelope: EventEnvelope) => void;

/** One row of the in-memory activity feed (newest first, capped). */
export type ActivityFeedEntry = {
	/** Client-side unique id — server `seq` resets across restarts. */
	entryId: number;
	seq: number;
	unixMs: number;
	actor: string;
	body: EventBody;
};

const FEED_ENTRIES_CAP = 200;
const INITIAL_RECONNECT_DELAY_MS = 1_000;
const MAX_RECONNECT_DELAY_MS = 15_000;

/**
 * Every event name on the bus. The `Record` forces this list to stay in
 * lockstep with the generated `EventBody` union: adding a server event type
 * without listing it here fails to compile. SSE listeners are registered per
 * name, so event types a newer server might add are ignored, not mangled.
 */
const KNOWN_EVENT_NAME_FLAGS: Record<EventBody["type"], true> = {
	dataset_registered: true,
	dataset_index_started: true,
	index_progress: true,
	dataset_indexed: true,
	dataset_index_failed: true,
	search_executed: true,
	dataset_search_executed: true,
	export_created: true,
	export_finished: true,
	export_failed: true,
	annotation_added: true,
	annotation_removed: true,
	analytics_executed: true,
};

const KNOWN_EVENT_NAMES = Object.keys(
	KNOWN_EVENT_NAME_FLAGS,
) as EventBody["type"][];

/** Parse one SSE `data` payload into an envelope; warn and drop otherwise. */
function parseEventEnvelope(rawData: string): EventEnvelope | null {
	try {
		const parsed: unknown = JSON.parse(rawData);
		if (typeof parsed === "object" && parsed !== null) {
			const candidate = parsed as {
				seq?: unknown;
				unix_ms?: unknown;
				actor?: unknown;
				event?: unknown;
			};
			const eventCandidate = candidate.event as { type?: unknown } | null;
			if (
				typeof candidate.seq === "number" &&
				typeof candidate.unix_ms === "number" &&
				typeof candidate.actor === "string" &&
				typeof eventCandidate === "object" &&
				eventCandidate !== null &&
				typeof eventCandidate.type === "string" &&
				Object.hasOwn(KNOWN_EVENT_NAME_FLAGS, eventCandidate.type)
			) {
				return parsed as EventEnvelope;
			}
		}
	} catch {
		// Fall through to the warning below.
	}
	console.warn("pareto: unrecognized event bus payload", rawData);
	return null;
}

/**
 * Event-driven freshness: terminal lifecycle events invalidate the queries
 * they affect, so the UI reacts instantly instead of waiting for the
 * (stretched, fallback-only) polling intervals in `api/queries.ts`.
 */
function invalidateQueriesForBusEvent(
	queryClient: QueryClient,
	eventBody: EventBody,
): void {
	switch (eventBody.type) {
		case "dataset_registered":
		case "dataset_index_started":
			void queryClient.invalidateQueries({ queryKey: listDatasetsQueryKey() });
			return;
		case "dataset_indexed":
		case "dataset_index_failed":
			void queryClient.invalidateQueries({ queryKey: listDatasetsQueryKey() });
			void queryClient.invalidateQueries({
				queryKey: browseEpisodesInfiniteQueryKey(),
			});
			void queryClient.invalidateQueries({
				queryKey: getDatasetDetailQueryKey({ path: { id: eventBody.id } }),
			});
			return;
		case "index_progress":
			// High-frequency; the per-dataset progress SSE panel renders these.
			return;
		case "export_created":
			return;
		case "export_finished":
		case "export_failed":
			void queryClient.invalidateQueries({
				queryKey: getExportStatusQueryKey({
					path: { id: eventBody.export_id },
				}),
			});
			return;
		case "annotation_added":
		case "annotation_removed":
			// Both card chips and the episode annotations section read the one
			// dataset-level annotations query, so this exact key covers them.
			void queryClient.invalidateQueries({
				queryKey: listAnnotationsQueryKey({
					query: { dataset: eventBody.dataset },
				}),
			});
			// Reserved curation flags use the annotation event stream too. These
			// broad operation prefixes refresh flag badges and flagged-only pages;
			// generic annotations are infrequent, so the harmless extra invalidation
			// keeps removal events simple (they intentionally carry only an id).
			for (const operationId of [
				"browseEpisodes",
				"searchFrames",
				"getEpisodeDetail",
			]) {
				void queryClient.invalidateQueries({
					queryKey: [{ _id: operationId }],
				});
			}
			return;
		case "search_executed":
		case "dataset_search_executed":
		case "analytics_executed":
			return;
		default:
			assertUnreachableVariant(eventBody);
	}
}

type EventBusControlContextValue = {
	connectionState: EventBusConnectionState;
	/** Side-effect subscription (follow mode); returns an unsubscribe. */
	subscribeToBusEvents: (listener: BusEventListener) => () => void;
};

const EventBusControlContext =
	createContext<EventBusControlContextValue | null>(null);

// Split from the control context so per-event re-renders stay scoped to the
// activity feed instead of every subscriber of connection state.
const EventBusFeedContext = createContext<readonly ActivityFeedEntry[] | null>(
	null,
);

/**
 * The single shared EventSource for `GET /api/events`.
 *
 * The stream has no replay and never closes on its own; on fatal errors the
 * source is recreated with exponential backoff (the browser handles the
 * transient retries itself). Events fan out three ways: the capped
 * newest-first feed list, query invalidation, and ad-hoc listeners.
 */
export function EventBusProvider({ children }: { children: ReactNode }) {
	const queryClient = useQueryClient();
	const [connectionState, setConnectionState] =
		useState<EventBusConnectionState>("connecting");
	const [feedEntries, setFeedEntries] = useState<readonly ActivityFeedEntry[]>(
		[],
	);
	const listenersRef = useRef(new Set<BusEventListener>());
	const nextEntryIdRef = useRef(1);

	const subscribeToBusEvents = useCallback((listener: BusEventListener) => {
		listenersRef.current.add(listener);
		return () => {
			listenersRef.current.delete(listener);
		};
	}, []);

	useEffect(() => {
		let isDisposed = false;
		let eventSource: EventSource | null = null;
		let reconnectTimerId: number | null = null;
		let reconnectAttempt = 0;

		const appendFeedEntry = (envelope: EventEnvelope) => {
			const entryId = nextEntryIdRef.current;
			nextEntryIdRef.current += 1;
			const entry: ActivityFeedEntry = {
				entryId,
				seq: envelope.seq,
				unixMs: envelope.unix_ms,
				actor: envelope.actor,
				body: envelope.event,
			};
			setFeedEntries((currentEntries) => {
				const newestEntry = currentEntries[0];
				// index_progress fires per frame batch; consecutive ticks for the
				// same dataset collapse into one row so they don't wash out the feed.
				if (
					entry.body.type === "index_progress" &&
					newestEntry !== undefined &&
					newestEntry.body.type === "index_progress" &&
					newestEntry.body.id === entry.body.id
				) {
					return [entry, ...currentEntries.slice(1)].slice(0, FEED_ENTRIES_CAP);
				}
				return [entry, ...currentEntries].slice(0, FEED_ENTRIES_CAP);
			});
		};

		const handleBusMessage = (messageEvent: MessageEvent<string>) => {
			const envelope = parseEventEnvelope(messageEvent.data);
			if (envelope === null) {
				return;
			}
			appendFeedEntry(envelope);
			invalidateQueriesForBusEvent(queryClient, envelope.event);
			for (const listener of listenersRef.current) {
				listener(envelope);
			}
		};

		const scheduleReconnect = () => {
			if (isDisposed) {
				return;
			}
			setConnectionState("reconnecting");
			const delayMs = Math.min(
				MAX_RECONNECT_DELAY_MS,
				INITIAL_RECONNECT_DELAY_MS * 2 ** reconnectAttempt,
			);
			reconnectAttempt += 1;
			reconnectTimerId = window.setTimeout(connect, delayMs);
		};

		const connect = () => {
			if (isDisposed) {
				return;
			}
			const source = new EventSource(apiUrl("/api/events"));
			eventSource = source;
			source.onopen = () => {
				reconnectAttempt = 0;
				setConnectionState("live");
			};
			for (const eventName of KNOWN_EVENT_NAMES) {
				source.addEventListener(eventName, handleBusMessage);
			}
			source.onerror = () => {
				if (source.readyState === EventSource.CLOSED) {
					// Fatal for this EventSource; recreate it with backoff.
					source.close();
					scheduleReconnect();
				} else {
					// The browser retries on its own while CONNECTING.
					setConnectionState("reconnecting");
				}
			};
		};

		connect();
		return () => {
			isDisposed = true;
			if (reconnectTimerId !== null) {
				window.clearTimeout(reconnectTimerId);
			}
			eventSource?.close();
		};
	}, [queryClient]);

	const controlContextValue = useMemo(
		() => ({ connectionState, subscribeToBusEvents }),
		[connectionState, subscribeToBusEvents],
	);

	return (
		<EventBusControlContext.Provider value={controlContextValue}>
			<EventBusFeedContext.Provider value={feedEntries}>
				{children}
			</EventBusFeedContext.Provider>
		</EventBusControlContext.Provider>
	);
}

/** Connection state plus the listener API — cheap, rarely re-renders. */
export function useEventBus(): EventBusControlContextValue {
	const contextValue = useContext(EventBusControlContext);
	if (contextValue === null) {
		throw new Error("useEventBus requires an EventBusProvider");
	}
	return contextValue;
}

/** The capped newest-first event list — re-renders on every event. */
export function useActivityFeedEntries(): readonly ActivityFeedEntry[] {
	const feedEntries = useContext(EventBusFeedContext);
	if (feedEntries === null) {
		throw new Error("useActivityFeedEntries requires an EventBusProvider");
	}
	return feedEntries;
}

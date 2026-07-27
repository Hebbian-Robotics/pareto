import { useEffect, useRef } from "react";
import { UI_ACTOR } from "./client";
import { useEventBus } from "./eventBus";

/** Everything needed to re-run an agent's search through the normal flow. */
export type FollowedAgentSearch = {
	actor: string;
	datasetId: string;
	queryText: string;
	cameraKey: string | null;
	taskContains: string;
	exactTask: string | null;
	flaggedOnly: boolean;
};

const FOLLOW_DEBOUNCE_MS = 500;

/**
 * Follow mode: while enabled, a `search_executed` event from any actor other
 * than the UI itself re-runs that search through the normal search flow so
 * the results grid mirrors what the agent just saw. Bursts are debounced —
 * only the latest event within the window is applied.
 */
export function useFollowAgentSearches(parameters: {
	enabled: boolean;
	onApplyFollowedSearch: (followedSearch: FollowedAgentSearch) => void;
}): void {
	const { enabled, onApplyFollowedSearch } = parameters;
	const { subscribeToBusEvents } = useEventBus();

	// Ref keeps the subscription effect stable across parent re-renders.
	const applyFollowedSearchRef = useRef(onApplyFollowedSearch);
	useEffect(() => {
		applyFollowedSearchRef.current = onApplyFollowedSearch;
	}, [onApplyFollowedSearch]);

	useEffect(() => {
		if (!enabled) {
			return;
		}
		let latestFollowedSearch: FollowedAgentSearch | null = null;
		let debounceTimerId: number | null = null;

		const unsubscribe = subscribeToBusEvents((envelope) => {
			if (
				envelope.event.type !== "search_executed" ||
				envelope.actor === UI_ACTOR
			) {
				return;
			}
			latestFollowedSearch = {
				actor: envelope.actor,
				datasetId: envelope.event.dataset,
				queryText: envelope.event.query,
				cameraKey: envelope.event.camera ?? null,
				taskContains: envelope.event.task_contains ?? "",
				exactTask: envelope.event.task_exact ?? null,
				flaggedOnly: envelope.event.flagged_only,
			};
			// One timer per burst: the first event arms it, later events within
			// the window only replace the payload, and the latest one wins.
			if (debounceTimerId === null) {
				debounceTimerId = window.setTimeout(() => {
					debounceTimerId = null;
					if (latestFollowedSearch !== null) {
						applyFollowedSearchRef.current(latestFollowedSearch);
						latestFollowedSearch = null;
					}
				}, FOLLOW_DEBOUNCE_MS);
			}
		});

		return () => {
			unsubscribe();
			if (debounceTimerId !== null) {
				window.clearTimeout(debounceTimerId);
			}
		};
	}, [enabled, subscribeToBusEvents]);
}

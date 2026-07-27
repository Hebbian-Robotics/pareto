import { UI_ACTOR } from "../api/client";
import {
	type ActivityFeedEntry,
	type EventBusConnectionState,
	useActivityFeedEntries,
	useEventBus,
} from "../api/eventBus";
import type { EventBody, IndexProgressDto } from "../client/types.gen";
import { formatAnnotationValueForDisplay } from "../lib/annotations";
import { assertUnreachableVariant } from "../lib/assertUnreachable";
import { displayDatasetName } from "../lib/datasetDisplayNames";
import {
	formatCount,
	formatEpisodeLabel,
	formatScoreForDisplay,
} from "../lib/formatters";
import { formatRelativeTime } from "../lib/relativeTime";
import { useNowMilliseconds } from "../lib/useNowMilliseconds";
import { ActorBadge } from "./Badge";

/** A clicked top-episode chip: enough to open that episode with its query. */
export type SearchHitNavigation = {
	datasetId: string;
	queryText: string;
	episodeIndex: number;
	score: number;
};

const RELATIVE_TIME_TICK_MS = 10_000;

/** Export ids are opaque UUIDs; eight characters identify one in a feed. */
function shortenExportId(exportId: string): string {
	return exportId.length > 8 ? exportId.slice(0, 8) : exportId;
}

function ConnectionStateIndicator({
	connectionState,
}: {
	connectionState: EventBusConnectionState;
}) {
	switch (connectionState) {
		case "connecting":
			return (
				<span className="flex items-center gap-1.5 font-mono text-[10px] text-ink-500">
					<span
						aria-hidden="true"
						className="h-1.5 w-1.5 rounded-full bg-ink-500"
					/>
					connecting
				</span>
			);
		case "live":
			return (
				<span className="flex items-center gap-1.5 font-mono text-[10px] text-score-400">
					<span
						aria-hidden="true"
						className="h-1.5 w-1.5 rounded-full bg-score-500"
					/>
					live
				</span>
			);
		case "reconnecting":
			return (
				<span className="flex items-center gap-1.5 font-mono text-[10px] text-mark-400">
					<span
						aria-hidden="true"
						className="h-1.5 w-1.5 rounded-full bg-mark-500"
					/>
					reconnecting
				</span>
			);
		default:
			return assertUnreachableVariant(connectionState);
	}
}

/** Emphasized inline dataset id inside a feed sentence. */
function InlineDatasetId({ datasetId }: { datasetId: string }) {
	return (
		<span className="font-mono text-ink-100">
			{displayDatasetName(datasetId)}
		</span>
	);
}

function describeIndexProgress(
	progress: IndexProgressDto,
	datasetId: string,
): string {
	const datasetName = displayDatasetName(datasetId);
	switch (progress.type) {
		case "started":
			return `indexing ${datasetName} — ${formatCount(progress.total_episodes)} episodes, ${progress.cameras.length} camera${progress.cameras.length === 1 ? "" : "s"}`;
		case "episode_started":
			return `indexing ${datasetName} — episode ${progress.episode_index}…`;
		case "frames_embedded":
			return `indexing ${datasetName} — ${formatCount(progress.frames_done)}/${formatCount(progress.frames_total_estimate)} frames`;
		case "episode_finished":
			return `indexing ${datasetName} — episode ${progress.episode_index} done (${formatCount(progress.frames)} frames)`;
		case "finished":
			return `indexing ${datasetName} — ${formatCount(progress.frames_indexed)} frames embedded`;
		default:
			return assertUnreachableVariant(progress);
	}
}

/** The human sentence (plus any chips) for one event, per type. */
function FeedEntryBody({
	body,
	onOpenSearchHit,
}: {
	body: EventBody;
	onOpenSearchHit: (searchHit: SearchHitNavigation) => void;
}) {
	switch (body.type) {
		case "dataset_registered":
			return (
				<p>
					registered dataset <InlineDatasetId datasetId={body.id} />
				</p>
			);
		case "dataset_index_started":
			return (
				<p>
					started indexing <InlineDatasetId datasetId={body.id} />
				</p>
			);
		case "index_progress":
			return (
				<p className="tabular-nums">
					{describeIndexProgress(body.progress, body.id)}
				</p>
			);
		case "dataset_indexed":
			return (
				<p>
					indexed <InlineDatasetId datasetId={body.id} /> ·{" "}
					<span className="text-score-400 tabular-nums">
						{formatCount(body.frames_indexed)} frames
					</span>
				</p>
			);
		case "dataset_index_failed":
			return (
				<p>
					indexing <InlineDatasetId datasetId={body.id} /> failed —{" "}
					<span className="text-alert-400">{body.error}</span>
				</p>
			);
		case "search_executed":
			return (
				<div className="flex flex-col gap-1">
					<p>
						searched{" "}
						<span className="text-ink-100" title={body.query}>
							“{body.query}”
						</span>{" "}
						in <InlineDatasetId datasetId={body.dataset} /> →{" "}
						<span className="tabular-nums">
							{formatCount(body.episode_count)} episode
							{body.episode_count === 1 ? "" : "s"}
						</span>
					</p>
					{body.top.length > 0 ? (
						<span className="flex flex-wrap gap-1">
							{body.top.map((episodeScore) => (
								<button
									key={episodeScore.episode_index}
									type="button"
									onClick={() =>
										onOpenSearchHit({
											datasetId: body.dataset,
											queryText: body.query,
											episodeIndex: episodeScore.episode_index,
											score: episodeScore.score,
										})
									}
									title={`Open ${formatEpisodeLabel(episodeScore.episode_index)} in ${displayDatasetName(body.dataset)}`}
									className="rounded border border-ink-600 bg-ink-800/60 px-1.5 py-0.5 font-mono text-[10px] text-ink-300 transition-colors hover:border-score-500/60 hover:text-score-300"
								>
									{formatEpisodeLabel(episodeScore.episode_index)}
									<span className="ml-1 text-score-400 tabular-nums">
										{formatScoreForDisplay(episodeScore.score)}
									</span>
								</button>
							))}
						</span>
					) : null}
				</div>
			);
		case "dataset_search_executed":
			return (
				<p>
					searched datasets for{" "}
					<span className="text-ink-100" title={body.query}>
						“{body.query}”
					</span>{" "}
					→{" "}
					<span className="text-score-400 tabular-nums">
						{formatCount(body.dataset_count)} dataset
						{body.dataset_count === 1 ? "" : "s"}
					</span>
				</p>
			);
		case "export_created":
			return (
				<p>
					started export of{" "}
					<span className="tabular-nums">
						{formatCount(body.episode_count)} episode
						{body.episode_count === 1 ? "" : "s"}
					</span>{" "}
					from <InlineDatasetId datasetId={body.dataset} />
				</p>
			);
		case "export_finished":
			return (
				<p>
					export{" "}
					<span className="font-mono text-ink-100" title={body.export_id}>
						{shortenExportId(body.export_id)}
					</span>{" "}
					finished
				</p>
			);
		case "export_failed":
			return (
				<p>
					export{" "}
					<span className="font-mono text-ink-100" title={body.export_id}>
						{shortenExportId(body.export_id)}
					</span>{" "}
					failed — <span className="text-alert-400">{body.error}</span>
				</p>
			);
		case "annotation_added":
			return (
				<p>
					annotated {formatEpisodeLabel(body.annotation.episode_index)} in{" "}
					<InlineDatasetId datasetId={body.dataset} /> ·{" "}
					<span className="font-mono text-mark-300">
						{body.annotation.key}=
						{formatAnnotationValueForDisplay(body.annotation.value)}
					</span>
				</p>
			);
		case "annotation_removed":
			return (
				<p>
					removed an annotation from{" "}
					<InlineDatasetId datasetId={body.dataset} />
				</p>
			);
		case "analytics_executed":
			return (
				<p>
					ran <span className="font-mono text-ink-100">{body.verb}</span>{" "}
					analytics on <InlineDatasetId datasetId={body.dataset} />
				</p>
			);
		default:
			return assertUnreachableVariant(body);
	}
}

function FeedEntryRow({
	entry,
	nowMs,
	onOpenSearchHit,
}: {
	entry: ActivityFeedEntry;
	nowMs: number;
	onOpenSearchHit: (searchHit: SearchHitNavigation) => void;
}) {
	const isUiActor = entry.actor === UI_ACTOR;
	return (
		<li
			className={`border-b border-ink-800 px-3 py-2 ${
				isUiActor ? "opacity-55" : ""
			}`}
		>
			<div className="flex items-center gap-2">
				<ActorBadge actor={entry.actor} />
				<span className="ml-auto shrink-0 font-mono text-[10px] text-ink-500 tabular-nums">
					{formatRelativeTime(entry.unixMs, nowMs)}
				</span>
			</div>
			<div className="mt-1 text-xs text-ink-300">
				<FeedEntryBody body={entry.body} onOpenSearchHit={onOpenSearchHit} />
			</div>
		</li>
	);
}

/**
 * The live activity rail: everything happening on the server — agent
 * searches, indexing, annotations, exports — newest first, straight off the
 * global event bus. The follow toggle mirrors agent searches in the grid.
 */
export function ActivityFeed({
	isFollowAgentEnabled,
	onToggleFollowAgent,
	onOpenSearchHit,
	onClose,
}: {
	isFollowAgentEnabled: boolean;
	onToggleFollowAgent: () => void;
	onOpenSearchHit: (searchHit: SearchHitNavigation) => void;
	onClose: () => void;
}) {
	const { connectionState } = useEventBus();
	const feedEntries = useActivityFeedEntries();
	const nowMs = useNowMilliseconds(RELATIVE_TIME_TICK_MS);

	return (
		<aside
			aria-label="Activity feed"
			className="fixed inset-y-0 right-0 z-40 w-full max-w-80 shrink-0 border-l border-ink-700 bg-ink-900/95 shadow-2xl shadow-ink-950/70 backdrop-blur xl:static xl:z-auto xl:w-80 xl:max-w-none xl:self-stretch xl:bg-ink-900/40 xl:shadow-none"
		>
			<div className="flex h-full max-h-screen flex-col xl:sticky xl:top-[57px] xl:h-auto xl:max-h-[calc(100vh-57px)]">
				<header className="flex items-center gap-2.5 border-b border-ink-700 px-3 py-2">
					<h2 className="text-sm font-semibold text-ink-200">Activity</h2>
					<ConnectionStateIndicator connectionState={connectionState} />
					<button
						type="button"
						onClick={onToggleFollowAgent}
						aria-pressed={isFollowAgentEnabled}
						title="Mirror agent searches in the results grid as they happen"
						className={`microlabel ml-auto rounded-full border px-2 py-0.5 transition-colors ${
							isFollowAgentEnabled
								? "border-mark-500 bg-mark-500/15 text-mark-300"
								: "border-ink-600 text-ink-400 hover:text-ink-200"
						}`}
					>
						follow agent
					</button>
					<button
						type="button"
						onClick={onClose}
						aria-label="Close activity feed"
						title="Close activity feed (a)"
						className="rounded p-1 text-ink-400 transition-colors hover:text-ink-100"
					>
						<Cross2Icon aria-hidden="true" />
					</button>
				</header>
				{feedEntries.length === 0 ? (
					<p className="px-3 py-4 text-xs text-ink-500">
						Waiting for events — searches, indexing, annotations, and exports
						land here live. History starts now (the bus has no replay).
					</p>
				) : (
					<ol className="scrollbar-slim flex-1 overflow-y-auto">
						{feedEntries.map((entry) => (
							<FeedEntryRow
								key={entry.entryId}
								entry={entry}
								nowMs={nowMs}
								onOpenSearchHit={onOpenSearchHit}
							/>
						))}
					</ol>
				)}
			</div>
		</aside>
	);
}

import { Cross2Icon } from "@radix-ui/react-icons";

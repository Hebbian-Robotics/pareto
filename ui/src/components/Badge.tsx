import { UI_ACTOR } from "../api/client";
import type { DatasetStatus } from "../client/types.gen";
import { assertUnreachableVariant } from "../lib/assertUnreachable";
import { displayDatasetName } from "../lib/datasetDisplayNames";
import { formatScoreForDisplay } from "../lib/formatters";

function statusBadgeAppearance(status: DatasetStatus): {
	label: string;
	badgeClassName: string;
	dotClassName: string;
} {
	switch (status) {
		case "unindexed":
			return {
				label: "unindexed",
				badgeClassName: "border-ink-600 text-ink-300",
				dotClassName: "bg-ink-500",
			};
		case "indexing":
			return {
				label: "indexing",
				badgeClassName: "border-mark-500/50 text-mark-400",
				dotClassName: "bg-mark-500",
			};
		case "indexed":
			return {
				label: "indexed",
				badgeClassName: "border-score-500/50 text-score-400",
				dotClassName: "bg-score-500",
			};
		case "failed":
			return {
				label: "failed",
				badgeClassName: "border-alert-500/50 text-alert-400",
				dotClassName: "bg-alert-500",
			};
		default:
			return assertUnreachableVariant(status);
	}
}

export function DatasetStatusBadge({ status }: { status: DatasetStatus }) {
	const appearance = statusBadgeAppearance(status);
	return (
		<span
			className={`microlabel inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 ${appearance.badgeClassName}`}
		>
			<span
				aria-hidden="true"
				className={`h-1.5 w-1.5 rounded-full ${appearance.dotClassName}`}
			/>
			{appearance.label}
		</span>
	);
}

/**
 * Which dataset an episode came from — a neutral structural facet (neither
 * human curation nor machine evidence), so it stays graphite. Shown in the
 * cross-dataset ("all") scope to disambiguate results.
 */
export function DatasetChip({ datasetId }: { datasetId: string }) {
	return (
		<span
			title={`dataset: ${displayDatasetName(datasetId)}`}
			className="inline-flex max-w-40 items-center gap-1 truncate rounded-full border border-ink-600 bg-ink-850 px-1.5 py-0.5 font-mono text-[10px] text-ink-300"
		>
			<span
				aria-hidden="true"
				className="h-1 w-1 shrink-0 rounded-full bg-ink-400"
			/>
			<span className="truncate">{displayDatasetName(datasetId)}</span>
		</span>
	);
}

export function CameraChip({ cameraKey }: { cameraKey: string }) {
	return (
		<span className="inline-flex max-w-40 items-center truncate rounded border border-ink-700 bg-ink-800 px-1.5 py-0.5 font-mono text-[10px] text-ink-300">
			{cameraKey}
		</span>
	);
}

/** Similarity score in the machine-evidence mint, always three decimals. */
export function ScoreBadge({
	score,
	labeled = false,
}: {
	score: number;
	labeled?: boolean;
}) {
	return (
		<span className="inline-flex items-baseline gap-1.5 font-mono tabular-nums">
			{labeled ? <span className="microlabel text-ink-400">score</span> : null}
			<span className="text-score-400">{formatScoreForDisplay(score)}</span>
		</span>
	);
}

/**
 * Who acted: agents and CLIs get the mark amber treatment (curation is
 * happening from outside), the UI's own actions stay muted graphite.
 */
export function ActorBadge({ actor }: { actor: string }) {
	const isUiActor = actor === UI_ACTOR;
	return (
		<span
			title={`actor: ${actor}`}
			className={`inline-flex max-w-32 items-center truncate rounded-full border px-1.5 py-px font-mono text-[10px] ${
				isUiActor
					? "border-ink-700 text-ink-500"
					: "border-mark-500/50 bg-mark-500/10 text-mark-300"
			}`}
		>
			{actor}
		</span>
	);
}

/** Annotations are human curation — always the mark amber family. */
export function AnnotationKeyChip({
	annotationKey,
}: {
	annotationKey: string;
}) {
	return (
		<span
			title={annotationKey}
			className="inline-flex max-w-44 items-center truncate rounded border border-mark-500/40 bg-mark-500/10 px-1.5 py-0.5 font-mono text-[10px] text-mark-300"
		>
			{annotationKey}
		</span>
	);
}

/** Keyboard hint cap, e.g. `/` or `⏎`. */
export function KeyCap({ label }: { label: string }) {
	return (
		<kbd className="rounded border border-ink-600 bg-ink-800 px-1.5 py-0.5 font-mono text-[10px] text-ink-300">
			{label}
		</kbd>
	);
}

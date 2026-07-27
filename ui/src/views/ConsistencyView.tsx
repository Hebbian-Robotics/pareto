import { useQuery } from "@tanstack/react-query";
import { Popover } from "radix-ui";
import { useEffect, useRef, useState } from "react";
import {
	consistencyQueryOptions,
	datasetListQueryOptions,
	episodePreviewFramesQueryOptions,
} from "../api/queries";
import type {
	ConsistencyReportDto,
	DatasetSummary,
	EpisodeConsistencyDto,
} from "../client/types.gen";
import { ActionVarianceHeatmap } from "../components/ActionVarianceHeatmap";
import { DatasetChip } from "../components/Badge";
import { CenteredNoticeCard } from "../components/CenteredNoticeCard";
import { EndpointContactSheet } from "../components/EndpointContactSheet";
import { ErrorBanner } from "../components/ErrorBanner";
import { SurfaceSection } from "../components/SurfaceSection";
import {
	MediaBufferingOverlay,
	VideoPreview,
} from "../components/VideoPreview";
import { assertUnreachableVariant } from "../lib/assertUnreachable";
import { consistencyMetricLabel } from "../lib/consistencyMetric";
import { displayDatasetName } from "../lib/datasetDisplayNames";
import {
	datasetStatusForViewing,
	isDatasetSummaryReadyForViewing,
} from "../lib/datasetReadiness";
import {
	formatCount,
	formatEpisodeLabel,
	formatScoreForDisplay,
} from "../lib/formatters";
import {
	singleDatasetIdOfScope,
	useActiveScope,
} from "../state/activeScopeContext";
import type { ConsistencyOutlierReason } from "../state/viewState";

const DEFAULT_OUTLIER_LIMIT = 20;
const MIN_OUTLIER_LIMIT = 1;
const MAX_OUTLIER_LIMIT = 200;

const DEFAULT_IQR_K = 1.5;
const MIN_IQR_K = 0.1;
const MAX_IQR_K = 5;

/** Refetch once the user settles a control rather than per keystroke. */
const CONTROL_COMMIT_DEBOUNCE_MS = 400;

// Score tiers for the meters: mint when episodes are alike, shading toward
// amber then alert as consistency drops.
const STRONG_CONSISTENCY_THRESHOLD = 0.8;
const MODERATE_CONSISTENCY_THRESHOLD = 0.5;

const OUTLIER_SKELETON_KEYS = [
	"outlier-skeleton-1",
	"outlier-skeleton-2",
	"outlier-skeleton-3",
	"outlier-skeleton-4",
];
const GAUGE_SKELETON_KEYS = [
	"gauge-overall",
	"gauge-visual",
	"gauge-trajectory",
	"gauge-endpoint",
];

const controlInputClassName =
	"w-20 rounded-md border border-ink-700 bg-ink-900 px-2 py-1 font-mono text-xs text-ink-200 outline-none focus:border-mark-500/70";

/** A gauge either reads a score in `[0, 1]` or is unavailable ("n/a"). */
type GaugeReading =
	| { kind: "available"; value: number }
	| { kind: "unavailable" };

type ConsistencyTier = "strong" | "moderate" | "weak";

function consistencyTier(value: number): ConsistencyTier {
	if (value >= STRONG_CONSISTENCY_THRESHOLD) {
		return "strong";
	}
	if (value >= MODERATE_CONSISTENCY_THRESHOLD) {
		return "moderate";
	}
	return "weak";
}

function tierAppearance(tier: ConsistencyTier): {
	fillClassName: string;
	textClassName: string;
} {
	switch (tier) {
		case "strong":
			return { fillClassName: "bg-score-500", textClassName: "text-score-400" };
		case "moderate":
			return { fillClassName: "bg-mark-500", textClassName: "text-mark-400" };
		case "weak":
			return { fillClassName: "bg-alert-500", textClassName: "text-alert-400" };
		default:
			return assertUnreachableVariant(tier);
	}
}

/** Clamp a `[0, 1]` score into a whole-percent readout for the meters. */
function consistencyPercent(value: number): number {
	return Math.round(Math.min(1, Math.max(0, value)) * 100);
}

/** Prompt shown in the all-datasets scope: consistency needs one dataset. */
function PickDatasetPrompt({
	datasets,
	onPickDataset,
}: {
	datasets: readonly DatasetSummary[];
	onPickDataset: (datasetId: string) => void;
}) {
	return (
		<section className="mx-auto mt-16 flex max-w-md flex-col items-start gap-3 rounded-lg border border-ink-700 bg-ink-900 p-6">
			<h2 className="font-mono text-sm font-semibold text-ink-100">
				Pick a dataset
			</h2>
			<p className="text-sm text-ink-300">
				Consistency is measured per dataset. Choose one to score how alike its
				episodes are.
			</p>
			<select
				aria-label="Dataset for consistency"
				defaultValue=""
				onChange={(event) => {
					if (event.target.value !== "") {
						onPickDataset(event.target.value);
					}
				}}
				className="w-full rounded-md border border-ink-700 bg-ink-900 px-2 py-1.5 font-mono text-xs text-ink-200"
			>
				<option value="" disabled>
					Select a dataset…
				</option>
				{datasets.map((dataset) => {
					const isReadyForViewing = isDatasetSummaryReadyForViewing(dataset);
					return (
						<option
							key={dataset.id}
							value={dataset.id}
							disabled={!isReadyForViewing}
						>
							{displayDatasetName(dataset.id)}
							{isReadyForViewing
								? ""
								: ` · ${datasetStatusForViewing(dataset)}`}
						</option>
					);
				})}
			</select>
		</section>
	);
}

/** Readiness gate for a single dataset that is not yet indexed. */
function NotIndexedConsistencyNotice({
	dataset,
	onNavigateToDatasets,
}: {
	dataset: DatasetSummary;
	onNavigateToDatasets: () => void;
}) {
	const statusForViewing = datasetStatusForViewing(dataset);
	switch (statusForViewing) {
		case "unindexed":
			return (
				<CenteredNoticeCard
					title={`${displayDatasetName(dataset.id)} is not indexed yet`}
					body="Index the dataset to measure how consistent its episodes are."
					actionLabel="Go to datasets"
					onAction={onNavigateToDatasets}
				/>
			);
		case "indexing":
			return (
				<CenteredNoticeCard
					title={`${displayDatasetName(dataset.id)} will be available soon`}
					body="Consistency will open when indexing finishes."
					actionLabel="View datasets"
					onAction={onNavigateToDatasets}
				/>
			);
		case "failed":
			return (
				<CenteredNoticeCard
					title={`Indexing failed for ${displayDatasetName(dataset.id)}`}
					body="Retry indexing from the datasets page."
					actionLabel="Go to datasets"
					onAction={onNavigateToDatasets}
				/>
			);
		case "indexed":
			return null;
		default:
			return assertUnreachableVariant(statusForViewing);
	}
}

/**
 * Positive number control whose value refetches the report once the user
 * settles (debounced), so dragging the value doesn't fire a request per step.
 */
function DebouncedNumberControl({
	inputId,
	label,
	value,
	min,
	max,
	step,
	integerOnly = false,
	onCommit,
}: {
	inputId: string;
	label: string;
	value: number;
	min: number;
	max: number;
	step: number;
	integerOnly?: boolean;
	onCommit: (nextValue: number) => void;
}) {
	const [draftText, setDraftText] = useState(String(value));
	const onCommitRef = useRef(onCommit);
	useEffect(() => {
		onCommitRef.current = onCommit;
	}, [onCommit]);
	// Reflect programmatic resets of the committed value.
	useEffect(() => {
		setDraftText(String(value));
	}, [value]);
	// Debounce the commit; skip invalid drafts and no-op edits entirely.
	useEffect(() => {
		const parsedValue = Number(draftText);
		const isValid =
			draftText.trim() !== "" &&
			Number.isFinite(parsedValue) &&
			parsedValue >= min &&
			parsedValue <= max &&
			(!integerOnly || Number.isInteger(parsedValue));
		if (!isValid || parsedValue === value) {
			return;
		}
		const timerId = window.setTimeout(() => {
			onCommitRef.current(parsedValue);
		}, CONTROL_COMMIT_DEBOUNCE_MS);
		return () => window.clearTimeout(timerId);
	}, [draftText, value, min, max, integerOnly]);
	return (
		<label
			htmlFor={inputId}
			className="flex items-center gap-1.5 text-xs text-ink-400"
		>
			<span className="microlabel">{label}</span>
			<input
				id={inputId}
				type="number"
				inputMode={integerOnly ? "numeric" : "decimal"}
				min={min}
				max={max}
				step={step}
				value={draftText}
				onChange={(event) => setDraftText(event.target.value)}
				className={controlInputClassName}
			/>
		</label>
	);
}

/** Small (i) action that opens an accessible explanation beside its subject. */
function InfoHint({ label, text }: { label: string; text: string }) {
	return (
		<Popover.Root>
			<Popover.Trigger
				type="button"
				aria-label={`Explain ${label}`}
				className="flex h-4 w-4 items-center justify-center rounded-full border border-ink-600 font-mono text-[9px] leading-none text-ink-400 transition-colors hover:border-ink-400 hover:text-ink-200 focus-visible:border-ink-400"
			>
				i
			</Popover.Trigger>
			<Popover.Portal>
				<Popover.Content
					aria-label={`${label} explanation`}
					side="bottom"
					align="end"
					sideOffset={8}
					collisionPadding={12}
					className="z-30 w-56 rounded-md border border-ink-700 bg-ink-850 p-2.5 text-[11px] leading-relaxed text-ink-200 shadow-lg outline-none"
				>
					{text}
				</Popover.Content>
			</Popover.Portal>
		</Popover.Root>
	);
}

/** One headline meter: a 0-100% readout plus a width-driven bar, or "n/a". */
function ConsistencyGauge({
	label,
	explanation,
	reading,
}: {
	label: string;
	explanation: string;
	reading: GaugeReading;
}) {
	switch (reading.kind) {
		case "unavailable":
			return (
				<div className="flex flex-col gap-2 rounded-lg border border-ink-700 bg-ink-900 p-4">
					<div className="flex items-start justify-between gap-2">
						<span className="microlabel text-ink-400">{label}</span>
						<InfoHint label={label} text={explanation} />
					</div>
					<span className="font-mono text-2xl font-semibold text-ink-500">
						n/a
					</span>
					<div className="h-2 w-full rounded-full bg-ink-800" />
				</div>
			);
		case "available": {
			const percent = consistencyPercent(reading.value);
			const appearance = tierAppearance(consistencyTier(reading.value));
			return (
				<div className="flex flex-col gap-2 rounded-lg border border-ink-700 bg-ink-900 p-4">
					<div className="flex items-start justify-between gap-2">
						<span className="microlabel text-ink-400">{label}</span>
						<InfoHint label={label} text={explanation} />
					</div>
					<span
						className={`font-mono text-2xl font-semibold tabular-nums ${appearance.textClassName}`}
					>
						{percent}%
					</span>
					<div className="h-2 w-full overflow-hidden rounded-full bg-ink-800">
						<div
							className={`h-full rounded-full transition-[width] duration-300 ${appearance.fillClassName}`}
							style={{ width: `${percent}%` }}
						/>
					</div>
				</div>
			);
		}
		default:
			return assertUnreachableVariant(reading);
	}
}

/** Trajectory metric that fell outside its IQR fence — a problem marker. */
function TrajectoryFlagChip({ flag }: { flag: string }) {
	return (
		<span
			title={flag}
			className="inline-flex items-center rounded border border-alert-500/40 bg-alert-500/10 px-1.5 py-0.5 font-mono text-[10px] text-alert-400"
		>
			{consistencyMetricLabel(flag)}
		</span>
	);
}

/** Endpoint agreement flag (start/end pose or camera view) — a distinct marker
 * family from the motion flags, so a start/end disagreement reads at a glance. */
function EndpointFlagChip({ flag }: { flag: string }) {
	return (
		<span
			title={flag}
			className="inline-flex items-center rounded border border-mark-500/40 bg-mark-500/10 px-1.5 py-0.5 font-mono text-[10px] text-mark-400"
		>
			{consistencyMetricLabel(flag)}
		</span>
	);
}

/** The flag chips for one outlier row: motion flags (when the trajectory axis
 * ran) plus endpoint start/end agreement flags, with graceful empty states. */
function OutlierFlags({
	trajectoryAvailable,
	trajectoryFlags,
	endpointFlags,
}: {
	trajectoryAvailable: boolean;
	trajectoryFlags: readonly string[];
	endpointFlags: readonly string[];
}) {
	const hasMotionFlags = trajectoryFlags.length > 0;
	const hasEndpointFlags = endpointFlags.length > 0;
	if (!trajectoryAvailable && !hasEndpointFlags) {
		return (
			<span className="font-mono text-[10px] text-ink-500">trajectory n/a</span>
		);
	}
	if (trajectoryAvailable && !hasMotionFlags && !hasEndpointFlags) {
		return (
			<span className="font-mono text-[10px] text-ink-500">
				no motion flags
			</span>
		);
	}
	return (
		<div className="flex flex-wrap items-center gap-1">
			{trajectoryAvailable
				? trajectoryFlags.map((flag) => (
						<TrajectoryFlagChip key={flag} flag={flag} />
					))
				: null}
			{endpointFlags.map((flag) => (
				<EndpointFlagChip key={flag} flag={flag} />
			))}
		</div>
	);
}

/**
 * One ranked least-consistent episode: a hover-to-play preview clip (evidence
 * for eyeballing the outlier), its deviation stats, and the trajectory flags.
 * The stretched button opens the episode via the normal episode-open flow.
 */
function OutlierRow({
	rank,
	episode,
	trajectoryAvailable,
	previewThumbnailUrl,
	isPreviewThumbnailLoading,
	onOpen,
}: {
	rank: number;
	episode: EpisodeConsistencyDto;
	trajectoryAvailable: boolean;
	previewThumbnailUrl: string | null;
	isPreviewThumbnailLoading: boolean;
	onOpen: () => void;
}) {
	const [isPreviewPlaying, setIsPreviewPlaying] = useState(false);
	const previewVideoUrl = Object.values(episode.preview_urls)[0] ?? null;
	return (
		<li>
			<article
				onMouseEnter={() => setIsPreviewPlaying(true)}
				onMouseLeave={() => setIsPreviewPlaying(false)}
				className="group relative flex items-center gap-4 rounded-lg border border-ink-700 bg-ink-900 p-3 transition-colors hover:border-ink-500"
			>
				<button
					type="button"
					onClick={onOpen}
					onFocus={() => setIsPreviewPlaying(true)}
					onBlur={() => setIsPreviewPlaying(false)}
					aria-label={`Open ${formatEpisodeLabel(episode.episode_index)}`}
					className="absolute inset-0 cursor-pointer"
				/>
				<span className="shrink-0 font-mono text-sm font-semibold text-ink-500 tabular-nums">
					#{rank}
				</span>
				<div className="relative aspect-video w-32 shrink-0 overflow-hidden rounded-md border border-ink-700 bg-ink-950">
					{isPreviewThumbnailLoading ? (
						<MediaBufferingOverlay label="Loading episode preview image" />
					) : previewThumbnailUrl === null ? (
						<div className="flex h-full w-full items-center justify-center font-mono text-[10px] text-ink-500">
							no preview
						</div>
					) : (
						<VideoPreview
							thumbnailUrl={previewThumbnailUrl}
							previewVideoUrl={previewVideoUrl}
							altText={`Representative frame from ${formatEpisodeLabel(episode.episode_index)}`}
							isPlaying={isPreviewPlaying}
						/>
					)}
				</div>
				<div className="flex min-w-0 flex-1 flex-col gap-1.5">
					<div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
						<span className="font-mono text-[13px] font-semibold text-ink-100">
							{formatEpisodeLabel(episode.episode_index)}
						</span>
						<span className="flex items-baseline gap-1.5 font-mono tabular-nums">
							<span className="microlabel text-ink-500">outlier</span>
							<span className="text-alert-400">
								{formatScoreForDisplay(episode.combined_outlier_score)}
							</span>
						</span>
						<span className="flex items-baseline gap-1.5 font-mono tabular-nums">
							<span className="microlabel text-ink-500">visual dev</span>
							<span className="text-ink-200">
								{formatScoreForDisplay(episode.visual_deviation)}
							</span>
						</span>
					</div>
					<OutlierFlags
						trajectoryAvailable={trajectoryAvailable}
						trajectoryFlags={episode.trajectory_flags}
						endpointFlags={episode.endpoint_flags}
					/>
				</div>
				<ChevronRightIcon
					aria-hidden="true"
					className="shrink-0 text-ink-600 transition-colors group-hover:text-ink-300"
				/>
			</article>
		</li>
	);
}

type NonEmptyConsistencyEpisodes = readonly [
	EpisodeConsistencyDto,
	...EpisodeConsistencyDto[],
];

function nonEmptyConsistencyEpisodes(
	episodes: readonly EpisodeConsistencyDto[],
): NonEmptyConsistencyEpisodes | null {
	return episodes.length === 0
		? null
		: (episodes as NonEmptyConsistencyEpisodes);
}

function ConsistencyOutlierList({
	datasetId,
	episodes,
	trajectoryAvailable,
	onOpenEpisode,
}: {
	datasetId: string;
	episodes: NonEmptyConsistencyEpisodes;
	trajectoryAvailable: boolean;
	onOpenEpisode: (
		datasetId: string,
		episodeIndex: number,
		reason: ConsistencyOutlierReason,
	) => void;
}) {
	const previewFramesQuery = useQuery(
		episodePreviewFramesQueryOptions({
			datasetId,
			episodeIndices: episodes.map((episode) => episode.episode_index) as [
				number,
				...number[],
			],
		}),
	);
	const previewThumbnailByEpisode = new Map<number, string>();
	for (const episodePreviewFrames of previewFramesQuery.data?.episodes ?? []) {
		const middleFrame =
			episodePreviewFrames.frames[
				Math.floor(episodePreviewFrames.frames.length / 2)
			];
		if (middleFrame !== undefined) {
			previewThumbnailByEpisode.set(
				episodePreviewFrames.episode_index,
				middleFrame.thumb_url,
			);
		}
	}

	return (
		<ol className="flex flex-col gap-2">
			{episodes.map((episode, rankIndex) => (
				<OutlierRow
					key={episode.episode_index}
					rank={rankIndex + 1}
					episode={episode}
					trajectoryAvailable={trajectoryAvailable}
					previewThumbnailUrl={
						previewThumbnailByEpisode.get(episode.episode_index) ?? null
					}
					isPreviewThumbnailLoading={previewFramesQuery.isPending}
					onOpen={() =>
						onOpenEpisode(datasetId, episode.episode_index, {
							trajectoryFlags: episode.trajectory_flags,
							endpointFlags: episode.endpoint_flags,
							visualDeviation: episode.visual_deviation,
							combinedOutlierScore: episode.combined_outlier_score,
						})
					}
				/>
			))}
		</ol>
	);
}

/** Gauges, the trajectory-n/a note, and the ranked least-consistent list. */
function ConsistencyReportBody({
	report,
	isFetching,
	onOpenEpisode,
}: {
	report: ConsistencyReportDto;
	isFetching: boolean;
	onOpenEpisode: (
		datasetId: string,
		episodeIndex: number,
		reason: ConsistencyOutlierReason,
	) => void;
}) {
	const trajectoryReading: GaugeReading = report.trajectory_available
		? { kind: "available", value: report.trajectory_consistency }
		: { kind: "unavailable" };
	const endpointReading: GaugeReading = report.endpoint_available
		? { kind: "available", value: report.endpoint_consistency }
		: { kind: "unavailable" };
	const outlierEpisodes = nonEmptyConsistencyEpisodes(report.least_consistent);

	return (
		<div className="flex flex-col gap-6">
			<SurfaceSection
				title="Consistency scores"
				description="Dataset-level agreement across visual and motion signals."
				headerAccessory={
					<span className="font-mono text-[11px] text-ink-500 tabular-nums">
						over {formatCount(report.episode_count)} episode
						{report.episode_count === 1 ? "" : "s"}
					</span>
				}
			>
				<div
					className={`grid gap-3 sm:grid-cols-2 lg:grid-cols-4 ${
						isFetching ? "opacity-60 transition-opacity" : ""
					}`}
				>
					<ConsistencyGauge
						label="overall"
						explanation="Mean of the available axes (visual, plus trajectory when the dataset has motion data). Higher = this dataset's episodes are more alike overall."
						reading={{ kind: "available", value: report.overall_consistency }}
					/>
					<ConsistencyGauge
						label="visual"
						explanation="How alike the camera views look across episodes, from pooled frame embeddings versus the dataset centroid. Higher = episodes look more similar."
						reading={{ kind: "available", value: report.visual_consistency }}
					/>
					<ConsistencyGauge
						label="trajectory"
						explanation="How alike the robot motion is across episodes — duration, jerk, peak velocity, motionless fraction, and final pose. Higher = motions are more similar; n/a when the dataset declares no action/state."
						reading={trajectoryReading}
					/>
					<ConsistencyGauge
						label="endpoint"
						explanation="Whether each episode STARTS and ENDS like the others — the first/last joint pose (state) and camera view. Higher = starts and ends line up; n/a when there are too few episodes to score agreement."
						reading={endpointReading}
					/>
				</div>
				{report.trajectory_available ? null : (
					<p className="mt-2 text-xs text-ink-500">
						Trajectory is n/a — this dataset declares no action or state
						features, so overall consistency reflects the visual axis only.
					</p>
				)}
			</SurfaceSection>

			<SurfaceSection
				title="Least consistent episodes"
				description="Episodes furthest from the dataset's typical behavior."
				headerAccessory={
					report.least_consistent.length > 0 ? (
						<span className="font-mono text-[11px] text-ink-500 tabular-nums">
							{formatCount(report.least_consistent.length)} shown
						</span>
					) : null
				}
			>
				{outlierEpisodes === null ? (
					<p className="border-l-2 border-ink-700 px-4 py-3 text-sm text-ink-400">
						No outlier episodes — every episode sits close to the dataset
						center.
						{report.episode_count <= 2
							? " This dataset is tiny, so consistency is easily skewed by a single episode."
							: ""}
					</p>
				) : (
					<div
						className={`flex flex-col gap-2 ${
							isFetching ? "opacity-60 transition-opacity" : ""
						}`}
					>
						<ConsistencyOutlierList
							datasetId={report.dataset}
							episodes={outlierEpisodes}
							trajectoryAvailable={report.trajectory_available}
							onOpenEpisode={onOpenEpisode}
						/>
					</div>
				)}
			</SurfaceSection>

			{report.variance_heatmap && report.variance_heatmap.groups.length > 0 ? (
				<SurfaceSection
					title="Action variance over time"
					description="Where commanded motion diverges along a normalized demonstration timeline."
					headerAccessory={
						<span className="flex items-center gap-2">
							<span className="font-mono text-[11px] text-ink-500 tabular-nums">
								{formatCount(report.variance_heatmap.groups.length)} task
								{report.variance_heatmap.groups.length === 1 ? "" : "s"}
							</span>
							<InfoHint
								label="action variance over time"
								text="Per task, WHERE along a normalized demonstration timeline (left = start, right = end) the episodes diverge in commanded motion. Rows are action dimensions; brighter = more disagreement at that point in time."
							/>
						</span>
					}
				>
					<ActionVarianceHeatmap heatmap={report.variance_heatmap} />
				</SurfaceSection>
			) : null}
		</div>
	);
}

function ConsistencySkeleton() {
	return (
		<div className="flex flex-col gap-6 motion-safe:animate-pulse">
			<div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
				{GAUGE_SKELETON_KEYS.map((skeletonKey) => (
					<div
						key={skeletonKey}
						className="h-24 rounded-lg border border-ink-700 bg-ink-900"
					/>
				))}
			</div>
			<div className="flex flex-col gap-2">
				{OUTLIER_SKELETON_KEYS.map((skeletonKey) => (
					<div
						key={skeletonKey}
						className="h-20 rounded-lg border border-ink-700 bg-ink-900"
					/>
				))}
			</div>
		</div>
	);
}

/**
 * Dataset consistency: how alike a single dataset's episodes are (visual
 * camera-view spread plus robot-motion spread), with the actionable
 * least-consistent episodes ranked for review. Consistency is inherently
 * per-dataset, so it only runs in the single-dataset scope; the all-datasets
 * scope shows a picker instead.
 */
export function ConsistencyView({
	exactTask,
	onOpenEpisode,
	onNavigateToDatasets,
}: {
	exactTask: string | null;
	onOpenEpisode: (
		datasetId: string,
		episodeIndex: number,
		reason: ConsistencyOutlierReason,
	) => void;
	onNavigateToDatasets: () => void;
}) {
	const { activeScope, setActiveScope } = useActiveScope();
	const datasetsQuery = useQuery(datasetListQueryOptions());
	const [outlierLimit, setOutlierLimit] = useState(DEFAULT_OUTLIER_LIMIT);
	const [iqrK, setIqrK] = useState(DEFAULT_IQR_K);

	const datasets = datasetsQuery.data?.datasets;
	const singleDatasetId = singleDatasetIdOfScope(activeScope);
	const singleDatasetSummary =
		singleDatasetId === null
			? null
			: (datasets?.find((dataset) => dataset.id === singleDatasetId) ?? null);
	const isDatasetIndexed =
		singleDatasetSummary != null &&
		isDatasetSummaryReadyForViewing(singleDatasetSummary);

	const consistencyQuery = useQuery({
		...consistencyQueryOptions({
			datasetId: singleDatasetId ?? "none",
			outlierLimit,
			iqrK,
			exactTask,
		}),
		enabled: singleDatasetId !== null && isDatasetIndexed,
	});

	if (datasetsQuery.isError) {
		return (
			<ErrorBanner
				error={datasetsQuery.error}
				title="Could not load datasets"
			/>
		);
	}
	if (datasets === undefined) {
		return (
			<div className="h-40 rounded-lg border border-ink-700 bg-ink-900 motion-safe:animate-pulse" />
		);
	}
	if (datasets.length === 0) {
		return (
			<CenteredNoticeCard
				title="No datasets registered"
				body="Consistency scores how alike a dataset's episodes are. Register and index a dataset to measure it."
				actionLabel="Add a dataset"
				onAction={onNavigateToDatasets}
			/>
		);
	}
	// Consistency needs exactly one dataset; the all and multi-dataset list scopes
	// select none or many, so offer a single-dataset picker.
	if (activeScope.kind !== "one") {
		return (
			<PickDatasetPrompt
				datasets={datasets}
				onPickDataset={(datasetId) =>
					setActiveScope({ kind: "one", datasetId })
				}
			/>
		);
	}
	if (singleDatasetSummary === null) {
		return (
			<CenteredNoticeCard
				title="Pick a dataset"
				body="Choose a dataset in the top bar, or manage datasets to index a new one."
				actionLabel="Go to datasets"
				onAction={onNavigateToDatasets}
			/>
		);
	}
	if (!isDatasetIndexed) {
		return (
			<NotIndexedConsistencyNotice
				dataset={singleDatasetSummary}
				onNavigateToDatasets={onNavigateToDatasets}
			/>
		);
	}

	const report = consistencyQuery.data;

	return (
		<div className="flex flex-col gap-6">
			<header className="flex flex-wrap items-center gap-3">
				<h1 className="font-mono text-lg font-semibold text-ink-100">
					Dataset consistency
				</h1>
				<DatasetChip datasetId={activeScope.datasetId} />
			</header>

			<div className="flex flex-wrap items-center gap-x-4 gap-y-2">
				<DebouncedNumberControl
					inputId="consistency-outlier-limit"
					label="outlier limit"
					value={outlierLimit}
					min={MIN_OUTLIER_LIMIT}
					max={MAX_OUTLIER_LIMIT}
					step={1}
					integerOnly
					onCommit={setOutlierLimit}
				/>
				<details className="group">
					<summary className="microlabel cursor-pointer list-none rounded px-1 py-0.5 text-ink-400 transition-colors hover:text-ink-200">
						advanced{" "}
						<span
							aria-hidden="true"
							className="inline-block transition-transform group-open:rotate-90"
						>
							›
						</span>
					</summary>
					<span className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-2">
						<DebouncedNumberControl
							inputId="consistency-iqr-k"
							label="IQR k"
							value={iqrK}
							min={MIN_IQR_K}
							max={MAX_IQR_K}
							step={0.1}
							onCommit={setIqrK}
						/>
						<span className="max-w-xs text-[11px] text-ink-500">
							Fence multiplier for flagging trajectory-metric outliers. Higher =
							fewer flags.
						</span>
					</span>
				</details>
				<span className="ml-auto font-mono text-[11px] text-ink-400 tabular-nums">
					{consistencyQuery.isFetching ? "measuring…" : ""}
				</span>
			</div>

			{consistencyQuery.isError ? (
				<ErrorBanner
					error={consistencyQuery.error}
					title="Could not measure consistency"
				/>
			) : report === undefined ? (
				<ConsistencySkeleton />
			) : (
				<ConsistencyReportBody
					report={report}
					isFetching={consistencyQuery.isFetching}
					onOpenEpisode={onOpenEpisode}
				/>
			)}

			<SurfaceSection
				title="Endpoint contact sheet"
				description="First and last frames ranked by how unusual each episode's start and end look."
			>
				<EndpointContactSheet
					datasetId={activeScope.datasetId}
					exactTask={exactTask}
					onOpenEpisode={onOpenEpisode}
				/>
			</SurfaceSection>
		</div>
	);
}

import { ChevronRightIcon } from "@radix-ui/react-icons";

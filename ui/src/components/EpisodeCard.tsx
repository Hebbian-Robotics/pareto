import { type ReactNode, useEffect, useRef, useState } from "react";
import { apiUrl } from "../api/apiUrl";
import { displayDatasetName } from "../lib/datasetDisplayNames";
import {
	formatCount,
	formatDistanceForDisplay,
	formatEpisodeLabel,
	formatScoreForDisplay,
	formatSecondsAsDuration,
	formatTimestampLabel,
} from "../lib/formatters";
import {
	AnnotationKeyChip,
	CameraChip,
	DatasetChip,
	ScoreBadge,
} from "./Badge";
import { CurationFlagControl } from "./CurationFlagControl";
import type {
	BrowseSequenceRanking,
	EpisodeCardModel,
	EpisodeCardPresentation,
	EpisodeCardRenderFrame,
} from "./episodeCardModel";
import {
	browseSequenceNumber,
	buildEpisodeCardMediaState,
	isBrowseSequenceReference,
} from "./episodeCardModel";
import { HitTickTrack } from "./HitTickTrack";
import {
	MediaBufferingOverlay,
	VideoPosterPreview,
	VideoPreview,
} from "./VideoPreview";

const CAMERA_CHIPS_SHOWN = 3;
const STRIP_FRAMES_SHOWN = 4;
const ANNOTATION_CHIPS_SHOWN = 3;

function assertUnreachableVariant(unreachableVariant: never): never {
	throw new Error(
		`Unhandled episode card variant: ${String(unreachableVariant)}`,
	);
}

function episodeCardFrameLabel(frame: EpisodeCardRenderFrame): string {
	switch (frame.kind) {
		case "query_evidence":
			return "Evidence";
		case "neutral_preview":
			return "Preview";
	}
}

function episodeCardFrameTitle(frame: EpisodeCardRenderFrame): string {
	const timestampLabel = formatTimestampLabel(frame.timestampSecs);
	switch (frame.kind) {
		case "query_evidence":
			return `${timestampLabel} · ${formatScoreForDisplay(frame.score)}`;
		case "neutral_preview":
			return timestampLabel;
	}
}

/**
 * Selection is a per-dataset curation concept, so it is only offered in the
 * single-dataset scope. `null` hides the toggle entirely (the cross-dataset
 * "all" scope, where there is no single export target).
 */
export type EpisodeCardSelection = {
	isSelected: boolean;
	onToggleSelection: () => void;
};

function BrowseSequenceRankingFooter({
	ranking,
}: {
	ranking: BrowseSequenceRanking;
}): ReactNode {
	const sequenceNumber = browseSequenceNumber(ranking);
	if (sequenceNumber === null) {
		return (
			<div className="flex items-center justify-between border-t border-ink-800 pt-2">
				<span className="microlabel text-ink-500">exploration order</span>
				<span className="font-mono text-[10px] text-ink-600">unavailable</span>
			</div>
		);
	}
	const isReferenceEpisode = isBrowseSequenceReference(ranking);
	const sequenceLabel = `#${String(sequenceNumber).padStart(2, "0")}`;

	switch (ranking.kind) {
		case "unavailable":
			return null;
		case "hdbscan_cluster":
			return (
				<div className="flex items-end justify-between gap-3 border-t border-ink-800 pt-2">
					<div className="min-w-0">
						<span className="microlabel block text-ink-400">
							{isReferenceEpisode ? "reference point" : "centroid distance"}
						</span>
						<span className="mt-0.5 block truncate font-mono text-[10px] text-ink-500">
							cluster {ranking.clusterId} · sequence {sequenceLabel}
						</span>
					</div>
					<span
						title="Raw cosine distance from the assigned cluster centroid"
						className="shrink-0 font-mono text-sm font-semibold text-score-400 tabular-nums"
					>
						{formatDistanceForDisplay(ranking.distanceFromClusterCentroid)}
					</span>
				</div>
			);
		case "hdbscan_noise":
			return (
				<div className="flex items-end justify-between gap-3 border-t border-ink-800 pt-2">
					<div className="min-w-0">
						<span className="microlabel block text-ink-400">
							nearest-centroid distance
						</span>
						<span className="mt-0.5 block truncate font-mono text-[10px] text-ink-500">
							noise · sequence {sequenceLabel}
						</span>
					</div>
					<span
						title="Raw cosine distance from the nearest detected cluster centroid"
						className="shrink-0 font-mono text-sm font-semibold text-score-400 tabular-nums"
					>
						{formatDistanceForDisplay(
							ranking.distanceFromNearestClusterCentroid,
						)}
					</span>
				</div>
			);
	}
	return assertUnreachableVariant(ranking);
}

export function EpisodeCardRankingFooter({
	presentation,
}: {
	presentation: EpisodeCardPresentation;
}): ReactNode {
	switch (presentation.kind) {
		case "query_match":
			return (
				<div className="flex items-center justify-between border-t border-ink-800 pt-2">
					<span className="microlabel text-ink-400">match</span>
					<ScoreBadge score={presentation.score} />
				</div>
			);
		case "episode_similarity":
			return (
				<div className="flex items-center justify-between border-t border-ink-800 pt-2">
					<span className="microlabel text-ink-400">similarity</span>
					<ScoreBadge score={presentation.score} />
				</div>
			);
		case "browse_sequence":
			return <BrowseSequenceRankingFooter ranking={presentation.ranking} />;
	}
	return assertUnreachableVariant(presentation);
}

export function EpisodeCardSkeleton() {
	return (
		<div
			aria-hidden="true"
			className="overflow-hidden rounded-lg border border-ink-700 bg-ink-900 motion-safe:animate-pulse"
		>
			<div className="aspect-video bg-ink-800" />
			<div className="grid grid-cols-4 gap-px bg-ink-950">
				<div className="h-12 bg-ink-800/80" />
				<div className="h-12 bg-ink-800/80" />
				<div className="h-12 bg-ink-800/80" />
				<div className="h-12 bg-ink-800/80" />
			</div>
			<div className="flex flex-col gap-3 p-3">
				<div className="h-3 w-24 rounded bg-ink-800" />
				<div className="h-3 w-3/4 rounded bg-ink-800" />
				<div className="h-3 w-36 rounded bg-ink-800/70" />
			</div>
		</div>
	);
}

/**
 * The canonical episode card across search, browse, and visual-neighbor
 * surfaces: one timed frame, a short filmstrip, hover playback, and shared
 * episode metadata. Ranking-only evidence (score and hit fingerprint) remains
 * explicit instead of being manufactured for unranked preview frames.
 */
export function EpisodeCard({
	episodeCard,
	annotationKeys,
	datasetChipLabel,
	selection,
	onOpenEpisode,
}: {
	episodeCard: EpisodeCardModel;
	/** Unique annotation keys on this episode (human curation chips). */
	annotationKeys: readonly string[];
	/** Dataset id to show as a chip (cross-dataset results), or `null` to hide. */
	datasetChipLabel: string | null;
	/** Per-dataset selection controls, or `null` when selection is unavailable. */
	selection: EpisodeCardSelection | null;
	onOpenEpisode: () => void;
}) {
	const articleElementRef = useRef<HTMLElement | null>(null);
	const [isNearViewport, setIsNearViewport] = useState(
		() => typeof IntersectionObserver === "undefined",
	);
	const [isPreviewPlaying, setIsPreviewPlaying] = useState(false);

	useEffect(() => {
		const articleElement = articleElementRef.current;
		if (
			articleElement === null ||
			typeof IntersectionObserver === "undefined"
		) {
			return;
		}
		const observer = new IntersectionObserver(
			(entries) =>
				setIsNearViewport(entries.some((entry) => entry.isIntersecting)),
			{ rootMargin: "500px 0px" },
		);
		observer.observe(articleElement);
		return () => observer.disconnect();
	}, []);

	const isSelected = selection?.isSelected ?? false;
	const isBrowseReference =
		episodeCard.presentation.kind === "browse_sequence" &&
		isBrowseSequenceReference(episodeCard.presentation.ranking);
	const browseSequencePosition =
		episodeCard.presentation.kind === "browse_sequence"
			? browseSequenceNumber(episodeCard.presentation.ranking)
			: null;
	const mediaState = buildEpisodeCardMediaState(episodeCard.presentation);
	const cardFrames = mediaState.kind === "frames" ? mediaState.frames : [];
	const primaryFrame = cardFrames[0];
	const stripFrames = cardFrames.slice(1, 1 + STRIP_FRAMES_SHOWN);
	const fallbackPreviewUrl =
		Object.values(episodeCard.previewUrlsByCamera)[0] ?? null;
	const primaryPreviewUrl =
		primaryFrame === undefined
			? fallbackPreviewUrl
			: (episodeCard.previewUrlsByCamera[primaryFrame.camera] ??
				fallbackPreviewUrl);
	const taskText = episodeCard.tasks.join(" · ");
	const episodeLabel = formatEpisodeLabel(episodeCard.episodeIndex);
	const camerasShown = episodeCard.cameras.slice(0, CAMERA_CHIPS_SHOWN);
	const camerasOverflowCount = episodeCard.cameras.length - camerasShown.length;
	const annotationKeysShown = annotationKeys.slice(0, ANNOTATION_CHIPS_SHOWN);
	const annotationKeysOverflowCount =
		annotationKeys.length - annotationKeysShown.length;
	const primaryFrameAltText =
		primaryFrame === undefined
			? ""
			: `${episodeCardFrameLabel(primaryFrame)} frame of episode ${episodeCard.episodeIndex} at ${formatTimestampLabel(primaryFrame.timestampSecs)}`;
	const episodeLengthLabel =
		episodeCard.durationSecs > 0
			? formatSecondsAsDuration(episodeCard.durationSecs)
			: `${formatCount(episodeCard.lengthFrames)} frames`;
	const posterPreviewMode = isPreviewPlaying
		? "playing"
		: isNearViewport
			? "poster"
			: "deferred";

	return (
		<article
			ref={articleElementRef}
			onMouseEnter={() => setIsPreviewPlaying(true)}
			onMouseLeave={() => setIsPreviewPlaying(false)}
			className={`group relative flex flex-col overflow-hidden rounded-lg border bg-ink-900 transition-colors has-[>button:focus-visible]:ring-2 has-[>button:focus-visible]:ring-mark-500/80 ${
				isSelected
					? "border-mark-500/70"
					: isBrowseReference
						? "border-score-500/60 hover:border-score-400/80"
						: "border-ink-700 hover:border-ink-500"
			}`}
		>
			{/* Stretched open affordance; interactive overlays sit above at z-10.
			    It also carries the full task text as the card's hover tooltip. */}
			<button
				type="button"
				onClick={onOpenEpisode}
				onFocus={() => setIsPreviewPlaying(true)}
				onBlur={() => setIsPreviewPlaying(false)}
				aria-label={`Open episode ${episodeCard.episodeIndex} from ${displayDatasetName(episodeCard.datasetId)}`}
				title={taskText === "" ? undefined : taskText}
				className="absolute inset-0 z-[1] cursor-pointer"
			/>

			<div className="relative aspect-video">
				{browseSequencePosition === null ? null : (
					<div
						title={`Exploration sequence number ${browseSequencePosition}${isBrowseReference ? ", reference episode" : ""}`}
						className={`absolute top-2 left-2 z-10 flex items-center gap-1.5 rounded-md border px-2 py-1 font-mono shadow-lg backdrop-blur-sm ${
							isBrowseReference
								? "border-score-400/80 bg-score-500/90 text-ink-950"
								: "border-ink-500/80 bg-ink-950/85 text-ink-100"
						}`}
					>
						<span className="text-sm font-bold tabular-nums">
							#{String(browseSequencePosition).padStart(2, "0")}
						</span>
						{isBrowseReference ? (
							<span className="text-[9px] font-semibold uppercase tracking-wide">
								reference
							</span>
						) : null}
					</div>
				)}
				{mediaState.kind === "loading" ? (
					<div className="relative h-full w-full bg-ink-800/80">
						<MediaBufferingOverlay label="Loading episode preview" />
					</div>
				) : primaryFrame === undefined ? (
					<VideoPosterPreview
						previewVideoUrl={fallbackPreviewUrl}
						previewMode={posterPreviewMode}
					/>
				) : (
					<VideoPreview
						thumbnailUrl={primaryFrame.thumbnailUrl}
						previewVideoUrl={primaryPreviewUrl}
						altText={primaryFrameAltText}
						isPlaying={isPreviewPlaying}
					/>
				)}
				{selection === null ? null : (
					<button
						type="button"
						onClick={selection.onToggleSelection}
						aria-pressed={isSelected}
						aria-label={
							isSelected
								? `Remove episode ${episodeCard.episodeIndex} from selection`
								: `Add episode ${episodeCard.episodeIndex} to selection`
						}
						title={isSelected ? "Remove from selection" : "Add to selection"}
						className={`absolute top-1.5 right-1.5 z-10 flex h-6 w-6 items-center justify-center rounded-full border transition-colors ${
							isSelected
								? "border-mark-500 bg-mark-500 text-ink-950"
								: "border-ink-500 bg-ink-950/70 text-ink-200 opacity-0 hover:border-mark-400 focus-visible:opacity-100 group-hover:opacity-100"
						}`}
					>
						{isSelected ? (
							<CheckIcon aria-hidden="true" />
						) : (
							<PlusIcon aria-hidden="true" />
						)}
					</button>
				)}
			</div>

			{stripFrames.length > 0 ? (
				<div
					className="grid gap-px bg-ink-950"
					style={{
						gridTemplateColumns: `repeat(${stripFrames.length}, minmax(0, 1fr))`,
					}}
				>
					{stripFrames.map((frame) => (
						<img
							key={frame.frameId}
							src={apiUrl(frame.thumbnailUrl)}
							alt={`${episodeCardFrameLabel(frame)} frame at ${formatTimestampLabel(frame.timestampSecs)}`}
							title={episodeCardFrameTitle(frame)}
							loading="lazy"
							className="h-12 w-full object-cover"
						/>
					))}
				</div>
			) : mediaState.kind === "loading" ? (
				<div className="grid grid-cols-4 gap-px bg-ink-950 motion-safe:animate-pulse">
					<div className="h-12 bg-ink-800/80" />
					<div className="h-12 bg-ink-800/80" />
					<div className="h-12 bg-ink-800/80" />
					<div className="h-12 bg-ink-800/80" />
				</div>
			) : mediaState.kind === "unavailable" ? (
				<div className="flex h-12 items-center justify-center bg-ink-950 px-3 font-mono text-[10px] text-ink-500">
					Filmstrip unavailable
				</div>
			) : null}

			<div className="flex flex-col gap-2 p-3">
				<div className="flex items-center justify-between gap-2">
					<span className="font-mono text-[13px] font-semibold text-ink-100">
						{episodeLabel}
					</span>
					<div className="flex min-w-0 items-center gap-1.5">
						{datasetChipLabel === null ? null : (
							<DatasetChip datasetId={datasetChipLabel} />
						)}
						<CurationFlagControl
							datasetId={episodeCard.datasetId}
							episodeIndex={episodeCard.episodeIndex}
							currentFlag={episodeCard.curationFlag}
							compact
						/>
					</div>
				</div>
				<p
					className="truncate text-sm text-ink-300"
					title={taskText === "" ? undefined : taskText}
				>
					{taskText === "" ? "—" : taskText}
				</p>
				<div className="flex flex-wrap items-center gap-1.5">
					<span className="font-mono text-[11px] text-ink-400 tabular-nums">
						{episodeLengthLabel}
					</span>
					{camerasShown.map((cameraKey) => (
						<CameraChip key={cameraKey} cameraKey={cameraKey} />
					))}
					{camerasOverflowCount > 0 ? (
						<span className="font-mono text-[10px] text-ink-500">
							+{camerasOverflowCount}
						</span>
					) : null}
				</div>
				{annotationKeysShown.length > 0 ? (
					<div className="flex flex-wrap items-center gap-1">
						{annotationKeysShown.map((annotationKey) => (
							<AnnotationKeyChip
								key={annotationKey}
								annotationKey={annotationKey}
							/>
						))}
						{annotationKeysOverflowCount > 0 ? (
							<span className="font-mono text-[10px] text-mark-500/70">
								+{annotationKeysOverflowCount}
							</span>
						) : null}
					</div>
				) : null}
				{episodeCard.presentation.kind === "query_match" &&
				episodeCard.presentation.frames.length > 0 ? (
					<HitTickTrack
						frames={episodeCard.presentation.frames}
						durationSecs={episodeCard.durationSecs}
					/>
				) : null}
				<EpisodeCardRankingFooter presentation={episodeCard.presentation} />
			</div>
		</article>
	);
}

import { CheckIcon, PlusIcon } from "@radix-ui/react-icons";

import { RecommendationsSlot, RerunDownloadSlot } from "@edition";
import {
	CheckIcon,
	DragHandleDots2Icon,
	PlayIcon,
} from "@radix-ui/react-icons";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiUrl } from "../api/apiUrl";
import {
	buildEpisodeRerunRecordingHref,
	episodeConsistencyDetailQueryOptions,
	episodeDetailQueryOptions,
	episodeSeriesQueryOptions,
	similarEpisodesQueryOptions,
} from "../api/queries";
import type {
	ConsistencySegmentDto,
	DatasetSummary,
	PreviewRenditionDto,
} from "../client/types.gen";
import { AnnotationsSection } from "../components/AnnotationsSection";
import { BackButton } from "../components/BackButton";
import { DatasetChip, ScoreBadge } from "../components/Badge";
import { CurationFlagControl } from "../components/CurationFlagControl";
import { EpisodeConsistencyPanel } from "../components/EpisodeConsistencyPanel";
import { EpisodeTransport } from "../components/EpisodeTransport";
import { ErrorBanner } from "../components/ErrorBanner";
import { FrameTimeline } from "../components/FrameTimeline";
import { JointSeriesCharts } from "../components/JointSeriesCharts";
import { QualityMenu } from "../components/QualityMenu";
import {
	SIMILAR_EPISODE_LIMIT,
	SimilarEpisodesPanel,
} from "../components/SimilarEpisodesPanel";
import { SurfaceSection } from "../components/SurfaceSection";
import { MediaBufferingOverlay } from "../components/VideoPreview";
import { assertUnreachableVariant } from "../lib/assertUnreachable";
import {
	CAMERA_WIDTH_STEP_PX,
	loadEpisodeCameraLayout,
	MAXIMUM_CAMERA_WIDTH_PX,
	MINIMUM_CAMERA_WIDTH_PX,
	moveCameraByOffset,
	moveCameraToTargetPosition,
	orderCamerasByPreference,
	saveEpisodeCameraLayout,
} from "../lib/episodeCameraLayout";
import {
	formatCount,
	formatEpisodeLabel,
	formatSecondsAsDuration,
} from "../lib/formatters";
import { useSyncedMultiCameraPlayback } from "../lib/useSyncedMultiCameraPlayback";
import {
	captureAutomaticQualityEnvironment,
	collectQualityHeights,
	detectCodecSupport,
	estimateAutomaticQualityBudgetHeight,
	loadQualityPreference,
	nextLowerQualityBudgetHeight,
	type QualityPreference,
	resolveBudgetHeight,
	saveQualityPreference,
	selectPlayableLadder,
	selectUsableRenditionForBudgetHeight,
} from "../lib/videoQuality";
import { useEpisodeSelection } from "../state/episodeSelectionContext";
import {
	type ConsistencyOutlierReason,
	defaultEpisodeViewMode,
	type EpisodeViewMode,
} from "../state/viewState";

/** One continuous buffering incident may lower Auto quality at most once. */
const SUSTAINED_AUTO_BUFFERING_MILLISECONDS = 3_000;

const NO_FAILED_PLAYBACK_URLS_BY_CAMERA: ReadonlyMap<
	string,
	ReadonlySet<string>
> = new Map();
const NO_FAILED_PLAYBACK_URLS: ReadonlySet<string> = new Set();

type ScopedFailedPlaybackUrls = {
	playbackSourceScopeKey: string;
	failedPlaybackUrlsByCamera: ReadonlyMap<string, ReadonlySet<string>>;
};

type ScopedAutomaticQualityCeiling = {
	playbackSourceScopeKey: string;
	maximumHeight: number;
};

/** Tab label for an episode drill-down mode; exhaustive over the union. */
function episodeViewModeLabel(mode: EpisodeViewMode): string {
	switch (mode) {
		case "normal":
			return "View";
		case "recommendations":
			return "Recommendations";
		default:
			return assertUnreachableVariant(mode);
	}
}

/**
 * The prominent tab strip at the top of the episode window. Rendered as real
 * tabs (underlined active state, full-height hit targets) so it reads as a
 * switchable surface rather than a single scrolling page.
 */
function EpisodeTabBar({
	mode,
	onModeChange,
}: {
	mode: EpisodeViewMode;
	onModeChange: (mode: EpisodeViewMode) => void;
}) {
	const modeOptions: readonly EpisodeViewMode[] = ["normal", "recommendations"];
	return (
		<div
			role="tablist"
			aria-label="Episode view"
			className="flex items-stretch border-b border-ink-700 bg-ink-900/60"
		>
			{modeOptions.map((modeOption) => {
				const isActive = modeOption === mode;
				return (
					<button
						key={modeOption}
						type="button"
						role="tab"
						aria-selected={isActive}
						onClick={() => onModeChange(modeOption)}
						className={`-mb-px border-b-2 px-5 py-3 font-mono text-sm transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-mark-400 ${
							isActive
								? "border-mark-500 text-ink-100"
								: "border-transparent text-ink-400 hover:border-ink-600 hover:text-ink-200"
						}`}
					>
						{episodeViewModeLabel(modeOption)}
					</button>
				);
			})}
		</div>
	);
}

/** Subtle inline note for the joint-plot area when series data is missing. */
function JointDataUnavailableNote() {
	return (
		<p className="border-l-2 border-ink-700 px-3 py-2 text-xs text-ink-500">
			Joint data isn't available for this dataset.
		</p>
	);
}

function JointSeriesSkeleton() {
	return (
		<div className="grid gap-4 motion-safe:animate-pulse md:grid-cols-2">
			<div className="h-24 rounded-md border border-ink-700 bg-ink-900" />
			<div className="h-24 rounded-md border border-ink-700 bg-ink-900" />
		</div>
	);
}

/**
 * The joint-signal plots for one episode. Series is an optional index sidecar,
 * so a 404/absent series (older or un-backfilled index) or a dataset with no
 * state/action columns falls back to a quiet note while the player keeps
 * working.
 */
function JointSeriesSection({
	datasetId,
	episodeIndex,
	durationSec,
	currentTimeSec,
	segments,
	onSeekToSeconds,
}: {
	datasetId: string;
	episodeIndex: number;
	durationSec: number;
	currentTimeSec: number;
	segments: readonly ConsistencySegmentDto[];
	onSeekToSeconds: (targetSec: number) => void;
}) {
	const seriesQuery = useQuery(
		episodeSeriesQueryOptions({ datasetId, episodeIndex }),
	);
	const series = seriesQuery.data;
	const hasSeriesData =
		series !== undefined &&
		(series.state.length > 0 || series.action.length > 0);

	const renderBody = () => {
		if (seriesQuery.isError) {
			return <JointDataUnavailableNote />;
		}
		if (series === undefined) {
			return <JointSeriesSkeleton />;
		}
		if (!hasSeriesData) {
			return <JointDataUnavailableNote />;
		}
		return (
			<JointSeriesCharts
				series={series}
				durationSec={durationSec}
				currentTimeSec={currentTimeSec}
				segments={segments}
				onSeekToSeconds={onSeekToSeconds}
			/>
		);
	};

	return (
		<SurfaceSection
			title="Joint signals"
			description="Normalized state and action traces sharing the video playhead."
			initiallyOpen={true}
		>
			{renderBody()}
		</SurfaceSection>
	);
}

/**
 * Full episode inspection built around ONE shared transport: every camera plays
 * on a single playhead, with the joint state/action plots and localized anomaly
 * spans tracking the same episode time. The sibling consistency tab is a
 * frontend-only recommendations workspace. Rerun stays
 * available as a subtle secondary action for heavy analysis.
 *
 * `datasetId` is the episode's OWN dataset (threaded from the result card), so
 * detail, preview, series, and Rerun-download URLs all resolve against the right
 * dataset even when the search spanned every dataset.
 */
export function EpisodeView({
	datasetId,
	episodeIndex,
	activeQueryText,
	onActiveQueryChange,
	scoreFromSearch,
	isSelectionEnabled,
	mode = defaultEpisodeViewMode,
	onModeChange,
	consistencyReason,
	datasetSummaries,
	exactTask,
	onOpenEpisode,
	onBackToResults,
	backDestinationLabel,
}: {
	datasetId: string;
	episodeIndex: number;
	activeQueryText: string | null;
	/** Set or clear (null) the active query without leaving the episode. */
	onActiveQueryChange: (queryText: string | null) => void;
	scoreFromSearch: number | null;
	/** Selection/export is single-dataset only; off in the all-datasets scope. */
	isSelectionEnabled: boolean;
	/** URL-backed episode detail tab; report deep-links arrive in Viewer. */
	mode?: EpisodeViewMode;
	onModeChange: (mode: EpisodeViewMode) => void;
	/**
	 * Why the dataset-level consistency report surfaced this episode; present on
	 * that report's deep-link, so Viewer can state the reason even when the
	 * per-episode localization finds no time span to highlight.
	 */
	consistencyReason?: ConsistencyOutlierReason;
	datasetSummaries: readonly DatasetSummary[];
	/** URL-backed exact task scope applied to visual neighbors. */
	exactTask: string | null;
	/** Open a visual neighbor in the same viewer surface. */
	onOpenEpisode: (datasetId: string, episodeIndex: number) => void;
	onBackToResults: () => void;
	/** Human-readable label for the router-preserved viewer origin. */
	backDestinationLabel: string;
}) {
	const { isEpisodeSelected, toggleEpisodeSelection } = useEpisodeSelection();
	const queryClient = useQueryClient();
	useEffect(() => {
		void queryClient.prefetchQuery(
			similarEpisodesQueryOptions({
				datasetId,
				episodeIndex,
				againstDatasetId: null,
				limit: SIMILAR_EPISODE_LIMIT,
				exactTask,
			}),
		);
	}, [datasetId, episodeIndex, exactTask, queryClient]);

	// Preview quality is a per-viewer choice, persisted across sessions. Changing
	// it swaps every camera's <video> src; the synced-playback hook re-applies the
	// shared playhead (and resumes if playing) on each element's canplay, so all
	// cameras stay in lockstep through the switch.
	const [qualityPreference, setQualityPreference] = useState<QualityPreference>(
		() => loadQualityPreference(),
	);
	const [cameraLayout, setCameraLayout] = useState(() =>
		loadEpisodeCameraLayout(datasetId),
	);
	const [draggedCameraName, setDraggedCameraName] = useState<string | null>(
		null,
	);
	// Browser connection/device hints are snapshotted rather than re-read on the
	// ~60fps playback tick. They are re-sampled only on an explicit quality
	// choice, while camera count and the user's stable tile-size preference refine
	// the snapshot without consulting a fluctuating network estimate.
	const [automaticQualityEnvironment, setAutomaticQualityEnvironment] =
		useState(() => captureAutomaticQualityEnvironment());
	const [scopedFailedPlaybackUrls, setScopedFailedPlaybackUrls] =
		useState<ScopedFailedPlaybackUrls>(() => ({
			playbackSourceScopeKey: "pending",
			failedPlaybackUrlsByCamera: new Map(),
		}));
	const [scopedAutomaticQualityCeiling, setScopedAutomaticQualityCeiling] =
		useState<ScopedAutomaticQualityCeiling | null>(null);
	const hasDowngradedForCurrentBufferingIncidentRef = useRef(false);

	// Draft for the within-episode search form; follows the URL-backed query.
	const [episodeQueryDraft, setEpisodeQueryDraft] = useState(
		activeQueryText ?? "",
	);
	useEffect(() => {
		setEpisodeQueryDraft(activeQueryText ?? "");
	}, [activeQueryText]);

	const episodeDetailQuery = useQuery(
		episodeDetailQueryOptions({
			datasetId,
			episodeIndex,
			queryText: activeQueryText,
		}),
	);
	const episodeDetail = episodeDetailQuery.data;
	const durationSec = episodeDetail?.duration_secs ?? 0;

	const playback = useSyncedMultiCameraPlayback(durationSec);

	// The quality ladder offered in the menu is the union of every camera's
	// available rungs; `autoResolvedHeight` is what "Auto" resolves to on this
	// connection (a hint shown beside the "Auto" option), from the same snapshot
	// the players use so the hint and the actual rung agree.
	// Depth views are extra synchronized angles: viridis-colorized h264
	// previews sharing the RGB ladder's aligned-keyframe contract, so they
	// join the same lockstep grid. They are never searchable — the server
	// keeps them out of `cameras` and only lists ones with renditions.
	// Probed once per mount: a ladder must not reshuffle under a playing video.
	const codecSupport = useMemo(() => detectCodecSupport(), []);
	// Reduce every camera to the renditions THIS browser can decode before any
	// rung selection happens, so quality choice and codec choice stay separate
	// and Safari never lands on an AV1 rung it cannot play.
	const episodeCameras = useMemo(() => {
		if (episodeDetail === undefined) {
			return undefined;
		}
		return [
			...episodeDetail.cameras,
			...(episodeDetail.depth_cameras ?? []),
		].map((episodeCamera) => ({
			...episodeCamera,
			renditions: selectPlayableLadder(episodeCamera.renditions, codecSupport),
		}));
	}, [codecSupport, episodeDetail]);
	const depthCameraNames = useMemo(
		() =>
			new Set(
				(episodeDetail?.depth_cameras ?? []).map(
					(episodeCamera) => episodeCamera.camera,
				),
			),
		[episodeDetail],
	);
	const availableQualityHeights = useMemo(
		() =>
			collectQualityHeights(
				(episodeCameras ?? []).map((episodeCamera) => episodeCamera.renditions),
			),
		[episodeCameras],
	);
	const playbackSourceScopeKey = useMemo(
		() =>
			`${datasetId}:${episodeIndex}:${(episodeCameras ?? [])
				.flatMap((episodeCamera) =>
					episodeCamera.renditions.map((rendition) => rendition.url),
				)
				.join("\n")}`,
		[datasetId, episodeCameras, episodeIndex],
	);
	const failedPlaybackUrlsByCamera =
		scopedFailedPlaybackUrls.playbackSourceScopeKey === playbackSourceScopeKey
			? scopedFailedPlaybackUrls.failedPlaybackUrlsByCamera
			: NO_FAILED_PLAYBACK_URLS_BY_CAMERA;
	const automaticQualityBudgetHeight = estimateAutomaticQualityBudgetHeight({
		environment: automaticQualityEnvironment,
		activeCameraCount: episodeCameras?.length ?? 1,
		cameraTargetWidthCssPixels: cameraLayout.cameraMinimumWidthPx,
	});
	const automaticQualityCeiling =
		scopedAutomaticQualityCeiling?.playbackSourceScopeKey ===
		playbackSourceScopeKey
			? scopedAutomaticQualityCeiling.maximumHeight
			: null;
	const effectiveAutomaticQualityBudgetHeight = Math.min(
		automaticQualityBudgetHeight,
		automaticQualityCeiling ?? Number.POSITIVE_INFINITY,
	);
	const autoResolvedHeight =
		selectUsableRenditionForBudgetHeight(
			// A synthetic ladder: only the heights matter for resolving what
			// "Auto" lands on, and the real per-camera pick happens below.
			availableQualityHeights.map((height) => ({
				height,
				codec: "unknown" as const,
				url: "",
			})),
			effectiveAutomaticQualityBudgetHeight,
			NO_FAILED_PLAYBACK_URLS,
		)?.height ?? null;

	// Each camera's chosen source is derived from stable rendition, preference,
	// Auto-budget, and recovery state — never from the ~60fps playback tick — so
	// `<video src>` changes only for an explicit quality/layout choice or a
	// bounded failure/buffering recovery.
	const orderedEpisodeCameras = useMemo(
		() =>
			orderCamerasByPreference(episodeCameras ?? [], cameraLayout.cameraOrder),
		[episodeCameras, cameraLayout.cameraOrder],
	);
	const displayedCameraOrder = orderedEpisodeCameras.map(
		(episodeCamera) => episodeCamera.camera,
	);
	const updateCameraLayout = useCallback(
		(
			createNextLayout: (
				currentLayout: typeof cameraLayout,
			) => typeof cameraLayout,
		) => {
			setCameraLayout((currentLayout) => {
				const nextLayout = createNextLayout(currentLayout);
				saveEpisodeCameraLayout(datasetId, nextLayout);
				return nextLayout;
			});
		},
		[datasetId],
	);
	const changeCameraMinimumWidth = useCallback(
		(cameraMinimumWidthPx: number) => {
			updateCameraLayout((currentLayout) => ({
				...currentLayout,
				cameraMinimumWidthPx,
			}));
		},
		[updateCameraLayout],
	);
	const reorderCameraToTargetPosition = useCallback(
		(movingCameraName: string, targetCameraName: string) => {
			updateCameraLayout((currentLayout) => ({
				...currentLayout,
				cameraOrder: moveCameraToTargetPosition(
					displayedCameraOrder,
					movingCameraName,
					targetCameraName,
				),
			}));
		},
		[displayedCameraOrder, updateCameraLayout],
	);
	const moveCameraInDirection = useCallback(
		(cameraName: string, offset: -1 | 1) => {
			updateCameraLayout((currentLayout) => ({
				...currentLayout,
				cameraOrder: moveCameraByOffset(
					displayedCameraOrder,
					cameraName,
					offset,
				),
			}));
		},
		[displayedCameraOrder, updateCameraLayout],
	);
	const clearCameraPlaybackFailures = useCallback(
		(cameraKey: string) => {
			setScopedFailedPlaybackUrls((previousScopedFailures) => {
				if (
					previousScopedFailures.playbackSourceScopeKey !==
						playbackSourceScopeKey ||
					!previousScopedFailures.failedPlaybackUrlsByCamera.has(cameraKey)
				) {
					return previousScopedFailures;
				}
				const nextFailedPlaybackUrlsByCamera = new Map(
					previousScopedFailures.failedPlaybackUrlsByCamera,
				);
				nextFailedPlaybackUrlsByCamera.delete(cameraKey);
				return {
					playbackSourceScopeKey,
					failedPlaybackUrlsByCamera: nextFailedPlaybackUrlsByCamera,
				};
			});
		},
		[playbackSourceScopeKey],
	);
	const markCameraPlaybackUrlFailed = useCallback(
		(cameraKey: string, failedPlaybackUrl: string) => {
			setScopedFailedPlaybackUrls((previousScopedFailures) => {
				const currentFailedPlaybackUrlsByCamera =
					previousScopedFailures.playbackSourceScopeKey ===
					playbackSourceScopeKey
						? previousScopedFailures.failedPlaybackUrlsByCamera
						: NO_FAILED_PLAYBACK_URLS_BY_CAMERA;
				const currentCameraFailures =
					currentFailedPlaybackUrlsByCamera.get(cameraKey) ?? new Set();
				if (currentCameraFailures.has(failedPlaybackUrl)) {
					return previousScopedFailures;
				}
				const nextCameraFailures = new Set(currentCameraFailures);
				nextCameraFailures.add(failedPlaybackUrl);
				return {
					playbackSourceScopeKey,
					failedPlaybackUrlsByCamera: new Map(
						currentFailedPlaybackUrlsByCamera,
					).set(cameraKey, nextCameraFailures),
				};
			});
		},
		[playbackSourceScopeKey],
	);
	const changeQualityPreference = useCallback(
		(preference: QualityPreference) => {
			setQualityPreference(preference);
			saveQualityPreference(preference);
			setAutomaticQualityEnvironment(captureAutomaticQualityEnvironment());
			setScopedFailedPlaybackUrls({
				playbackSourceScopeKey,
				failedPlaybackUrlsByCamera: new Map(),
			});
			setScopedAutomaticQualityCeiling(null);
			hasDowngradedForCurrentBufferingIncidentRef.current = false;
		},
		[playbackSourceScopeKey],
	);
	const selectedQualityBudgetHeight = resolveBudgetHeight(
		qualityPreference,
		effectiveAutomaticQualityBudgetHeight,
	);
	const chosenRenditionByCamera = useMemo(() => {
		const renditionByCamera = new Map<string, PreviewRenditionDto | null>();
		for (const episodeCamera of episodeCameras ?? []) {
			const selectedRendition = selectUsableRenditionForBudgetHeight(
				episodeCamera.renditions,
				selectedQualityBudgetHeight,
				failedPlaybackUrlsByCamera.get(episodeCamera.camera) ??
					NO_FAILED_PLAYBACK_URLS,
			);
			renditionByCamera.set(episodeCamera.camera, selectedRendition);
		}
		return renditionByCamera;
	}, [episodeCameras, failedPlaybackUrlsByCamera, selectedQualityBudgetHeight]);
	const downgradeAutomaticQualityAfterSustainedBuffering = useCallback(() => {
		setScopedAutomaticQualityCeiling((previousScopedCeiling) => {
			const currentQualityBudgetHeight = Math.min(
				automaticQualityBudgetHeight,
				previousScopedCeiling?.playbackSourceScopeKey === playbackSourceScopeKey
					? previousScopedCeiling.maximumHeight
					: Number.POSITIVE_INFINITY,
			);
			const nextLowerHeight = nextLowerQualityBudgetHeight(
				availableQualityHeights,
				currentQualityBudgetHeight,
			);
			return nextLowerHeight === null
				? previousScopedCeiling
				: {
						playbackSourceScopeKey,
						maximumHeight: nextLowerHeight,
					};
		});
	}, [
		automaticQualityBudgetHeight,
		availableQualityHeights,
		playbackSourceScopeKey,
	]);
	useEffect(() => {
		if (!playback.isBuffering) {
			hasDowngradedForCurrentBufferingIncidentRef.current = false;
			return;
		}
		if (
			qualityPreference !== "auto" ||
			!playback.isPlaying ||
			hasDowngradedForCurrentBufferingIncidentRef.current
		) {
			return;
		}
		const downgradeTimeout = window.setTimeout(() => {
			hasDowngradedForCurrentBufferingIncidentRef.current = true;
			downgradeAutomaticQualityAfterSustainedBuffering();
		}, SUSTAINED_AUTO_BUFFERING_MILLISECONDS);
		return () => window.clearTimeout(downgradeTimeout);
	}, [
		downgradeAutomaticQualityAfterSustainedBuffering,
		playback.isBuffering,
		playback.isPlaying,
		qualityPreference,
	]);

	// Localization now belongs to the complete Viewer tab. The deep-link's
	// endpoint flags are forwarded so the server localizes the
	// start/end spans (cross-episode agreement the viewer cannot derive alone).
	const consistencyDetailQuery = useQuery({
		...episodeConsistencyDetailQueryOptions({
			datasetId,
			episodeIndex,
			endpointFlags: consistencyReason?.endpointFlags,
		}),
		enabled: mode === "normal",
	});
	const overlaySegments: readonly ConsistencySegmentDto[] =
		mode === "normal" ? (consistencyDetailQuery.data?.segments ?? []) : [];

	const isSelected = isEpisodeSelected(episodeIndex);
	const rerunRecordingHref = buildEpisodeRerunRecordingHref(
		datasetId,
		episodeIndex,
	);

	return (
		<div className="flex flex-col gap-6">
			<div>
				<BackButton
					label={`Back to ${backDestinationLabel}`}
					onClick={onBackToResults}
				/>
			</div>

			{episodeDetailQuery.isError ? (
				<ErrorBanner
					error={episodeDetailQuery.error}
					title="Could not load episode"
				/>
			) : episodeDetail === undefined ? (
				<div className="flex flex-col gap-4 motion-safe:animate-pulse">
					<div className="h-8 w-64 rounded bg-ink-800" />
					<div className="grid gap-4 md:grid-cols-2">
						<div className="aspect-video rounded-lg bg-ink-800" />
						<div className="aspect-video rounded-lg bg-ink-800" />
					</div>
				</div>
			) : (
				<>
					<header className="flex flex-wrap items-start justify-between gap-4">
						<div className="min-w-0">
							<div className="flex flex-wrap items-center gap-4">
								<h1 className="font-mono text-2xl font-semibold text-ink-100">
									{formatEpisodeLabel(episodeDetail.episode_index)}
								</h1>
								<DatasetChip datasetId={datasetId} />
								{scoreFromSearch === null ? null : (
									<ScoreBadge score={scoreFromSearch} labeled />
								)}
							</div>
							{episodeDetail.tasks.length > 0 ? (
								<p className="mt-1.5 max-w-3xl text-sm text-ink-200">
									{episodeDetail.tasks.join(" · ")}
								</p>
							) : null}
							<p className="mt-2 font-mono text-[11px] text-ink-400 tabular-nums">
								{formatSecondsAsDuration(episodeDetail.duration_secs)} ·{" "}
								{formatCount(episodeDetail.length_frames)} frames
								{episodeDetail.dataset_from_index != null &&
								episodeDetail.dataset_to_index != null
									? ` · global ${formatCount(episodeDetail.dataset_from_index)}–${formatCount(episodeDetail.dataset_to_index)}`
									: ""}
							</p>
							{episodeDetail.dataset_episode_averages == null ? null : (
								<p className="mt-1 flex flex-wrap items-baseline gap-x-2 text-ink-500">
									<span className="microlabel">dataset avg</span>
									<span className="font-mono text-[11px] tabular-nums">
										{formatSecondsAsDuration(
											episodeDetail.dataset_episode_averages
												.average_duration_secs,
										)}{" "}
										·{" "}
										{formatCount(
											Math.round(
												episodeDetail.dataset_episode_averages
													.average_length_frames,
											),
										)}{" "}
										frames
									</span>
								</p>
							)}
						</div>
						<div className="flex flex-wrap items-center gap-2">
							<CurationFlagControl
								datasetId={datasetId}
								episodeIndex={episodeIndex}
								currentFlag={episodeDetail.curation_flag ?? null}
							/>
							<RerunDownloadSlot
								href={rerunRecordingHref}
								downloadName={`${datasetId}_episode_${episodeIndex}.rrd`}
								datasetId={datasetId}
								episodeIndex={episodeIndex}
							/>
							{isSelectionEnabled ? (
								<button
									type="button"
									onClick={() => toggleEpisodeSelection(episodeIndex)}
									aria-pressed={isSelected}
									className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-mono text-xs font-semibold transition-colors ${
										isSelected
											? "bg-mark-500 text-ink-950 hover:bg-mark-400"
											: "border border-mark-500/60 text-mark-400 hover:bg-mark-500/10"
									}`}
								>
									{isSelected ? (
										<>
											<CheckIcon aria-hidden="true" />
											Selected — remove
										</>
									) : (
										"Add to selection"
									)}
								</button>
							) : null}
						</div>
					</header>

					<section
						aria-label="Episode detail"
						className="overflow-hidden rounded-lg border border-ink-700 bg-ink-950"
					>
						<EpisodeTabBar mode={mode} onModeChange={onModeChange} />
						<div className="flex flex-col gap-6 p-4 sm:p-6">
							{mode === "normal" ? (
								<div role="tabpanel" className="flex flex-col gap-6">
									<section
										aria-label="Synced camera player"
										className="flex flex-col gap-3"
									>
										{(episodeCameras?.length ?? 0) === 0 ? (
											<p className="border-l-2 border-ink-700 px-4 py-3 text-sm text-ink-400">
												No cameras were indexed for this episode.
											</p>
										) : (
											<>
												<div className="flex flex-wrap items-center justify-end gap-x-4 gap-y-2">
													<label className="flex items-center gap-2 font-mono text-[11px] text-ink-400">
														<span>camera size</span>
														<input
															type="range"
															min={MINIMUM_CAMERA_WIDTH_PX}
															max={MAXIMUM_CAMERA_WIDTH_PX}
															step={CAMERA_WIDTH_STEP_PX}
															value={cameraLayout.cameraMinimumWidthPx}
															onChange={(event) =>
																changeCameraMinimumWidth(
																	Number(event.currentTarget.value),
																)
															}
															aria-label="Minimum camera tile width"
															className="w-28 accent-mark-500"
														/>
														<span className="w-12 text-right tabular-nums">
															{cameraLayout.cameraMinimumWidthPx}px
														</span>
													</label>
													{availableQualityHeights.length >= 2 ? (
														<QualityMenu
															availableHeights={availableQualityHeights}
															preference={qualityPreference}
															resolvedHeight={autoResolvedHeight}
															onChange={changeQualityPreference}
														/>
													) : null}
												</div>
												<div className="flex flex-wrap justify-center gap-4">
													{orderedEpisodeCameras.map((episodeCamera) => {
														const selectedRendition =
															chosenRenditionByCamera.get(
																episodeCamera.camera,
															) ?? null;
														const selectedRenditionUrl =
															selectedRendition === null
																? undefined
																: apiUrl(selectedRendition.url);
														const cameraPlaybackFailed =
															selectedRendition === null;
														return (
															<figure
																key={episodeCamera.camera}
																style={{
																	flex: `0 1 ${cameraLayout.cameraMinimumWidthPx}px`,
																	maxWidth: "100%",
																}}
																className={`min-w-0 rounded-lg transition-opacity ${
																	draggedCameraName === episodeCamera.camera
																		? "opacity-45"
																		: "opacity-100"
																}`}
																onDragOver={(event) => {
																	if (draggedCameraName !== null) {
																		event.preventDefault();
																		event.dataTransfer.dropEffect = "move";
																	}
																}}
																onDrop={(event) => {
																	event.preventDefault();
																	if (draggedCameraName !== null) {
																		reorderCameraToTargetPosition(
																			draggedCameraName,
																			episodeCamera.camera,
																		);
																	}
																	setDraggedCameraName(null);
																}}
															>
																<div className="relative overflow-hidden rounded-lg border border-ink-700 bg-ink-950">
																	{cameraPlaybackFailed ? (
																		<div
																			role="alert"
																			className="flex aspect-video flex-col items-center justify-center gap-3 bg-ink-950 px-6 text-center font-mono text-xs text-alert-300"
																		>
																			<span>
																				This preview could not be loaded. Try
																				again or choose another quality.
																			</span>
																			<button
																				type="button"
																				onClick={() =>
																					clearCameraPlaybackFailures(
																						episodeCamera.camera,
																					)
																				}
																				className="rounded border border-alert-400/60 px-3 py-1 text-alert-200 hover:bg-alert-500/10"
																			>
																				Retry
																			</button>
																		</div>
																	) : (
																		<>
																			{/* Robot previews are silent; no caption track exists, and
															    per-camera controls are gone — one transport drives all. */}
																			<video
																				ref={playback.getVideoElementRef(
																					episodeCamera.camera,
																				)}
																				src={selectedRenditionUrl}
																				muted
																				playsInline
																				preload="metadata"
																				onError={(event) => {
																					if (
																						selectedRendition !== null &&
																						event.currentTarget.getAttribute(
																							"src",
																						) === selectedRenditionUrl
																					) {
																						const failedUrlsIncludingCurrent =
																							new Set(
																								failedPlaybackUrlsByCamera.get(
																									episodeCamera.camera,
																								),
																							);
																						failedUrlsIncludingCurrent.add(
																							selectedRendition.url,
																						);
																						markCameraPlaybackUrlFailed(
																							episodeCamera.camera,
																							selectedRendition.url,
																						);
																						const fallbackRendition =
																							selectUsableRenditionForBudgetHeight(
																								episodeCamera.renditions,
																								selectedQualityBudgetHeight,
																								failedUrlsIncludingCurrent,
																							);
																						if (fallbackRendition === null) {
																							playback.pausePlayback();
																						}
																					}
																				}}
																				className="block w-full bg-ink-950"
																			/>
																			{playback.isBuffering ? (
																				<MediaBufferingOverlay
																					label={`Buffering ${episodeCamera.camera} camera`}
																				/>
																			) : null}
																			<button
																				type="button"
																				onClick={playback.togglePlayback}
																				aria-label={
																					playback.isPlaying
																						? "Pause all cameras"
																						: "Play all cameras"
																				}
																				className="absolute inset-0 flex items-center justify-center bg-transparent transition-colors hover:bg-ink-950/10"
																			>
																				{playback.isPlaying ? null : (
																					<span className="flex h-11 w-11 items-center justify-center rounded-full bg-ink-950/70 text-ink-100">
																						<PlayIcon
																							aria-hidden="true"
																							className="h-5 w-5"
																						/>
																					</span>
																				)}
																			</button>
																		</>
																	)}
																</div>
																<figcaption className="mt-1.5 flex items-center justify-between gap-2 font-mono text-[11px] text-ink-400">
																	<span className="flex min-w-0 items-center gap-1.5">
																		<span className="truncate">
																			{episodeCamera.camera}
																		</span>
																		{depthCameraNames.has(
																			episodeCamera.camera,
																		) ? (
																			<span className="shrink-0 rounded border border-ink-600 px-1 py-px text-[10px] uppercase tracking-wide text-ink-300">
																				depth
																			</span>
																		) : null}
																	</span>
																	<button
																		type="button"
																		draggable
																		onDragStart={(event) => {
																			setDraggedCameraName(
																				episodeCamera.camera,
																			);
																			event.dataTransfer.effectAllowed = "move";
																			event.dataTransfer.setData(
																				"text/plain",
																				episodeCamera.camera,
																			);
																		}}
																		onDragEnd={() => setDraggedCameraName(null)}
																		onKeyDown={(event) => {
																			if (event.key === "ArrowLeft") {
																				event.preventDefault();
																				moveCameraInDirection(
																					episodeCamera.camera,
																					-1,
																				);
																			} else if (event.key === "ArrowRight") {
																				event.preventDefault();
																				moveCameraInDirection(
																					episodeCamera.camera,
																					1,
																				);
																			}
																		}}
																		aria-label={`Reorder ${episodeCamera.camera} camera. Drag, or use left and right arrow keys.`}
																		title="Drag to reorder · arrow keys also work"
																		className="cursor-grab rounded px-1.5 py-0.5 text-ink-500 hover:bg-ink-800 hover:text-ink-200 active:cursor-grabbing"
																	>
																		<DragHandleDots2Icon aria-hidden="true" />
																	</button>
																</figcaption>
															</figure>
														);
													})}
												</div>
												<EpisodeTransport
													isPlaying={playback.isPlaying}
													isBuffering={playback.isBuffering}
													bufferedRanges={playback.bufferedRanges}
													currentTimeSec={playback.currentTimeSec}
													durationSec={durationSec}
													segments={overlaySegments}
													onTogglePlayback={playback.togglePlayback}
													onSeekToSeconds={playback.seekToSeconds}
													onScrubbingChange={playback.setScrubbing}
												/>
											</>
										)}
									</section>

									<JointSeriesSection
										datasetId={datasetId}
										episodeIndex={episodeIndex}
										durationSec={durationSec}
										currentTimeSec={playback.currentTimeSec}
										segments={overlaySegments}
										onSeekToSeconds={playback.seekToSeconds}
									/>

									<EpisodeConsistencyPanel
										detail={consistencyDetailQuery.data}
										isError={consistencyDetailQuery.isError}
										error={consistencyDetailQuery.error}
										reason={consistencyReason}
										onSeekToSeconds={playback.seekToSeconds}
									/>

									<SurfaceSection
										title="Search within episode"
										description="Find matching moments and seek directly to them."
										initiallyOpen={false}
										headerAccessory={
											activeQueryText === null ||
											episodeDetail.frames === null ||
											episodeDetail.frames === undefined ||
											episodeDetailQuery.isPlaceholderData ? null : (
												<span className="font-mono text-[11px] text-ink-500 tabular-nums">
													{formatCount(episodeDetail.frames.length)} hits
												</span>
											)
										}
									>
										<form
											onSubmit={(event) => {
												event.preventDefault();
												const trimmedQueryText = episodeQueryDraft.trim();
												onActiveQueryChange(
													trimmedQueryText === "" ? null : trimmedQueryText,
												);
											}}
											className="flex max-w-xl items-center gap-2"
										>
											<input
												type="search"
												value={episodeQueryDraft}
												onChange={(event) =>
													setEpisodeQueryDraft(event.target.value)
												}
												placeholder='Describe the moment — "gripper grasps the red block"'
												aria-label="Search within this episode"
												className="min-w-0 flex-1 rounded-md border border-ink-700 bg-ink-900 px-3 py-1.5 text-sm text-ink-100 outline-none transition-colors placeholder:text-ink-500 focus:border-mark-500/70"
											/>
											<button
												type="submit"
												className="shrink-0 rounded-md border border-ink-600 px-3 py-1.5 font-mono text-xs font-semibold text-ink-200 transition-colors hover:border-mark-500/60 hover:text-mark-300"
											>
												search
											</button>
											{activeQueryText === null ? null : (
												<button
													type="button"
													onClick={() => onActiveQueryChange(null)}
													className="shrink-0 rounded-md border border-ink-600 px-3 py-1.5 font-mono text-xs text-ink-400 transition-colors hover:border-ink-400 hover:text-ink-100"
												>
													clear
												</button>
											)}
										</form>
										<div className="mt-3">
											{activeQueryText === null ? (
												<p className="text-sm text-ink-400">
													Matching frames appear here on a seekable timeline.
												</p>
											) : episodeDetailQuery.isPlaceholderData ? (
												<p className="text-sm text-ink-400">searching…</p>
											) : episodeDetail.frames === null ||
												episodeDetail.frames === undefined ||
												episodeDetail.frames.length === 0 ? (
												<p className="text-sm text-ink-400">
													No hits in this episode for this query.
												</p>
											) : (
												<FrameTimeline
													frames={episodeDetail.frames}
													durationSecs={episodeDetail.duration_secs}
													onSeekToSeconds={playback.seekToSeconds}
												/>
											)}
										</div>
									</SurfaceSection>

									<SimilarEpisodesPanel
										datasetId={datasetId}
										episodeIndex={episodeIndex}
										datasetSummaries={datasetSummaries}
										exactTask={exactTask}
										onOpenEpisode={onOpenEpisode}
									/>

									<AnnotationsSection
										datasetId={datasetId}
										episodeIndex={episodeIndex}
									/>
								</div>
							) : null}

							<div role="tabpanel" hidden={mode !== "recommendations"}>
								<RecommendationsSlot
									datasetId={datasetId}
									episodeIndex={episodeIndex}
									episodeTask={episodeDetail.tasks[0] ?? null}
									isRecommendationsTabVisible={mode === "recommendations"}
								/>
							</div>
						</div>
					</section>
				</>
			)}
		</div>
	);
}

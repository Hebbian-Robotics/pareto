import { useInfiniteQuery, useQueries, useQuery } from "@tanstack/react-query";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useRef } from "react";
import {
	describeApiError,
	isDatasetUnavailableApiError,
} from "../api/apiErrors";
import {
	browseClusterGroupLookupQueryOptions,
	browseClusterOverviewInfiniteQueryOptions,
	browseEpisodesInfiniteQueryOptions,
	episodePreviewFramesQueryOptions,
} from "../api/queries";
import type {
	DatasetSummary,
	EpisodeBrowseItemDto,
	EpisodeClusterGroupDto,
} from "../client/types.gen";
import {
	type BrowseClusterSelection,
	browseClusterRouteParameterForGroup,
	browseClusterSelectionFromRouteParameters,
	clusterGroupMatchesSelection,
} from "../lib/clusterBrowse";
import { displayDatasetName } from "../lib/datasetDisplayNames";
import { formatCount } from "../lib/formatters";
import { isScopeSearchable } from "../lib/scopeSearchability";
import type { ActiveScope } from "../state/activeScopeContext";
import { routeSearchForEpisodeNavigation } from "../state/routerSearch";
import { BackButton } from "./BackButton";
import { DatasetAvailableSoonNotice } from "./DatasetAvailableSoonNotice";
import { EpisodeCard, EpisodeCardSkeleton } from "./EpisodeCard";
import { EpisodeClusterCard } from "./EpisodeClusterCard";
import {
	type BrowseEpisodeCardModel,
	type BrowseSequenceRankingAlgorithm,
	browseSequenceRankingAlgorithm,
	buildBrowseEpisodeCardModel,
	type EpisodeCardPreviewFrameState,
	LOADING_EPISODE_CARD_PREVIEW_FRAMES,
	loadedEpisodeCardPreviewFrames,
	UNAVAILABLE_EPISODE_CARD_PREVIEW_FRAMES,
} from "./episodeCardModel";

const BROWSE_SKELETON_KEYS = ["one", "two", "three", "four", "five", "six"];
const MAXIMUM_PREVIEW_EPISODES_PER_REQUEST = 100;

function scopeDescription(activeScope: ActiveScope): string {
	switch (activeScope.kind) {
		case "all":
			return "all indexed datasets";
		case "one":
			return displayDatasetName(activeScope.datasetId);
		case "list":
			return `${activeScope.datasetIds.length} selected datasets`;
	}
}

type BrowseSequenceGuideMode = "awaiting_data" | "unavailable" | "hdbscan";

type AvailableBrowseSequenceGuideMode = Exclude<
	BrowseSequenceGuideMode,
	"unavailable"
>;

type BrowseSequenceGuideContent = {
	title: string;
	description: string;
};

function browseSequenceGuideMode(
	episodeCards: readonly BrowseEpisodeCardModel[],
): BrowseSequenceGuideMode {
	if (episodeCards.length === 0) {
		return "awaiting_data";
	}
	const availableAlgorithms = new Set<BrowseSequenceRankingAlgorithm>();
	for (const episodeCard of episodeCards) {
		const rankingAlgorithm = browseSequenceRankingAlgorithm(
			episodeCard.presentation.ranking,
		);
		if (rankingAlgorithm !== null) {
			availableAlgorithms.add(rankingAlgorithm);
		}
	}
	if (availableAlgorithms.size === 0) {
		return "unavailable";
	}
	return "hdbscan";
}

function browseSequenceGuideContent({
	activeScope,
	exactTask,
	guideMode,
	clusterSelection,
}: {
	activeScope: ActiveScope;
	exactTask: string | null;
	guideMode: BrowseSequenceGuideMode;
	clusterSelection: BrowseClusterSelection | null;
}): BrowseSequenceGuideContent {
	if (guideMode === "unavailable") {
		return {
			title: "Representative ordering unavailable",
			description:
				"This scope does not have complete exploration-distance data yet, so the cards remain in stable episode order.",
		};
	}
	if (clusterSelection?.kind === "cluster") {
		return {
			title: `Cluster ${clusterSelection.clusterId}: centroid outward`,
			description:
				"The first card is the observed episode nearest this cluster’s centroid. Continue left to right, then down, as centroid distance grows; sequence numbers retain their positions from the full dataset.",
		};
	}
	if (clusterSelection?.kind === "noise") {
		return {
			title: "Episodes outside the dense clusters",
			description:
				"These episodes were classified as noise. They are ordered by distance from the nearest detected cluster centroid, from closer edge cases toward more isolated behavior.",
		};
	}
	if (exactTask !== null) {
		return {
			title: `“${exactTask}” in the dataset-wide sequence`,
			description:
				"Sequence numbers and distances keep their positions from the full dataset, so the first visible match may appear after the reference point.",
		};
	}
	if (activeScope.kind !== "one") {
		return {
			title: "Explore each dataset from its center",
			description:
				"Dataset sequences are interleaved from left to right. Each ranked dataset begins at its own #1 reference; the footer names the distance metric used for the cards that follow.",
		};
	}
	const availableGuideMode: AvailableBrowseSequenceGuideMode = guideMode;

	switch (availableGuideMode) {
		case "awaiting_data":
			return {
				title: "Explore from the center",
				description:
					"The first card is the reference point. Continue left to right, then down, to move from representative episodes toward more unusual ones.",
			};
		case "hdbscan":
			return {
				title: "Start at the densest cluster’s center",
				description:
					"Card #1 is the observed episode nearest the centroid of the largest dense cluster. Read left to right, then down: clusters appear largest first, and episodes move from nearest to farthest within each cluster.",
			};
	}
}

function BrowseSequenceGuide({
	activeScope,
	exactTask,
	episodeCards,
	clusterSelection,
}: {
	activeScope: ActiveScope;
	exactTask: string | null;
	episodeCards: readonly BrowseEpisodeCardModel[];
	clusterSelection: BrowseClusterSelection | null;
}) {
	const guideContent = browseSequenceGuideContent({
		activeScope,
		exactTask,
		guideMode: browseSequenceGuideMode(episodeCards),
		clusterSelection,
	});

	return (
		<div className="rounded-md border border-score-500/25 border-l-2 bg-ink-900">
			<div className="px-4 py-4">
				<div className="flex min-w-0 items-start gap-3">
					<div className="min-w-0">
						<h2 className="font-mono text-sm font-semibold text-ink-100">
							{guideContent.title}
						</h2>
						<p className="mt-1 max-w-3xl text-sm leading-5 text-ink-300">
							{guideContent.description}
						</p>
					</div>
				</div>
			</div>
		</div>
	);
}

function ClusterOverviewGuide({
	activeScope,
	totalClusterGroups,
}: {
	activeScope: ActiveScope;
	// The server-reported group total: the overview is paginated, so the
	// fetched pages alone cannot count the scope's groups.
	totalClusterGroups: number;
}) {
	const guideContent =
		activeScope.kind === "one"
			? {
					title: "Choose a behavior neighborhood",
					description: `Each of the ${formatCount(totalClusterGroups)} groups begins with its centroid-nearest episode. Clusters appear largest first; unclustered outliers remain available at the end.`,
				}
			: {
					title: "Choose a dataset behavior neighborhood",
					description: `The ${formatCount(totalClusterGroups)} groups keep their dataset-local identities and centroid-nearest episodes. Open any neighborhood without losing the surrounding scope.`,
				};
	return (
		<div className="rounded-md border border-score-500/25 border-l-2 bg-ink-900">
			<div className="px-4 py-4">
				<h2 className="font-mono text-sm font-semibold text-ink-100">
					{guideContent.title}
				</h2>
				<p className="mt-1 max-w-3xl text-sm leading-5 text-ink-300">
					{guideContent.description}
				</p>
			</div>
		</div>
	);
}

function episodePreviewFrameMapKey(
	datasetId: string,
	episodeIndex: number,
): string {
	return `${datasetId}:${episodeIndex}`;
}

function clusterPreviewFrameRequestGroups(
	clusterGroups: readonly EpisodeClusterGroupDto[],
): Array<{ datasetId: string; episodeIndices: [number, ...number[]] }> {
	const representativeEpisodeIndicesByDataset = new Map<string, number[]>();
	for (const clusterGroup of clusterGroups) {
		const representativeEpisodeIndices =
			representativeEpisodeIndicesByDataset.get(clusterGroup.dataset_id);
		if (representativeEpisodeIndices === undefined) {
			representativeEpisodeIndicesByDataset.set(clusterGroup.dataset_id, [
				clusterGroup.representative_episode_index,
			]);
		} else {
			representativeEpisodeIndices.push(
				clusterGroup.representative_episode_index,
			);
		}
	}
	const requestGroups: Array<{
		datasetId: string;
		episodeIndices: [number, ...number[]];
	}> = [];
	for (const [
		datasetId,
		representativeEpisodeIndices,
	] of representativeEpisodeIndicesByDataset) {
		for (
			let firstEpisodePosition = 0;
			firstEpisodePosition < representativeEpisodeIndices.length;
			firstEpisodePosition += MAXIMUM_PREVIEW_EPISODES_PER_REQUEST
		) {
			const episodeIndices = representativeEpisodeIndices.slice(
				firstEpisodePosition,
				firstEpisodePosition + MAXIMUM_PREVIEW_EPISODES_PER_REQUEST,
			);
			const [firstEpisodeIndex, ...remainingEpisodeIndices] = episodeIndices;
			if (firstEpisodeIndex !== undefined) {
				requestGroups.push({
					datasetId,
					episodeIndices: [firstEpisodeIndex, ...remainingEpisodeIndices],
				});
			}
		}
	}
	return requestGroups;
}

function denseClusterOrderWithinDataset(
	clusterGroups: readonly EpisodeClusterGroupDto[],
	clusterGroupIndex: number,
): number {
	const selectedClusterGroup = clusterGroups[clusterGroupIndex];
	if (selectedClusterGroup === undefined) {
		return 1;
	}
	return clusterGroups
		.slice(0, clusterGroupIndex + 1)
		.filter(
			(clusterGroup) =>
				clusterGroup.dataset_id === selectedClusterGroup.dataset_id &&
				clusterGroup.kind === "cluster",
		).length;
}

function EpisodeBrowseSkeletonGrid() {
	return (
		<div className="grid grid-cols-[repeat(auto-fill,minmax(300px,1fr))] gap-4">
			{BROWSE_SKELETON_KEYS.map((skeletonKey) => (
				<EpisodeCardSkeleton key={skeletonKey} />
			))}
		</div>
	);
}

export function EpisodeBrowseGrid({
	activeScope,
	datasetSummaries,
	isDatasetRegistryLoading,
	exactTask,
	isScopeIndexing,
	selectedClusterRouteParameter,
	selectedClusterDatasetRouteParameter,
}: {
	activeScope: ActiveScope;
	datasetSummaries: readonly DatasetSummary[];
	isDatasetRegistryLoading: boolean;
	exactTask: string | null;
	isScopeIndexing: boolean;
	selectedClusterRouteParameter: string | undefined;
	selectedClusterDatasetRouteParameter: string | undefined;
}) {
	const navigate = useNavigate();
	const selectedCluster = browseClusterSelectionFromRouteParameters(
		selectedClusterRouteParameter,
		selectedClusterDatasetRouteParameter,
	);
	// Clustering is task-scoped, so a cluster already IS a task selection; its
	// drill-down always shows the whole cluster and names its task in the
	// header instead of honoring (or offering) the task filter. The noise
	// bucket spans tasks, so its drill-down keeps the filter — counts stay
	// consistent with the (task-filtered) overview card.
	const drillDownExactTask =
		selectedCluster?.kind === "cluster" ? null : exactTask;
	const browseEpisodesQuery = useInfiniteQuery(
		browseEpisodesInfiniteQueryOptions({
			scope: activeScope,
			exactTask: drillDownExactTask,
			refetchWhileIndexing: isScopeIndexing,
			clusterSelection: selectedCluster,
		}),
	);
	// Fired in parallel with the first episode page: the overview total decides
	// overview-vs-episode-grid mode without a waterfall. Keyed by the ROUTE task
	// filter (not the drill-down override) so the overview cache is shared with
	// a drill-down's header lookup.
	const clusterOverviewQuery = useInfiniteQuery(
		browseClusterOverviewInfiniteQueryOptions({
			scope: activeScope,
			exactTask,
			refetchWhileIndexing: isScopeIndexing,
		}),
	);
	const loadMoreSentinelRef = useRef<HTMLDivElement | null>(null);
	const episodes =
		browseEpisodesQuery.data?.pages.flatMap((page) => page.episodes) ?? [];
	const totalEpisodes = browseEpisodesQuery.data?.pages.at(-1)?.total ?? 0;
	const clusterGroups =
		clusterOverviewQuery.data?.pages.flatMap((page) => page.groups) ?? [];
	const totalClusterGroups =
		clusterOverviewQuery.data?.pages.at(-1)?.total ?? 0;
	const isClusterOverviewVisible =
		selectedCluster === null && totalClusterGroups > 0;
	// A drill-down deep link may name a group beyond the fetched overview
	// pages, and the overview cache is keyed by the route task filter, which
	// can drop or reshape the group. The header therefore resolves the selected
	// group from the dataset's complete UNFILTERED overview (a cached read
	// server-side); the fetched overview pages only bridge its first load.
	const selectedClusterDatasetId =
		selectedCluster === null
			? null
			: (selectedCluster.datasetId ??
				(activeScope.kind === "one" ? activeScope.datasetId : null));
	const selectedClusterGroupLookupQuery = useQuery({
		...browseClusterGroupLookupQueryOptions({
			datasetId: selectedClusterDatasetId ?? "",
		}),
		enabled: selectedClusterDatasetId !== null,
	});
	const findSelectedClusterGroup = (
		candidateClusterGroups: readonly EpisodeClusterGroupDto[],
	): EpisodeClusterGroupDto | null =>
		selectedCluster === null
			? null
			: (candidateClusterGroups.find((clusterGroup) =>
					clusterGroupMatchesSelection(clusterGroup, selectedCluster),
				) ?? null);
	const selectedClusterGroup =
		findSelectedClusterGroup(
			selectedClusterGroupLookupQuery.data?.groups ?? [],
		) ?? findSelectedClusterGroup(clusterGroups);
	// The cluster's single task headlines the drill-down in place of the
	// hidden task filter; noise spans tasks so it stays unlabeled.
	const selectedClusterTask =
		selectedClusterGroup?.kind === "cluster"
			? (selectedClusterGroup.task ?? null)
			: null;
	// Overview preview frames batch PER FETCHED PAGE (like episode pages) so an
	// arriving page never re-chunks earlier requests out of the query cache.
	const previewFrameRequestGroups = isClusterOverviewVisible
		? (clusterOverviewQuery.data?.pages.flatMap((page) =>
				clusterPreviewFrameRequestGroups(page.groups),
			) ?? [])
		: (browseEpisodesQuery.data?.pages.flatMap((page) => {
				const episodeIndicesByDataset = new Map<
					string,
					[number, ...number[]]
				>();
				for (const episode of page.episodes) {
					const existingEpisodeIndices = episodeIndicesByDataset.get(
						episode.dataset_id,
					);
					if (existingEpisodeIndices === undefined) {
						episodeIndicesByDataset.set(episode.dataset_id, [
							episode.episode_index,
						]);
					} else {
						existingEpisodeIndices.push(episode.episode_index);
					}
				}
				return [...episodeIndicesByDataset].map(
					([datasetId, episodeIndices]) => ({ datasetId, episodeIndices }),
				);
			}) ?? []);
	const previewFrameQueries = useQueries({
		queries: previewFrameRequestGroups.map((requestGroup) =>
			episodePreviewFramesQueryOptions(requestGroup),
		),
	});
	const previewFrameStateByEpisode = new Map<
		string,
		EpisodeCardPreviewFrameState
	>();
	for (const [queryIndex, previewFrameQuery] of previewFrameQueries.entries()) {
		const requestGroup = previewFrameRequestGroups[queryIndex];
		if (previewFrameQuery.isPending && requestGroup !== undefined) {
			for (const episodeIndex of requestGroup.episodeIndices) {
				previewFrameStateByEpisode.set(
					episodePreviewFrameMapKey(requestGroup.datasetId, episodeIndex),
					LOADING_EPISODE_CARD_PREVIEW_FRAMES,
				);
			}
		}
		if (previewFrameQuery.isError && requestGroup !== undefined) {
			for (const episodeIndex of requestGroup.episodeIndices) {
				previewFrameStateByEpisode.set(
					episodePreviewFrameMapKey(requestGroup.datasetId, episodeIndex),
					UNAVAILABLE_EPISODE_CARD_PREVIEW_FRAMES,
				);
			}
		}
		const previewFrameResponse = previewFrameQuery.data;
		if (previewFrameResponse === undefined) {
			continue;
		}
		for (const episodeFrames of previewFrameResponse.episodes) {
			previewFrameStateByEpisode.set(
				episodePreviewFrameMapKey(
					previewFrameResponse.dataset_id,
					episodeFrames.episode_index,
				),
				loadedEpisodeCardPreviewFrames(episodeFrames.frames),
			);
		}
	}
	const browseEpisodeCards = episodes.map((episode) => {
		const previewFrameKey = episodePreviewFrameMapKey(
			episode.dataset_id,
			episode.episode_index,
		);
		const previewFrameState =
			previewFrameStateByEpisode.get(previewFrameKey) ??
			loadedEpisodeCardPreviewFrames([]);
		return {
			episode,
			previewFrameKey,
			episodeCard: buildBrowseEpisodeCardModel(episode, previewFrameState),
		};
	});
	const openEpisode = (episode: EpisodeBrowseItemDto) => {
		void navigate({
			to: "/episode",
			search: (previousSearch) => ({
				...routeSearchForEpisodeNavigation(previousSearch, "/browse"),
				ds: episode.dataset_id,
				ep: episode.episode_index,
				mode: "normal",
			}),
			state: (previousHistoryState) => ({
				...previousHistoryState,
				paretoSearchScore: undefined,
				paretoConsistencyReason: undefined,
				paretoEpisodeOrigin: "/browse",
			}),
		});
	};
	const openClusterGroup = (clusterGroup: EpisodeClusterGroupDto) => {
		void navigate({
			to: "/browse",
			search: (previousSearch) => ({
				...previousSearch,
				cluster: browseClusterRouteParameterForGroup(clusterGroup),
				cluster_dataset: clusterGroup.dataset_id,
			}),
		});
	};
	const returnToClusterOverview = () => {
		void navigate({
			to: "/browse",
			search: (previousSearch) => ({
				...previousSearch,
				cluster: undefined,
				cluster_dataset: undefined,
			}),
		});
	};

	// The sentinel pages whichever infinite query owns the visible grid; its
	// footer (and therefore the sentinel element) is the only one rendered.
	const activeInfiniteQuery = isClusterOverviewVisible
		? clusterOverviewQuery
		: browseEpisodesQuery;

	useEffect(() => {
		const sentinelElement = loadMoreSentinelRef.current;
		if (
			sentinelElement === null ||
			!activeInfiniteQuery.hasNextPage ||
			activeInfiniteQuery.isFetchNextPageError ||
			typeof IntersectionObserver === "undefined"
		) {
			return;
		}
		const observer = new IntersectionObserver(
			(entries) => {
				if (
					entries.some((entry) => entry.isIntersecting) &&
					!activeInfiniteQuery.isFetchingNextPage
				) {
					void activeInfiniteQuery.fetchNextPage();
				}
			},
			{ rootMargin: "600px 0px" },
		);
		observer.observe(sentinelElement);
		return () => observer.disconnect();
	}, [
		activeInfiniteQuery.fetchNextPage,
		activeInfiniteQuery.hasNextPage,
		activeInfiniteQuery.isFetchNextPageError,
		activeInfiniteQuery.isFetchingNextPage,
	]);

	// A blocking overview failure WITHOUT a structured API error code is a
	// transport-level outcome — most importantly a deploy window in which the
	// server predates `/api/episodes/clusters` and answers it with a bodyless
	// 404. Browse then degrades to the flat episode grid instead of
	// dead-ending; a genuine API fault keeps its structured code and still
	// surfaces as an error below. (An unreachable server also fails the
	// episode query, whose error still reaches the error box.)
	const isOverviewFailureDegradable =
		selectedCluster === null &&
		clusterOverviewQuery.isError &&
		clusterOverviewQuery.data === undefined &&
		describeApiError(clusterOverviewQuery.error).errorCode === null;

	// The mode decision waits on the overview total; the episode drill-down and
	// plain grids wait on the episode page. Only a query with NO data blocks —
	// a failed background refetch keeps the loaded grid on screen.
	const browseContentState:
		| { kind: "pending" }
		| { kind: "error"; failedQuery: typeof activeInfiniteQuery }
		| { kind: "overview" }
		| { kind: "episodes" } =
		selectedCluster === null && clusterOverviewQuery.isPending
			? { kind: "pending" }
			: selectedCluster === null &&
					clusterOverviewQuery.isError &&
					clusterOverviewQuery.data === undefined &&
					!isOverviewFailureDegradable
				? { kind: "error", failedQuery: clusterOverviewQuery }
				: isClusterOverviewVisible
					? { kind: "overview" }
					: browseEpisodesQuery.isPending
						? { kind: "pending" }
						: browseEpisodesQuery.isError &&
								browseEpisodesQuery.data === undefined
							? { kind: "error", failedQuery: browseEpisodesQuery }
							: { kind: "episodes" };

	// A partially indexed dataset (first checkpoint published) answers the
	// browse queries with 200 and PARTIAL data, so an explicit scope's
	// availability can never be inferred from the responses alone. Once the
	// registry settles, any named not-ready dataset shows the available-soon
	// notice — even over successful responses — mirroring EpisodeRouteView's
	// readiness gate for the same dataset. The pinned public all scope needs
	// no gate: its `skip_unavailable` requests serve complete indexes only.
	if (
		activeScope.kind !== "all" &&
		!isDatasetRegistryLoading &&
		!isScopeSearchable(activeScope, datasetSummaries)
	) {
		return <DatasetAvailableSoonNotice />;
	}
	// The route mounts this grid without waiting for /api/datasets, so an
	// explicitly named unknown/unready dataset also surfaces here as a
	// 404/409. Only the resolved registry can distinguish "available soon"
	// (the gate above, once it settles) from a real server fault, so the
	// skeleton holds while the registry is still loading.
	if (
		browseContentState.kind === "error" &&
		isDatasetUnavailableApiError(browseContentState.failedQuery.error) &&
		isDatasetRegistryLoading
	) {
		return (
			<section className="flex flex-col gap-5" aria-busy>
				<EpisodeBrowseSkeletonGrid />
			</section>
		);
	}

	return (
		<section
			className="flex flex-col gap-5"
			aria-busy={browseContentState.kind === "pending"}
		>
			<header className="border-b border-ink-800 pb-4">
				<div className="min-w-0">
					{selectedCluster === null ? null : (
						<BackButton
							label="All clusters"
							onClick={returnToClusterOverview}
							className="mb-3"
						/>
					)}
					<div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
						<h1
							title={selectedClusterTask ?? undefined}
							className="line-clamp-2 font-mono text-lg font-semibold text-ink-100"
						>
							{isClusterOverviewVisible
								? "Explore clusters"
								: selectedCluster?.kind === "cluster"
									? (selectedClusterTask ??
										`Cluster ${selectedCluster.clusterId}`)
									: selectedCluster?.kind === "noise"
										? "Unclustered episodes"
										: "Explore episodes"}
						</h1>
						{browseEpisodesQuery.data === undefined ? null : (
							<span className="font-mono text-xs text-ink-500 tabular-nums">
								{formatCount(totalEpisodes)} episodes
							</span>
						)}
					</div>
					<p className="mt-1 text-sm text-ink-400">
						{isClusterOverviewVisible
							? `Behavior neighborhoods discovered across ${scopeDescription(activeScope)}.`
							: selectedClusterGroup?.kind === "cluster"
								? `${selectedClusterTask === null ? "" : `Cluster ${selectedClusterGroup.cluster_id} · `}Within ${displayDatasetName(selectedClusterGroup.dataset_id)}, ordered by distance from this cluster’s centroid.`
								: selectedClusterGroup?.kind === "noise"
									? `Within ${displayDatasetName(selectedClusterGroup.dataset_id)}, outside the detected dense clusters with nearest-cluster distance first.`
									: `A representative exploration sequence across ${scopeDescription(activeScope)}.`}
					</p>
				</div>
			</header>

			{isClusterOverviewVisible ? (
				<ClusterOverviewGuide
					activeScope={activeScope}
					totalClusterGroups={totalClusterGroups}
				/>
			) : (
				<BrowseSequenceGuide
					activeScope={activeScope}
					exactTask={drillDownExactTask}
					episodeCards={browseEpisodeCards.map(
						({ episodeCard }) => episodeCard,
					)}
					clusterSelection={selectedCluster}
				/>
			)}

			{browseContentState.kind === "pending" ? (
				<EpisodeBrowseSkeletonGrid />
			) : browseContentState.kind === "error" ? (
				<div className="rounded-lg border border-alert-500/40 bg-alert-500/10 px-4 py-3">
					<p className="font-mono text-xs font-semibold text-alert-400">
						Could not browse this scope
					</p>
					<p className="mt-1 text-sm text-ink-300">
						{describeApiError(browseContentState.failedQuery.error).message}
					</p>
					<button
						type="button"
						onClick={() => void browseContentState.failedQuery.refetch()}
						className="mt-2 rounded border border-alert-500/50 px-2 py-1 font-mono text-[10px] text-alert-300 transition-colors hover:bg-alert-500/15"
					>
						retry
					</button>
				</div>
			) : browseContentState.kind === "overview" ? (
				<>
					<div className="grid grid-cols-[repeat(auto-fill,minmax(280px,1fr))] gap-4">
						{clusterGroups.map((clusterGroup, clusterGroupIndex) => {
							const previewFrameKey = episodePreviewFrameMapKey(
								clusterGroup.dataset_id,
								clusterGroup.representative_episode_index,
							);
							return (
								<EpisodeClusterCard
									key={`${clusterGroup.dataset_id}:${
										clusterGroup.kind === "noise"
											? "noise"
											: `cluster-${clusterGroup.cluster_id}`
									}`}
									clusterGroup={clusterGroup}
									clusterOrder={denseClusterOrderWithinDataset(
										clusterGroups,
										clusterGroupIndex,
									)}
									datasetChipLabel={
										activeScope.kind === "one" ? null : clusterGroup.dataset_id
									}
									previewFrameState={
										previewFrameStateByEpisode.get(previewFrameKey) ??
										loadedEpisodeCardPreviewFrames([])
									}
									onOpen={() => openClusterGroup(clusterGroup)}
								/>
							);
						})}
					</div>
					{clusterOverviewQuery.isFetchNextPageError ? (
						<div className="flex flex-col items-center gap-2 rounded-lg border border-alert-500/30 bg-alert-500/10 px-4 py-3">
							<p className="text-center text-xs text-alert-300">
								{describeApiError(clusterOverviewQuery.error).message}
							</p>
							<button
								type="button"
								onClick={() => void clusterOverviewQuery.fetchNextPage()}
								className="rounded border border-alert-500/50 px-2.5 py-1 font-mono text-[10px] text-alert-300 transition-colors hover:bg-alert-500/15"
							>
								retry next page
							</button>
						</div>
					) : clusterOverviewQuery.hasNextPage ? (
						<div ref={loadMoreSentinelRef} className="flex justify-center py-4">
							<button
								type="button"
								onClick={() => void clusterOverviewQuery.fetchNextPage()}
								disabled={clusterOverviewQuery.isFetchingNextPage}
								className="rounded border border-ink-700 px-3 py-1.5 font-mono text-xs text-ink-300 transition-colors hover:border-ink-500 hover:text-ink-100 disabled:cursor-wait disabled:opacity-60"
							>
								{clusterOverviewQuery.isFetchingNextPage
									? "loading more…"
									: "load more clusters"}
							</button>
						</div>
					) : (
						<p className="py-2 text-center font-mono text-[10px] text-ink-600">
							{formatCount(clusterGroups.length)} of{" "}
							{formatCount(totalClusterGroups)}
						</p>
					)}
				</>
			) : browseEpisodeCards.length === 0 ? (
				<div className="border-l-2 border-ink-700 px-5 py-4 text-center">
					<p className="font-mono text-sm text-ink-300">
						{drillDownExactTask !== null
							? `No episodes have the exact task “${drillDownExactTask}”.`
							: "No indexed episodes are browsable in this scope yet."}
					</p>
				</div>
			) : (
				<>
					<div className="grid grid-cols-[repeat(auto-fill,minmax(300px,1fr))] gap-4">
						{browseEpisodeCards.map(
							({ episode, episodeCard, previewFrameKey }) => {
								return (
									<EpisodeCard
										key={previewFrameKey}
										episodeCard={episodeCard}
										annotationKeys={[]}
										datasetChipLabel={
											activeScope.kind === "one" ? null : episode.dataset_id
										}
										selection={null}
										onOpenEpisode={() => openEpisode(episode)}
									/>
								);
							},
						)}
					</div>
					{browseEpisodesQuery.isFetchNextPageError ? (
						<div className="flex flex-col items-center gap-2 rounded-lg border border-alert-500/30 bg-alert-500/10 px-4 py-3">
							<p className="text-center text-xs text-alert-300">
								{describeApiError(browseEpisodesQuery.error).message}
							</p>
							<button
								type="button"
								onClick={() => void browseEpisodesQuery.fetchNextPage()}
								className="rounded border border-alert-500/50 px-2.5 py-1 font-mono text-[10px] text-alert-300 transition-colors hover:bg-alert-500/15"
							>
								retry next page
							</button>
						</div>
					) : browseEpisodesQuery.hasNextPage ? (
						<div ref={loadMoreSentinelRef} className="flex justify-center py-4">
							<button
								type="button"
								onClick={() => void browseEpisodesQuery.fetchNextPage()}
								disabled={browseEpisodesQuery.isFetchingNextPage}
								className="rounded border border-ink-700 px-3 py-1.5 font-mono text-xs text-ink-300 transition-colors hover:border-ink-500 hover:text-ink-100 disabled:cursor-wait disabled:opacity-60"
							>
								{browseEpisodesQuery.isFetchingNextPage
									? "loading more…"
									: "load more episodes"}
							</button>
						</div>
					) : (
						<p className="py-2 text-center font-mono text-[10px] text-ink-600">
							{formatCount(episodes.length)} of {formatCount(totalEpisodes)}
						</p>
					)}
				</>
			)}
		</section>
	);
}

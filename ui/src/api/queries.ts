import {
	browseAllScopePinnedDatasetIds,
	selectableAllScopeDatasetIds,
	selectVisibleDatasetSummaries,
} from "@edition/datasetPolicy";
import {
	infiniteQueryOptions,
	keepPreviousData,
	queryOptions,
} from "@tanstack/react-query";
import {
	browseEpisodesInfiniteOptions,
	datasetConsistencyRouteOptions,
	endpointContactSheetRouteOptions,
	getDatasetDetailOptions,
	getEpisodeConsistencyOptions,
	getEpisodeDetailOptions,
	getEpisodePreviewFramesOptions,
	getEpisodeSeriesOptions,
	listAnnotationsOptions,
	listDatasetsOptions,
	listEpisodeClustersInfiniteOptions,
	listEpisodeClustersOptions,
	listTaskFacetsOptions,
	searchDatasetsOptions,
	searchFramesOptions,
	similarEpisodesRouteOptions,
} from "../client/@tanstack/react-query.gen";
import type { DatasetSummary } from "../client/types.gen";
import {
	type BrowseClusterSelection,
	browseClusterDatasetQueryParameter,
	browseClusterQueryParameter,
} from "../lib/clusterBrowse";
import type { ActiveScope } from "../state/activeScopeContext";
import type { SearchFilters } from "../state/viewState";
import { apiUrl } from "./apiUrl";

/**
 * The `dataset` / `datasets` query params for a scope, honoring the edition
 * allowlist. `one` pins a single id; `list` sends the multi-select; `all` omits
 * both in an unrestricted edition (server ranks/browses every dataset) but pins
 * `datasets` to the allowlist in a restricted edition.
 */
function resolveScopeDatasetQuery(
	scope: ActiveScope,
	datasetSummaries: readonly DatasetSummary[],
): {
	query: {
		dataset: string | undefined;
		datasets: string | undefined;
	};
	hasRequestableDatasets: boolean;
} {
	if (scope.kind === "one") {
		return {
			query: { dataset: scope.datasetId, datasets: undefined },
			hasRequestableDatasets: true,
		};
	}
	if (scope.kind === "list") {
		return {
			query: { dataset: undefined, datasets: scope.datasetIds.join(",") },
			hasRequestableDatasets: scope.datasetIds.length > 0,
		};
	}
	const allScopeDatasetIds = selectableAllScopeDatasetIds(datasetSummaries);
	return allScopeDatasetIds === null
		? {
				query: { dataset: undefined, datasets: undefined },
				hasRequestableDatasets: true,
			}
		: {
				query: {
					dataset: undefined,
					datasets: allScopeDatasetIds.join(","),
				},
				hasRequestableDatasets: allScopeDatasetIds.length > 0,
			};
}

/**
 * The `dataset` / `datasets` / `skip_unavailable` query params for the browse
 * family (`GET /api/episodes`, `GET /api/episodes/clusters`), computed WITHOUT
 * the dataset registry so the first browse paint never waits on
 * `/api/datasets`. A restricted edition pins its FULL release list for the all
 * scope and lets the server skip members without a complete index yet
 * (`skip_unavailable`); explicit `one`/`list` scopes stay strict so an
 * unavailable dataset still fails with 404/409 and drives the available-soon
 * notice.
 */
function resolveBrowseScopeDatasetQuery(scope: ActiveScope): {
	query: {
		dataset: string | undefined;
		datasets: string | undefined;
		skip_unavailable: boolean | undefined;
	};
	hasRequestableDatasets: boolean;
} {
	if (scope.kind === "one") {
		return {
			query: {
				dataset: scope.datasetId,
				datasets: undefined,
				skip_unavailable: undefined,
			},
			hasRequestableDatasets: true,
		};
	}
	if (scope.kind === "list") {
		return {
			query: {
				dataset: undefined,
				datasets: scope.datasetIds.join(","),
				skip_unavailable: undefined,
			},
			hasRequestableDatasets: scope.datasetIds.length > 0,
		};
	}
	return browseAllScopePinnedDatasetIds === null
		? {
				query: {
					dataset: undefined,
					datasets: undefined,
					skip_unavailable: undefined,
				},
				hasRequestableDatasets: true,
			}
		: {
				query: {
					dataset: undefined,
					datasets: browseAllScopePinnedDatasetIds.join(","),
					skip_unavailable: true,
				},
				hasRequestableDatasets: browseAllScopePinnedDatasetIds.length > 0,
			};
}

/**
 * Dataset listing freshness is event-driven: the global event bus
 * invalidates this query on dataset lifecycle events. The interval while a
 * dataset is indexing is only a fallback for a broken event stream.
 */
export function datasetListQueryOptions() {
	return queryOptions({
		...listDatasetsOptions(),
		// Every consumer sees the edition's canonical dataset catalog. Public
		// datasets awaiting their first backend registry record remain visible as
		// generic indexing placeholders; preview preserves the registry unchanged.
		select: (data) => ({
			...data,
			datasets: selectVisibleDatasetSummaries(data.datasets),
		}),
		staleTime: 10_000,
		refetchInterval: (query) =>
			selectVisibleDatasetSummaries(query.state.data?.datasets ?? []).some(
				(dataset) =>
					dataset.status === "indexing" ||
					dataset.target_total_episodes != null,
			)
				? 30_000
				: false,
	});
}

export function datasetDetailQueryOptions(datasetId: string) {
	return queryOptions({
		...getDatasetDetailOptions({ path: { id: datasetId } }),
		staleTime: 30_000,
	});
}

export type SearchRequestParameters = {
	scope: ActiveScope;
	datasetSummaries: readonly DatasetSummary[];
	queryText: string;
	filters: SearchFilters;
};

export type BrowseEpisodesRequestParameters = {
	scope: ActiveScope;
	exactTask: string | null;
	refetchWhileIndexing: boolean;
	clusterSelection: BrowseClusterSelection | null;
};

const BROWSE_EPISODES_PAGE_SIZE = 60;

/**
 * Stable offset pages for the router-native episode browser. The generated
 * infinite-query transport maps each numeric `pageParam` to `offset`; this
 * wrapper owns the scope contract and stops once the server-reported total has
 * been reached.
 */
export function browseEpisodesInfiniteQueryOptions(
	parameters: BrowseEpisodesRequestParameters,
) {
	const { scope, exactTask, refetchWhileIndexing, clusterSelection } =
		parameters;
	const resolvedScopeQuery = resolveBrowseScopeDatasetQuery(scope);
	return infiniteQueryOptions({
		...browseEpisodesInfiniteOptions({
			query: {
				...resolvedScopeQuery.query,
				limit: BROWSE_EPISODES_PAGE_SIZE,
				task_exact: exactTask ?? undefined,
				ordering: "representativeness",
				cluster: browseClusterQueryParameter(clusterSelection),
				cluster_dataset: browseClusterDatasetQueryParameter(clusterSelection),
			},
		}),
		enabled: resolvedScopeQuery.hasRequestableDatasets,
		initialPageParam: 0,
		getNextPageParam: (lastPage) => {
			if (lastPage.episodes.length === 0) {
				return undefined;
			}
			const nextOffset = lastPage.offset + lastPage.episodes.length;
			return nextOffset < lastPage.total ? nextOffset : undefined;
		},
		staleTime: 5 * 60_000,
		refetchInterval: refetchWhileIndexing ? 30_000 : false,
	});
}

export type BrowseClusterOverviewRequestParameters = {
	scope: ActiveScope;
	exactTask: string | null;
	refetchWhileIndexing: boolean;
};

const CLUSTER_OVERVIEW_PAGE_SIZE = 24;

/**
 * Stable offset pages of the scope's HDBSCAN cluster overview, fetched in
 * parallel with the first episode page. The response `total` is the full group
 * count for the scope and filters (0 when any dataset in scope lacks a
 * complete ordering), so page one alone decides overview-vs-episode-grid mode.
 */
export function browseClusterOverviewInfiniteQueryOptions(
	parameters: BrowseClusterOverviewRequestParameters,
) {
	const { scope, exactTask, refetchWhileIndexing } = parameters;
	const resolvedScopeQuery = resolveBrowseScopeDatasetQuery(scope);
	return infiniteQueryOptions({
		...listEpisodeClustersInfiniteOptions({
			query: {
				...resolvedScopeQuery.query,
				limit: CLUSTER_OVERVIEW_PAGE_SIZE,
				task_exact: exactTask ?? undefined,
			},
		}),
		enabled: resolvedScopeQuery.hasRequestableDatasets,
		initialPageParam: 0,
		getNextPageParam: (lastPage) => {
			if (lastPage.groups.length === 0) {
				return undefined;
			}
			const nextOffset = lastPage.offset + lastPage.groups.length;
			return nextOffset < lastPage.total ? nextOffset : undefined;
		},
		staleTime: 5 * 60_000,
		refetchInterval: refetchWhileIndexing ? 30_000 : false,
	});
}

export type BrowseClusterGroupLookupRequestParameters = {
	/** Dataset owning the drill-down's selected cluster group. */
	datasetId: string;
};

// The server's maximum page size. One page covers any real dataset's group
// count (the largest live overview is under 100 groups); a dataset beyond it
// merely degrades the drill-down header to its generic labels.
const CLUSTER_GROUP_LOOKUP_LIMIT = 1000;

/**
 * One dataset's complete, task-UNFILTERED cluster overview in a single page,
 * used to resolve a drill-down's selected group (task headline and ids) no
 * matter how few overview pages are fetched and whether a route task filter
 * would drop the group. Server-side this reads the per-index cached overview,
 * so it is one cheap request per dataset.
 */
export function browseClusterGroupLookupQueryOptions(
	parameters: BrowseClusterGroupLookupRequestParameters,
) {
	return queryOptions({
		...listEpisodeClustersOptions({
			query: {
				dataset: parameters.datasetId,
				limit: CLUSTER_GROUP_LOOKUP_LIMIT,
			},
		}),
		staleTime: 5 * 60_000,
	});
}

/**
 * Search results are cached per scope+query+filters; previous results are
 * kept on screen while a filter tweak refetches. The all-datasets scope omits
 * both params (server ranks every compatible dataset); a single scope pins
 * `dataset=<id>`; a multi-select list sends `datasets=a,b` (the server ranks
 * across just those, and `datasets` takes precedence over `dataset`).
 */
export function searchResultsQueryOptions(parameters: SearchRequestParameters) {
	const { scope, datasetSummaries, queryText, filters } = parameters;
	const resolvedScopeQuery = resolveScopeDatasetQuery(scope, datasetSummaries);
	const trimmedTaskFilter = filters.taskContains.trim();
	return queryOptions({
		...searchFramesOptions({
			query: {
				...resolvedScopeQuery.query,
				q: queryText,
				limit_episodes: filters.limitEpisodes,
				frames_per_episode: filters.framesPerEpisode,
				candidate_frames: filters.candidateFrames ?? undefined,
				camera: filters.cameraKey ?? undefined,
				task_contains: trimmedTaskFilter === "" ? undefined : trimmedTaskFilter,
				task_exact: filters.exactTask ?? undefined,
				flagged_only: filters.flaggedOnly || undefined,
				// Cross-modal scores are small; omit the threshold when it's off so
				// the server returns the top episodes regardless of absolute score.
				min_score: filters.minScore > 0 ? filters.minScore : undefined,
			},
		}),
		enabled: resolvedScopeQuery.hasRequestableDatasets,
		staleTime: 5 * 60_000,
		placeholderData: keepPreviousData,
	});
}

export type DatasetSearchRequestParameters = {
	scope: ActiveScope;
	datasetSummaries: readonly DatasetSummary[];
	queryText: string;
	filters: SearchFilters;
};

/**
 * Dataset-ranked results, cached per scope+query+threshold. The all-datasets
 * scope omits both params so the server ranks every compatible dataset (this is
 * O(datasets) server-side, embedding the query once and grouping per dataset);
 * a single scope pins `dataset=<id>` to rank just that one; a multi-select list
 * sends `datasets=a,b` to rank just those. Only `min_score` is wired from the
 * shared filters — the dataset-level threshold read off the same slider episode
 * search uses. Previous results stay on screen while a threshold tweak refetches.
 */
export function datasetSearchQueryOptions(
	parameters: DatasetSearchRequestParameters,
) {
	const { scope, datasetSummaries, queryText, filters } = parameters;
	const resolvedScopeQuery = resolveScopeDatasetQuery(scope, datasetSummaries);
	return queryOptions({
		...searchDatasetsOptions({
			query: {
				...resolvedScopeQuery.query,
				q: queryText,
				task_exact: filters.exactTask ?? undefined,
				// Cross-modal scores are small; omit the threshold when it's off so
				// the server returns the top datasets regardless of absolute score.
				min_score: filters.minScore > 0 ? filters.minScore : undefined,
			},
		}),
		enabled: resolvedScopeQuery.hasRequestableDatasets,
		staleTime: 5 * 60_000,
		placeholderData: keepPreviousData,
	});
}

export type ConsistencyRequestParameters = {
	/** Consistency is per-dataset, so a single dataset id is required. */
	datasetId: string;
	/** Least-consistent episodes to return, 1..=200. */
	outlierLimit: number;
	/** IQR multiplier for the trajectory-metric fences; must be positive. */
	iqrK: number;
	/** Exact task population, or `null` for the whole dataset. */
	exactTask: string | null;
};

/**
 * Per-dataset consistency report (visual + trajectory spread plus the ranked
 * least-consistent episodes). Cached per dataset+limit+k; previous results stay
 * on screen while a control tweak refetches. Callers gate `enabled` on the
 * dataset being indexed, so the 409 "not indexed" branch rarely surfaces.
 */
export function consistencyQueryOptions(
	parameters: ConsistencyRequestParameters,
) {
	const { datasetId, outlierLimit, iqrK, exactTask } = parameters;
	return queryOptions({
		...datasetConsistencyRouteOptions({
			query: {
				dataset: datasetId,
				outlier_limit: outlierLimit,
				iqr_k: iqrK,
				task_exact: exactTask ?? undefined,
			},
		}),
		staleTime: 5 * 60_000,
		placeholderData: keepPreviousData,
	});
}

export type ContactSheetRequestParameters = {
	datasetId: string;
	exactTask: string | null;
};

/**
 * The dataset's endpoint contact sheet: every indexed episode's first/last
 * frame per camera, ranked by endpoint deviation. Cached per dataset; a browsing
 * tool, so previous results stay on screen while a camera switch is client-side
 * only (the payload carries every camera, so no refetch is needed).
 */
export function contactSheetQueryOptions(
	parameters: ContactSheetRequestParameters,
) {
	const { datasetId, exactTask } = parameters;
	return queryOptions({
		...endpointContactSheetRouteOptions({
			query: { dataset: datasetId, task_exact: exactTask ?? undefined },
		}),
		staleTime: 5 * 60_000,
		placeholderData: keepPreviousData,
	});
}

/**
 * Absolute-path URL for one episode's Rerun recording (`.rrd`). It is a plain
 * file download (application/octet-stream), so it's fetched via an anchor's
 * `download` rather than the react-query client.
 */
export function buildEpisodeRerunRecordingHref(
	datasetId: string,
	episodeIndex: number,
): string {
	return apiUrl(
		`/api/episodes/${encodeURIComponent(datasetId)}/${episodeIndex}/rerun.rrd`,
	);
}

export type EpisodeSeriesRequestParameters = {
	datasetId: string;
	episodeIndex: number;
};

/**
 * The episode's downsampled state/action series for the synced viewer plots.
 * A missing series is an expected outcome on older/un-backfilled indexes (the
 * server answers `404 series_unavailable`), so we do not retry — the viewer
 * shows a "joint data not available" note and keeps the player working.
 */
export function episodeSeriesQueryOptions(
	parameters: EpisodeSeriesRequestParameters,
) {
	const { datasetId, episodeIndex } = parameters;
	return queryOptions({
		...getEpisodeSeriesOptions({
			path: { dataset_id: datasetId, episode_index: episodeIndex },
		}),
		staleTime: 5 * 60_000,
		retry: false,
	});
}

export type EpisodeConsistencyDetailRequestParameters =
	EpisodeSeriesRequestParameters & {
		/** Dataset-level endpoint flags for this episode, threaded from the
		 * consistency deep-link so the server localizes the start/end spans.
		 * Endpoint agreement is a cross-episode determination the viewer cannot
		 * make from one episode. */
		endpointFlags?: readonly string[];
	};

/**
 * Per-episode consistency localization (which metrics are anomalous and WHERE).
 * Like the series, an unavailable localization is an expected 404, so we do not
 * retry and let the consistency panel render the unavailable state. Any threaded
 * `endpointFlags` are forwarded so the server emits the matching start/end
 * spans.
 */
export function episodeConsistencyDetailQueryOptions(
	parameters: EpisodeConsistencyDetailRequestParameters,
) {
	const { datasetId, episodeIndex, endpointFlags } = parameters;
	const endpointFlagsParam =
		endpointFlags && endpointFlags.length > 0
			? endpointFlags.join(",")
			: undefined;
	return queryOptions({
		...getEpisodeConsistencyOptions({
			path: { dataset_id: datasetId, episode_index: episodeIndex },
			query: { endpoint_flags: endpointFlagsParam },
		}),
		staleTime: 5 * 60_000,
		retry: false,
	});
}

export type EpisodeDetailRequestParameters = {
	datasetId: string;
	episodeIndex: number;
	/** When present, the response includes ranked frame hits for this query. */
	queryText: string | null;
};

export function episodeDetailQueryOptions(
	parameters: EpisodeDetailRequestParameters,
) {
	const { datasetId, episodeIndex, queryText } = parameters;
	return queryOptions({
		...getEpisodeDetailOptions({
			path: { dataset_id: datasetId, episode_index: episodeIndex },
			query: queryText === null ? undefined : { q: queryText, frames: 60 },
		}),
		staleTime: 5 * 60_000,
		// Changing the within-episode query must keep the loaded episode on
		// screen (players included) while the new hits are fetched.
		placeholderData: keepPreviousData,
	});
}

type NonEmptyEpisodeIndexList = readonly [number, ...number[]];

export type EpisodePreviewFramesRequestParameters = {
	datasetId: string;
	episodeIndices: NonEmptyEpisodeIndexList;
};

/**
 * Query-free filmstrip frames load independently from episode metadata so a
 * remote scalar scan never delays Browse or the episode-detail shell.
 */
export function episodePreviewFramesQueryOptions(
	parameters: EpisodePreviewFramesRequestParameters,
) {
	const { datasetId, episodeIndices } = parameters;
	return queryOptions({
		...getEpisodePreviewFramesOptions({
			path: { dataset_id: datasetId },
			query: { episode_indices: episodeIndices.join(",") },
		}),
		staleTime: 5 * 60_000,
		retry: false,
	});
}

export type SimilarEpisodesRequestParameters = {
	datasetId: string;
	episodeIndex: number;
	/** `null` searches the query episode's own dataset. */
	againstDatasetId: string | null;
	/** Maximum neighbors to return, 1..=200. */
	limit: number;
	/** Restrict eligible neighbors to one exact task. */
	exactTask: string | null;
};

/**
 * Episodes nearest to one query episode in pooled-vector space. Results are
 * cached per source episode, target dataset, and limit so callers can prefetch
 * them before a visual-neighbor surface becomes visible.
 */
export function similarEpisodesQueryOptions(
	parameters: SimilarEpisodesRequestParameters,
) {
	const { datasetId, episodeIndex, againstDatasetId, limit, exactTask } =
		parameters;
	return queryOptions({
		...similarEpisodesRouteOptions({
			query: {
				dataset: datasetId,
				episode_index: episodeIndex,
				against: againstDatasetId,
				limit,
				task_exact: exactTask ?? undefined,
			},
		}),
		staleTime: 5 * 60_000,
	});
}

/** Exact task facets and per-task episode counts for the active scope. */
export function taskFacetsQueryOptions(
	scope: ActiveScope,
	datasetSummaries: readonly DatasetSummary[] = [],
) {
	const resolvedScopeQuery = resolveScopeDatasetQuery(scope, datasetSummaries);
	return queryOptions({
		...listTaskFacetsOptions({
			query: {
				...resolvedScopeQuery.query,
			},
		}),
		enabled: resolvedScopeQuery.hasRequestableDatasets,
		staleTime: 5 * 60_000,
	});
}

/**
 * All annotations of a dataset in one query — cards and the episode
 * annotations section slice it client-side, and the event bus invalidates
 * this single key on `annotation_added`/`annotation_removed`.
 */
export function datasetAnnotationsQueryOptions(datasetId: string) {
	return queryOptions({
		...listAnnotationsOptions({ query: { dataset: datasetId } }),
		staleTime: 60_000,
	});
}

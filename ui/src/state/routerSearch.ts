import { z } from "zod";
import { validatedBrowseClusterRouteParameter } from "../lib/clusterBrowse";
import {
	type ActiveScope,
	scopeFromSelectedDatasetIds,
} from "./activeScopeContext";
import {
	defaultEpisodeViewMode,
	defaultSearchFilters,
	defaultSearchMode,
	type EpisodeViewMode,
	type SearchFilters,
	type SearchMode,
	type SubmittedSearch,
} from "./viewState";

const ALL_DATASETS_ROUTE_VALUE = "*";

/**
 * Search parameters shared by every top-level route. Scope and search state
 * stay in the query string so switching views does not discard them.
 */
export type AppRouteSearch = {
	dataset?: string;
	datasets?: string;
	q?: string;
	smode?: SearchMode;
	ds?: string;
	ep?: number;
	mode?: EpisodeViewMode;
	cam?: string;
	task?: string;
	task_exact?: string;
	flagged?: boolean;
	min?: number;
	limit?: number;
	frames?: number;
	candidates?: number;
	cluster?: string;
	cluster_dataset?: string;
};

export type EpisodeOriginPath = "/browse" | "/search" | "/consistency";

type UnvalidatedAppRouteSearch = Record<string, unknown> & {
	[ParameterName in keyof AppRouteSearch]?: unknown;
};

/** Resolve the viewer's Back target independently from a persisted query. */
export function episodeOriginPathForNavigation({
	currentPathname,
	routeSearch,
	previousEpisodeOrigin,
}: {
	currentPathname: string;
	routeSearch: AppRouteSearch;
	previousEpisodeOrigin?: EpisodeOriginPath;
}): EpisodeOriginPath {
	if (currentPathname === "/episode" && previousEpisodeOrigin !== undefined) {
		return previousEpisodeOrigin;
	}
	if (
		currentPathname === "/browse" ||
		currentPathname === "/search" ||
		currentPathname === "/consistency"
	) {
		return currentPathname;
	}
	return routeSearch.q === undefined ? "/browse" : "/search";
}

const nonEmptyTrimmedStringSchema = z.preprocess((value) => {
	if (typeof value !== "string") {
		return undefined;
	}
	const trimmedValue = value.trim();
	return trimmedValue === "" ? undefined : trimmedValue;
}, z.string().optional());

const finiteNumberSchema = z.preprocess((value) => {
	const parsedValue =
		typeof value === "number"
			? value
			: typeof value === "string" && value.trim() !== ""
				? Number(value)
				: Number.NaN;
	return Number.isFinite(parsedValue) ? parsedValue : undefined;
}, z.number().optional());

const positiveIntegerSchema = finiteNumberSchema.pipe(
	z.number().int().positive().optional().catch(undefined),
);

const nonNegativeIntegerSchema = finiteNumberSchema.pipe(
	z.number().int().nonnegative().optional().catch(undefined),
);

const enabledFlagSchema = z.preprocess(
	(value) =>
		value === true || value === 1 || value === "1" || value === "true"
			? true
			: undefined,
	z.literal(true).optional(),
);

const appRouteSearchSchema: z.ZodType<AppRouteSearch> = z.object({
	dataset: nonEmptyTrimmedStringSchema,
	datasets: nonEmptyTrimmedStringSchema,
	q: nonEmptyTrimmedStringSchema,
	smode: z.preprocess(
		(value) =>
			value === "episodes" || value === "datasets" ? value : undefined,
		z.enum(["episodes", "datasets"]).optional(),
	),
	ds: nonEmptyTrimmedStringSchema,
	ep: nonNegativeIntegerSchema,
	mode: z.preprocess(
		(value) =>
			value === "normal" || value === "recommendations" ? value : undefined,
		z.enum(["normal", "recommendations"]).optional(),
	),
	cam: nonEmptyTrimmedStringSchema,
	task: nonEmptyTrimmedStringSchema,
	task_exact: nonEmptyTrimmedStringSchema,
	flagged: enabledFlagSchema,
	min: finiteNumberSchema.pipe(
		z.number().nonnegative().optional().catch(undefined),
	),
	limit: positiveIntegerSchema,
	frames: positiveIntegerSchema,
	candidates: positiveIntegerSchema,
	cluster: z.preprocess(
		validatedBrowseClusterRouteParameter,
		z.string().optional(),
	),
	cluster_dataset: nonEmptyTrimmedStringSchema,
});

/** TanStack Router search validator at the URL boundary. */
export function validateAppRouteSearch(
	unvalidatedSearch: UnvalidatedAppRouteSearch,
): AppRouteSearch {
	return appRouteSearchSchema.parse(unvalidatedSearch);
}

/** A non-empty explicit list matches the server's precedence over `dataset`. */
export function activeScopeFromRouteSearch(
	routeSearch: AppRouteSearch,
): ActiveScope {
	if (routeSearch.datasets !== undefined) {
		const explicitListScope = scopeFromSelectedDatasetIds(
			routeSearch.datasets.split(","),
		);
		if (explicitListScope.kind !== "all") {
			return explicitListScope;
		}
	}
	if (routeSearch.dataset !== undefined) {
		if (routeSearch.dataset === ALL_DATASETS_ROUTE_VALUE) {
			return { kind: "all" };
		}
		return { kind: "one", datasetId: routeSearch.dataset };
	}
	return { kind: "all" };
}

/** Whether the user has made an explicit dataset choice in this URL. */
export function hasDatasetScopeSelection(routeSearch: AppRouteSearch): boolean {
	return (
		routeSearch.dataset !== undefined || routeSearch.datasets !== undefined
	);
}

/** Replace the scope keys while retaining query and filter state. */
export function routeSearchWithActiveScope(
	routeSearch: AppRouteSearch,
	activeScope: ActiveScope,
): AppRouteSearch {
	switch (activeScope.kind) {
		case "all":
			return {
				...routeSearch,
				dataset: ALL_DATASETS_ROUTE_VALUE,
				datasets: undefined,
				cluster: undefined,
				cluster_dataset: undefined,
			};
		case "one":
			return {
				...routeSearch,
				dataset: activeScope.datasetId,
				datasets: undefined,
				cluster: undefined,
				cluster_dataset: undefined,
			};
		case "list":
			return {
				...routeSearch,
				dataset: undefined,
				datasets: activeScope.datasetIds.join(","),
				cluster: undefined,
				cluster_dataset: undefined,
			};
	}
}

/**
 * Remove an explicit dataset choice, returning browse and search views to their
 * initial "Choose datasets" state. Dataset-local cluster state cannot survive
 * without its owning scope, while episode identity remains independent.
 */
export function routeSearchWithoutActiveScope(
	routeSearch: AppRouteSearch,
): AppRouteSearch {
	return {
		...routeSearch,
		dataset: undefined,
		datasets: undefined,
		cluster: undefined,
		cluster_dataset: undefined,
	};
}

/**
 * A submitted query follows the user into an episode only along the search
 * path; browse and consistency arrivals must not resurface frame hits for a
 * query the user has moved on from.
 */
export function routeSearchForEpisodeNavigation(
	routeSearch: AppRouteSearch,
	episodeOrigin: EpisodeOriginPath,
): AppRouteSearch {
	return episodeOrigin === "/search"
		? routeSearch
		: { ...routeSearch, q: undefined };
}

export function submittedSearchFromRouteSearch(
	routeSearch: AppRouteSearch,
): SubmittedSearch | null {
	return routeSearch.q === undefined ? null : { queryText: routeSearch.q };
}

export function searchModeFromRouteSearch(
	routeSearch: AppRouteSearch,
): SearchMode {
	return routeSearch.smode ?? defaultSearchMode;
}

export function searchFiltersFromRouteSearch(
	routeSearch: AppRouteSearch,
): SearchFilters {
	return {
		cameraKey: routeSearch.cam ?? defaultSearchFilters.cameraKey,
		taskContains: routeSearch.task ?? defaultSearchFilters.taskContains,
		exactTask: routeSearch.task_exact ?? defaultSearchFilters.exactTask,
		flaggedOnly: routeSearch.flagged ?? defaultSearchFilters.flaggedOnly,
		minScore: routeSearch.min ?? defaultSearchFilters.minScore,
		limitEpisodes: routeSearch.limit ?? defaultSearchFilters.limitEpisodes,
		framesPerEpisode:
			routeSearch.frames ?? defaultSearchFilters.framesPerEpisode,
		candidateFrames:
			routeSearch.candidates ?? defaultSearchFilters.candidateFrames,
	};
}

export function routeSearchWithSearchFilters(
	routeSearch: AppRouteSearch,
	searchFilters: SearchFilters,
): AppRouteSearch {
	return {
		...routeSearch,
		cam: searchFilters.cameraKey ?? undefined,
		task: searchFilters.taskContains || undefined,
		task_exact: searchFilters.exactTask ?? undefined,
		flagged: searchFilters.flaggedOnly || undefined,
		min: searchFilters.minScore || undefined,
		limit:
			searchFilters.limitEpisodes === defaultSearchFilters.limitEpisodes
				? undefined
				: searchFilters.limitEpisodes,
		frames:
			searchFilters.framesPerEpisode === defaultSearchFilters.framesPerEpisode
				? undefined
				: searchFilters.framesPerEpisode,
		candidates: searchFilters.candidateFrames ?? undefined,
	};
}

/** Remove the parameters that only identify an episode route. */
export function routeSearchWithoutEpisode(
	routeSearch: AppRouteSearch,
): AppRouteSearch {
	return {
		...routeSearch,
		ds: undefined,
		ep: undefined,
		mode: undefined,
	};
}

export function episodeModeFromRouteSearch(
	routeSearch: AppRouteSearch,
): EpisodeViewMode {
	return routeSearch.mode ?? defaultEpisodeViewMode;
}

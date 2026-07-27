import { describe, expect, it } from "vitest";
import {
	activeScopeFromRouteSearch,
	episodeOriginPathForNavigation,
	hasDatasetScopeSelection,
	routeSearchForEpisodeNavigation,
	routeSearchWithActiveScope,
	routeSearchWithoutActiveScope,
	routeSearchWithSearchFilters,
	searchFiltersFromRouteSearch,
	validateAppRouteSearch,
} from "./routerSearch";
import { defaultSearchFilters } from "./viewState";

describe("route search validation", () => {
	it("validates typed navigation state and rejects malformed URL values", () => {
		expect(
			validateAppRouteSearch({
				dataset: " alpha ",
				q: " grasp block ",
				smode: "datasets",
				ep: "42",
				mode: "recommendations",
				min: "0.125",
				limit: "bad",
				cluster: "0004",
				cluster_dataset: " beta ",
			}),
		).toEqual({
			dataset: "alpha",
			datasets: undefined,
			q: "grasp block",
			smode: "datasets",
			ds: undefined,
			ep: 42,
			mode: "recommendations",
			cam: undefined,
			task: undefined,
			task_exact: undefined,
			flagged: undefined,
			min: 0.125,
			limit: undefined,
			frames: undefined,
			candidates: undefined,
			cluster: "4",
			cluster_dataset: "beta",
		});
	});

	it("accepts zero as the first episode index", () => {
		expect(validateAppRouteSearch({ ep: "0" }).ep).toBe(0);
	});

	it("accepts HDBSCAN cluster ids and noise while rejecting malformed groups", () => {
		expect(validateAppRouteSearch({ cluster: "0" }).cluster).toBe("0");
		expect(validateAppRouteSearch({ cluster: "noise" }).cluster).toBe("noise");
		expect(validateAppRouteSearch({ cluster: "-1" }).cluster).toBeUndefined();
		expect(
			validateAppRouteSearch({ cluster: "dense" }).cluster,
		).toBeUndefined();
	});
});

describe("scope route search", () => {
	it("round-trips all, one, and explicit-list scopes", () => {
		const scopes = [
			{ kind: "all" } as const,
			{ kind: "one", datasetId: "alpha" } as const,
			{ kind: "list", datasetIds: ["alpha", "beta"] } as const,
		];
		for (const activeScope of scopes) {
			expect(
				activeScopeFromRouteSearch(
					routeSearchWithActiveScope({ q: "stack blocks" }, activeScope),
				),
			).toEqual(activeScope);
		}
	});

	it("distinguishes the untouched homepage from an explicit all selection", () => {
		expect(hasDatasetScopeSelection({})).toBe(false);
		const explicitAllSearch = routeSearchWithActiveScope({}, { kind: "all" });
		expect(explicitAllSearch).toEqual({
			dataset: "*",
			datasets: undefined,
			cluster: undefined,
			cluster_dataset: undefined,
		});
		expect(hasDatasetScopeSelection(explicitAllSearch)).toBe(true);
		expect(activeScopeFromRouteSearch(explicitAllSearch)).toEqual({
			kind: "all",
		});
	});

	it("matches the API by giving a non-empty explicit list precedence", () => {
		expect(
			activeScopeFromRouteSearch({ dataset: "alpha", datasets: "beta,gamma" }),
		).toEqual({ kind: "list", datasetIds: ["beta", "gamma"] });
	});

	it("falls back to dataset when the explicit list has no usable ids", () => {
		expect(
			activeScopeFromRouteSearch({ dataset: "alpha", datasets: ",," }),
		).toEqual({ kind: "one", datasetId: "alpha" });
	});

	it("clears a dataset-local cluster when the scope changes", () => {
		expect(
			routeSearchWithActiveScope(
				{ dataset: "alpha", cluster: "4", cluster_dataset: "alpha" },
				{ kind: "one", datasetId: "beta" },
			),
		).toEqual({
			dataset: "beta",
			datasets: undefined,
			cluster: undefined,
			cluster_dataset: undefined,
		});
	});

	it("clears the explicit scope without discarding unrelated route state", () => {
		expect(
			routeSearchWithoutActiveScope({
				dataset: "alpha",
				datasets: "beta,gamma",
				cluster: "4",
				cluster_dataset: "beta",
				q: "stack blocks",
				ds: "alpha",
				ep: 12,
			}),
		).toEqual({
			dataset: undefined,
			datasets: undefined,
			cluster: undefined,
			cluster_dataset: undefined,
			q: "stack blocks",
			ds: "alpha",
			ep: 12,
		});
	});
});

describe("filter route search", () => {
	it("preserves every search filter while omitting unchanged defaults", () => {
		const searchFilters = {
			...defaultSearchFilters,
			cameraKey: "observation.images.front",
			taskContains: "sponge",
			exactTask: "wipe the table",
			flaggedOnly: true,
			minScore: 0.2,
			limitEpisodes: 40,
		};
		const routeSearch = routeSearchWithSearchFilters(
			{ dataset: "alpha" },
			searchFilters,
		);
		expect(routeSearch).toEqual({
			dataset: "alpha",
			cam: "observation.images.front",
			task: "sponge",
			task_exact: "wipe the table",
			flagged: true,
			min: 0.2,
			limit: 40,
			frames: undefined,
			candidates: undefined,
		});
		expect(searchFiltersFromRouteSearch(routeSearch)).toEqual(searchFilters);
	});
});

describe("episode navigation origin", () => {
	it("uses the browse origin even when an old query persists", () => {
		expect(
			episodeOriginPathForNavigation({
				currentPathname: "/browse",
				routeSearch: { q: "old query" },
			}),
		).toBe("/browse");
	});

	it("preserves the origin while moving between similar episodes", () => {
		expect(
			episodeOriginPathForNavigation({
				currentPathname: "/episode",
				routeSearch: { q: "old query" },
				previousEpisodeOrigin: "/consistency",
			}),
		).toBe("/consistency");
	});

	it("derives a direct episode link origin from its retained search context", () => {
		expect(
			episodeOriginPathForNavigation({
				currentPathname: "/episode",
				routeSearch: { q: "persisted query", mode: "recommendations" },
			}),
		).toBe("/search");
	});

	it("carries the query into an episode only along the search path", () => {
		const routeSearch = { dataset: "alpha", q: "grasp block" };
		expect(routeSearchForEpisodeNavigation(routeSearch, "/search")).toEqual(
			routeSearch,
		);
		expect(routeSearchForEpisodeNavigation(routeSearch, "/browse")).toEqual({
			dataset: "alpha",
			q: undefined,
		});
		expect(
			routeSearchForEpisodeNavigation(routeSearch, "/consistency"),
		).toEqual({ dataset: "alpha", q: undefined });
	});
});

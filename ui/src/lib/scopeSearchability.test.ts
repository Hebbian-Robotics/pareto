import { describe, expect, it } from "vitest";
import type { DatasetStatus, DatasetSummary } from "../client/types.gen";
import { isScopeSearchable } from "./scopeSearchability";

/** A minimal registry entry carrying the metadata the search gate reads. */
function datasetSummary(
	id: string,
	status: DatasetStatus,
	totalEpisodes?: number,
	targetTotalEpisodes?: number,
): DatasetSummary {
	return {
		id,
		status,
		tags: [],
		total_episodes: totalEpisodes,
		target_total_episodes: targetTotalEpisodes,
	};
}

const registry: readonly DatasetSummary[] = [
	datasetSummary("alpha", "indexed"),
	datasetSummary("beta", "indexed"),
	datasetSummary("gamma", "indexing"),
	datasetSummary("delta", "indexing", 12),
	datasetSummary("checkpoint", "indexed", 46, 4_500),
];

describe("isScopeSearchable", () => {
	it("all scope: searchable when any dataset has a complete index", () => {
		expect(isScopeSearchable({ kind: "all" }, registry)).toBe(true);
		expect(
			isScopeSearchable({ kind: "all" }, [datasetSummary("gamma", "indexing")]),
		).toBe(false);
		expect(
			isScopeSearchable({ kind: "all" }, [
				datasetSummary("delta", "indexing", 12),
			]),
		).toBe(false);
		expect(
			isScopeSearchable({ kind: "all" }, [
				datasetSummary("checkpoint", "indexed", 46, 4_500),
			]),
		).toBe(false);
	});

	it("one scope: opens only after indexing completes", () => {
		expect(
			isScopeSearchable({ kind: "one", datasetId: "alpha" }, registry),
		).toBe(true);
		expect(
			isScopeSearchable({ kind: "one", datasetId: "gamma" }, registry),
		).toBe(false);
		expect(
			isScopeSearchable({ kind: "one", datasetId: "delta" }, registry),
		).toBe(false);
		expect(
			isScopeSearchable({ kind: "one", datasetId: "checkpoint" }, registry),
		).toBe(false);
	});

	it("list scope: searchable only when EVERY named dataset is indexed", () => {
		// The server 404s an explicit scope naming an unindexed dataset, so one
		// non-indexed member disables the whole subset search.
		expect(
			isScopeSearchable(
				{ kind: "list", datasetIds: ["alpha", "beta"] },
				registry,
			),
		).toBe(true);
		expect(
			isScopeSearchable(
				{ kind: "list", datasetIds: ["alpha", "delta"] },
				registry,
			),
		).toBe(false);
		expect(
			isScopeSearchable(
				{ kind: "list", datasetIds: ["alpha", "gamma"] },
				registry,
			),
		).toBe(false);
		expect(
			isScopeSearchable(
				{ kind: "list", datasetIds: ["alpha", "checkpoint"] },
				registry,
			),
		).toBe(false);
	});
});

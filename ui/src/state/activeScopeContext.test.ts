import { describe, expect, it } from "vitest";
import {
	type ActiveScope,
	scopeFromSelectedDatasetIds,
	selectedDatasetIdsOfScope,
	singleDatasetIdOfScope,
} from "./activeScopeContext";

describe("scopeFromSelectedDatasetIds", () => {
	it("maps zero selected datasets to the all scope", () => {
		expect(scopeFromSelectedDatasetIds([])).toEqual({ kind: "all" });
	});

	it("maps one selected dataset to the single (one) scope", () => {
		expect(scopeFromSelectedDatasetIds(["alpha"])).toEqual({
			kind: "one",
			datasetId: "alpha",
		});
	});

	it("maps two or more selected datasets to the list scope", () => {
		expect(scopeFromSelectedDatasetIds(["alpha", "beta"])).toEqual({
			kind: "list",
			datasetIds: ["alpha", "beta"],
		});
	});

	it("trims, drops blanks, and de-dupes while preserving order", () => {
		expect(
			scopeFromSelectedDatasetIds([" alpha ", "", "beta", "alpha"]),
		).toEqual({ kind: "list", datasetIds: ["alpha", "beta"] });
	});

	it("collapses to one when de-duping leaves a single id", () => {
		expect(scopeFromSelectedDatasetIds(["alpha", "alpha"])).toEqual({
			kind: "one",
			datasetId: "alpha",
		});
	});
});

describe("selectedDatasetIdsOfScope", () => {
	it("round-trips with scopeFromSelectedDatasetIds for each variant", () => {
		const cases: readonly ActiveScope[] = [
			{ kind: "all" },
			{ kind: "one", datasetId: "alpha" },
			{ kind: "list", datasetIds: ["alpha", "beta"] },
		];
		for (const scope of cases) {
			expect(
				scopeFromSelectedDatasetIds([...selectedDatasetIdsOfScope(scope)]),
			).toEqual(scope);
		}
	});

	it("is empty for the all scope", () => {
		expect(selectedDatasetIdsOfScope({ kind: "all" })).toEqual([]);
	});
});

describe("singleDatasetIdOfScope", () => {
	it("returns the id only for the one scope, null for all and list", () => {
		expect(singleDatasetIdOfScope({ kind: "one", datasetId: "alpha" })).toBe(
			"alpha",
		);
		expect(singleDatasetIdOfScope({ kind: "all" })).toBeNull();
		expect(
			singleDatasetIdOfScope({ kind: "list", datasetIds: ["alpha", "beta"] }),
		).toBeNull();
	});
});

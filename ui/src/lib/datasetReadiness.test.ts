import { describe, expect, it } from "vitest";
import {
	datasetStatusForViewing,
	isDatasetSummaryReadyForViewing,
} from "./datasetReadiness";

describe("dataset readiness", () => {
	it("treats a complete indexed dataset as ready", () => {
		const datasetSummary = {
			status: "indexed" as const,
			target_total_episodes: null,
		};

		expect(datasetStatusForViewing(datasetSummary)).toBe("indexed");
		expect(isDatasetSummaryReadyForViewing(datasetSummary)).toBe(true);
	});

	it("treats an indexed partial checkpoint as still indexing", () => {
		const datasetSummary = {
			status: "indexed" as const,
			target_total_episodes: 4_500,
		};

		expect(datasetStatusForViewing(datasetSummary)).toBe("indexing");
		expect(isDatasetSummaryReadyForViewing(datasetSummary)).toBe(false);
	});
});

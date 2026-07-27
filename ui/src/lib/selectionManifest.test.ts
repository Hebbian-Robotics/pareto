import { describe, expect, it } from "vitest";
import {
	buildEpisodeSelectionManifest,
	selectionManifestFilename,
} from "./selectionManifest";

describe("episode selection manifests", () => {
	it("preserves selection order in the generated handoff", () => {
		expect(
			buildEpisodeSelectionManifest("customer-dataset", [3, 7, 2]),
		).toEqual({
			schema: "pareto.episode-selection/v1",
			dataset_id: "customer-dataset",
			episode_indices: [3, 7, 2],
		});
	});

	it("creates a safe descriptive filename", () => {
		expect(selectionManifestFilename(" customer/dataset ")).toBe(
			"pareto-selection-customer-dataset.json",
		);
	});
});

import { describe, expect, it } from "vitest";
import type { EpisodeClusterGroupDto } from "../client/types.gen";
import {
	browseClusterDatasetQueryParameter,
	browseClusterQueryParameter,
	browseClusterSelectionFromRouteParameters,
	clusterGroupMatchesSelection,
} from "./clusterBrowse";

describe("dataset-qualified cluster selection", () => {
	it("keeps colliding dataset-local cluster ids independently addressable", () => {
		const selectedBetaCluster = browseClusterSelectionFromRouteParameters(
			"4",
			"beta",
		);
		const alphaCluster: EpisodeClusterGroupDto = {
			kind: "cluster",
			dataset_id: "alpha",
			cluster_id: 4,
			episode_count: 2,
			representative_episode_index: 7,
		};
		const betaCluster: EpisodeClusterGroupDto = {
			...alphaCluster,
			dataset_id: "beta",
			representative_episode_index: 2,
		};

		expect(selectedBetaCluster).toEqual({
			kind: "cluster",
			clusterId: 4,
			datasetId: "beta",
		});
		if (selectedBetaCluster === null) {
			throw new Error("expected the beta cluster route to parse");
		}
		expect(
			clusterGroupMatchesSelection(alphaCluster, selectedBetaCluster),
		).toBe(false);
		expect(clusterGroupMatchesSelection(betaCluster, selectedBetaCluster)).toBe(
			true,
		);
		expect(browseClusterQueryParameter(selectedBetaCluster)).toBe("4");
		expect(browseClusterDatasetQueryParameter(selectedBetaCluster)).toBe(
			"beta",
		);
	});

	it("retains backward-compatible single-dataset cluster routes", () => {
		expect(
			browseClusterSelectionFromRouteParameters("noise", undefined),
		).toEqual({
			kind: "noise",
			datasetId: null,
		});
	});
});

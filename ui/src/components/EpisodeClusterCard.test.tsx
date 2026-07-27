import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { EpisodeClusterGroupDto } from "../client/types.gen";
import { EpisodeClusterCard } from "./EpisodeClusterCard";

describe("EpisodeClusterCard", () => {
	it("presents a dense cluster as a centroid-sequence destination", () => {
		const clusterGroup: EpisodeClusterGroupDto = {
			kind: "cluster",
			dataset_id: "alpha",
			cluster_id: 4,
			episode_count: 238,
			representative_episode_index: 17,
		};
		const renderedCard = renderToStaticMarkup(
			<EpisodeClusterCard
				clusterGroup={clusterGroup}
				clusterOrder={2}
				datasetChipLabel="alpha"
				previewFrameState={{ kind: "loaded", frames: [] }}
				onOpen={() => undefined}
			/>,
		);

		expect(renderedCard).toContain("Cluster 4");
		expect(renderedCard).toContain("alpha");
		expect(renderedCard).toContain("238 episodes");
		expect(renderedCard).toContain("Open centroid sequence");
		expect(renderedCard).toContain("EP 017");
	});

	it("headlines a task-labeled cluster with its task", () => {
		// Clustering is task-scoped, so a cluster's task is its
		// human-meaningful name; the cluster number moves to the detail line.
		const clusterGroup: EpisodeClusterGroupDto = {
			kind: "cluster",
			dataset_id: "alpha",
			cluster_id: 4,
			episode_count: 238,
			representative_episode_index: 17,
			task: "Untangle cables",
		};
		const renderedCard = renderToStaticMarkup(
			<EpisodeClusterCard
				clusterGroup={clusterGroup}
				clusterOrder={2}
				datasetChipLabel="alpha"
				previewFrameState={{ kind: "loaded", frames: [] }}
				onOpen={() => undefined}
			/>,
		);

		expect(renderedCard).toContain("Untangle cables");
		expect(renderedCard).toContain("Cluster 4 · 238 episodes");
	});

	it("keeps the unclustered group task-less", () => {
		const noiseGroup: EpisodeClusterGroupDto = {
			kind: "noise",
			dataset_id: "alpha",
			episode_count: 12,
			representative_episode_index: 3,
		};
		const renderedCard = renderToStaticMarkup(
			<EpisodeClusterCard
				clusterGroup={noiseGroup}
				clusterOrder={9}
				datasetChipLabel="alpha"
				previewFrameState={{ kind: "loaded", frames: [] }}
				onOpen={() => undefined}
			/>,
		);

		expect(renderedCard).toContain("Unclustered");
		expect(renderedCard).toContain("12 episodes");
	});
});

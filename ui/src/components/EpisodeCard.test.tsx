import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { EpisodeCardRankingFooter } from "./EpisodeCard";
import type {
	BrowseSequenceRanking,
	EpisodeCardPresentation,
} from "./episodeCardModel";

function renderBrowseRankingFooter(ranking: BrowseSequenceRanking): string {
	const presentation: Extract<
		EpisodeCardPresentation,
		{ kind: "browse_sequence" }
	> = {
		kind: "browse_sequence",
		ranking,
		previewFrames: { kind: "loaded", frames: [] },
	};
	return renderToStaticMarkup(
		<EpisodeCardRankingFooter presentation={presentation} />,
	);
}

describe("EpisodeCardRankingFooter", () => {
	it("identifies the HDBSCAN reference and its assigned-centroid distance", () => {
		const renderedFooter = renderBrowseRankingFooter({
			kind: "hdbscan_cluster",
			position: { kind: "reference" },
			clusterId: 4,
			distanceFromClusterCentroid: 0.014,
		});

		expect(renderedFooter).toContain("reference point");
		expect(renderedFooter).toContain("cluster 4 · sequence #01");
		expect(renderedFooter).toContain("0.0140");
	});

	it("labels HDBSCAN noise with its nearest-centroid metric", () => {
		const noiseFooter = renderBrowseRankingFooter({
			kind: "hdbscan_noise",
			position: { kind: "following", sequenceNumber: 12 },
			distanceFromNearestClusterCentroid: 0.12,
		});

		expect(noiseFooter).toContain("nearest-centroid distance");
		expect(noiseFooter).toContain("noise · sequence #12");
	});

	it("shows an explicit unavailable outcome when no complete ranking exists", () => {
		const renderedFooter = renderBrowseRankingFooter({
			kind: "unavailable",
			reason: "not_provided",
		});

		expect(renderedFooter).toContain("exploration order");
		expect(renderedFooter).toContain("unavailable");
	});
});

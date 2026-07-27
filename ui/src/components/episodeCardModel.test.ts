import { describe, expect, it } from "vitest";
import type {
	EpisodeBrowseItemDto,
	FrameHitDto,
	PreviewFrameDto,
} from "../client/types.gen";
import {
	buildBrowseEpisodeCardModel,
	buildEpisodeCardMediaState,
	loadedEpisodeCardPreviewFrames,
	UNAVAILABLE_EPISODE_CARD_PREVIEW_FRAMES,
} from "./episodeCardModel";

const QUERY_EVIDENCE_FRAME: FrameHitDto = {
	frame_id: "evidence-frame",
	episode_index: 7,
	camera: "observation.images.front",
	t_sec: 1.25,
	frame_index: 38,
	score: 0.92,
	thumb_url: "/assets/demo/thumbs/evidence-frame.jpg",
};

const NEUTRAL_PREVIEW_FRAME: PreviewFrameDto = {
	frame_id: "preview-frame",
	camera: "observation.images.front",
	t_sec: 4.5,
	frame_index: 135,
	thumb_url: "/assets/demo/thumbs/preview-frame.jpg",
};

describe("buildEpisodeCardMediaState", () => {
	it("preserves the distinction between scored evidence and neutral previews", () => {
		const queryMedia = buildEpisodeCardMediaState({
			kind: "query_match",
			score: 0.9,
			frames: [QUERY_EVIDENCE_FRAME],
		});
		const previewMedia = buildEpisodeCardMediaState({
			kind: "browse_sequence",
			ranking: { kind: "unavailable", reason: "not_provided" },
			previewFrames: loadedEpisodeCardPreviewFrames([NEUTRAL_PREVIEW_FRAME]),
		});

		expect(queryMedia).toMatchObject({
			kind: "frames",
			frames: [{ kind: "query_evidence", score: 0.92 }],
		});
		expect(previewMedia).toMatchObject({
			kind: "frames",
			frames: [{ kind: "neutral_preview" }],
		});
	});

	it("keeps failed filmstrips distinct from successfully loaded empty ones", () => {
		expect(
			buildEpisodeCardMediaState({
				kind: "browse_sequence",
				ranking: { kind: "unavailable", reason: "not_provided" },
				previewFrames: UNAVAILABLE_EPISODE_CARD_PREVIEW_FRAMES,
			}),
		).toEqual({ kind: "unavailable" });
		expect(
			buildEpisodeCardMediaState({
				kind: "browse_sequence",
				ranking: { kind: "unavailable", reason: "not_provided" },
				previewFrames: loadedEpisodeCardPreviewFrames([]),
			}),
		).toEqual({ kind: "empty" });
	});
});

describe("buildBrowseEpisodeCardModel", () => {
	it("preserves the server-ranked reference and raw centroid distance", () => {
		const referenceEpisode: EpisodeBrowseItemDto = {
			dataset_id: "demo",
			episode_index: 7,
			tasks: ["fold towel"],
			length_frames: 300,
			duration_secs: 10,
			cameras: ["observation.images.front"],
			preview_urls: {},
			curation_flag: null,
			ranking: {
				kind: "hdbscan_cluster",
				sequence_index: 0,
				cluster_id: 4,
				distance_from_cluster_centroid: 0.014,
			},
		};

		const episodeCard = buildBrowseEpisodeCardModel(
			referenceEpisode,
			loadedEpisodeCardPreviewFrames([NEUTRAL_PREVIEW_FRAME]),
		);

		expect(episodeCard.presentation).toEqual({
			kind: "browse_sequence",
			ranking: {
				kind: "hdbscan_cluster",
				position: { kind: "reference" },
				clusterId: 4,
				distanceFromClusterCentroid: 0.014,
			},
			previewFrames: {
				kind: "loaded",
				frames: [NEUTRAL_PREVIEW_FRAME],
			},
		});
	});

	it("keeps a missing sidecar explicit instead of inventing a distance", () => {
		const unrankedEpisode: EpisodeBrowseItemDto = {
			dataset_id: "demo",
			episode_index: 9,
			tasks: [],
			length_frames: 90,
			duration_secs: 3,
			cameras: [],
			preview_urls: {},
			ranking: null,
		};

		const episodeCard = buildBrowseEpisodeCardModel(
			unrankedEpisode,
			loadedEpisodeCardPreviewFrames([]),
		);

		expect(episodeCard.presentation).toMatchObject({
			kind: "browse_sequence",
			ranking: { kind: "unavailable", reason: "not_provided" },
		});
	});

	it("rejects invalid ranking metrics at the API boundary", () => {
		const invalidEpisode: EpisodeBrowseItemDto = {
			dataset_id: "demo",
			episode_index: 10,
			tasks: [],
			length_frames: 90,
			duration_secs: 3,
			cameras: [],
			preview_urls: {},
			ranking: {
				kind: "hdbscan_cluster",
				sequence_index: 0,
				cluster_id: 3,
				distance_from_cluster_centroid: -0.25,
			},
		};

		const episodeCard = buildBrowseEpisodeCardModel(
			invalidEpisode,
			loadedEpisodeCardPreviewFrames([]),
		);

		expect(episodeCard.presentation.ranking).toEqual({
			kind: "unavailable",
			reason: "invalid",
		});
	});
});

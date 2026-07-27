import type {
	EpisodeBrowseItemDto,
	EpisodeBrowseRankingDto,
	EpisodeCurationFlagDto,
	EpisodeHitDto,
	EpisodeNeighborDto,
	FrameHitDto,
	PreviewFrameDto,
} from "../client/types.gen";

export type EpisodeCardPreviewFrameState =
	| { kind: "loading" }
	| { kind: "unavailable" }
	| { kind: "loaded"; frames: readonly PreviewFrameDto[] };

export const LOADING_EPISODE_CARD_PREVIEW_FRAMES: EpisodeCardPreviewFrameState =
	{
		kind: "loading",
	};

export const UNAVAILABLE_EPISODE_CARD_PREVIEW_FRAMES: EpisodeCardPreviewFrameState =
	{
		kind: "unavailable",
	};

export function loadedEpisodeCardPreviewFrames(
	frames: readonly PreviewFrameDto[],
): EpisodeCardPreviewFrameState {
	return { kind: "loaded", frames };
}

type BrowseSequencePosition =
	| { kind: "reference" }
	| { kind: "following"; sequenceNumber: number };

export type BrowseSequenceRanking =
	| { kind: "unavailable"; reason: "not_provided" | "invalid" }
	| {
			kind: "hdbscan_cluster";
			position: BrowseSequencePosition;
			clusterId: number;
			distanceFromClusterCentroid: number;
	  }
	| {
			kind: "hdbscan_noise";
			position: Extract<BrowseSequencePosition, { kind: "following" }>;
			distanceFromNearestClusterCentroid: number;
	  };

export type BrowseSequenceRankingAlgorithm = "hdbscan";

function parseBrowseSequencePosition(
	sequenceIndex: number,
): BrowseSequencePosition | null {
	if (!Number.isSafeInteger(sequenceIndex) || sequenceIndex < 0) {
		return null;
	}
	return sequenceIndex === 0
		? { kind: "reference" }
		: { kind: "following", sequenceNumber: sequenceIndex + 1 };
}

function isCosineDistance(rawDistance: number): boolean {
	return Number.isFinite(rawDistance) && rawDistance >= 0 && rawDistance <= 2;
}

function invalidBrowseSequenceRanking(
	rawRanking: EpisodeBrowseRankingDto,
): BrowseSequenceRanking {
	console.warn("Invalid browse-sequence ranking received from the API", {
		rawRanking,
	});
	return { kind: "unavailable", reason: "invalid" };
}

function parseBrowseSequenceRanking(
	rawRanking: EpisodeBrowseRankingDto | null | undefined,
): BrowseSequenceRanking {
	if (rawRanking == null) {
		return { kind: "unavailable", reason: "not_provided" };
	}
	const position = parseBrowseSequencePosition(rawRanking.sequence_index);
	if (position === null) {
		return invalidBrowseSequenceRanking(rawRanking);
	}

	switch (rawRanking.kind) {
		case "hdbscan_cluster":
			return Number.isSafeInteger(rawRanking.cluster_id) &&
				rawRanking.cluster_id >= 0 &&
				isCosineDistance(rawRanking.distance_from_cluster_centroid)
				? {
						kind: "hdbscan_cluster",
						position,
						clusterId: rawRanking.cluster_id,
						distanceFromClusterCentroid:
							rawRanking.distance_from_cluster_centroid,
					}
				: invalidBrowseSequenceRanking(rawRanking);
		case "hdbscan_noise":
			return position.kind === "following" &&
				isCosineDistance(rawRanking.distance_from_nearest_cluster_centroid)
				? {
						kind: "hdbscan_noise",
						position,
						distanceFromNearestClusterCentroid:
							rawRanking.distance_from_nearest_cluster_centroid,
					}
				: invalidBrowseSequenceRanking(rawRanking);
	}
}

export function browseSequenceNumber(
	ranking: BrowseSequenceRanking,
): number | null {
	switch (ranking.kind) {
		case "unavailable":
			return null;
		case "hdbscan_cluster":
		case "hdbscan_noise":
			return ranking.position.kind === "reference"
				? 1
				: ranking.position.sequenceNumber;
	}
}

export function isBrowseSequenceReference(
	ranking: BrowseSequenceRanking,
): boolean {
	switch (ranking.kind) {
		case "unavailable":
			return false;
		case "hdbscan_cluster":
		case "hdbscan_noise":
			return ranking.position.kind === "reference";
	}
}

export function browseSequenceRankingAlgorithm(
	ranking: BrowseSequenceRanking,
): BrowseSequenceRankingAlgorithm | null {
	switch (ranking.kind) {
		case "unavailable":
			return null;
		case "hdbscan_cluster":
		case "hdbscan_noise":
			return "hdbscan";
	}
}

export type EpisodeCardPresentation =
	| { kind: "query_match"; score: number; frames: readonly FrameHitDto[] }
	| {
			kind: "episode_similarity";
			score: number;
			previewFrames: EpisodeCardPreviewFrameState;
	  }
	| {
			kind: "browse_sequence";
			ranking: BrowseSequenceRanking;
			previewFrames: EpisodeCardPreviewFrameState;
	  };

export type EpisodeCardRenderFrame =
	| {
			kind: "query_evidence";
			frameId: string;
			camera: string;
			timestampSecs: number;
			thumbnailUrl: string;
			score: number;
	  }
	| {
			kind: "neutral_preview";
			frameId: string;
			camera: string;
			timestampSecs: number;
			thumbnailUrl: string;
	  };

export type EpisodeCardMediaState =
	| {
			kind: "frames";
			frames: readonly [EpisodeCardRenderFrame, ...EpisodeCardRenderFrame[]];
	  }
	| { kind: "loading" }
	| { kind: "unavailable" }
	| { kind: "empty" };

export function buildEpisodeCardMediaState(
	presentation: EpisodeCardPresentation,
): EpisodeCardMediaState {
	switch (presentation.kind) {
		case "query_match": {
			const [firstFrame, ...remainingFrames] = presentation.frames;
			if (firstFrame === undefined) {
				return { kind: "empty" };
			}
			return {
				kind: "frames",
				frames: [
					{
						kind: "query_evidence",
						frameId: firstFrame.frame_id,
						camera: firstFrame.camera,
						timestampSecs: firstFrame.t_sec,
						thumbnailUrl: firstFrame.thumb_url,
						score: firstFrame.score,
					},
					...remainingFrames.map((frame) => ({
						kind: "query_evidence" as const,
						frameId: frame.frame_id,
						camera: frame.camera,
						timestampSecs: frame.t_sec,
						thumbnailUrl: frame.thumb_url,
						score: frame.score,
					})),
				],
			};
		}
		case "episode_similarity":
		case "browse_sequence": {
			switch (presentation.previewFrames.kind) {
				case "loading":
					return { kind: "loading" };
				case "unavailable":
					return { kind: "unavailable" };
				case "loaded": {
					const [firstFrame, ...remainingFrames] =
						presentation.previewFrames.frames;
					if (firstFrame === undefined) {
						return { kind: "empty" };
					}
					return {
						kind: "frames",
						frames: [
							{
								kind: "neutral_preview",
								frameId: firstFrame.frame_id,
								camera: firstFrame.camera,
								timestampSecs: firstFrame.t_sec,
								thumbnailUrl: firstFrame.thumb_url,
							},
							...remainingFrames.map((frame) => ({
								kind: "neutral_preview" as const,
								frameId: frame.frame_id,
								camera: frame.camera,
								timestampSecs: frame.t_sec,
								thumbnailUrl: frame.thumb_url,
							})),
						],
					};
				}
			}
		}
	}
}

export type EpisodeCardModel = {
	datasetId: string;
	episodeIndex: number;
	tasks: readonly string[];
	lengthFrames: number;
	durationSecs: number;
	cameras: readonly string[];
	previewUrlsByCamera: Readonly<Record<string, string>>;
	curationFlag: EpisodeCurationFlagDto | null;
	presentation: EpisodeCardPresentation;
};

export type BrowseEpisodeCardModel = Omit<EpisodeCardModel, "presentation"> & {
	presentation: Extract<EpisodeCardPresentation, { kind: "browse_sequence" }>;
};

export function buildSearchEpisodeCardModel(
	episodeHit: EpisodeHitDto,
): EpisodeCardModel {
	return {
		datasetId: episodeHit.dataset,
		episodeIndex: episodeHit.episode_index,
		tasks: episodeHit.tasks,
		lengthFrames: episodeHit.length_frames,
		durationSecs: episodeHit.duration_secs,
		cameras: episodeHit.cameras,
		previewUrlsByCamera: episodeHit.preview_urls,
		curationFlag: episodeHit.curation_flag ?? null,
		presentation: {
			kind: "query_match",
			score: episodeHit.score,
			frames: episodeHit.frames,
		},
	};
}

export function buildBrowseEpisodeCardModel(
	episode: EpisodeBrowseItemDto,
	previewFrameState: EpisodeCardPreviewFrameState,
): BrowseEpisodeCardModel {
	return {
		datasetId: episode.dataset_id,
		episodeIndex: episode.episode_index,
		tasks: episode.tasks,
		lengthFrames: episode.length_frames,
		durationSecs: episode.duration_secs,
		cameras: episode.cameras,
		previewUrlsByCamera: episode.preview_urls,
		curationFlag: episode.curation_flag ?? null,
		presentation: {
			kind: "browse_sequence",
			ranking: parseBrowseSequenceRanking(episode.ranking),
			previewFrames: previewFrameState,
		},
	};
}

export function buildSimilarEpisodeCardModel(
	targetDatasetId: string,
	neighbor: EpisodeNeighborDto,
): EpisodeCardModel {
	return {
		datasetId: targetDatasetId,
		episodeIndex: neighbor.episode_index,
		tasks: neighbor.tasks,
		lengthFrames: neighbor.length_frames,
		durationSecs: neighbor.duration_secs,
		cameras: neighbor.cameras,
		previewUrlsByCamera: neighbor.preview_urls,
		curationFlag: neighbor.curation_flag ?? null,
		presentation: {
			kind: "episode_similarity",
			score: neighbor.score,
			previewFrames: loadedEpisodeCardPreviewFrames(
				neighbor.representative_preview_frames,
			),
		},
	};
}

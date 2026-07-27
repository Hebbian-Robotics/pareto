import type { EpisodeSelectionManifestDto } from "../client/types.gen";

const EPISODE_SELECTION_MANIFEST_SCHEMA =
	"pareto.episode-selection/v1" as const;

export function buildEpisodeSelectionManifest(
	datasetId: string,
	episodeIndices: readonly number[],
): EpisodeSelectionManifestDto {
	return {
		schema: EPISODE_SELECTION_MANIFEST_SCHEMA,
		dataset_id: datasetId,
		episode_indices: [...episodeIndices],
	};
}

export function selectionManifestFilename(datasetId: string): string {
	const filenameDatasetId =
		datasetId
			.trim()
			.replaceAll(/[^a-zA-Z0-9._-]+/g, "-")
			.replaceAll(/^-+|-+$/g, "") || "dataset";
	return `pareto-selection-${filenameDatasetId}.json`;
}

export function downloadEpisodeSelectionManifest(
	datasetId: string,
	episodeIndices: readonly number[],
): void {
	const manifest = buildEpisodeSelectionManifest(datasetId, episodeIndices);
	const manifestBlob = new Blob([`${JSON.stringify(manifest, null, 2)}\n`], {
		type: "application/json",
	});
	const manifestUrl = URL.createObjectURL(manifestBlob);
	const downloadAnchor = document.createElement("a");
	downloadAnchor.href = manifestUrl;
	downloadAnchor.download = selectionManifestFilename(datasetId);
	downloadAnchor.click();
	URL.revokeObjectURL(manifestUrl);
}

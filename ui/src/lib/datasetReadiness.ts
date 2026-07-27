import type { DatasetStatus, DatasetSummary } from "../client/types.gen";

export type DatasetReadinessSummary = Pick<
	DatasetSummary,
	"status" | "target_total_episodes"
>;

/**
 * User-facing status derived from both the registry status and index metadata.
 * A checkpoint manifest can outlive its worker and therefore report `indexed`;
 * its target count still proves that the published index is incomplete.
 */
export function datasetStatusForViewing(
	datasetSummary: DatasetReadinessSummary,
): DatasetStatus {
	if (
		datasetSummary.status === "indexed" &&
		datasetSummary.target_total_episodes != null
	) {
		return "indexing";
	}
	return datasetSummary.status;
}

/** Whether a dataset has a complete index and can serve user-facing results. */
export function isDatasetSummaryReadyForViewing(
	datasetSummary: DatasetReadinessSummary,
): boolean {
	return datasetStatusForViewing(datasetSummary) === "indexed";
}

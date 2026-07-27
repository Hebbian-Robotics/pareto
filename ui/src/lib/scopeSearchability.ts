import type { DatasetSummary } from "../client/types.gen";
import {
	type ActiveScope,
	selectedDatasetIdsOfScope,
} from "../state/activeScopeContext";
import { isDatasetSummaryReadyForViewing } from "./datasetReadiness";

export { isDatasetSummaryReadyForViewing as isDatasetSummarySearchable } from "./datasetReadiness";

/**
 * Whether a search can run for a scope without a certain server rejection.
 * Only a complete index is searchable. An explicit `one`/`list` scope NAMES
 * datasets, and the server rejects the whole request when any named dataset is
 * not ready, so EVERY named dataset must be indexed. Pure so the gate is
 * unit-testable.
 */
export function isScopeSearchable(
	scope: ActiveScope,
	datasetSummaries: readonly DatasetSummary[],
): boolean {
	const isDatasetIdSearchable = (datasetId: string): boolean =>
		datasetSummaries.some(
			(dataset) =>
				dataset.id === datasetId && isDatasetSummaryReadyForViewing(dataset),
		);
	if (scope.kind === "all") {
		return datasetSummaries.some(isDatasetSummaryReadyForViewing);
	}
	const selectedDatasetIds = selectedDatasetIdsOfScope(scope);
	return (
		selectedDatasetIds.length > 0 &&
		selectedDatasetIds.every(isDatasetIdSearchable)
	);
}

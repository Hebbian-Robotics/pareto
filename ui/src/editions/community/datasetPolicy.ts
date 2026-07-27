import type { DatasetSummary } from "../../client/types.gen";

/** A self-hosted deployment exposes every dataset registered by its operator. */
export function selectVisibleDatasetSummaries(
	datasetSummaries: readonly DatasetSummary[],
): DatasetSummary[] {
	return [...datasetSummaries];
}

/** Let the server resolve its unrestricted all-datasets scope. */
export function selectableAllScopeDatasetIds(
	_datasetSummaries: readonly Pick<DatasetSummary, "id" | "status">[],
): readonly string[] | null {
	return null;
}

/** Browse also uses the server's unrestricted all scope — nothing to pin. */
export const browseAllScopePinnedDatasetIds: readonly string[] | null = null;

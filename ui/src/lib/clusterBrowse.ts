import type { EpisodeClusterGroupDto } from "../client/types.gen";

const MAXIMUM_U32_VALUE = 4_294_967_295;

export type BrowseClusterSelection =
	| { kind: "cluster"; clusterId: number; datasetId: string | null }
	| { kind: "noise"; datasetId: string | null };

/** Canonicalize the cluster URL parameter at the router boundary. */
export function validatedBrowseClusterRouteParameter(
	rawRouteParameter: unknown,
): string | undefined {
	if (rawRouteParameter === "noise") {
		return "noise";
	}
	const parsedClusterId =
		typeof rawRouteParameter === "number"
			? rawRouteParameter
			: typeof rawRouteParameter === "string" && rawRouteParameter.trim() !== ""
				? Number(rawRouteParameter)
				: Number.NaN;
	return Number.isInteger(parsedClusterId) &&
		parsedClusterId >= 0 &&
		parsedClusterId <= MAXIMUM_U32_VALUE
		? String(parsedClusterId)
		: undefined;
}

export function browseClusterSelectionFromRouteParameters(
	routeParameter: string | undefined,
	datasetIdRouteParameter: string | undefined,
): BrowseClusterSelection | null {
	const canonicalRouteParameter =
		validatedBrowseClusterRouteParameter(routeParameter);
	if (canonicalRouteParameter === undefined) {
		return null;
	}
	return canonicalRouteParameter === "noise"
		? { kind: "noise", datasetId: datasetIdRouteParameter ?? null }
		: {
				kind: "cluster",
				clusterId: Number(canonicalRouteParameter),
				datasetId: datasetIdRouteParameter ?? null,
			};
}

export function browseClusterRouteParameterForGroup(
	clusterGroup: EpisodeClusterGroupDto,
): string {
	return clusterGroup.kind === "noise"
		? "noise"
		: String(clusterGroup.cluster_id);
}

export function browseClusterQueryParameter(
	clusterSelection: BrowseClusterSelection | null,
): string | undefined {
	if (clusterSelection === null) {
		return undefined;
	}
	return clusterSelection.kind === "noise"
		? "noise"
		: String(clusterSelection.clusterId);
}

export function browseClusterDatasetQueryParameter(
	clusterSelection: BrowseClusterSelection | null,
): string | undefined {
	return clusterSelection?.datasetId ?? undefined;
}

export function clusterGroupMatchesSelection(
	clusterGroup: EpisodeClusterGroupDto,
	clusterSelection: BrowseClusterSelection,
): boolean {
	if (
		clusterSelection.datasetId !== null &&
		clusterGroup.dataset_id !== clusterSelection.datasetId
	) {
		return false;
	}
	return clusterGroup.kind === "noise"
		? clusterSelection.kind === "noise"
		: clusterSelection.kind === "cluster" &&
				clusterGroup.cluster_id === clusterSelection.clusterId;
}

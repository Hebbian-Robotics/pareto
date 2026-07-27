import {
	createContext,
	type ReactNode,
	useCallback,
	useContext,
	useMemo,
	useState,
} from "react";
import {
	readStringFromLocalStorage,
	writeStringToLocalStorage,
} from "./persistentStorage";

// Kept from the pre-scope single-dataset era so an existing user's persisted
// dataset id migrates seamlessly into the "one" scope.
const ACTIVE_SCOPE_STORAGE_KEY = "pareto.activeDatasetId";

/**
 * Wildcard sentinel persisted for the all-datasets scope. Dataset ids are
 * registry slugs, so `*` can never collide with a real id.
 */
const ALL_DATASETS_SENTINEL = "*";

/**
 * Which datasets the search covers, keyed by how many datasets are selected:
 * `all` sends no dataset param (the server defaults to every compatible
 * dataset); `one` pins a single dataset id (`dataset=<id>`); `list` names an
 * explicit subset (`datasets=a,b`, ranked together). The `one` variant is kept
 * distinct from a one-element `list` so single-dataset features (selection,
 * export, per-dataset consistency) stay available for exactly one dataset.
 */
export type ActiveScope =
	| { kind: "all" }
	| { kind: "one"; datasetId: string }
	| { kind: "list"; datasetIds: readonly string[] };

/** Separator for the persisted multi-select id list; ids are `,`-free slugs. */
const DATASET_ID_LIST_SEPARATOR = ",";

/**
 * Canonical scope for a chosen SET of dataset ids: none selected covers every
 * compatible dataset (`all`), exactly one pins that dataset (`one`), and two or
 * more rank across just those datasets (`list`). Trims, drops blanks, and
 * de-dupes while preserving order. This is the single source of truth for the
 * count -> variant mapping used by both the picker and the storage boundary.
 */
export function scopeFromSelectedDatasetIds(
	selectedDatasetIds: readonly string[],
): ActiveScope {
	const uniqueDatasetIds: string[] = [];
	const seenDatasetIds = new Set<string>();
	for (const rawDatasetId of selectedDatasetIds) {
		const datasetId = rawDatasetId.trim();
		if (datasetId === "" || seenDatasetIds.has(datasetId)) {
			continue;
		}
		seenDatasetIds.add(datasetId);
		uniqueDatasetIds.push(datasetId);
	}
	const [firstDatasetId, ...remainingDatasetIds] = uniqueDatasetIds;
	if (firstDatasetId === undefined) {
		return { kind: "all" };
	}
	if (remainingDatasetIds.length === 0) {
		return { kind: "one", datasetId: firstDatasetId };
	}
	return { kind: "list", datasetIds: uniqueDatasetIds };
}

/** The dataset ids currently selected for a scope; empty for the all scope. */
export function selectedDatasetIdsOfScope(
	scope: ActiveScope,
): readonly string[] {
	switch (scope.kind) {
		case "all":
			return [];
		case "one":
			return [scope.datasetId];
		case "list":
			return scope.datasetIds;
	}
}

/**
 * Parse the persisted string into a scope at the storage boundary. Absent, an
 * empty string, or the wildcard sentinel all mean the all-datasets scope; any
 * other value is a `,`-separated id list funneled through the canonical
 * count -> variant mapping (a lone legacy id migrates to the `one` scope).
 */
function readActiveScopeFromStorage(): ActiveScope {
	const persistedValue = readStringFromLocalStorage(ACTIVE_SCOPE_STORAGE_KEY);
	if (
		persistedValue === null ||
		persistedValue === "" ||
		persistedValue === ALL_DATASETS_SENTINEL
	) {
		return { kind: "all" };
	}
	return scopeFromSelectedDatasetIds(
		persistedValue.split(DATASET_ID_LIST_SEPARATOR),
	);
}

function writeActiveScopeToStorage(scope: ActiveScope): void {
	switch (scope.kind) {
		case "all":
			writeStringToLocalStorage(
				ACTIVE_SCOPE_STORAGE_KEY,
				ALL_DATASETS_SENTINEL,
			);
			return;
		case "one":
			writeStringToLocalStorage(ACTIVE_SCOPE_STORAGE_KEY, scope.datasetId);
			return;
		case "list":
			writeStringToLocalStorage(
				ACTIVE_SCOPE_STORAGE_KEY,
				scope.datasetIds.join(DATASET_ID_LIST_SEPARATOR),
			);
			return;
	}
}

type ActiveScopeContextValue = {
	activeScope: ActiveScope;
	setActiveScope: (scope: ActiveScope) => void;
};

const ActiveScopeContext = createContext<ActiveScopeContextValue | null>(null);

export function ActiveScopeProvider({
	children,
	activeScope: controlledActiveScope,
	onActiveScopeChange,
}: {
	children: ReactNode;
	/** When provided, the URL-backed router owns the scope state. */
	activeScope?: ActiveScope;
	onActiveScopeChange?: (scope: ActiveScope) => void;
}) {
	const [uncontrolledActiveScope, setUncontrolledActiveScope] =
		useState<ActiveScope>(readActiveScopeFromStorage);
	const activeScope = controlledActiveScope ?? uncontrolledActiveScope;

	const setActiveScope = useCallback(
		(scope: ActiveScope) => {
			if (controlledActiveScope !== undefined) {
				onActiveScopeChange?.(scope);
				return;
			}
			setUncontrolledActiveScope(scope);
			writeActiveScopeToStorage(scope);
		},
		[controlledActiveScope, onActiveScopeChange],
	);

	const contextValue = useMemo(
		() => ({ activeScope, setActiveScope }),
		[activeScope, setActiveScope],
	);

	return (
		<ActiveScopeContext.Provider value={contextValue}>
			{children}
		</ActiveScopeContext.Provider>
	);
}

export function useActiveScope(): ActiveScopeContextValue {
	const contextValue = useContext(ActiveScopeContext);
	if (contextValue === null) {
		throw new Error("useActiveScope requires an ActiveScopeProvider");
	}
	return contextValue;
}

/**
 * The single dataset id when scoped to exactly one dataset, else `null` (the
 * all and multi-dataset list scopes have no single owner).
 */
export function singleDatasetIdOfScope(scope: ActiveScope): string | null {
	switch (scope.kind) {
		case "all":
			return null;
		case "one":
			return scope.datasetId;
		case "list":
			return null;
	}
}

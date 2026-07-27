import {
	createContext,
	type ReactNode,
	useCallback,
	useContext,
	useEffect,
	useMemo,
	useState,
} from "react";
import {
	readNumberArrayFromLocalStorage,
	writeNumberArrayToLocalStorage,
} from "./persistentStorage";

function selectionStorageKeyForDataset(datasetId: string): string {
	return `pareto.selection.${datasetId}`;
}

type EpisodeSelectionContextValue = {
	/** Episode indices in curation (insertion) order — export preserves it. */
	selectedEpisodeIndices: readonly number[];
	isEpisodeSelected: (episodeIndex: number) => boolean;
	toggleEpisodeSelection: (episodeIndex: number) => void;
	removeEpisodeFromSelection: (episodeIndex: number) => void;
	clearSelection: () => void;
};

const EpisodeSelectionContext =
	createContext<EpisodeSelectionContextValue | null>(null);

/**
 * Per-dataset episode selection with localStorage persistence. Mount with a
 * `key` of the dataset id so switching datasets swaps selections cleanly.
 */
export function EpisodeSelectionProvider({
	datasetId,
	children,
}: {
	datasetId: string | null;
	children: ReactNode;
}) {
	const [selectedEpisodeIndices, setSelectedEpisodeIndices] = useState<
		readonly number[]
	>(() =>
		datasetId === null
			? []
			: (readNumberArrayFromLocalStorage(
					selectionStorageKeyForDataset(datasetId),
				) ?? []),
	);

	useEffect(() => {
		if (datasetId !== null) {
			writeNumberArrayToLocalStorage(
				selectionStorageKeyForDataset(datasetId),
				selectedEpisodeIndices,
			);
		}
	}, [datasetId, selectedEpisodeIndices]);

	const isEpisodeSelected = useCallback(
		(episodeIndex: number) => selectedEpisodeIndices.includes(episodeIndex),
		[selectedEpisodeIndices],
	);

	const toggleEpisodeSelection = useCallback((episodeIndex: number) => {
		setSelectedEpisodeIndices((currentIndices) =>
			currentIndices.includes(episodeIndex)
				? currentIndices.filter((index) => index !== episodeIndex)
				: [...currentIndices, episodeIndex],
		);
	}, []);

	const removeEpisodeFromSelection = useCallback((episodeIndex: number) => {
		setSelectedEpisodeIndices((currentIndices) =>
			currentIndices.filter((index) => index !== episodeIndex),
		);
	}, []);

	const clearSelection = useCallback(() => {
		setSelectedEpisodeIndices([]);
	}, []);

	const contextValue = useMemo(
		() => ({
			selectedEpisodeIndices,
			isEpisodeSelected,
			toggleEpisodeSelection,
			removeEpisodeFromSelection,
			clearSelection,
		}),
		[
			selectedEpisodeIndices,
			isEpisodeSelected,
			toggleEpisodeSelection,
			removeEpisodeFromSelection,
			clearSelection,
		],
	);

	return (
		<EpisodeSelectionContext.Provider value={contextValue}>
			{children}
		</EpisodeSelectionContext.Provider>
	);
}

export function useEpisodeSelection(): EpisodeSelectionContextValue {
	const contextValue = useContext(EpisodeSelectionContext);
	if (contextValue === null) {
		throw new Error("useEpisodeSelection requires an EpisodeSelectionProvider");
	}
	return contextValue;
}

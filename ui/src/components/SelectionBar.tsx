import { Cross2Icon, DownloadIcon } from "@radix-ui/react-icons";
import { formatEpisodeLabel } from "../lib/formatters";
import { downloadEpisodeSelectionManifest } from "../lib/selectionManifest";
import { useEpisodeSelection } from "../state/episodeSelectionContext";

const SELECTION_CHIPS_SHOWN = 10;

/**
 * Persistent curation tray. The browser hands the ordered selection to an
 * operator as a typed manifest; dataset materialization remains CLI-only.
 */
export function SelectionBar({ datasetId }: { datasetId: string }) {
	const { selectedEpisodeIndices, removeEpisodeFromSelection, clearSelection } =
		useEpisodeSelection();

	if (selectedEpisodeIndices.length === 0) {
		return null;
	}

	const chipIndices = selectedEpisodeIndices.slice(0, SELECTION_CHIPS_SHOWN);
	const overflowCount = selectedEpisodeIndices.length - chipIndices.length;

	return (
		<div className="fixed inset-x-0 bottom-16 z-40 border-t border-mark-500/30 bg-ink-900/95 backdrop-blur md:bottom-0 md:left-[var(--app-navigation-width)]">
			<div className="mx-auto flex max-w-[1400px] flex-wrap items-center gap-3 px-4 py-2.5">
				<span className="microlabel text-mark-400 tabular-nums">
					{selectedEpisodeIndices.length} episode
					{selectedEpisodeIndices.length === 1 ? "" : "s"} selected
				</span>
				<span className="flex min-w-0 flex-1 flex-wrap items-center gap-1.5">
					{chipIndices.map((episodeIndex) => (
						<button
							key={episodeIndex}
							type="button"
							onClick={() => removeEpisodeFromSelection(episodeIndex)}
							title={`Remove episode ${episodeIndex} from selection`}
							className="group flex items-center gap-1.5 rounded border border-mark-500/40 bg-mark-500/10 px-2 py-0.5 font-mono text-[11px] text-mark-300 transition-colors hover:border-mark-500 hover:bg-mark-500/20"
						>
							{formatEpisodeLabel(episodeIndex)}
							<span
								aria-hidden="true"
								className="text-mark-500/70 group-hover:text-mark-300"
							>
								<Cross2Icon aria-hidden="true" />
							</span>
						</button>
					))}
					{overflowCount > 0 ? (
						<span className="font-mono text-[11px] text-ink-400">
							+{overflowCount} more
						</span>
					) : null}
				</span>
				<button
					type="button"
					onClick={clearSelection}
					className="rounded-md border border-ink-600 px-2.5 py-1 font-mono text-[11px] text-ink-300 transition-colors hover:bg-ink-800"
				>
					Clear
				</button>
				<button
					type="button"
					onClick={() =>
						downloadEpisodeSelectionManifest(datasetId, selectedEpisodeIndices)
					}
					className="inline-flex items-center gap-1.5 rounded-md bg-mark-500 px-3 py-1.5 font-mono text-xs font-semibold text-ink-950 transition-colors hover:bg-mark-400"
				>
					<DownloadIcon aria-hidden="true" />
					Download selection manifest
				</button>
			</div>
		</div>
	);
}

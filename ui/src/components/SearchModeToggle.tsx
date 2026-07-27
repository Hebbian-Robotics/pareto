import type { SearchMode } from "../state/viewState";

/** One segment of the mode toggle; the array below stays exhaustive by type. */
type SearchModeSegment = {
	mode: SearchMode;
	label: string;
	title: string;
};

const SEARCH_MODE_SEGMENTS: readonly SearchModeSegment[] = [
	{
		mode: "episodes",
		label: "episodes",
		title: "Rank episodes within the current scope",
	},
	{
		mode: "datasets",
		label: "datasets",
		title: "Rank datasets by how well their episodes match the query",
	},
];

/**
 * Segmented control choosing what the shared query box ranks. The same query
 * drives both modes; switching only changes which entity comes back ranked.
 */
export function SearchModeToggle({
	mode,
	onModeChange,
}: {
	mode: SearchMode;
	onModeChange: (mode: SearchMode) => void;
}) {
	return (
		<div className="flex items-center gap-2">
			<span className="microlabel text-ink-500">rank</span>
			<fieldset
				aria-label="Search mode"
				className="inline-flex items-center gap-0.5 rounded-md border border-ink-700 bg-ink-900 p-0.5"
			>
				{SEARCH_MODE_SEGMENTS.map((segment) => {
					const isActiveMode = segment.mode === mode;
					return (
						<button
							key={segment.mode}
							type="button"
							onClick={() => onModeChange(segment.mode)}
							aria-pressed={isActiveMode}
							title={segment.title}
							className={`microlabel rounded px-2.5 py-1 transition-colors ${
								isActiveMode
									? "bg-ink-700 text-ink-100"
									: "text-ink-400 hover:text-ink-200"
							}`}
						>
							{segment.label}
						</button>
					);
				})}
			</fieldset>
		</div>
	);
}

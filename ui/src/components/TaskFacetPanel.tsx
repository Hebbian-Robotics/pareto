import {
	ChevronDownIcon,
	Cross2Icon,
	MagnifyingGlassIcon,
} from "@radix-ui/react-icons";
import { useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { taskFacetsQueryOptions } from "../api/queries";
import type { DatasetSummary } from "../client/types.gen";
import { formatCount } from "../lib/formatters";
import type { ActiveScope } from "../state/activeScopeContext";

/**
 * Dataset-scope task filter: exact task chips with episode counts. Selecting
 * one task is URL-backed by the app shell, so the same population follows the
 * user through browse, search, consistency, and the episode viewer.
 */
export function TaskFacetPanel({
	activeScope,
	datasetSummaries,
	selectedTask,
	onSelectedTaskChange,
}: {
	activeScope: ActiveScope;
	datasetSummaries: readonly DatasetSummary[];
	selectedTask: string | null;
	onSelectedTaskChange: (task: string | null) => void;
}) {
	const panelContentId = useId();
	const panelHeadingId = useId();
	const [isExpanded, setIsExpanded] = useState(true);
	const taskFacetsQuery = useQuery(
		taskFacetsQueryOptions(activeScope, datasetSummaries),
	);
	const taskFacets = taskFacetsQuery.data?.tasks ?? [];
	const [taskSearchText, setTaskSearchText] = useState("");
	const normalizedTaskSearchText = taskSearchText.trim().toLocaleLowerCase();
	const visibleTaskFacets =
		normalizedTaskSearchText === ""
			? taskFacets
			: taskFacets.filter((taskFacet) =>
					taskFacet.task.toLocaleLowerCase().includes(normalizedTaskSearchText),
				);
	if (
		taskFacetsQuery.isSuccess &&
		taskFacets.length === 0 &&
		selectedTask === null
	) {
		return null;
	}

	return (
		<section
			aria-labelledby={panelHeadingId}
			className="mb-5 flex flex-col gap-2 rounded-lg border border-ink-700 bg-ink-900/70 p-3"
		>
			<div className="flex flex-wrap items-center gap-2">
				<button
					type="button"
					onClick={() => setIsExpanded((wasExpanded) => !wasExpanded)}
					aria-expanded={isExpanded}
					aria-controls={panelContentId}
					className="group flex min-w-0 shrink-0 flex-wrap items-baseline gap-x-3 gap-y-1 rounded text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-mark-400/70"
				>
					<span id={panelHeadingId} className="microlabel text-ink-300">
						task filter
					</span>
					<span className="font-mono text-[10px] text-ink-500 tabular-nums">
						{taskFacetsQuery.isFetching
							? "loading tasks…"
							: `${formatCount(taskFacets.length)} tasks · ${formatCount(taskFacetsQuery.data?.total_episodes ?? 0)} total`}
					</span>
					<ChevronDownIcon
						aria-hidden="true"
						className={`shrink-0 text-ink-500 transition-transform group-hover:text-ink-200 ${isExpanded ? "rotate-180" : ""}`}
					/>
				</button>
				<div
					className={`ml-auto flex min-w-0 items-center gap-2 ${
						isExpanded ? "w-full sm:w-auto" : "w-auto"
					}`}
				>
					{selectedTask === null ? null : (
						<button
							type="button"
							onClick={() => onSelectedTaskChange(null)}
							className="shrink-0 rounded border border-mark-500/40 px-2 py-0.5 font-mono text-[10px] text-mark-300 transition-colors hover:bg-mark-500/10"
						>
							show all tasks
						</button>
					)}
					{isExpanded && !taskFacetsQuery.isError ? (
						<div className="relative min-w-0 flex-1 sm:w-60 sm:flex-none">
							<MagnifyingGlassIcon
								aria-hidden="true"
								className="pointer-events-none absolute top-1/2 left-2.5 -translate-y-1/2 text-ink-500"
							/>
							<input
								type="search"
								value={taskSearchText}
								onChange={(event) =>
									setTaskSearchText(event.currentTarget.value)
								}
								aria-label="Search task filters"
								placeholder="Search tasks"
								className="h-7 w-full rounded border border-ink-700 bg-ink-950 pr-8 pl-8 font-mono text-[10px] text-ink-200 outline-none placeholder:text-ink-500 focus:border-mark-500"
							/>
							{taskSearchText === "" ? null : (
								<button
									type="button"
									onClick={() => setTaskSearchText("")}
									aria-label="Clear task search"
									className="absolute top-1/2 right-1.5 flex size-5 -translate-y-1/2 items-center justify-center rounded text-ink-500 transition-colors hover:bg-ink-800 hover:text-ink-200"
								>
									<Cross2Icon aria-hidden="true" />
								</button>
							)}
						</div>
					) : null}
				</div>
			</div>
			{isExpanded ? (
				<div id={panelContentId}>
					{taskFacetsQuery.isError ? (
						<p className="text-xs text-alert-400">Tasks could not be loaded.</p>
					) : (
						<div className="flex flex-col gap-2">
							<div className="flex max-h-28 flex-wrap gap-1.5 overflow-y-auto">
								{visibleTaskFacets.map((taskFacet) => {
									const isSelected = taskFacet.task === selectedTask;
									return (
										<button
											type="button"
											key={taskFacet.task}
											onClick={() =>
												onSelectedTaskChange(isSelected ? null : taskFacet.task)
											}
											aria-pressed={isSelected}
											title={`${taskFacet.task} · ${formatCount(taskFacet.episode_count)} episodes`}
											className={`max-w-full rounded border px-2 py-1 font-mono text-[10px] transition-colors ${
												isSelected
													? "border-mark-500/60 bg-mark-500/15 text-mark-300"
													: "border-ink-700 bg-ink-850 text-ink-300 hover:border-ink-500 hover:text-ink-100"
											}`}
										>
											<span className="inline-block max-w-72 truncate align-bottom">
												{taskFacet.task}
											</span>{" "}
											<span className="text-ink-500 tabular-nums">
												{formatCount(taskFacet.episode_count)}
											</span>
										</button>
									);
								})}
							</div>
							{visibleTaskFacets.length === 0 && taskSearchText !== "" ? (
								<p className="font-mono text-[10px] text-ink-500">
									No tasks match “{taskSearchText.trim()}”.
								</p>
							) : null}
						</div>
					)}
				</div>
			) : null}
		</section>
	);
}

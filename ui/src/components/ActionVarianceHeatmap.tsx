import { useMemo } from "react";
import type { ActionVarianceHeatmapDto } from "../client/types.gen";
import { formatCount } from "../lib/formatters";

/**
 * Per-task-group action-variance heatmap: WHERE, along a normalized demonstration
 * timeline (left = start, right = end), a task's episodes diverge in their
 * commanded motion. Rows are action dimensions, columns are normalized-time
 * steps; a brighter cell = higher across-episode variance at that (dim, time).
 * Each group is normalized by its own peak variance, so the pattern (not the raw
 * scale) reads across tasks with different action magnitudes.
 */

/** A task key is the episode's tasks joined with `'\n'`; render it readably. */
function taskLabel(task: string): string {
	const trimmed = task.trim();
	if (trimmed === "") {
		return "(no task)";
	}
	return task.split("\n").join(" + ");
}

/** One task group's grid: rows = action dims, cols = normalized-time steps. */
function TaskGroupGrid({
	task,
	episodeCount,
	variance,
}: {
	task: string;
	episodeCount: number;
	variance: number[][];
}) {
	const peak = useMemo(() => {
		let max = 0;
		for (const dimensionRow of variance) {
			for (const cell of dimensionRow) {
				if (cell > max) {
					max = cell;
				}
			}
		}
		return max;
	}, [variance]);
	const columnCount = variance[0]?.length ?? 0;

	return (
		<div className="flex flex-col gap-1.5">
			<div className="flex items-baseline justify-between gap-3">
				<span
					title={taskLabel(task)}
					className="truncate font-mono text-[11px] text-ink-200"
				>
					{taskLabel(task)}
				</span>
				<span className="shrink-0 font-mono text-[10px] text-ink-500 tabular-nums">
					{formatCount(episodeCount)} ep · {variance.length}d
				</span>
			</div>
			<div
				className="grid gap-px overflow-hidden rounded border border-ink-700 bg-ink-800"
				style={{
					gridTemplateColumns: `repeat(${columnCount}, minmax(0, 1fr))`,
				}}
			>
				{variance.flatMap((dimensionRow, dimensionIndex) =>
					dimensionRow.map((cell, timestepIndex) => {
						// Normalize by the group's peak so the pattern reads regardless
						// of a task's absolute action scale; a flat group (peak 0) is all
						// baseline.
						const intensity = peak > 0 ? cell / peak : 0;
						return (
							<div
								// biome-ignore lint/suspicious/noArrayIndexKey: a fixed (dim, timestep) lattice that never reorders, so the index IS the stable identity.
								key={`${dimensionIndex}-${timestepIndex}`}
								className="aspect-square"
								style={{
									backgroundColor: `rgba(244, 63, 94, ${(0.06 + intensity * 0.94).toFixed(3)})`,
								}}
							/>
						);
					}),
				)}
			</div>
		</div>
	);
}

export function ActionVarianceHeatmap({
	heatmap,
}: {
	heatmap: ActionVarianceHeatmapDto;
}) {
	if (heatmap.groups.length === 0) {
		return null;
	}
	return (
		<div className="flex flex-col gap-4">
			<div className="grid gap-x-6 gap-y-4 sm:grid-cols-2 lg:grid-cols-3">
				{heatmap.groups.map((group) => (
					<TaskGroupGrid
						key={group.task}
						task={group.task}
						episodeCount={group.episode_count}
						variance={group.variance}
					/>
				))}
			</div>
			<div className="flex items-center gap-2 text-[10px] text-ink-500">
				<span className="microlabel">start</span>
				<span
					aria-hidden="true"
					className="h-2 w-24 rounded-full"
					style={{
						background:
							"linear-gradient(to right, rgba(244,63,94,0.06), rgba(244,63,94,1))",
					}}
				/>
				<span className="microlabel">
					end · brighter = episodes diverge more
				</span>
			</div>
		</div>
	);
}

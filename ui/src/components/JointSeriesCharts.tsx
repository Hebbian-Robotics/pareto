import { useMemo } from "react";
import type {
	ConsistencySegmentDto,
	EpisodeSeriesResponse,
} from "../client/types.gen";
import {
	ConsistencySegmentBands,
	PlayheadCursor,
	useTimelinePointerSeek,
} from "./timelineTrack";

/**
 * Inline SVG so the plot stretches to its container width without distorting
 * stroke weight: the viewBox is a fixed coordinate space, `preserveAspectRatio
 * none` maps x linearly onto the container (so time->x matches the scrub track
 * and overlays exactly), and non-scaling strokes keep lines crisp.
 */
const CHART_VIEWBOX_WIDTH = 1000;
const CHART_VIEWBOX_HEIGHT = 100;
const CHART_VERTICAL_PADDING = 8;

/** Cap plotted vertices per line so long episodes stay light in the DOM. */
const MAX_PLOT_SAMPLES = 800;

/** Which joint signal a chart shows — drives its hue and heading. */
type JointSeriesKind = "state" | "action";

/**
 * Distinguish the lines within one chart by a lightness ramp of a single hue,
 * cohesive with the console palette (cool blue for state, mint for action)
 * rather than a clashing rainbow — the goal is reading WHERE motion happens
 * against the playhead, not identifying each joint by color.
 */
function jointLineColor(
	seriesKind: JointSeriesKind,
	lineIndex: number,
	lineCount: number,
): string {
	const hue = seriesKind === "state" ? 205 : 158;
	const ramp = lineCount <= 1 ? 0.5 : lineIndex / (lineCount - 1);
	const lightness = Math.round(48 + ramp * 34);
	return `hsl(${hue} 62% ${lightness}%)`;
}

function sampleRowIndices(rowCount: number): number[] {
	const stride = Math.max(1, Math.ceil(rowCount / MAX_PLOT_SAMPLES));
	const indices: number[] = [];
	for (let rowIndex = 0; rowIndex < rowCount; rowIndex += stride) {
		indices.push(rowIndex);
	}
	const lastRowIndex = rowCount - 1;
	if (indices[indices.length - 1] !== lastRowIndex) {
		indices.push(lastRowIndex);
	}
	return indices;
}

/** One plotted dimension: its fixed index (stable identity) and SVG path. */
type DimensionPath = { dimensionIndex: number; pathData: string };

/**
 * One SVG path `d` per dimension, each min-max normalized over the episode so
 * every joint uses the full plot height regardless of its native units.
 */
function buildDimensionPaths(
	rows: readonly number[][],
	timestampsSec: readonly number[],
	durationSec: number,
): DimensionPath[] {
	const rowCount = Math.min(rows.length, timestampsSec.length);
	const dimensionCount = rows[0]?.length ?? 0;
	if (rowCount === 0 || dimensionCount === 0 || durationSec <= 0) {
		return [];
	}

	const sampledIndices = sampleRowIndices(rowCount);
	const minByDimension = new Array<number>(dimensionCount).fill(
		Number.POSITIVE_INFINITY,
	);
	const maxByDimension = new Array<number>(dimensionCount).fill(
		Number.NEGATIVE_INFINITY,
	);
	for (const rowIndex of sampledIndices) {
		const row = rows[rowIndex];
		if (row === undefined) {
			continue;
		}
		for (let dimension = 0; dimension < dimensionCount; dimension += 1) {
			const value = row[dimension];
			if (value === undefined || !Number.isFinite(value)) {
				continue;
			}
			if (value < (minByDimension[dimension] ?? Number.POSITIVE_INFINITY)) {
				minByDimension[dimension] = value;
			}
			if (value > (maxByDimension[dimension] ?? Number.NEGATIVE_INFINITY)) {
				maxByDimension[dimension] = value;
			}
		}
	}

	const plotHeight = CHART_VIEWBOX_HEIGHT - 2 * CHART_VERTICAL_PADDING;
	const paths: DimensionPath[] = [];
	for (let dimension = 0; dimension < dimensionCount; dimension += 1) {
		const minimum = minByDimension[dimension] ?? 0;
		const maximum = maxByDimension[dimension] ?? 0;
		const range = maximum - minimum;
		let pathData = "";
		sampledIndices.forEach((rowIndex, plottedIndex) => {
			const timestampSec = timestampsSec[rowIndex] ?? 0;
			const value = rows[rowIndex]?.[dimension];
			const xFraction = Math.min(1, Math.max(0, timestampSec / durationSec));
			const normalized =
				range > 1e-9 && value !== undefined && Number.isFinite(value)
					? (value - minimum) / range
					: 0.5;
			const x = xFraction * CHART_VIEWBOX_WIDTH;
			const y = CHART_VERTICAL_PADDING + (1 - normalized) * plotHeight;
			pathData += `${plottedIndex === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(
				1,
			)} `;
		});
		paths.push({ dimensionIndex: dimension, pathData: pathData.trim() });
	}
	return paths;
}

function SeriesLineChart({
	seriesKind,
	heading,
	rows,
	timestampsSec,
	durationSec,
	currentTimeSec,
	segments,
	onSeekToSeconds,
}: {
	seriesKind: JointSeriesKind;
	heading: string;
	rows: readonly number[][];
	timestampsSec: readonly number[];
	durationSec: number;
	currentTimeSec: number;
	segments: readonly ConsistencySegmentDto[];
	onSeekToSeconds: (targetSec: number) => void;
}) {
	const dimensionPaths = useMemo(
		() => buildDimensionPaths(rows, timestampsSec, durationSec),
		[rows, timestampsSec, durationSec],
	);
	const pointerSeekHandlers = useTimelinePointerSeek(
		durationSec,
		onSeekToSeconds,
	);
	const dimensionCount = rows[0]?.length ?? 0;

	return (
		<figure className="min-w-0">
			<figcaption className="mb-1 flex items-baseline justify-between font-mono text-[10px] text-ink-500">
				<span className="microlabel text-ink-400">{heading}</span>
				<span className="tabular-nums">{dimensionCount}d</span>
			</figcaption>
			<div
				className="relative h-24 w-full touch-none overflow-hidden rounded-md border border-ink-700 bg-ink-950"
				style={{ cursor: "ew-resize" }}
				{...pointerSeekHandlers}
			>
				<ConsistencySegmentBands
					segments={segments}
					durationSec={durationSec}
				/>
				<svg
					className="block h-full w-full"
					viewBox={`0 0 ${CHART_VIEWBOX_WIDTH} ${CHART_VIEWBOX_HEIGHT}`}
					preserveAspectRatio="none"
					role="img"
					aria-label={`${heading} over episode time (${dimensionCount} dimensions)`}
				>
					{dimensionPaths.map((dimensionPath) => (
						<path
							key={`${seriesKind}-dim-${dimensionPath.dimensionIndex}`}
							d={dimensionPath.pathData}
							fill="none"
							stroke={jointLineColor(
								seriesKind,
								dimensionPath.dimensionIndex,
								dimensionCount,
							)}
							strokeWidth={1.25}
							strokeLinejoin="round"
							strokeLinecap="round"
							vectorEffect="non-scaling-stroke"
							opacity={0.85}
						/>
					))}
				</svg>
				<PlayheadCursor
					currentTimeSec={currentTimeSec}
					durationSec={durationSec}
				/>
			</div>
		</figure>
	);
}

/**
 * The episode's downsampled joint signals as inline line charts sharing the
 * viewer's playhead and x-axis: one chart for `observation.state`, one for
 * `action`, each normalized per dimension. Whichever column the dataset lacks is
 * simply omitted; the caller only renders this when at least one is present.
 */
export function JointSeriesCharts({
	series,
	durationSec,
	currentTimeSec,
	segments,
	onSeekToSeconds,
}: {
	series: EpisodeSeriesResponse;
	durationSec: number;
	currentTimeSec: number;
	segments: readonly ConsistencySegmentDto[];
	onSeekToSeconds: (targetSec: number) => void;
}) {
	return (
		<div className="grid gap-4 md:grid-cols-2">
			{series.state.length > 0 ? (
				<SeriesLineChart
					seriesKind="state"
					heading="observation.state"
					rows={series.state}
					timestampsSec={series.timestamps_sec}
					durationSec={durationSec}
					currentTimeSec={currentTimeSec}
					segments={segments}
					onSeekToSeconds={onSeekToSeconds}
				/>
			) : null}
			{series.action.length > 0 ? (
				<SeriesLineChart
					seriesKind="action"
					heading="action"
					rows={series.action}
					timestampsSec={series.timestamps_sec}
					durationSec={durationSec}
					currentTimeSec={currentTimeSec}
					segments={segments}
					onSeekToSeconds={onSeekToSeconds}
				/>
			) : null}
		</div>
	);
}

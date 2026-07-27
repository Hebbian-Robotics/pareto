import { useMemo, useState } from "react";
import { apiUrl } from "../api/apiUrl";
import type { FrameHitDto } from "../client/types.gen";
import { formatScoreForDisplay, formatTimestampLabel } from "../lib/formatters";

const TIMELINE_THUMB_SLOT_WIDTH_PX = 152;

function chooseAxisStepSeconds(durationSecs: number): number {
	const candidateSteps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
	for (const candidateStep of candidateSteps) {
		if (durationSecs / candidateStep <= 8) {
			return candidateStep;
		}
	}
	return 1_200;
}

function formatAxisLabel(tickSeconds: number): string {
	if (tickSeconds < 60) {
		return `${tickSeconds}s`;
	}
	const minutes = Math.floor(tickSeconds / 60);
	const seconds = tickSeconds % 60;
	return `${minutes}:${String(seconds).padStart(2, "0")}`;
}

/**
 * The expanded signature motif: frame hits ordered by time in a scrollable
 * thumbnail row, laid over a real 0..duration axis. Every hit is a mint tick
 * on the axis; hovering a thumbnail lights its tick amber, and clicking a
 * thumbnail seeks the preview players.
 */
export function FrameTimeline({
	frames,
	durationSecs,
	onSeekToSeconds,
}: {
	frames: readonly FrameHitDto[];
	durationSecs: number;
	onSeekToSeconds: ((tSec: number) => void) | null;
}) {
	const [hoveredFrameId, setHoveredFrameId] = useState<string | null>(null);

	const framesInTimeOrder = useMemo(
		() => [...frames].sort((left, right) => left.t_sec - right.t_sec),
		[frames],
	);

	if (framesInTimeOrder.length === 0 || durationSecs <= 0) {
		return null;
	}

	const axisStepSeconds = chooseAxisStepSeconds(durationSecs);
	const axisTickSeconds: number[] = [];
	for (
		let tickSeconds = 0;
		tickSeconds <= durationSecs;
		tickSeconds += axisStepSeconds
	) {
		axisTickSeconds.push(tickSeconds);
	}

	const positionPercent = (tSec: number) =>
		`${Math.min(100, (tSec / durationSecs) * 100)}%`;

	return (
		<div className="scrollbar-slim overflow-x-auto pb-1">
			<div
				style={{
					minWidth: "100%",
					width: `${framesInTimeOrder.length * TIMELINE_THUMB_SLOT_WIDTH_PX}px`,
				}}
			>
				<div className="flex gap-2">
					{framesInTimeOrder.map((frameHit) => (
						<button
							key={frameHit.frame_id}
							type="button"
							onClick={
								onSeekToSeconds === null
									? undefined
									: () => onSeekToSeconds(frameHit.t_sec)
							}
							onMouseEnter={() => setHoveredFrameId(frameHit.frame_id)}
							onMouseLeave={() => setHoveredFrameId(null)}
							onFocus={() => setHoveredFrameId(frameHit.frame_id)}
							onBlur={() => setHoveredFrameId(null)}
							title={
								onSeekToSeconds === null
									? undefined
									: `Seek previews to ${formatTimestampLabel(frameHit.t_sec)}`
							}
							className="w-36 shrink-0 overflow-hidden rounded-md border border-ink-700 bg-ink-900 text-left transition-colors hover:border-mark-500/60"
						>
							<img
								src={apiUrl(frameHit.thumb_url)}
								alt={`Frame hit at ${formatTimestampLabel(frameHit.t_sec)} on ${frameHit.camera}`}
								loading="lazy"
								className="h-20 w-full object-cover"
							/>
							<span className="flex items-baseline justify-between px-2 py-1 font-mono text-[11px] tabular-nums">
								<span className="text-ink-300">
									{formatTimestampLabel(frameHit.t_sec)}
								</span>
								<span className="text-score-400">
									{formatScoreForDisplay(frameHit.score)}
								</span>
							</span>
						</button>
					))}
				</div>

				<div className="relative mt-3 h-9 border-t border-ink-700">
					{axisTickSeconds.map((tickSeconds) => (
						<span
							key={tickSeconds}
							className="absolute top-0 -translate-x-1/2"
							style={{ left: positionPercent(tickSeconds) }}
						>
							<span
								aria-hidden="true"
								className="mx-auto block h-1.5 w-px bg-ink-600"
							/>
							<span className="block pt-1 font-mono text-[10px] text-ink-500 tabular-nums">
								{formatAxisLabel(tickSeconds)}
							</span>
						</span>
					))}
					{framesInTimeOrder.map((frameHit) => (
						<span
							key={frameHit.frame_id}
							aria-hidden="true"
							className={`absolute w-0.5 rounded-sm transition-colors ${
								hoveredFrameId === frameHit.frame_id
									? "-top-2 h-4 bg-mark-400"
									: "-top-1.5 h-3 bg-score-500"
							}`}
							style={{ left: positionPercent(frameHit.t_sec) }}
						/>
					))}
				</div>
			</div>
		</div>
	);
}

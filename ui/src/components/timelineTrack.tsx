import {
	type PointerEvent as ReactPointerEvent,
	useCallback,
	useRef,
} from "react";
import type { ConsistencySegmentDto } from "../client/types.gen";
import { consistencyMetricLabel } from "../lib/consistencyMetric";
import { formatTimestampLabel } from "../lib/formatters";
import type { BufferedTimeRange } from "../lib/useSyncedMultiCameraPlayback";

/** Fraction (0..100) of the episode timeline a given time sits at. */
function timelinePercent(tSec: number, durationSec: number): number {
	if (durationSec <= 0) {
		return 0;
	}
	return Math.min(100, Math.max(0, (tSec / durationSec) * 100));
}

/**
 * Pointer handlers that turn a horizontal element into a scrub surface: press or
 * drag anywhere maps the x-position to an episode time and seeks. Pointer
 * capture keeps the drag alive even when the cursor leaves the element. Spread
 * the returned handlers onto a positioned `<div>`.
 *
 * `onScrubbingChange` (optional) is notified when a drag starts (`true`) and
 * ends (`false`) so a synced player can freeze its playhead while the user
 * scrubs — otherwise the animation-frame loop would overwrite the drag.
 */
export function useTimelinePointerSeek(
	durationSec: number,
	onSeekToSeconds: (targetSec: number) => void,
	onScrubbingChange?: (isScrubbing: boolean) => void,
) {
	const isScrubbingRef = useRef(false);

	const seekFromClientX = useCallback(
		(trackElement: HTMLDivElement, clientX: number) => {
			const trackRect = trackElement.getBoundingClientRect();
			if (trackRect.width <= 0 || durationSec <= 0) {
				return;
			}
			const fraction = Math.min(
				1,
				Math.max(0, (clientX - trackRect.left) / trackRect.width),
			);
			onSeekToSeconds(fraction * durationSec);
		},
		[durationSec, onSeekToSeconds],
	);

	const onPointerDown = useCallback(
		(event: ReactPointerEvent<HTMLDivElement>) => {
			isScrubbingRef.current = true;
			onScrubbingChange?.(true);
			event.currentTarget.setPointerCapture(event.pointerId);
			seekFromClientX(event.currentTarget, event.clientX);
		},
		[seekFromClientX, onScrubbingChange],
	);

	const onPointerMove = useCallback(
		(event: ReactPointerEvent<HTMLDivElement>) => {
			if (!isScrubbingRef.current) {
				return;
			}
			seekFromClientX(event.currentTarget, event.clientX);
		},
		[seekFromClientX],
	);

	// Clears the scrub guard on ANY end-of-interaction: a normal pointerup, but
	// also a pointercancel or lostpointercapture (touch/stylus/palm rejection, an
	// OS gesture, focus loss). Clearing only on pointerup would leave the guard
	// stuck `true` on those paths, freezing the playhead until the next
	// pointerdown.
	const endScrub = useCallback(
		(event: ReactPointerEvent<HTMLDivElement>) => {
			isScrubbingRef.current = false;
			onScrubbingChange?.(false);
			// `lostpointercapture` fires after capture is already gone, so guard the
			// release; on pointerup/pointercancel it hands capture back.
			if (event.currentTarget.hasPointerCapture(event.pointerId)) {
				event.currentTarget.releasePointerCapture(event.pointerId);
			}
		},
		[onScrubbingChange],
	);

	return {
		onPointerDown,
		onPointerMove,
		onPointerUp: endScrub,
		onPointerCancel: endScrub,
		onLostPointerCapture: endScrub,
	};
}

/** Vertical playhead line over a timeline track — the mark-amber focus cue. */
export function PlayheadCursor({
	currentTimeSec,
	durationSec,
}: {
	currentTimeSec: number;
	durationSec: number;
}) {
	if (durationSec <= 0) {
		return null;
	}
	return (
		<span
			aria-hidden="true"
			className="pointer-events-none absolute inset-y-0 w-px -translate-x-1/2 bg-mark-500"
			style={{ left: `${timelinePercent(currentTimeSec, durationSec)}%` }}
		/>
	);
}

/** Common buffered coverage, rendered behind played progress and the playhead. */
export function BufferedRangeBands({
	bufferedRanges,
	durationSec,
}: {
	bufferedRanges: readonly BufferedTimeRange[];
	durationSec: number;
}) {
	if (durationSec <= 0) {
		return null;
	}
	return (
		<>
			{bufferedRanges.map((bufferedRange) => {
				const startPercent = timelinePercent(
					bufferedRange.startSec,
					durationSec,
				);
				const endPercent = timelinePercent(bufferedRange.endSec, durationSec);
				return (
					<span
						key={`${bufferedRange.startSec}-${bufferedRange.endSec}`}
						aria-hidden="true"
						className="pointer-events-none absolute top-1/2 h-1 -translate-y-1/2 rounded-full bg-ink-400/35"
						style={{
							left: `${startPercent}%`,
							width: `${Math.max(0, endPercent - startPercent)}%`,
						}}
					/>
				);
			})}
		</>
	);
}

function segmentKey(segment: ConsistencySegmentDto, index: number): string {
	return `${segment.metric}-${segment.start_sec}-${segment.end_sec}-${index}`;
}

/**
 * Alert-tinted highlight spans for the localized consistency anomalies, placed
 * by episode time over a positioned track. When `onSeekToSegmentStart` is given
 * each span is a button that seeks to its start (used on the scrub timeline);
 * otherwise the spans are inert context (used behind the joint plots).
 */
export function ConsistencySegmentBands({
	segments,
	durationSec,
	onSeekToSegmentStart,
}: {
	segments: readonly ConsistencySegmentDto[];
	durationSec: number;
	onSeekToSegmentStart?: (startSec: number) => void;
}) {
	if (durationSec <= 0 || segments.length === 0) {
		return null;
	}
	return (
		<>
			{segments.map((segment, index) => {
				const startPercent = timelinePercent(segment.start_sec, durationSec);
				const endPercent = timelinePercent(segment.end_sec, durationSec);
				const widthPercent = Math.max(endPercent - startPercent, 0);
				const positionStyle = {
					left: `${startPercent}%`,
					width: `${widthPercent}%`,
				};
				const spanTitle = `${consistencyMetricLabel(segment.metric)} · ${
					segment.detail
				} (${formatTimestampLabel(segment.start_sec)})`;
				if (onSeekToSegmentStart === undefined) {
					return (
						<span
							key={segmentKey(segment, index)}
							aria-hidden="true"
							title={spanTitle}
							className="pointer-events-none absolute inset-y-0 min-w-[2px] border-x border-alert-500/40 bg-alert-500/15"
							style={positionStyle}
						/>
					);
				}
				return (
					<button
						key={segmentKey(segment, index)}
						type="button"
						title={spanTitle}
						aria-label={`Seek to ${consistencyMetricLabel(
							segment.metric,
						)} anomaly at ${formatTimestampLabel(segment.start_sec)}`}
						// Own the press so it seeks to the exact start rather than
						// starting a scrub drag on the underlying track.
						onPointerDown={(event) => event.stopPropagation()}
						onClick={() => onSeekToSegmentStart(segment.start_sec)}
						className="absolute inset-y-0 z-20 min-w-[3px] cursor-pointer border-x border-alert-500/60 bg-alert-500/25 transition-colors hover:bg-alert-500/40"
						style={positionStyle}
					/>
				);
			})}
		</>
	);
}

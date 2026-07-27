import { PauseIcon, PlayIcon } from "@radix-ui/react-icons";
import { Slider } from "radix-ui";
import { type KeyboardEvent as ReactKeyboardEvent, useRef } from "react";
import type { ConsistencySegmentDto } from "../client/types.gen";
import { formatPlaybackClock } from "../lib/formatters";
import { isScrubGuardActive, isTimelineScrubKey } from "../lib/scrubGuard";
import type { BufferedTimeRange } from "../lib/useSyncedMultiCameraPlayback";
import { BufferedRangeBands, ConsistencySegmentBands } from "./timelineTrack";

/** Arrow-key nudge and PageUp/Down jump for the keyboard scrub path. */
const SCRUB_STEP_SEC = 1;
const SCRUB_PAGE_STEP_SEC = 5;

function PlayPauseButton({
	isPlaying,
	disabled,
	onToggle,
}: {
	isPlaying: boolean;
	disabled: boolean;
	onToggle: () => void;
}) {
	return (
		<button
			type="button"
			onClick={onToggle}
			disabled={disabled}
			aria-label={isPlaying ? "Pause all cameras" : "Play all cameras"}
			className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-mark-500 text-ink-950 transition-colors hover:bg-mark-400 disabled:cursor-not-allowed disabled:opacity-40"
		>
			{isPlaying ? (
				<PauseIcon aria-hidden="true" />
			) : (
				<PlayIcon aria-hidden="true" />
			)}
		</button>
	);
}

/**
 * The one shared transport for every camera: a play/pause button plus a
 * keyboard- and pointer-scrubbable timeline that seeks all cameras together, an
 * `m:ss / m:ss` clock, and — in Viewer — the localized anomaly spans
 * overlaid on the track (click one to seek to its start).
 */
export function EpisodeTransport({
	isPlaying,
	isBuffering = false,
	bufferedRanges = [],
	currentTimeSec,
	durationSec,
	segments,
	onTogglePlayback,
	onSeekToSeconds,
	onScrubbingChange,
}: {
	isPlaying: boolean;
	isBuffering?: boolean;
	bufferedRanges?: readonly BufferedTimeRange[];
	currentTimeSec: number;
	durationSec: number;
	segments: readonly ConsistencySegmentDto[];
	onTogglePlayback: () => void;
	onSeekToSeconds: (targetSec: number) => void;
	/**
	 * Notified when the user starts (`true`) / stops (`false`) scrubbing via the
	 * pointer or keyboard, so the synced player can freeze its playhead for the
	 * duration of the scrub instead of letting the playback loop overwrite it.
	 */
	onScrubbingChange?: (isScrubbing: boolean) => void;
}) {
	const hasTimeline = durationSec > 0;
	const clampedCurrentTimeSec = hasTimeline
		? Math.min(durationSec, Math.max(0, currentTimeSec))
		: 0;

	// The scrub keys currently held down. The guard is released only once the SET
	// is empty, so releasing one of two simultaneously-held arrow keys does not
	// prematurely unfreeze the playhead.
	const heldScrubKeysRef = useRef<Set<string>>(new Set());

	const handleScrubKeyDown = (event: ReactKeyboardEvent<HTMLSpanElement>) => {
		if (event.key === " ") {
			// Space toggles play/pause on the focused slider (instead of scrolling
			// the page, the default for Space on a focusable element).
			event.preventDefault();
			onTogglePlayback();
			return;
		}
		if (!isTimelineScrubKey(event.key)) {
			return;
		}
		// Mark the scrub guard so the playback loop leaves the playhead alone until
		// every scrub key is released (keyup/blur clear it).
		heldScrubKeysRef.current.add(event.key);
		onScrubbingChange?.(true);
		switch (event.key) {
			case "ArrowLeft":
			case "ArrowDown":
				event.preventDefault();
				onSeekToSeconds(currentTimeSec - SCRUB_STEP_SEC);
				return;
			case "ArrowRight":
			case "ArrowUp":
				event.preventDefault();
				onSeekToSeconds(currentTimeSec + SCRUB_STEP_SEC);
				return;
			case "PageDown":
				event.preventDefault();
				onSeekToSeconds(currentTimeSec - SCRUB_PAGE_STEP_SEC);
				return;
			case "PageUp":
				event.preventDefault();
				onSeekToSeconds(currentTimeSec + SCRUB_PAGE_STEP_SEC);
				return;
			case "Home":
				event.preventDefault();
				onSeekToSeconds(0);
				return;
			case "End":
				event.preventDefault();
				onSeekToSeconds(durationSec);
				return;
			default:
				return;
		}
	};

	const handleScrubKeyUp = (event: ReactKeyboardEvent<HTMLSpanElement>) => {
		if (!isTimelineScrubKey(event.key)) {
			return;
		}
		heldScrubKeysRef.current.delete(event.key);
		// Only release once no scrub key remains down.
		if (!isScrubGuardActive(heldScrubKeysRef.current)) {
			onScrubbingChange?.(false);
		}
	};

	const handleScrubBlur = () => {
		// Focus loss drops all keyup events; clear the held set so the guard can
		// never get stuck.
		heldScrubKeysRef.current.clear();
		onScrubbingChange?.(false);
	};

	const endPointerScrubbing = () => {
		onScrubbingChange?.(false);
	};

	return (
		<div className="flex items-center gap-3">
			<PlayPauseButton
				isPlaying={isPlaying}
				disabled={!hasTimeline}
				onToggle={onTogglePlayback}
			/>
			<div className="relative flex h-6 flex-1 items-center">
				<Slider.Root
					value={[clampedCurrentTimeSec]}
					min={0}
					max={hasTimeline ? durationSec : 1}
					step={0.01}
					disabled={!hasTimeline}
					onValueChange={(nextValues) => {
						const nextTimeSec = nextValues[0];
						if (nextTimeSec !== undefined) {
							onSeekToSeconds(nextTimeSec);
						}
					}}
					onPointerDown={() => onScrubbingChange?.(true)}
					onPointerUp={endPointerScrubbing}
					onPointerCancel={endPointerScrubbing}
					onLostPointerCapture={endPointerScrubbing}
					onKeyDown={handleScrubKeyDown}
					onKeyUp={handleScrubKeyUp}
					onBlur={handleScrubBlur}
					className="relative flex h-6 w-full cursor-pointer touch-none select-none items-center data-disabled:cursor-default"
				>
					<Slider.Track className="relative h-1 w-full overflow-visible rounded-full bg-ink-700">
						<BufferedRangeBands
							bufferedRanges={bufferedRanges}
							durationSec={durationSec}
						/>
						<Slider.Range className="absolute h-full rounded-full bg-mark-500/60" />
					</Slider.Track>
					<Slider.Thumb
						aria-label="Playback position"
						aria-valuetext={`${formatPlaybackClock(
							currentTimeSec,
						)} of ${formatPlaybackClock(durationSec)}`}
						className="relative z-30 block h-3 w-3 rounded-full border border-ink-950 bg-mark-500 outline-none focus-visible:ring-2 focus-visible:ring-mark-400/80"
					/>
				</Slider.Root>
				<ConsistencySegmentBands
					segments={segments}
					durationSec={durationSec}
					onSeekToSegmentStart={onSeekToSeconds}
				/>
			</div>
			{isBuffering ? (
				<span
					role="status"
					aria-label="Buffering all cameras"
					className="flex h-4 w-4 shrink-0 items-center justify-center text-mark-400"
				>
					<svg
						aria-hidden="true"
						width="14"
						height="14"
						viewBox="0 0 14 14"
						className="motion-safe:animate-spin"
					>
						<circle
							cx="7"
							cy="7"
							r="5"
							fill="none"
							stroke="var(--color-ink-600)"
							strokeWidth="1.5"
						/>
						<path
							d="M7 2 A5 5 0 0 1 12 7"
							fill="none"
							stroke="currentColor"
							strokeLinecap="round"
							strokeWidth="1.5"
						/>
					</svg>
				</span>
			) : null}
			<span className="shrink-0 font-mono text-[11px] text-ink-300 tabular-nums">
				{formatPlaybackClock(currentTimeSec)} /{" "}
				{formatPlaybackClock(durationSec)}
			</span>
		</div>
	);
}

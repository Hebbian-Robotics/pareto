/** Similarity scores render with a fixed three-decimal mono treatment. */
export function formatScoreForDisplay(score: number): string {
	return score.toFixed(3);
}

/**
 * Raw cosine distance with roughly three significant digits. Very small
 * centroid distances need more than three decimal places to remain useful.
 */
export function formatDistanceForDisplay(distance: number): string {
	if (distance === 0) {
		return "0.000";
	}
	const distanceMagnitude = Math.abs(distance);
	const decimalPlacesForThreeSignificantDigits =
		2 - Math.floor(Math.log10(distanceMagnitude));
	const displayedDecimalPlaces = Math.min(
		6,
		Math.max(3, decimalPlacesForThreeSignificantDigits),
	);
	return distance.toFixed(displayedDecimalPlaces);
}

/** `42.3s` under a minute, `m:ss` above it. */
export function formatSecondsAsDuration(totalSeconds: number): string {
	if (totalSeconds < 60) {
		return `${totalSeconds.toFixed(1)}s`;
	}
	const roundedSeconds = Math.round(totalSeconds);
	const minutes = Math.floor(roundedSeconds / 60);
	const seconds = roundedSeconds % 60;
	return `${minutes}:${String(seconds).padStart(2, "0")}`;
}

/** Episode-relative timecode label for frame hits, e.g. `t=12.4s`. */
export function formatTimestampLabel(tSec: number): string {
	return `t=${tSec.toFixed(1)}s`;
}

/** Running-clock timecode for the transport, always `m:ss` (e.g. `1:07`). */
export function formatPlaybackClock(totalSeconds: number): string {
	const safeSeconds =
		Number.isFinite(totalSeconds) && totalSeconds > 0 ? totalSeconds : 0;
	const wholeSeconds = Math.floor(safeSeconds);
	const minutes = Math.floor(wholeSeconds / 60);
	const seconds = wholeSeconds % 60;
	return `${minutes}:${String(seconds).padStart(2, "0")}`;
}

/** Thousands-separated integer counts. */
export function formatCount(count: number): string {
	return count.toLocaleString("en-US");
}

/** Zero-padded episode label, e.g. `EP 012`. */
export function formatEpisodeLabel(episodeIndex: number): string {
	return `EP ${String(episodeIndex).padStart(3, "0")}`;
}

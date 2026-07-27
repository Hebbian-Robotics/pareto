/** Compact relative timestamp for feed rows and annotations, e.g. `3m ago`. */
export function formatRelativeTime(unixMs: number, nowMs: number): string {
	const elapsedSeconds = Math.max(0, Math.floor((nowMs - unixMs) / 1000));
	if (elapsedSeconds < 10) {
		return "just now";
	}
	if (elapsedSeconds < 60) {
		return `${elapsedSeconds}s ago`;
	}
	const elapsedMinutes = Math.floor(elapsedSeconds / 60);
	if (elapsedMinutes < 60) {
		return `${elapsedMinutes}m ago`;
	}
	const elapsedHours = Math.floor(elapsedMinutes / 60);
	if (elapsedHours < 24) {
		return `${elapsedHours}h ago`;
	}
	return `${Math.floor(elapsedHours / 24)}d ago`;
}

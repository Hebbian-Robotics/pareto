import { useEffect, useState } from "react";

/**
 * The current time, re-sampled on an interval — keeps relative timestamps
 * ("12s ago") ticking without re-rendering on every animation frame.
 */
export function useNowMilliseconds(intervalMs: number): number {
	const [nowMs, setNowMs] = useState(() => Date.now());
	useEffect(() => {
		const timerId = window.setInterval(() => setNowMs(Date.now()), intervalMs);
		return () => window.clearInterval(timerId);
	}, [intervalMs]);
	return nowMs;
}

/**
 * The keyboard keys that scrub the shared playhead. While ANY of them is held,
 * the "user is scrubbing" guard must stay set so the playback loop does not
 * overwrite the scrub target with the next animation frame.
 */
export const TIMELINE_SCRUB_KEYS: ReadonlySet<string> = new Set([
	"ArrowLeft",
	"ArrowRight",
	"ArrowUp",
	"ArrowDown",
	"PageDown",
	"PageUp",
	"Home",
	"End",
]);

/** Whether a key press should scrub the playhead (and arm the scrub guard). */
export function isTimelineScrubKey(key: string): boolean {
	return TIMELINE_SCRUB_KEYS.has(key);
}

/**
 * Whether the keyboard scrub guard should stay set given the scrub keys still
 * held down. The guard tracks the SET of held scrub keys and only releases once
 * the last one is up, so releasing one of two simultaneously-held arrow keys
 * does NOT prematurely unfreeze the playhead. Pure so the transition is
 * unit-testable.
 */
export function isScrubGuardActive(
	heldScrubKeys: ReadonlySet<string>,
): boolean {
	return heldScrubKeys.size > 0;
}

import { describe, expect, it } from "vitest";
import {
	isScrubGuardActive,
	isTimelineScrubKey,
	TIMELINE_SCRUB_KEYS,
} from "./scrubGuard";

describe("isTimelineScrubKey", () => {
	it("recognizes the arrow, page, and edge scrub keys", () => {
		for (const key of TIMELINE_SCRUB_KEYS) {
			expect(isTimelineScrubKey(key)).toBe(true);
		}
	});

	it("ignores non-scrub keys (Space, Enter, letters)", () => {
		expect(isTimelineScrubKey(" ")).toBe(false);
		expect(isTimelineScrubKey("Enter")).toBe(false);
		expect(isTimelineScrubKey("k")).toBe(false);
	});
});

describe("isScrubGuardActive", () => {
	it("is inactive when no scrub key is held", () => {
		expect(isScrubGuardActive(new Set())).toBe(false);
	});

	it("stays active until the LAST of two held keys is released", () => {
		// Reproduces the two-arrow-keys-held case: releasing one must not
		// unfreeze the playhead while the other is still down.
		const heldScrubKeys = new Set<string>();

		heldScrubKeys.add("ArrowLeft");
		expect(isScrubGuardActive(heldScrubKeys)).toBe(true);

		heldScrubKeys.add("ArrowRight");
		expect(isScrubGuardActive(heldScrubKeys)).toBe(true);

		heldScrubKeys.delete("ArrowLeft");
		expect(isScrubGuardActive(heldScrubKeys)).toBe(true);

		heldScrubKeys.delete("ArrowRight");
		expect(isScrubGuardActive(heldScrubKeys)).toBe(false);
	});
});

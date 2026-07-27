import { describe, expect, it } from "vitest";
import {
	cameraPlaybackReadinessAfterEvent,
	clampPlayheadSeconds,
	clampTimeIntoClip,
	createInitialCameraPlaybackReadiness,
	intersectBufferedTimeRanges,
	selectMasterCameraKey,
	sharedPlaybackIsBuffering,
} from "./useSyncedMultiCameraPlayback";

/** A minimal video-like stand-in: the master selection only reads `duration`. */
function videoLike(duration: number): HTMLVideoElement {
	return { duration } as unknown as HTMLVideoElement;
}

function cameraMap(
	entries: ReadonlyArray<[string, number]>,
): Map<string, HTMLVideoElement> {
	return new Map(
		entries.map(([cameraKey, duration]) => [cameraKey, videoLike(duration)]),
	);
}

describe("clampPlayheadSeconds", () => {
	it("clamps a target into [0, durationSec]", () => {
		expect(clampPlayheadSeconds(5, 10)).toBe(5);
		expect(clampPlayheadSeconds(-3, 10)).toBe(0);
		expect(clampPlayheadSeconds(42, 10)).toBe(10);
	});

	it("collapses a non-finite target to 0 (guards NaN scrub math)", () => {
		expect(clampPlayheadSeconds(Number.NaN, 10)).toBe(0);
	});
});

describe("clampTimeIntoClip", () => {
	it("keeps the target when it fits inside the clip", () => {
		expect(clampTimeIntoClip(4, 10)).toBe(4);
	});

	it("stops a hair short of a shorter clip's end so it never latches ended", () => {
		// A follower clip shorter than the desired playhead stops just before end.
		expect(clampTimeIntoClip(9.9, 8)).toBeCloseTo(8 - 0.03, 5);
	});

	it("applies the raw target when the clip duration is unknown", () => {
		expect(clampTimeIntoClip(4, Number.NaN)).toBe(4);
	});

	it("parks a shorter follower at a stable point so drift correction converges", () => {
		// A follower clip (8s) shorter than the master playhead (9.9s) is clamped
		// to its own guarded end. Drift correction now compares/assigns against
		// THIS clip-clamped target, so once the follower has been seeked there the
		// gap collapses to ~0 — below any correction threshold — and it is not
		// re-seeked every frame for the whole tail (the churn bug).
		const followerClipDurationSec = 8;
		const masterPlayheadSec = 9.9;
		const followerTargetSec = clampTimeIntoClip(
			masterPlayheadSec,
			followerClipDurationSec,
		);
		// Once parked at its clip-clamped target, re-clamping the (still advancing)
		// master time keeps landing on the same point: zero residual drift.
		const laterMasterPlayheadSec = 10.4;
		const followerTargetSecLater = clampTimeIntoClip(
			laterMasterPlayheadSec,
			followerClipDurationSec,
		);
		expect(followerTargetSecLater).toBe(followerTargetSec);
		expect(Math.abs(followerTargetSecLater - followerTargetSec)).toBe(0);
	});
});

describe("selectMasterCameraKey", () => {
	it("prefers the camera whose duration is closest to the episode duration", () => {
		const cameras = cameraMap([
			["up", 9.5],
			["side", 10.1],
			["wrist", 4.0],
		]);
		expect(selectMasterCameraKey(cameras, 10)).toBe("side");
	});

	it("falls back to the first registered camera when no duration is known yet", () => {
		// preload has not resolved metadata, so every duration is NaN.
		const cameras = cameraMap([
			["up", Number.NaN],
			["side", Number.NaN],
		]);
		expect(selectMasterCameraKey(cameras, 10)).toBe("up");
	});

	it("returns null when there are no cameras", () => {
		expect(selectMasterCameraKey(new Map(), 10)).toBeNull();
	});

	it("ignores a zero/negative duration and never switches on it", () => {
		const cameras = cameraMap([
			["up", 0],
			["side", 10],
		]);
		// Only `side` has a usable duration, so it is the master (not `up` at 0),
		// mirroring why the stable master never gets dragged to ~0.
		expect(selectMasterCameraKey(cameras, 10)).toBe("side");
	});
});

describe("buffering-aware seeking", () => {
	it("holds an unbuffered seek until both canplay and seeked have arrived", () => {
		let readiness = cameraPlaybackReadinessAfterEvent(
			createInitialCameraPlaybackReadiness(),
			"unbuffered-seek",
			4,
			false,
		);
		expect(readiness.isBuffering).toBe(true);

		// Future data may arrive before the browser completes the seek. The clock
		// remains held so healthy cameras cannot run ahead.
		readiness = cameraPlaybackReadinessAfterEvent(
			readiness,
			"canplay",
			3,
			true,
		);
		expect(readiness.isBuffering).toBe(true);

		readiness = cameraPlaybackReadinessAfterEvent(
			readiness,
			"seeked",
			3,
			false,
		);
		expect(readiness.isBuffering).toBe(false);
	});

	it("continues holding when seeked arrives before future data", () => {
		let readiness = cameraPlaybackReadinessAfterEvent(
			createInitialCameraPlaybackReadiness(),
			"unbuffered-seek",
			2,
			false,
		);
		readiness = cameraPlaybackReadinessAfterEvent(
			readiness,
			"seeked",
			2,
			false,
		);
		expect(readiness.isBuffering).toBe(true);

		readiness = cameraPlaybackReadinessAfterEvent(
			readiness,
			"canplay",
			3,
			false,
		);
		expect(readiness.isBuffering).toBe(false);
	});

	it("restarts the handshake when the user scrubs again mid-buffer", () => {
		let readiness = cameraPlaybackReadinessAfterEvent(
			createInitialCameraPlaybackReadiness(),
			"unbuffered-seek",
			2,
			false,
		);
		readiness = cameraPlaybackReadinessAfterEvent(
			readiness,
			"seeked",
			2,
			false,
		);

		readiness = cameraPlaybackReadinessAfterEvent(
			readiness,
			"unbuffered-seek",
			2,
			false,
		);
		readiness = cameraPlaybackReadinessAfterEvent(
			readiness,
			"canplay",
			3,
			true,
		);
		expect(readiness.isBuffering).toBe(true);

		readiness = cameraPlaybackReadinessAfterEvent(
			readiness,
			"seeked",
			3,
			false,
		);
		expect(readiness.isBuffering).toBe(false);
	});

	it("does not hold for a network stall while future data remains playable", () => {
		const readiness = cameraPlaybackReadinessAfterEvent(
			createInitialCameraPlaybackReadiness(),
			"stalled",
			3,
			false,
		);

		expect(readiness.isBuffering).toBe(false);
	});

	it("holds the shared clock until every buffering camera becomes ready", () => {
		const initialReadiness = createInitialCameraPlaybackReadiness();
		let firstCameraReadiness = cameraPlaybackReadinessAfterEvent(
			initialReadiness,
			"unbuffered-seek",
			2,
			false,
		);
		let secondCameraReadiness = cameraPlaybackReadinessAfterEvent(
			initialReadiness,
			"unbuffered-seek",
			2,
			false,
		);
		expect(
			sharedPlaybackIsBuffering([firstCameraReadiness, secondCameraReadiness]),
		).toBe(true);

		firstCameraReadiness = cameraPlaybackReadinessAfterEvent(
			firstCameraReadiness,
			"seeked",
			3,
			false,
		);
		expect(
			sharedPlaybackIsBuffering([firstCameraReadiness, secondCameraReadiness]),
		).toBe(true);

		secondCameraReadiness = cameraPlaybackReadinessAfterEvent(
			secondCameraReadiness,
			"canplay",
			3,
			true,
		);
		secondCameraReadiness = cameraPlaybackReadinessAfterEvent(
			secondCameraReadiness,
			"seeked",
			3,
			false,
		);
		expect(
			sharedPlaybackIsBuffering([firstCameraReadiness, secondCameraReadiness]),
		).toBe(false);
	});
});

describe("intersectBufferedTimeRanges", () => {
	it("reports only coverage shared by every camera", () => {
		expect(
			intersectBufferedTimeRanges([
				[
					{ startSec: 0, endSec: 10 },
					{ startSec: 20, endSec: 30 },
				],
				[
					{ startSec: 2, endSec: 8 },
					{ startSec: 12, endSec: 25 },
				],
				[
					{ startSec: 1, endSec: 4 },
					{ startSec: 6, endSec: 22 },
				],
			]),
		).toEqual([
			{ startSec: 2, endSec: 4 },
			{ startSec: 6, endSec: 8 },
			{ startSec: 20, endSec: 22 },
		]);
	});

	it("reports no common coverage when one camera has no buffered data", () => {
		expect(
			intersectBufferedTimeRanges([[{ startSec: 0, endSec: 10 }], []]),
		).toEqual([]);
	});
});

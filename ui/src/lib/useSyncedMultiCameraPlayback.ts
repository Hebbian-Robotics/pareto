import { useCallback, useEffect, useRef, useState } from "react";

/**
 * How far a follower camera may drift from the master clock before we snap it
 * back. Video elements decode independently, so tiny offsets are normal; only
 * correct once the gap is visible to avoid constant reseeking (which itself
 * stutters).
 */
const DRIFT_CORRECTION_THRESHOLD_SEC = 0.18;

/** Keep seeks a hair short of a clip's end so a follower does not latch `ended`. */
const CLIP_END_GUARD_SEC = 0.03;

/**
 * Below this gap we consider a video already at the desired playhead and skip
 * writing `currentTime` — a redundant write restarts an in-flight seek, which is
 * the churn that used to make followers stutter and lag.
 */
const DESIRED_TIME_REAPPLY_EPSILON_SEC = 0.05;

/** `HTMLMediaElement.HAVE_FUTURE_DATA`, kept numeric so pure tests run in Node. */
const HAVE_FUTURE_DATA_READY_STATE = 3;

export type BufferedTimeRange = {
	startSec: number;
	endSec: number;
};

export type CameraPlaybackReadiness = {
	isSeeking: boolean;
	isBuffering: boolean;
	requiresSeeked: boolean;
	hasSeekedSinceBufferingStarted: boolean;
	hasPlayableDataSinceBufferingStarted: boolean;
};

export type CameraPlaybackReadinessEvent =
	| "waiting"
	| "stalled"
	| "seeking"
	| "seeked"
	| "canplay"
	| "playing"
	| "progress"
	| "emptied"
	| "unbuffered-seek";

const INITIAL_CAMERA_PLAYBACK_READINESS: CameraPlaybackReadiness = {
	isSeeking: false,
	isBuffering: false,
	requiresSeeked: false,
	hasSeekedSinceBufferingStarted: false,
	hasPlayableDataSinceBufferingStarted: false,
};

export function createInitialCameraPlaybackReadiness(): CameraPlaybackReadiness {
	return { ...INITIAL_CAMERA_PLAYBACK_READINESS };
}

/**
 * Advances one camera's buffering handshake. A seek that runs out of decoded
 * data is not ready merely because one event arrived: both the seek itself and
 * future-data readiness must finish, in either event order. Ordinary
 * waiting/stalled playback only needs playable data again.
 */
export function cameraPlaybackReadinessAfterEvent(
	previousReadiness: CameraPlaybackReadiness,
	event: CameraPlaybackReadinessEvent,
	readyState: number,
	elementIsSeeking: boolean,
): CameraPlaybackReadiness {
	const isSeeking =
		event === "seeking" ? true : event === "seeked" ? false : elementIsSeeking;
	const eventStartsBuffering =
		event === "waiting" ||
		(event === "stalled" && readyState < HAVE_FUTURE_DATA_READY_STATE) ||
		event === "emptied" ||
		event === "unbuffered-seek" ||
		(event === "seeking" && readyState < HAVE_FUTURE_DATA_READY_STATE) ||
		(event === "progress" &&
			isSeeking &&
			readyState < HAVE_FUTURE_DATA_READY_STATE);

	let nextReadiness: CameraPlaybackReadiness = {
		...previousReadiness,
		isSeeking,
	};
	if (eventStartsBuffering) {
		const seekMustFinish =
			event === "emptied"
				? isSeeking
				: event === "unbuffered-seek" ||
					isSeeking ||
					previousReadiness.requiresSeeked;
		nextReadiness = {
			isSeeking,
			isBuffering: true,
			requiresSeeked: seekMustFinish,
			hasSeekedSinceBufferingStarted: seekMustFinish
				? event !== "unbuffered-seek" &&
					!isSeeking &&
					previousReadiness.isBuffering &&
					previousReadiness.hasSeekedSinceBufferingStarted
				: true,
			hasPlayableDataSinceBufferingStarted: false,
		};
	}

	if (!nextReadiness.isBuffering) {
		return nextReadiness;
	}
	if (isSeeking && !nextReadiness.requiresSeeked) {
		nextReadiness = {
			...nextReadiness,
			requiresSeeked: true,
			hasSeekedSinceBufferingStarted: false,
		};
	}

	if (event === "seeked") {
		nextReadiness = {
			...nextReadiness,
			hasSeekedSinceBufferingStarted: true,
		};
	}
	if (
		event === "canplay" ||
		event === "playing" ||
		(event === "progress" && readyState >= HAVE_FUTURE_DATA_READY_STATE) ||
		(event === "seeked" && readyState >= HAVE_FUTURE_DATA_READY_STATE)
	) {
		nextReadiness = {
			...nextReadiness,
			hasPlayableDataSinceBufferingStarted: true,
		};
	}

	const seekIsReady =
		!nextReadiness.requiresSeeked ||
		nextReadiness.hasSeekedSinceBufferingStarted;
	if (seekIsReady && nextReadiness.hasPlayableDataSinceBufferingStarted) {
		return {
			...INITIAL_CAMERA_PLAYBACK_READINESS,
			isSeeking,
		};
	}
	return nextReadiness;
}

/** Whether at least one registered camera must hold the shared playback clock. */
export function sharedPlaybackIsBuffering(
	playbackReadinessByCamera: Iterable<CameraPlaybackReadiness>,
): boolean {
	for (const cameraPlaybackReadiness of playbackReadinessByCamera) {
		if (cameraPlaybackReadiness.isBuffering) {
			return true;
		}
	}
	return false;
}

function normalizedBufferedRanges(
	ranges: readonly BufferedTimeRange[],
): BufferedTimeRange[] {
	const sortedRanges = ranges
		.filter(
			(range) =>
				Number.isFinite(range.startSec) &&
				Number.isFinite(range.endSec) &&
				range.endSec > range.startSec,
		)
		.sort((left, right) => left.startSec - right.startSec);
	const mergedRanges: BufferedTimeRange[] = [];
	for (const range of sortedRanges) {
		const previousRange = mergedRanges.at(-1);
		if (previousRange !== undefined && range.startSec <= previousRange.endSec) {
			previousRange.endSec = Math.max(previousRange.endSec, range.endSec);
		} else {
			mergedRanges.push({ ...range });
		}
	}
	return mergedRanges;
}

/** Returns only the time spans buffered by every registered camera. */
export function intersectBufferedTimeRanges(
	bufferedRangesByCamera: readonly (readonly BufferedTimeRange[])[],
): BufferedTimeRange[] {
	if (bufferedRangesByCamera.length === 0) {
		return [];
	}
	let commonRanges = normalizedBufferedRanges(bufferedRangesByCamera[0] ?? []);
	for (const cameraRanges of bufferedRangesByCamera.slice(1)) {
		const normalizedCameraRanges = normalizedBufferedRanges(cameraRanges);
		const intersections: BufferedTimeRange[] = [];
		let commonRangeIndex = 0;
		let cameraRangeIndex = 0;
		while (
			commonRangeIndex < commonRanges.length &&
			cameraRangeIndex < normalizedCameraRanges.length
		) {
			const commonRange = commonRanges[commonRangeIndex];
			const cameraRange = normalizedCameraRanges[cameraRangeIndex];
			if (commonRange === undefined || cameraRange === undefined) {
				break;
			}
			const startSec = Math.max(commonRange.startSec, cameraRange.startSec);
			const endSec = Math.min(commonRange.endSec, cameraRange.endSec);
			if (endSec > startSec) {
				intersections.push({ startSec, endSec });
			}
			if (commonRange.endSec <= cameraRange.endSec) {
				commonRangeIndex += 1;
			} else {
				cameraRangeIndex += 1;
			}
		}
		commonRanges = intersections;
		if (commonRanges.length === 0) {
			break;
		}
	}
	return commonRanges;
}

function readBufferedTimeRanges(
	videoElement: HTMLVideoElement,
): BufferedTimeRange[] {
	const ranges: BufferedTimeRange[] = [];
	try {
		for (
			let rangeIndex = 0;
			rangeIndex < videoElement.buffered.length;
			rangeIndex += 1
		) {
			ranges.push({
				startSec: videoElement.buffered.start(rangeIndex),
				endSec: videoElement.buffered.end(rangeIndex),
			});
		}
	} catch {
		// A live TimeRanges object may change between reading `length` and an
		// indexed value. The next progress/media event will recompute it.
		return [];
	}
	return ranges;
}

function videoHasBufferedTime(
	videoElement: HTMLVideoElement,
	targetSec: number,
): boolean {
	return readBufferedTimeRanges(videoElement).some(
		(range) => targetSec >= range.startSec && targetSec <= range.endSec,
	);
}

function bufferedTimeRangesAreEqual(
	leftRanges: readonly BufferedTimeRange[],
	rightRanges: readonly BufferedTimeRange[],
): boolean {
	return (
		leftRanges.length === rightRanges.length &&
		leftRanges.every((leftRange, rangeIndex) => {
			const rightRange = rightRanges[rangeIndex];
			return (
				rightRange !== undefined &&
				leftRange.startSec === rightRange.startSec &&
				leftRange.endSec === rightRange.endSec
			);
		})
	);
}

/**
 * Clamp a target playhead into `[0, durationSec]`; a non-finite target (NaN from
 * a bad computation) collapses to 0. Pure so the boundary is unit-testable.
 */
export function clampPlayheadSeconds(
	targetSec: number,
	durationSec: number,
): number {
	if (!Number.isFinite(targetSec)) {
		return 0;
	}
	const upperBound = Number.isFinite(durationSec)
		? Math.max(durationSec, 0)
		: targetSec;
	return Math.min(Math.max(targetSec, 0), upperBound);
}

/**
 * The `currentTime` to write onto a clip for a desired playhead: the target,
 * but clamped a hair short of the clip's own end (a shorter camera stops just
 * before `ended`). A non-finite clip duration (metadata not loaded) applies the
 * raw target. Pure so the clip-clamp is unit-testable.
 */
export function clampTimeIntoClip(
	targetSec: number,
	clipDuration: number,
): number {
	if (!Number.isFinite(clipDuration)) {
		return targetSec;
	}
	return Math.min(targetSec, Math.max(0, clipDuration - CLIP_END_GUARD_SEC));
}

/**
 * Picks the STABLE master camera key: the registered element whose (finite,
 * positive) clip duration is closest to the episode `durationSec`, falling back
 * to the first registered camera when no duration is known yet. Pure so the
 * selection rule is unit-testable.
 *
 * Once chosen from real durations the master is kept (see `resolveMasterElement`);
 * this function never consults `readyState`, so a follower momentarily reaching
 * decodable data first can never usurp the clock mid-playback — the bug that used
 * to drag every camera back to ~0 when the clock silently switched to a camera
 * still at start.
 */
export function selectMasterCameraKey(
	videoElementsByCamera: Map<string, HTMLVideoElement>,
	durationSec: number,
): string | null {
	let firstRegisteredKey: string | null = null;
	let closestKey: string | null = null;
	let closestDistance = Number.POSITIVE_INFINITY;
	for (const [cameraKey, videoElement] of videoElementsByCamera) {
		if (firstRegisteredKey === null) {
			firstRegisteredKey = cameraKey;
		}
		const clipDuration = videoElement.duration;
		if (Number.isFinite(clipDuration) && clipDuration > 0) {
			const distance = Math.abs(clipDuration - durationSec);
			if (distance < closestDistance) {
				closestDistance = distance;
				closestKey = cameraKey;
			}
		}
	}
	return closestKey ?? firstRegisteredKey;
}

export type SyncedMultiCameraPlayback = {
	/**
	 * Returns the STABLE ref callback for a camera's `<video>`. The callback
	 * identity is memoized per camera key, so React registers/deregisters the
	 * element on mount/unmount ONLY — never on the ~60fps playback re-renders,
	 * which would otherwise thrash the element's listeners and repeatedly null
	 * the master key.
	 */
	getVideoElementRef: (
		cameraKey: string,
	) => (videoElement: HTMLVideoElement | null) => void;
	isPlaying: boolean;
	/** True while at least one camera cannot advance the shared clock. */
	isBuffering: boolean;
	/** Episode-relative spans already buffered by every registered camera. */
	bufferedRanges: readonly BufferedTimeRange[];
	/** Episode-relative playhead in seconds, read from the master camera. */
	currentTimeSec: number;
	/** Pause every registered camera and update the shared transport state. */
	pausePlayback: () => void;
	togglePlayback: () => void;
	/** Seek every camera (and the playhead) to an episode-relative time. */
	seekToSeconds: (targetSec: number) => void;
	/**
	 * Toggle the "user is actively scrubbing" guard. While set, the playback
	 * loop leaves `currentTimeSec` and the follower drift-correction alone so a
	 * scrub is never overwritten by the next animation frame.
	 */
	setScrubbing: (isScrubbing: boolean) => void;
};

/**
 * One transport for every camera of an episode, built around a STABLE master
 * clock.
 *
 * Design (fixes three confirmed bugs):
 *   1. Scrubbing moved only one camera. FIX: `seekToSeconds` applies the target
 *      to EVERY registered element and, for any element mid-seek or not-yet-
 *      loaded, re-applies it once the element is ready (a persistent
 *      loadedmetadata/canplay listener plus a one-shot `seeked` listener), so no
 *      camera is left behind.
 *   2. Seek-then-Play jumped back to the start. FIX: the master is picked ONCE
 *      and kept, never switched on transient `readyState`; Play resumes from the
 *      current playhead (`desiredTimeRef`) and only resets to 0 when the master
 *      has actually `ended`.
 *   3. Scrubbing WHILE playing snapped to the front. FIX: while `isScrubbingRef`
 *      is set OR the master reports `seeking`, the rAF loop does NOT overwrite
 *      `currentTimeSec` and does NOT drift-correct; `desiredTimeRef` holds the
 *      scrub target, so playback continues from the scrubbed position.
 *   4. Seeking beyond downloaded media looked frozen while healthy cameras ran
 *      ahead. FIX: any camera entering a buffering handshake pauses every media
 *      element and holds the shared clock until all cameras have both completed
 *      their seek and recovered future data, then resumes from `desiredTimeRef`.
 *
 * `desiredTimeRef` is the single source of truth for the intended playhead: it
 * is the seek/scrub target while paused/seeking, and tracks the live master time
 * while playing — so re-applying it on any element's (re)load (initial buffering
 * OR a quality src swap) always lands every camera on the same frame.
 *
 * `durationSec` is the episode's authoritative duration (from metadata), so the
 * playhead range stays stable even before the clips finish loading.
 */
export function useSyncedMultiCameraPlayback(
	durationSec: number,
): SyncedMultiCameraPlayback {
	const videoElementsByCamera = useRef(new Map<string, HTMLVideoElement>());
	const playbackReadinessByCamera = useRef(
		new Map<string, CameraPlaybackReadiness>(),
	);
	/** Per-camera teardown for the persistent "ready" listeners. */
	const perElementListenerCleanup = useRef(new Map<string, () => void>());
	/** Memoized, referentially-stable ref callback per camera key. */
	const refCallbacksByCamera = useRef(
		new Map<string, (videoElement: HTMLVideoElement | null) => void>(),
	);
	const masterCameraKeyRef = useRef<string | null>(null);
	/** The single source of truth for the intended playhead (see the docblock). */
	const desiredTimeRef = useRef(0);
	const isScrubbingRef = useRef(false);
	const isPlayingRef = useRef(false);
	const isBufferingRef = useRef(false);
	const durationRef = useRef(durationSec);
	const animationFrameRef = useRef<number | null>(null);
	const [isPlaying, setIsPlaying] = useState(false);
	const [isBuffering, setIsBuffering] = useState(false);
	const [bufferedRanges, setBufferedRanges] = useState<BufferedTimeRange[]>([]);
	const [currentTimeSec, setCurrentTimeSec] = useState(0);

	useEffect(() => {
		durationRef.current = durationSec;
	}, [durationSec]);
	useEffect(() => {
		isPlayingRef.current = isPlaying;
	}, [isPlaying]);

	/**
	 * Writes `desiredTimeRef` onto one element, clamped inside the element's own
	 * clip (a shorter camera stops just before its end). Returns whether a seek
	 * was actually requested; redundant writes would restart an in-flight seek.
	 */
	const applyDesiredTimeToElement = useCallback(
		(videoElement: HTMLVideoElement) => {
			const clampedForClip = clampTimeIntoClip(
				desiredTimeRef.current,
				videoElement.duration,
			);
			if (
				Math.abs(videoElement.currentTime - clampedForClip) >
				DESIRED_TIME_REAPPLY_EPSILON_SEC
			) {
				videoElement.currentTime = clampedForClip;
				return true;
			}
			return false;
		},
		[],
	);

	const pauseAllVideos = useCallback(() => {
		for (const videoElement of videoElementsByCamera.current.values()) {
			videoElement.pause();
		}
	}, []);
	const pausePlayback = useCallback(() => {
		pauseAllVideos();
		isPlayingRef.current = false;
		setIsPlaying(false);
	}, [pauseAllVideos]);

	const recomputeCommonBufferedRanges = useCallback(() => {
		const rangesByCamera = Array.from(
			videoElementsByCamera.current.values(),
			readBufferedTimeRanges,
		);
		const nextBufferedRanges = intersectBufferedTimeRanges(rangesByCamera);
		setBufferedRanges((previousBufferedRanges) =>
			bufferedTimeRangesAreEqual(previousBufferedRanges, nextBufferedRanges)
				? previousBufferedRanges
				: nextBufferedRanges,
		);
	}, []);

	/**
	 * Applies the aggregate hold transition immediately, rather than waiting for
	 * React state to flush. Pausing every element matters when a follower stalls:
	 * otherwise a healthy master keeps advancing behind the frozen UI clock.
	 */
	const synchronizeAggregateBufferingState = useCallback(() => {
		const nextIsBuffering = sharedPlaybackIsBuffering(
			playbackReadinessByCamera.current.values(),
		);
		if (nextIsBuffering === isBufferingRef.current) {
			return;
		}
		isBufferingRef.current = nextIsBuffering;
		setIsBuffering(nextIsBuffering);
		if (nextIsBuffering) {
			pauseAllVideos();
			return;
		}
		if (!isPlayingRef.current) {
			return;
		}
		for (const videoElement of videoElementsByCamera.current.values()) {
			applyDesiredTimeToElement(videoElement);
			if (!videoElement.ended) {
				void videoElement.play().catch(() => {});
			}
		}
	}, [applyDesiredTimeToElement, pauseAllVideos]);

	const recordCameraPlaybackEvent = useCallback(
		(
			cameraKey: string,
			videoElement: HTMLVideoElement,
			event: CameraPlaybackReadinessEvent,
		) => {
			const previousReadiness =
				playbackReadinessByCamera.current.get(cameraKey) ??
				INITIAL_CAMERA_PLAYBACK_READINESS;
			playbackReadinessByCamera.current.set(
				cameraKey,
				cameraPlaybackReadinessAfterEvent(
					previousReadiness,
					event,
					videoElement.readyState,
					videoElement.seeking,
				),
			);
			synchronizeAggregateBufferingState();
		},
		[synchronizeAggregateBufferingState],
	);

	/**
	 * Resolves the master element. A master already backed by a real (finite,
	 * positive) clip duration is kept as long as it stays registered — never
	 * switched on transient `readyState`. A master picked before any metadata
	 * loaded (all durations NaN) is only PROVISIONAL: it is re-evaluated on each
	 * call so we UPGRADE to the duration-matched master once real durations are
	 * known, instead of locking onto that NaN-duration first pick.
	 */
	const resolveMasterElement = useCallback((): HTMLVideoElement | null => {
		const videoElements = videoElementsByCamera.current;
		const currentKey = masterCameraKeyRef.current;
		if (currentKey !== null) {
			const existing = videoElements.get(currentKey);
			if (existing === undefined) {
				// The chosen master unregistered; fall through to re-select.
				masterCameraKeyRef.current = null;
			} else if (Number.isFinite(existing.duration) && existing.duration > 0) {
				return existing;
			}
			// Otherwise the current master is a provisional (pre-metadata) pick;
			// fall through so a finite-duration candidate can take over.
		}
		const selectedKey = selectMasterCameraKey(
			videoElements,
			durationRef.current,
		);
		masterCameraKeyRef.current = selectedKey;
		return selectedKey === null
			? null
			: (videoElements.get(selectedKey) ?? null);
	}, []);

	const registerVideoElement = useCallback(
		(cameraKey: string, videoElement: HTMLVideoElement | null) => {
			// Tear down any listeners bound to the element previously at this key.
			const existingCleanup = perElementListenerCleanup.current.get(cameraKey);
			if (existingCleanup !== undefined) {
				existingCleanup();
				perElementListenerCleanup.current.delete(cameraKey);
			}

			if (videoElement === null) {
				videoElementsByCamera.current.delete(cameraKey);
				playbackReadinessByCamera.current.delete(cameraKey);
				if (masterCameraKeyRef.current === cameraKey) {
					masterCameraKeyRef.current = null;
				}
				recomputeCommonBufferedRanges();
				synchronizeAggregateBufferingState();
				return;
			}
			videoElementsByCamera.current.set(cameraKey, videoElement);
			playbackReadinessByCamera.current.set(cameraKey, {
				...INITIAL_CAMERA_PLAYBACK_READINESS,
				isSeeking: videoElement.seeking,
			});

			// On every (re)load — initial buffering, a seek that arrived before
			// metadata, or a quality src swap — snap this element onto the shared
			// desired playhead and, if we are playing, resume it so all cameras
			// stay together. `desiredTimeRef` tracks the live master time while
			// playing, so this re-apply is always toward the correct frame.
			const handleLoadedMetadata = () => {
				applyDesiredTimeToElement(videoElement);
				recomputeCommonBufferedRanges();
				if (
					isPlayingRef.current &&
					!isBufferingRef.current &&
					!videoElement.ended
				) {
					void videoElement.play().catch(() => {});
				}
			};
			const handleProgress = () => {
				recomputeCommonBufferedRanges();
				recordCameraPlaybackEvent(cameraKey, videoElement, "progress");
			};
			const handleWaiting = () => {
				recordCameraPlaybackEvent(cameraKey, videoElement, "waiting");
			};
			const handleStalled = () => {
				recordCameraPlaybackEvent(cameraKey, videoElement, "stalled");
			};
			const handleSeeking = () => {
				recomputeCommonBufferedRanges();
				recordCameraPlaybackEvent(cameraKey, videoElement, "seeking");
			};
			const handleSeeked = () => {
				recomputeCommonBufferedRanges();
				const requestedFollowupSeek = applyDesiredTimeToElement(videoElement);
				recordCameraPlaybackEvent(
					cameraKey,
					videoElement,
					requestedFollowupSeek ? "unbuffered-seek" : "seeked",
				);
			};
			const handleCanPlay = () => {
				const requestedFollowupSeek = applyDesiredTimeToElement(videoElement);
				recomputeCommonBufferedRanges();
				recordCameraPlaybackEvent(
					cameraKey,
					videoElement,
					requestedFollowupSeek ? "unbuffered-seek" : "canplay",
				);
			};
			const handlePlaying = () => {
				recordCameraPlaybackEvent(cameraKey, videoElement, "playing");
			};
			const handleEmptied = () => {
				recomputeCommonBufferedRanges();
				recordCameraPlaybackEvent(cameraKey, videoElement, "emptied");
			};
			videoElement.addEventListener("loadedmetadata", handleLoadedMetadata);
			videoElement.addEventListener("progress", handleProgress);
			videoElement.addEventListener("waiting", handleWaiting);
			videoElement.addEventListener("stalled", handleStalled);
			videoElement.addEventListener("seeking", handleSeeking);
			videoElement.addEventListener("seeked", handleSeeked);
			videoElement.addEventListener("canplay", handleCanPlay);
			videoElement.addEventListener("playing", handlePlaying);
			videoElement.addEventListener("emptied", handleEmptied);
			recomputeCommonBufferedRanges();
			perElementListenerCleanup.current.set(cameraKey, () => {
				videoElement.removeEventListener(
					"loadedmetadata",
					handleLoadedMetadata,
				);
				videoElement.removeEventListener("progress", handleProgress);
				videoElement.removeEventListener("waiting", handleWaiting);
				videoElement.removeEventListener("stalled", handleStalled);
				videoElement.removeEventListener("seeking", handleSeeking);
				videoElement.removeEventListener("seeked", handleSeeked);
				videoElement.removeEventListener("canplay", handleCanPlay);
				videoElement.removeEventListener("playing", handlePlaying);
				videoElement.removeEventListener("emptied", handleEmptied);
			});
		},
		[
			applyDesiredTimeToElement,
			recomputeCommonBufferedRanges,
			recordCameraPlaybackEvent,
			synchronizeAggregateBufferingState,
		],
	);

	const getVideoElementRef = useCallback(
		(cameraKey: string) => {
			const existing = refCallbacksByCamera.current.get(cameraKey);
			if (existing !== undefined) {
				return existing;
			}
			// One stable callback per camera: React only invokes it on mount
			// (register) and unmount (deregister with `null`), never per render.
			const refCallback = (videoElement: HTMLVideoElement | null) => {
				registerVideoElement(cameraKey, videoElement);
			};
			refCallbacksByCamera.current.set(cameraKey, refCallback);
			return refCallback;
		},
		[registerVideoElement],
	);

	const seekToSeconds = useCallback(
		(targetSec: number) => {
			const boundedSec = clampPlayheadSeconds(targetSec, durationSec);
			desiredTimeRef.current = boundedSec;
			// Optimistic: reflect the target immediately so the transport does not
			// wait for a decode round-trip.
			setCurrentTimeSec(boundedSec);
			for (const [
				cameraKey,
				videoElement,
			] of videoElementsByCamera.current.entries()) {
				// A seek already in flight may coalesce this write. The persistent
				// `seeked` listener re-applies the latest desired time before it lets
				// the shared clock resume.
				const clampedForClip = clampTimeIntoClip(
					boundedSec,
					videoElement.duration,
				);
				const seekWillChangeTime =
					Math.abs(videoElement.currentTime - clampedForClip) >
					DESIRED_TIME_REAPPLY_EPSILON_SEC;
				if (
					seekWillChangeTime &&
					!videoHasBufferedTime(videoElement, clampedForClip)
				) {
					recordCameraPlaybackEvent(cameraKey, videoElement, "unbuffered-seek");
				}
				applyDesiredTimeToElement(videoElement);
			}
		},
		[durationSec, applyDesiredTimeToElement, recordCameraPlaybackEvent],
	);

	const togglePlayback = useCallback(() => {
		const videoElements = videoElementsByCamera.current;
		if (videoElements.size === 0) {
			return;
		}
		if (isPlayingRef.current) {
			pausePlayback();
			return;
		}
		const masterVideo = resolveMasterElement();
		// Pressing play after a full play-through restarts from the top; otherwise
		// resume from the CURRENT playhead.
		if (masterVideo?.ended) {
			desiredTimeRef.current = 0;
			setCurrentTimeSec(0);
		}
		// Snap every camera onto the shared playhead before resuming so they start
		// aligned (drift correction then keeps them there).
		for (const videoElement of videoElements.values()) {
			applyDesiredTimeToElement(videoElement);
			if (!isBufferingRef.current) {
				// Muted playback needs no user-gesture grant; ignore autoplay rejects.
				void videoElement.play().catch(() => {});
			}
		}
		isPlayingRef.current = true;
		setIsPlaying(true);
	}, [pausePlayback, resolveMasterElement, applyDesiredTimeToElement]);

	const setScrubbing = useCallback((isScrubbing: boolean) => {
		isScrubbingRef.current = isScrubbing;
	}, []);

	// Drive the playhead from the STABLE master while playing, correcting drift on
	// the followers. Runs only while playing; seeks update the playhead directly.
	useEffect(() => {
		if (!isPlaying) {
			return;
		}
		const advancePlayhead = () => {
			const masterVideo = resolveMasterElement();
			if (masterVideo !== null) {
				if (masterVideo.ended) {
					pauseAllVideos();
					setCurrentTimeSec(masterVideo.currentTime);
					isPlayingRef.current = false;
					setIsPlaying(false);
					// Do not reschedule: playback has stopped.
					return;
				}
				// While the user scrubs, the master is mid-seek, or the master is
				// re-buffering (e.g. reloading after a quality src swap, when its
				// currentTime briefly reads 0), leave the playhead and followers
				// untouched so nothing is overwritten with a stale/garbage time.
				const isBusySeeking =
					isScrubbingRef.current ||
					isBufferingRef.current ||
					masterVideo.seeking ||
					masterVideo.readyState < HTMLMediaElement.HAVE_CURRENT_DATA;
				if (!isBusySeeking) {
					const masterTimeSec = masterVideo.currentTime;
					desiredTimeRef.current = masterTimeSec;
					setCurrentTimeSec(masterTimeSec);
					for (const videoElement of videoElementsByCamera.current.values()) {
						if (videoElement === masterVideo) {
							continue;
						}
						// Compare AND assign against this follower's OWN clip-clamped
						// target. A follower whose clip is shorter than the master is
						// legitimately parked a hair before its own end; comparing to the
						// raw master time would read that as permanent drift and re-seek it
						// every frame for the whole tail.
						const followerTargetSec = clampTimeIntoClip(
							masterTimeSec,
							videoElement.duration,
						);
						if (
							videoElement.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
							!videoElement.seeking &&
							Math.abs(videoElement.currentTime - followerTargetSec) >
								DRIFT_CORRECTION_THRESHOLD_SEC
						) {
							videoElement.currentTime = followerTargetSec;
						}
					}
				}
			}
			animationFrameRef.current = requestAnimationFrame(advancePlayhead);
		};
		animationFrameRef.current = requestAnimationFrame(advancePlayhead);
		return () => {
			if (animationFrameRef.current !== null) {
				cancelAnimationFrame(animationFrameRef.current);
			}
		};
	}, [isPlaying, resolveMasterElement, pauseAllVideos]);

	return {
		getVideoElementRef,
		isPlaying,
		isBuffering,
		bufferedRanges,
		currentTimeSec,
		pausePlayback,
		togglePlayback,
		seekToSeconds,
		setScrubbing,
	};
}

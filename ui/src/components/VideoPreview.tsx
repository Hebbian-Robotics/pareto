import { useCallback, useEffect, useRef, useState } from "react";
import { apiUrl } from "../api/apiUrl";

const POSTER_FRAME_TIME_SECONDS = 0.001;

type VideoPosterPreviewMode = "deferred" | "poster" | "playing";

type VideoPosterLoadState =
	| { kind: "pending" }
	| { kind: "loaded"; videoUrl: string }
	| { kind: "failed"; videoUrl: string };

function resetVideoToPosterFrame(videoElement: HTMLVideoElement): void {
	videoElement.pause();
	if (videoElement.readyState < HTMLMediaElement.HAVE_METADATA) {
		return;
	}
	try {
		videoElement.currentTime = POSTER_FRAME_TIME_SECONDS;
	} catch {
		// A browser may reject a seek while metadata is being replaced. The
		// loaded-metadata callback retries for the current source.
	}
}

/**
 * A lightweight paused-video poster that plays while its parent signals
 * hover/focus. Loading can be deferred for large grids while keeping the same
 * behavior in smaller result sets.
 */
export function VideoPosterPreview({
	previewVideoUrl,
	previewMode,
}: {
	previewVideoUrl: string | null;
	previewMode: VideoPosterPreviewMode;
}) {
	const videoElementRef = useRef<HTMLVideoElement | null>(null);
	const resolvedPreviewVideoUrl =
		previewVideoUrl === null ? null : apiUrl(previewVideoUrl);
	const [videoPosterLoadState, setVideoPosterLoadState] =
		useState<VideoPosterLoadState>({ kind: "pending" });
	const shouldLoadVideo = previewMode !== "deferred";
	const isPlaying = previewMode === "playing";
	const hasLoadedPosterFrame =
		videoPosterLoadState.kind === "loaded" &&
		videoPosterLoadState.videoUrl === resolvedPreviewVideoUrl;
	const previewFailed =
		videoPosterLoadState.kind === "failed" &&
		videoPosterLoadState.videoUrl === resolvedPreviewVideoUrl;

	useEffect(() => {
		if (!shouldLoadVideo) {
			setVideoPosterLoadState({ kind: "pending" });
		}
	}, [shouldLoadVideo]);

	useEffect(() => {
		const videoElement = videoElementRef.current;
		if (videoElement === null) {
			return;
		}
		if (isPlaying) {
			void videoElement.play().catch(() => {
				// Muted hover playback can still be denied by a browser policy. The
				// paused poster remains a complete fallback.
			});
			return;
		}
		resetVideoToPosterFrame(videoElement);
	}, [isPlaying]);

	return (
		<div className="relative h-full w-full overflow-hidden bg-ink-950">
			{resolvedPreviewVideoUrl === null || previewFailed ? (
				<div className="flex h-full items-center justify-center font-mono text-[11px] text-ink-500">
					no preview available
				</div>
			) : shouldLoadVideo ? (
				// Indexed previews are silent robot footage; no caption track exists.
				<video
					ref={videoElementRef}
					src={resolvedPreviewVideoUrl}
					preload="metadata"
					muted
					loop
					playsInline
					onLoadStart={() => setVideoPosterLoadState({ kind: "pending" })}
					onLoadedMetadata={(event) => {
						if (!isPlaying) {
							resetVideoToPosterFrame(event.currentTarget);
						}
					}}
					onLoadedData={(event) => {
						setVideoPosterLoadState({
							kind: "loaded",
							videoUrl: resolvedPreviewVideoUrl,
						});
						if (isPlaying) {
							void event.currentTarget.play().catch(() => {});
						}
					}}
					onError={() =>
						setVideoPosterLoadState({
							kind: "failed",
							videoUrl: resolvedPreviewVideoUrl,
						})
					}
					className={`pointer-events-none h-full w-full object-cover transition-opacity ${
						hasLoadedPosterFrame ? "opacity-100" : "opacity-0"
					}`}
				/>
			) : null}
			{shouldLoadVideo &&
			resolvedPreviewVideoUrl !== null &&
			!previewFailed &&
			!hasLoadedPosterFrame ? (
				<MediaBufferingOverlay label="Loading episode preview" />
			) : null}
			{resolvedPreviewVideoUrl !== null && !previewFailed && !isPlaying ? (
				<span
					aria-hidden="true"
					className="pointer-events-none absolute right-2 bottom-2 flex h-7 w-7 items-center justify-center rounded-full border border-ink-600 bg-ink-950/75 text-ink-200 transition-colors group-hover:border-score-500/50 group-hover:text-score-400"
				>
					<PlayIcon aria-hidden="true" className="h-3 w-3" />
				</span>
			) : null}
		</div>
	);
}

export function MediaBufferingOverlay({ label }: { label: string }) {
	return (
		<div
			role="status"
			aria-label={label}
			className="pointer-events-none absolute inset-0 z-20 flex items-center justify-center bg-ink-950/35"
		>
			<span className="flex h-8 w-8 items-center justify-center rounded-full bg-ink-950/75 shadow-lg">
				<svg
					aria-hidden="true"
					width="18"
					height="18"
					viewBox="0 0 18 18"
					className="motion-safe:animate-spin"
				>
					<circle
						cx="9"
						cy="9"
						r="6.5"
						fill="none"
						stroke="var(--color-ink-600)"
						strokeWidth="2"
					/>
					<path
						d="M9 2.5 A6.5 6.5 0 0 1 15.5 9"
						fill="none"
						stroke="var(--color-mark-400)"
						strokeLinecap="round"
						strokeWidth="2"
					/>
				</svg>
			</span>
		</div>
	);
}

/**
 * Evidence thumbnail that swaps to a muted looping preview clip while its
 * parent signals hover/focus. The video only mounts while active so the
 * results grid never loads clips it does not need.
 */
export function VideoPreview({
	thumbnailUrl,
	previewVideoUrl,
	altText,
	isPlaying,
	onBufferingChange,
}: {
	thumbnailUrl: string;
	previewVideoUrl: string | null;
	altText: string;
	isPlaying: boolean;
	/** Optional readiness signal for a parent coordinating several previews. */
	onBufferingChange?: (isBuffering: boolean) => void;
}) {
	const resolvedThumbnailUrl = apiUrl(thumbnailUrl);
	const resolvedPreviewVideoUrl =
		previewVideoUrl === null ? null : apiUrl(previewVideoUrl);
	const [isBuffering, setIsBuffering] = useState(false);
	const isBufferingRef = useRef(false);
	const bufferingChangeCallbackRef = useRef(onBufferingChange);
	bufferingChangeCallbackRef.current = onBufferingChange;
	const reportBuffering = useCallback((nextIsBuffering: boolean) => {
		if (isBufferingRef.current === nextIsBuffering) {
			return;
		}
		isBufferingRef.current = nextIsBuffering;
		setIsBuffering(nextIsBuffering);
		bufferingChangeCallbackRef.current?.(nextIsBuffering);
	}, []);

	useEffect(() => {
		if (isPlaying && resolvedPreviewVideoUrl !== null) {
			reportBuffering(true);
		} else {
			reportBuffering(false);
		}
	}, [isPlaying, resolvedPreviewVideoUrl, reportBuffering]);

	useEffect(() => {
		onBufferingChange?.(isBufferingRef.current);
		return () => onBufferingChange?.(false);
	}, [onBufferingChange]);

	const reportPlayableWhenReady = useCallback(
		(videoElement: HTMLVideoElement) => {
			if (
				!videoElement.seeking &&
				videoElement.readyState >= HTMLMediaElement.HAVE_FUTURE_DATA
			) {
				reportBuffering(false);
			}
		},
		[reportBuffering],
	);
	const reportBufferingWhenFutureDataIsUnavailable = useCallback(
		(videoElement: HTMLVideoElement) => {
			if (videoElement.readyState < HTMLMediaElement.HAVE_FUTURE_DATA) {
				reportBuffering(true);
			}
		},
		[reportBuffering],
	);

	return (
		<div className="relative h-full w-full overflow-hidden bg-ink-950">
			<img
				src={resolvedThumbnailUrl}
				alt={altText}
				loading="lazy"
				className="h-full w-full object-cover"
			/>
			{isPlaying && resolvedPreviewVideoUrl !== null ? (
				// Preview clips are silent robot footage; no caption track exists.
				<video
					src={resolvedPreviewVideoUrl}
					autoPlay
					muted
					loop
					playsInline
					preload="metadata"
					onLoadStart={() => reportBuffering(true)}
					onWaiting={() => reportBuffering(true)}
					onStalled={(event) =>
						reportBufferingWhenFutureDataIsUnavailable(event.currentTarget)
					}
					onSeeking={(event) =>
						reportBufferingWhenFutureDataIsUnavailable(event.currentTarget)
					}
					onProgress={(event) => reportPlayableWhenReady(event.currentTarget)}
					onCanPlay={(event) => reportPlayableWhenReady(event.currentTarget)}
					onPlaying={(event) => reportPlayableWhenReady(event.currentTarget)}
					onSeeked={(event) => reportPlayableWhenReady(event.currentTarget)}
					className="pointer-events-none absolute inset-0 h-full w-full object-cover"
				/>
			) : null}
			{isPlaying && isBuffering ? (
				<MediaBufferingOverlay label="Loading video preview" />
			) : null}
			{!isPlaying && resolvedPreviewVideoUrl !== null ? (
				<span
					aria-hidden="true"
					className="absolute right-1.5 bottom-1.5 flex h-5 w-5 items-center justify-center rounded-full bg-ink-950/70"
				>
					<PlayIcon aria-hidden="true" className="h-2.5 w-2.5 text-ink-200" />
				</span>
			) : null}
		</div>
	);
}

import { PlayIcon } from "@radix-ui/react-icons";

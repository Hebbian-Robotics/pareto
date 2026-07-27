import type { FrameHitDto } from "../client/types.gen";
import { formatScoreForDisplay, formatTimestampLabel } from "../lib/formatters";

/**
 * The pareto signature motif: a time track with one evidence tick per frame
 * hit at its true position, a fingerprint of where the match lives in the
 * episode. Expanded into a full axis in FrameTimeline.
 */
export function HitTickTrack({
	frames,
	durationSecs,
}: {
	frames: readonly FrameHitDto[];
	durationSecs: number;
}) {
	if (durationSecs <= 0) {
		return null;
	}
	return (
		<div
			aria-hidden="true"
			className="relative h-1 w-full rounded-full bg-ink-700"
		>
			{frames.map((frameHit) => (
				<span
					key={frameHit.frame_id}
					title={`${formatTimestampLabel(frameHit.t_sec)} · ${formatScoreForDisplay(frameHit.score)}`}
					className="absolute top-1/2 h-2.5 w-0.5 -translate-y-1/2 rounded-sm bg-score-500"
					style={{
						left: `${Math.min(100, (frameHit.t_sec / durationSecs) * 100)}%`,
					}}
				/>
			))}
		</div>
	);
}

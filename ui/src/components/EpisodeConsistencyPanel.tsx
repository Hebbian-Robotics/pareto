import type { ReactNode } from "react";
import { describeApiError } from "../api/apiErrors";
import type { EpisodeConsistencyDetailDto } from "../client/types.gen";
import { consistencyMetricLabel } from "../lib/consistencyMetric";
import { formatScoreForDisplay } from "../lib/formatters";
import type { ConsistencyOutlierReason } from "../state/viewState";
import { SurfaceSection } from "./SurfaceSection";

function PanelShell({ children }: { children: ReactNode }) {
	return (
		<SurfaceSection
			title="Episode quality signals"
			description="Review automated flags and localized anomaly ranges."
			initiallyOpen={false}
			tone="alert"
		>
			<div className="flex flex-col gap-3">{children}</div>
		</SurfaceSection>
	);
}

function formatSpanRange(startSec: number, endSec: number): string {
	if (endSec - startSec < 0.05) {
		return `${startSec.toFixed(1)}s`;
	}
	return `${startSec.toFixed(1)}–${endSec.toFixed(1)}s`;
}

/**
 * Why the dataset-level consistency report surfaced this episode, stated up front so the panel
 * never contradicts the list that linked here. The dataset-level flags and
 * visual deviation drove the ranking, and several of them (duration, visual
 * deviation, low-side IQR outliers) describe the whole episode, so they have no
 * single moment to localize below.
 */
function OutlierReasonBanner({ reason }: { reason: ConsistencyOutlierReason }) {
	const flagLabels = [...reason.trajectoryFlags, ...reason.endpointFlags].map(
		consistencyMetricLabel,
	);
	const reasonSummary =
		flagLabels.length > 0
			? `Flagged: ${flagLabels.join(", ")}`
			: "Flagged as a visual outlier";
	return (
		<p className="text-xs">
			<span className="text-alert-400">{reasonSummary}</span>
			<span className="text-ink-400">
				{" · visual deviation "}
				{formatScoreForDisplay(reason.visualDeviation)}
			</span>
		</p>
	);
}

/**
 * Shown when the per-episode `/consistency` read localizes no time span. With a
 * threaded outlier reason this is honest about WHY (a visual/whole-episode
 * metric has no single instant); without one — an episode opened directly in
 * Viewer — it makes no claim about the norm.
 */
function NoLocalizedSpanNote({
	reason,
}: {
	reason: ConsistencyOutlierReason | undefined;
}) {
	if (reason === undefined) {
		return (
			<p className="text-xs text-ink-300">
				No trajectory anomalies were localized in this episode.
			</p>
		);
	}
	return (
		<p className="text-xs text-ink-300">
			No single time span to highlight — this episode was flagged on a visual or
			whole-episode metric (e.g. duration or visual deviation), not a moment in
			the trajectory.
		</p>
	);
}

/**
 * The Viewer-tab evidence panel for one episode. It ALWAYS states why the episode
 * was surfaced (the threaded dataset-level reason), then overlays whatever
 * localized anomaly spans the per-episode `/consistency` read found — each a chip
 * that seeks the player to its start. When no span localizes (a visual or
 * whole-episode metric), it says so honestly instead of claiming the episode
 * tracks the dataset norm. Handles its own loading/unavailable states so the
 * Viewer keeps working when the index has no series for this episode.
 */
export function EpisodeConsistencyPanel({
	detail,
	isError,
	error,
	reason,
	onSeekToSeconds,
}: {
	detail: EpisodeConsistencyDetailDto | undefined;
	isError: boolean;
	error: unknown;
	/** Why the dataset-level consistency report surfaced this episode; absent
	 * when the episode was opened directly in Viewer. */
	reason?: ConsistencyOutlierReason;
	onSeekToSeconds: (startSec: number) => void;
}) {
	if (isError) {
		const describedError = describeApiError(error);
		const isSeriesUnavailable =
			describedError.errorCode === "series_unavailable";
		return (
			<PanelShell>
				{reason ? <OutlierReasonBanner reason={reason} /> : null}
				<p className="text-xs text-ink-400">
					{isSeriesUnavailable
						? "Trajectory localization isn't available for this episode — the index has no joint series to analyze."
						: describedError.message}
				</p>
			</PanelShell>
		);
	}

	if (detail === undefined) {
		return (
			<PanelShell>
				{reason ? <OutlierReasonBanner reason={reason} /> : null}
				<p className="font-mono text-[11px] text-ink-400">
					localizing anomalies…
				</p>
			</PanelShell>
		);
	}

	return (
		<PanelShell>
			{reason ? <OutlierReasonBanner reason={reason} /> : null}

			{detail.segments.length > 0 ? (
				<>
					<div className="flex flex-col gap-1.5">
						<span className="microlabel text-ink-500">flagged sections</span>
						<div className="flex flex-wrap gap-1">
							{detail.flags.map((flag) => (
								<span
									key={flag}
									title={flag}
									className="inline-flex items-center rounded border border-alert-500/40 bg-alert-500/10 px-1.5 py-0.5 font-mono text-[10px] text-alert-400"
								>
									{consistencyMetricLabel(flag)}
								</span>
							))}
						</div>
					</div>

					<div className="flex flex-col gap-1.5">
						<span className="microlabel text-ink-500">click to seek</span>
						<ul className="flex flex-col gap-1">
							{detail.segments.map((segment) => (
								<li
									key={`${segment.metric}-${segment.start_sec}-${segment.end_sec}`}
								>
									<button
										type="button"
										onClick={() => onSeekToSeconds(segment.start_sec)}
										title={segment.detail}
										className="flex w-full items-baseline gap-2 rounded border border-ink-700 bg-ink-900 px-2 py-1 text-left transition-colors hover:border-alert-500/50"
									>
										<span className="font-mono text-[11px] font-semibold text-alert-400">
											{consistencyMetricLabel(segment.metric)}
										</span>
										<span className="font-mono text-[10px] text-ink-400 tabular-nums">
											{formatSpanRange(segment.start_sec, segment.end_sec)}
										</span>
										<span className="min-w-0 flex-1 truncate text-[11px] text-ink-300">
											{segment.detail}
										</span>
									</button>
								</li>
							))}
						</ul>
					</div>
				</>
			) : (
				<NoLocalizedSpanNote reason={reason} />
			)}
		</PanelShell>
	);
}

import { apiUrl } from "../api/apiUrl";
import type { DatasetHitDto, FrameHitDto } from "../client/types.gen";
import { displayDatasetName } from "../lib/datasetDisplayNames";
import {
	formatCount,
	formatScoreForDisplay,
	formatTimestampLabel,
} from "../lib/formatters";
import { CameraChip, ScoreBadge } from "./Badge";

const EVIDENCE_THUMBS_SHOWN = 5;
const CAMERA_CHIPS_SHOWN = 3;

/**
 * Flatten evidence frames across the dataset's top episodes (best episodes
 * first, best frames first within each), capped at the strip width.
 */
function collectEvidenceFrames(
	datasetHit: DatasetHitDto,
): readonly FrameHitDto[] {
	const evidenceFrames: FrameHitDto[] = [];
	for (const episodeHit of datasetHit.episodes) {
		for (const frameHit of episodeHit.frames) {
			evidenceFrames.push(frameHit);
			if (evidenceFrames.length >= EVIDENCE_THUMBS_SHOWN) {
				return evidenceFrames;
			}
		}
	}
	return evidenceFrames;
}

/** Union of cameras across the evidence episodes, in first-seen order. */
function collectCameras(datasetHit: DatasetHitDto): readonly string[] {
	const seenCameras = new Set<string>();
	for (const episodeHit of datasetHit.episodes) {
		for (const cameraKey of episodeHit.cameras) {
			seenCameras.add(cameraKey);
		}
	}
	return [...seenCameras];
}

/**
 * One ranked dataset in the datasets-mode grid: a strip of evidence thumbnails
 * pulled from its best episodes, the dataset id, how many episodes matched, and
 * a labeled match-score footer (same treatment as EpisodeCard). The whole card
 * is a drill-in affordance — clicking pins the scope to this dataset, switches
 * back to episode search, and re-runs the same query inside it.
 */
export function DatasetResultCard({
	datasetHit,
	onDrillIn,
}: {
	datasetHit: DatasetHitDto;
	onDrillIn: () => void;
}) {
	const evidenceFrames = collectEvidenceFrames(datasetHit);
	const cameras = collectCameras(datasetHit);
	const camerasShown = cameras.slice(0, CAMERA_CHIPS_SHOWN);
	const camerasOverflowCount = cameras.length - camerasShown.length;
	const matchingEpisodeCount = datasetHit.matching_episode_count;

	return (
		<article className="group relative flex flex-col overflow-hidden rounded-lg border border-ink-700 bg-ink-900 transition-colors hover:border-score-500/60">
			{/* Stretched drill-in affordance; the visible cue below echoes it. */}
			<button
				type="button"
				onClick={onDrillIn}
				aria-label={`Search episodes in ${displayDatasetName(datasetHit.dataset)}`}
				title={`Search episodes in ${displayDatasetName(datasetHit.dataset)}`}
				className="absolute inset-0 cursor-pointer"
			/>

			{evidenceFrames.length > 0 ? (
				<div
					className="grid gap-px bg-ink-950"
					style={{
						gridTemplateColumns: `repeat(${evidenceFrames.length}, minmax(0, 1fr))`,
					}}
				>
					{evidenceFrames.map((frameHit) => (
						<img
							key={frameHit.frame_id}
							src={apiUrl(frameHit.thumb_url)}
							alt={`Evidence frame at ${formatTimestampLabel(frameHit.t_sec)}`}
							title={`${formatTimestampLabel(frameHit.t_sec)} · ${formatScoreForDisplay(frameHit.score)}`}
							loading="lazy"
							className="h-20 w-full object-cover"
						/>
					))}
				</div>
			) : (
				<div className="flex h-20 w-full items-center justify-center bg-ink-950 font-mono text-xs text-ink-500">
					no evidence frames
				</div>
			)}

			<div className="flex flex-col gap-2 p-3">
				<h3
					className="min-w-0 truncate font-mono text-sm font-semibold text-ink-100"
					title={displayDatasetName(datasetHit.dataset)}
				>
					{displayDatasetName(datasetHit.dataset)}
				</h3>
				<p className="text-xs text-ink-300 tabular-nums">
					<span className="text-score-400">
						{formatCount(matchingEpisodeCount)}
					</span>{" "}
					episode{matchingEpisodeCount === 1 ? "" : "s"} match
				</p>
				{camerasShown.length > 0 ? (
					<div className="flex flex-wrap items-center gap-1.5">
						{camerasShown.map((cameraKey) => (
							<CameraChip key={cameraKey} cameraKey={cameraKey} />
						))}
						{camerasOverflowCount > 0 ? (
							<span className="font-mono text-[10px] text-ink-500">
								+{camerasOverflowCount}
							</span>
						) : null}
					</div>
				) : null}
				<span className="microlabel flex items-center gap-1 text-ink-500 transition-colors group-hover:text-score-300">
					search its episodes
					<ArrowRightIcon
						aria-hidden="true"
						className="transition-transform group-hover:translate-x-0.5"
					/>
				</span>
				{/* Footer: how strongly the dataset matched the query, clearly labeled. */}
				<div className="flex items-center justify-between border-t border-ink-800 pt-2">
					<span className="microlabel text-ink-400">match</span>
					<ScoreBadge score={datasetHit.score} />
				</div>
			</div>
		</article>
	);
}

import { ArrowRightIcon } from "@radix-ui/react-icons";

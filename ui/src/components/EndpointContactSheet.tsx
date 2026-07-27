import { useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { apiUrl } from "../api/apiUrl";
import { contactSheetQueryOptions } from "../api/queries";
import type {
	ContactSheetEpisodeDto,
	ContactSheetResponse,
} from "../client/types.gen";
import { formatEpisodeLabel, formatScoreForDisplay } from "../lib/formatters";
import type { ConsistencyOutlierReason } from "../state/viewState";
import { ErrorBanner } from "./ErrorBanner";

/**
 * Endpoint contact sheet: every indexed episode's paired FIRST and LAST frame
 * for one camera, ranked by how unusual the episode's start/end looks for the
 * dataset. Scanning the pairs surfaces episodes that begin or end off-pattern
 * (a mis-grasp, a different start pose, an unfinished fold); clicking one opens
 * it in the viewer's consistency lens for a closer look and flagging.
 */

/** Episodes shown before the "show all" control expands the full ranking. */
const DEFAULT_VISIBLE_EPISODES = 48;

/** The endpoint frames for one episode restricted to the selected camera. */
function cameraFramesOf(episode: ContactSheetEpisodeDto, camera: string) {
	return episode.cameras.find((entry) => entry.camera === camera) ?? null;
}

/** The dominant endpoint signal, so the viewer localizes the worse end. */
function dominantEndpointFlag(episode: ContactSheetEpisodeDto): string {
	return episode.visual_end_deviation >= episode.visual_start_deviation
		? "visual_end"
		: "visual_start";
}

function EndpointPair({
	episode,
	camera,
	onOpen,
}: {
	episode: ContactSheetEpisodeDto;
	camera: string;
	onOpen: () => void;
}) {
	const frames = cameraFramesOf(episode, camera);
	return (
		<li>
			<button
				type="button"
				onClick={onOpen}
				aria-label={`Open ${formatEpisodeLabel(episode.episode_index)}`}
				className="group flex w-full flex-col gap-1.5 rounded-lg border border-ink-700 bg-ink-900 p-2 text-left transition-colors hover:border-ink-500"
			>
				<div className="grid grid-cols-2 gap-1">
					{frames === null ? (
						<div className="col-span-2 flex aspect-video items-center justify-center rounded border border-ink-700 bg-ink-950 font-mono text-[10px] text-ink-500">
							no frame for this camera
						</div>
					) : (
						<>
							<figure className="relative m-0 aspect-video overflow-hidden rounded border border-ink-700 bg-ink-950">
								<img
									src={apiUrl(frames.first_thumb_url)}
									alt={`${formatEpisodeLabel(episode.episode_index)} first frame`}
									loading="lazy"
									className="h-full w-full object-cover"
								/>
								<figcaption className="absolute left-1 top-1 rounded bg-ink-950/70 px-1 font-mono text-[9px] text-ink-300">
									first
								</figcaption>
							</figure>
							<figure className="relative m-0 aspect-video overflow-hidden rounded border border-ink-700 bg-ink-950">
								<img
									src={apiUrl(frames.last_thumb_url)}
									alt={`${formatEpisodeLabel(episode.episode_index)} last frame`}
									loading="lazy"
									className="h-full w-full object-cover"
								/>
								<figcaption className="absolute left-1 top-1 rounded bg-ink-950/70 px-1 font-mono text-[9px] text-ink-300">
									last
								</figcaption>
							</figure>
						</>
					)}
				</div>
				<div className="flex items-baseline justify-between gap-2">
					<span className="font-mono text-[11px] font-semibold text-ink-100">
						{formatEpisodeLabel(episode.episode_index)}
					</span>
					<span className="flex items-baseline gap-1 font-mono text-[10px] tabular-nums">
						<span className="microlabel text-ink-500">endpoint dev</span>
						<span className="text-mark-400">
							{formatScoreForDisplay(episode.endpoint_deviation)}
						</span>
					</span>
				</div>
			</button>
		</li>
	);
}

function ContactSheetBody({
	sheet,
	onOpenEpisode,
}: {
	sheet: ContactSheetResponse;
	onOpenEpisode: (
		datasetId: string,
		episodeIndex: number,
		reason: ConsistencyOutlierReason,
	) => void;
}) {
	const [selectedCamera, setSelectedCamera] = useState(
		() => sheet.cameras[0] ?? "",
	);
	const [showAll, setShowAll] = useState(false);

	// The active camera can vanish if the query refetches a different dataset;
	// fall back to the first available one.
	const activeCamera = useMemo(() => {
		if (sheet.cameras.includes(selectedCamera)) {
			return selectedCamera;
		}
		return sheet.cameras[0] ?? "";
	}, [sheet.cameras, selectedCamera]);

	if (sheet.episodes.length === 0) {
		return (
			<p className="border-l-2 border-ink-700 px-4 py-3 text-sm text-ink-400">
				No indexed episodes to show endpoints for.
			</p>
		);
	}

	const visibleEpisodes = showAll
		? sheet.episodes
		: sheet.episodes.slice(0, DEFAULT_VISIBLE_EPISODES);

	return (
		<div className="flex flex-col gap-3">
			<div className="flex flex-wrap items-center gap-x-4 gap-y-2">
				{sheet.cameras.length > 1 ? (
					<label
						htmlFor="contact-sheet-camera"
						className="flex items-center gap-1.5 text-xs text-ink-400"
					>
						<span className="microlabel">camera</span>
						<select
							id="contact-sheet-camera"
							value={activeCamera}
							onChange={(event) => setSelectedCamera(event.target.value)}
							className="rounded-md border border-ink-700 bg-ink-900 px-2 py-1 font-mono text-xs text-ink-200 outline-none focus:border-mark-500/70"
						>
							{sheet.cameras.map((camera) => (
								<option key={camera} value={camera}>
									{camera}
								</option>
							))}
						</select>
					</label>
				) : null}
				<span className="font-mono text-[11px] text-ink-500 tabular-nums">
					{sheet.episodes.length} episodes · ranked by endpoint deviation
				</span>
			</div>

			<ul className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-6">
				{visibleEpisodes.map((episode) => (
					<EndpointPair
						key={episode.episode_index}
						episode={episode}
						camera={activeCamera}
						onOpen={() =>
							onOpenEpisode(sheet.dataset, episode.episode_index, {
								trajectoryFlags: [],
								endpointFlags: [dominantEndpointFlag(episode)],
								visualDeviation: episode.endpoint_deviation,
								combinedOutlierScore: episode.endpoint_deviation,
							})
						}
					/>
				))}
			</ul>

			{!showAll && sheet.episodes.length > DEFAULT_VISIBLE_EPISODES ? (
				<button
					type="button"
					onClick={() => setShowAll(true)}
					className="self-center rounded-md border border-ink-700 bg-ink-900 px-3 py-1.5 font-mono text-xs text-ink-300 transition-colors hover:border-ink-500 hover:text-ink-100"
				>
					show all {sheet.episodes.length}
				</button>
			) : null}
		</div>
	);
}

export function EndpointContactSheet({
	datasetId,
	exactTask,
	onOpenEpisode,
}: {
	datasetId: string;
	exactTask: string | null;
	onOpenEpisode: (
		datasetId: string,
		episodeIndex: number,
		reason: ConsistencyOutlierReason,
	) => void;
}) {
	const contactSheetQuery = useQuery(
		contactSheetQueryOptions({ datasetId, exactTask }),
	);

	if (contactSheetQuery.isError) {
		return (
			<ErrorBanner
				error={contactSheetQuery.error}
				title="Could not load the contact sheet"
			/>
		);
	}
	if (contactSheetQuery.data === undefined) {
		return (
			<div className="h-40 rounded-lg border border-ink-700 bg-ink-900 motion-safe:animate-pulse" />
		);
	}
	return (
		<ContactSheetBody
			sheet={contactSheetQuery.data}
			onOpenEpisode={onOpenEpisode}
		/>
	);
}

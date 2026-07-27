import { ArrowRightIcon } from "@radix-ui/react-icons";
import { apiUrl } from "../api/apiUrl";
import type {
	EpisodeClusterGroupDto,
	PreviewFrameDto,
} from "../client/types.gen";
import { displayDatasetName } from "../lib/datasetDisplayNames";
import { formatCount, formatEpisodeLabel } from "../lib/formatters";
import { DatasetChip } from "./Badge";
import type { EpisodeCardPreviewFrameState } from "./episodeCardModel";

const CLUSTER_FILMSTRIP_FRAME_COUNT = 4;

function ClusterRepresentativeFrame({
	frame,
	clusterGroup,
}: {
	frame: PreviewFrameDto;
	clusterGroup: EpisodeClusterGroupDto;
}) {
	const groupLabel =
		clusterGroup.kind === "cluster"
			? `cluster ${clusterGroup.cluster_id}`
			: "unclustered episodes";
	return (
		<img
			src={apiUrl(frame.thumb_url)}
			alt={`Representative frame for ${groupLabel} in ${displayDatasetName(clusterGroup.dataset_id)}`}
			loading="lazy"
			className="h-full w-full object-cover transition-transform duration-300 motion-safe:group-hover:scale-[1.02]"
		/>
	);
}

function ClusterCardMedia({
	clusterGroup,
	previewFrameState,
}: {
	clusterGroup: EpisodeClusterGroupDto;
	previewFrameState: EpisodeCardPreviewFrameState;
}) {
	if (previewFrameState.kind === "loading") {
		return (
			<div className="aspect-video bg-ink-800 motion-safe:animate-pulse" />
		);
	}
	if (
		previewFrameState.kind === "unavailable" ||
		previewFrameState.frames.length === 0
	) {
		return (
			<div className="flex aspect-video items-center justify-center bg-ink-950 px-4 font-mono text-[10px] text-ink-500">
				Representative frame unavailable
			</div>
		);
	}

	const [primaryFrame, ...remainingFrames] = previewFrameState.frames;
	if (primaryFrame === undefined) {
		return null;
	}
	const filmstripFrames = remainingFrames.slice(
		0,
		CLUSTER_FILMSTRIP_FRAME_COUNT,
	);
	return (
		<>
			<div className="aspect-video overflow-hidden bg-ink-950">
				<ClusterRepresentativeFrame
					frame={primaryFrame}
					clusterGroup={clusterGroup}
				/>
			</div>
			{filmstripFrames.length === 0 ? null : (
				<div
					className="grid gap-px bg-ink-950"
					style={{
						gridTemplateColumns: `repeat(${filmstripFrames.length}, minmax(0, 1fr))`,
					}}
				>
					{filmstripFrames.map((frame) => (
						<img
							key={frame.frame_id}
							src={apiUrl(frame.thumb_url)}
							alt=""
							loading="lazy"
							className="h-11 w-full object-cover opacity-75 transition-opacity group-hover:opacity-100"
						/>
					))}
				</div>
			)}
		</>
	);
}

export function EpisodeClusterCard({
	clusterGroup,
	clusterOrder,
	datasetChipLabel,
	previewFrameState,
	onOpen,
}: {
	clusterGroup: EpisodeClusterGroupDto;
	clusterOrder: number;
	datasetChipLabel: string | null;
	previewFrameState: EpisodeCardPreviewFrameState;
	onOpen: () => void;
}) {
	const isNoiseGroup = clusterGroup.kind === "noise";
	// Clusters are task-scoped, so the task is the human-meaningful headline;
	// the cluster number stays as the secondary identifier.
	const clusterTask =
		clusterGroup.kind === "cluster" ? (clusterGroup.task ?? null) : null;
	const groupTitle = isNoiseGroup
		? "Unclustered"
		: (clusterTask ?? `Cluster ${clusterGroup.cluster_id}`);
	const episodeCountLabel = `${formatCount(clusterGroup.episode_count)} ${
		clusterGroup.episode_count === 1 ? "episode" : "episodes"
	}`;
	const groupDetailLabel =
		clusterGroup.kind === "cluster" && clusterTask !== null
			? `Cluster ${clusterGroup.cluster_id} · ${episodeCountLabel}`
			: episodeCountLabel;
	const actionLabel = isNoiseGroup
		? "Review nearest-cluster outliers"
		: "Open centroid sequence";
	const accessibleGroupTitle =
		datasetChipLabel === null
			? groupTitle
			: `${groupTitle} in ${displayDatasetName(datasetChipLabel)}`;

	return (
		<article
			className={`group relative flex flex-col overflow-hidden rounded-lg border bg-ink-900 transition-colors has-[>button:focus-visible]:ring-2 has-[>button:focus-visible]:ring-mark-500/80 ${
				isNoiseGroup
					? "border-dashed border-ink-600 hover:border-ink-400"
					: "border-score-500/30 hover:border-score-400/70"
			}`}
		>
			<button
				type="button"
				onClick={onOpen}
				aria-label={`Open ${accessibleGroupTitle}, ${episodeCountLabel}`}
				className="absolute inset-0 z-[1] cursor-pointer"
			/>

			<div className="relative">
				<ClusterCardMedia
					clusterGroup={clusterGroup}
					previewFrameState={previewFrameState}
				/>
				<div
					className={`pointer-events-none absolute top-2 left-2 z-10 rounded-md border px-2 py-1 font-mono text-[10px] font-semibold uppercase tracking-wider shadow-lg backdrop-blur-sm ${
						isNoiseGroup
							? "border-ink-500/80 bg-ink-950/85 text-ink-300"
							: "border-score-400/70 bg-score-500/90 text-ink-950"
					}`}
				>
					{isNoiseGroup ? "noise" : String(clusterOrder).padStart(2, "0")}
				</div>
			</div>

			<div className="flex flex-1 flex-col gap-3 p-4">
				<div className="flex items-start justify-between gap-3">
					<div className="min-w-0">
						{datasetChipLabel === null ? null : (
							<div className="mb-2">
								<DatasetChip datasetId={datasetChipLabel} />
							</div>
						)}
						<h3
							title={clusterTask ?? undefined}
							className="line-clamp-2 font-mono text-sm font-semibold text-ink-100"
						>
							{groupTitle}
						</h3>
						<p className="mt-1 text-sm text-ink-400">{groupDetailLabel}</p>
					</div>
					<span className="shrink-0 font-mono text-[10px] text-ink-500">
						{formatEpisodeLabel(clusterGroup.representative_episode_index)}
					</span>
				</div>
				<div className="mt-auto flex items-center justify-between gap-3 border-t border-ink-800 pt-3">
					<span className="font-mono text-[10px] text-ink-400">
						{actionLabel}
					</span>
					<ArrowRightIcon
						aria-hidden="true"
						className="shrink-0 text-score-400 transition-transform group-hover:translate-x-0.5"
					/>
				</div>
			</div>
		</article>
	);
}

import { useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { similarEpisodesQueryOptions } from "../api/queries";
import type { DatasetSummary } from "../client/types.gen";
import { displayDatasetName } from "../lib/datasetDisplayNames";
import { formatCount } from "../lib/formatters";
import { isDatasetSummarySearchable } from "../lib/scopeSearchability";
import { EpisodeCard, EpisodeCardSkeleton } from "./EpisodeCard";
import { ErrorBanner } from "./ErrorBanner";
import { buildSimilarEpisodeCardModel } from "./episodeCardModel";
import { SurfaceSection } from "./SurfaceSection";

export const SIMILAR_EPISODE_LIMIT = 6;
const SIMILAR_EPISODE_SKELETON_KEYS = [
	"first-neighbor",
	"second-neighbor",
	"third-neighbor",
] as const;

function SimilarEpisodeCardSkeleton() {
	return <EpisodeCardSkeleton />;
}

/**
 * Visual-neighbor browser for the current episode. EpisodeView starts the
 * default bounded request in the background; opening this disclosure reuses
 * that cached result. Selecting another target dataset starts a separate query.
 */
export function SimilarEpisodesPanel({
	datasetId,
	episodeIndex,
	datasetSummaries,
	exactTask,
	onOpenEpisode,
}: {
	datasetId: string;
	episodeIndex: number;
	datasetSummaries: readonly DatasetSummary[];
	exactTask: string | null;
	onOpenEpisode: (datasetId: string, episodeIndex: number) => void;
}) {
	const [againstDatasetId, setAgainstDatasetId] = useState<string | null>(null);
	const compatibleTargetDatasets = useMemo(() => {
		const sourceDatasetSummary = datasetSummaries.find(
			(datasetSummary) => datasetSummary.id === datasetId,
		);
		if (sourceDatasetSummary?.embedding_model_id == null) {
			return [];
		}
		return datasetSummaries.filter(
			(datasetSummary) =>
				datasetSummary.id !== datasetId &&
				isDatasetSummarySearchable(datasetSummary) &&
				datasetSummary.embedding_model_id ===
					sourceDatasetSummary.embedding_model_id,
		);
	}, [datasetId, datasetSummaries]);

	useEffect(() => {
		if (
			againstDatasetId !== null &&
			!compatibleTargetDatasets.some(
				(datasetSummary) => datasetSummary.id === againstDatasetId,
			)
		) {
			setAgainstDatasetId(null);
		}
	}, [againstDatasetId, compatibleTargetDatasets]);

	const similarEpisodesQuery = useQuery({
		...similarEpisodesQueryOptions({
			datasetId,
			episodeIndex,
			againstDatasetId,
			limit: SIMILAR_EPISODE_LIMIT,
			exactTask,
		}),
	});
	const similarEpisodesResponse = similarEpisodesQuery.data;
	const targetDatasetId =
		similarEpisodesResponse?.against ??
		similarEpisodesResponse?.dataset ??
		againstDatasetId ??
		datasetId;
	const neighbors = similarEpisodesResponse?.neighbors ?? [];

	const panelBody = (() => {
		if (similarEpisodesQuery.isError) {
			return (
				<div className="flex flex-col gap-3">
					<ErrorBanner
						error={similarEpisodesQuery.error}
						title="Could not find similar episodes"
					/>
					<div>
						<button
							type="button"
							onClick={() => void similarEpisodesQuery.refetch()}
							className="rounded-md border border-ink-600 px-3 py-1.5 font-mono text-xs text-ink-200 transition-colors hover:border-ink-400 hover:text-ink-100"
						>
							Retry
						</button>
					</div>
				</div>
			);
		}
		if (similarEpisodesResponse === undefined) {
			return (
				<div role="status">
					<span className="sr-only">Finding similar episodes…</span>
					<div className="grid grid-cols-[repeat(auto-fill,minmax(300px,1fr))] gap-4">
						{SIMILAR_EPISODE_SKELETON_KEYS.map((skeletonKey) => (
							<SimilarEpisodeCardSkeleton key={skeletonKey} />
						))}
					</div>
				</div>
			);
		}
		if (neighbors.length === 0) {
			return (
				<p className="border-l-2 border-ink-700 px-4 py-3 text-sm text-ink-400">
					No similar episodes were found in{" "}
					{displayDatasetName(targetDatasetId)}.
				</p>
			);
		}
		return (
			<div className="grid grid-cols-[repeat(auto-fill,minmax(300px,1fr))] gap-4">
				{neighbors.map((neighbor) => {
					const episodeCard = buildSimilarEpisodeCardModel(
						targetDatasetId,
						neighbor,
					);
					return (
						<EpisodeCard
							key={`${targetDatasetId}#${neighbor.episode_index}`}
							episodeCard={episodeCard}
							annotationKeys={[]}
							datasetChipLabel={
								targetDatasetId === datasetId ? null : targetDatasetId
							}
							selection={null}
							onOpenEpisode={() =>
								onOpenEpisode(targetDatasetId, neighbor.episode_index)
							}
						/>
					);
				})}
			</div>
		);
	})();

	return (
		<SurfaceSection
			title="Similar episodes"
			description="Find episodes with similar visual content and appearance."
			initiallyOpen={false}
		>
			<div className="flex flex-col gap-4">
				<div className="flex flex-wrap items-center justify-between gap-3">
					<p className="font-mono text-[11px] text-ink-500">
						{similarEpisodesResponse === undefined
							? "Ranking full-episode visual similarity…"
							: `${formatCount(neighbors.length)} nearest in ${displayDatasetName(targetDatasetId)}`}
					</p>
					{compatibleTargetDatasets.length > 0 ? (
						<label className="flex items-center gap-1.5 text-xs text-ink-400">
							<span className="microlabel">compare against</span>
							<select
								value={againstDatasetId ?? ""}
								onChange={(event) =>
									setAgainstDatasetId(event.target.value || null)
								}
								className="max-w-52 rounded-md border border-ink-700 bg-ink-900 px-2 py-1 font-mono text-xs text-ink-200 outline-none focus:border-mark-500/70"
							>
								<option value="">
									this dataset · {displayDatasetName(datasetId)}
								</option>
								{compatibleTargetDatasets.map((datasetSummary) => (
									<option key={datasetSummary.id} value={datasetSummary.id}>
										{displayDatasetName(datasetSummary.id)}
									</option>
								))}
							</select>
						</label>
					) : null}
				</div>
				{panelBody}
			</div>
		</SurfaceSection>
	);
}

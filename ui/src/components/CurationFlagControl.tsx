import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
	clearEpisodeCurationFlagMutation,
	setEpisodeCurationFlagMutation,
} from "../client/@tanstack/react-query.gen";
import type { EpisodeCurationFlagDto } from "../client/types.gen";
import { useAccess } from "../state/accessContext";

const CURATION_FLAG_OPTIONS: readonly EpisodeCurationFlagDto[] = [
	"good",
	"bad",
	"needs-review",
	"flagged-outlier",
];

function curationFlagLabel(flag: EpisodeCurationFlagDto): string {
	switch (flag) {
		case "good":
			return "good";
		case "bad":
			return "bad";
		case "needs-review":
			return "review";
		case "flagged-outlier":
			return "outlier";
	}
}

function curationFlagActiveClassName(flag: EpisodeCurationFlagDto): string {
	switch (flag) {
		case "good":
			return "border-score-500/70 bg-score-500/20 text-score-300";
		case "bad":
			return "border-alert-500/70 bg-alert-500/20 text-alert-300";
		case "needs-review":
			return "border-mark-500/70 bg-mark-500/20 text-mark-300";
		case "flagged-outlier":
			return "border-violet-400/70 bg-violet-400/20 text-violet-200";
	}
}

function CurationFlagBadge({ flag }: { flag: EpisodeCurationFlagDto }) {
	return (
		<span
			className={`rounded-md border px-2 py-0.5 font-mono text-[9px] font-semibold ${curationFlagActiveClassName(flag)}`}
		>
			{curationFlagLabel(flag)}
		</span>
	);
}

/**
 * Mutually-exclusive episode curation controls. Clicking the active flag
 * clears it; clicking another replaces it through the typed server endpoint.
 */
export function CurationFlagControl({
	datasetId,
	episodeIndex,
	currentFlag,
	compact = false,
}: {
	datasetId: string;
	episodeIndex: number;
	currentFlag: EpisodeCurationFlagDto | null;
	compact?: boolean;
}) {
	const { canCurate } = useAccess();
	const queryClient = useQueryClient();
	const setFlagMutation = useMutation(setEpisodeCurationFlagMutation());
	const clearFlagMutation = useMutation(clearEpisodeCurationFlagMutation());
	const isPending = setFlagMutation.isPending || clearFlagMutation.isPending;

	const invalidateEpisodeCurationReads = () => {
		for (const operationId of [
			"browseEpisodes",
			"searchFrames",
			"getEpisodeDetail",
			"listAnnotations",
		]) {
			void queryClient.invalidateQueries({ queryKey: [{ _id: operationId }] });
		}
	};

	if (!canCurate) {
		return currentFlag === null ? null : (
			<CurationFlagBadge flag={currentFlag} />
		);
	}

	return (
		<fieldset
			aria-label={`Curation flag for episode ${episodeIndex}`}
			className={`flex flex-wrap items-center ${compact ? "gap-0.5" : "gap-1"}`}
		>
			{CURATION_FLAG_OPTIONS.map((flag) => {
				const isActive = currentFlag === flag;
				return (
					<button
						key={flag}
						type="button"
						disabled={isPending}
						aria-pressed={isActive}
						title={isActive ? `Clear ${flag} flag` : `Mark ${flag}`}
						onClick={() => {
							if (isActive) {
								clearFlagMutation.mutate(
									{
										path: {
											dataset_id: datasetId,
											episode_index: episodeIndex,
										},
									},
									{ onSuccess: invalidateEpisodeCurationReads },
								);
								return;
							}
							setFlagMutation.mutate(
								{
									path: {
										dataset_id: datasetId,
										episode_index: episodeIndex,
									},
									body: { flag },
								},
								{ onSuccess: invalidateEpisodeCurationReads },
							);
						}}
						className={`rounded-md border font-mono font-semibold transition-colors disabled:cursor-wait disabled:opacity-50 ${
							compact ? "px-1.5 py-0.5 text-[8px]" : "px-2 py-1 text-[9px]"
						} ${
							isActive
								? curationFlagActiveClassName(flag)
								: "border-ink-600 bg-ink-950/80 text-ink-400 hover:border-ink-400 hover:text-ink-200"
						}`}
					>
						{curationFlagLabel(flag)}
					</button>
				);
			})}
		</fieldset>
	);
}

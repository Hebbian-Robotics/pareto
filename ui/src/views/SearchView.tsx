import { useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import {
	datasetAnnotationsQueryOptions,
	datasetDetailQueryOptions,
	datasetSearchQueryOptions,
	searchResultsQueryOptions,
} from "../api/queries";
import type { DatasetSummary } from "../client/types.gen";
import { CenteredNoticeCard } from "../components/CenteredNoticeCard";
import { DatasetResultCard } from "../components/DatasetResultCard";
import { EpisodeCard, EpisodeCardSkeleton } from "../components/EpisodeCard";
import { ErrorBanner } from "../components/ErrorBanner";
import { buildSearchEpisodeCardModel } from "../components/episodeCardModel";
import { SearchModeToggle } from "../components/SearchModeToggle";
import { groupAnnotationKeysByEpisode } from "../lib/annotations";
import { assertUnreachableVariant } from "../lib/assertUnreachable";
import { displayDatasetName } from "../lib/datasetDisplayNames";
import { datasetStatusForViewing } from "../lib/datasetReadiness";
import { formatCount, formatScoreForDisplay } from "../lib/formatters";
import {
	isDatasetSummarySearchable,
	isScopeSearchable,
} from "../lib/scopeSearchability";
import {
	type ActiveScope,
	selectedDatasetIdsOfScope,
	singleDatasetIdOfScope,
} from "../state/activeScopeContext";
import { useEpisodeSelection } from "../state/episodeSelectionContext";
import type {
	SearchFilters,
	SearchMode,
	SubmittedSearch,
} from "../state/viewState";

const SKELETON_CARD_KEYS = [
	"skeleton-card-1",
	"skeleton-card-2",
	"skeleton-card-3",
	"skeleton-card-4",
	"skeleton-card-5",
	"skeleton-card-6",
];

const SUGGESTED_TASKS_SHOWN = 6;

const MIN_SCORE_SLIDER_MAX = 0.5;
const MIN_SCORE_SLIDER_STEP = 0.005;
const MIN_SCORE_COMMIT_DEBOUNCE_MS = 300;

const filterInputClassName =
	"rounded-md border border-ink-700 bg-ink-900 px-2 py-1 font-mono text-xs text-ink-200 outline-none focus:border-mark-500/70";

/** Text filter that only commits on Enter or blur, to avoid per-keystroke searches. */
function CommittedTextFilterInput({
	inputId,
	value,
	onCommit,
	placeholder,
}: {
	inputId: string;
	value: string;
	onCommit: (committedValue: string) => void;
	placeholder: string;
}) {
	const [draftValue, setDraftValue] = useState(value);
	useEffect(() => {
		setDraftValue(value);
	}, [value]);
	return (
		<input
			id={inputId}
			type="text"
			value={draftValue}
			onChange={(event) => setDraftValue(event.target.value)}
			onBlur={() => onCommit(draftValue)}
			onKeyDown={(event) => {
				if (event.key === "Enter") {
					event.preventDefault();
					onCommit(draftValue);
				}
			}}
			placeholder={placeholder}
			className={`${filterInputClassName} w-44`}
		/>
	);
}

/** Positive-integer filter committed on Enter or blur; invalid input reverts. */
function CommittedNumberFilterInput({
	inputId,
	value,
	onCommit,
}: {
	inputId: string;
	value: number;
	onCommit: (committedValue: number) => void;
}) {
	const [draftText, setDraftText] = useState(String(value));
	useEffect(() => {
		setDraftText(String(value));
	}, [value]);
	const commitDraft = () => {
		const parsedValue = Number(draftText);
		if (Number.isInteger(parsedValue) && parsedValue > 0) {
			onCommit(parsedValue);
		} else {
			setDraftText(String(value));
		}
	};
	return (
		<input
			id={inputId}
			type="number"
			inputMode="numeric"
			min="1"
			value={draftText}
			onChange={(event) => setDraftText(event.target.value)}
			onBlur={commitDraft}
			onKeyDown={(event) => {
				if (event.key === "Enter") {
					event.preventDefault();
					commitDraft();
				}
			}}
			className={`${filterInputClassName} w-20`}
		/>
	);
}

/**
 * Native range slider for the `min_score` threshold. The dragged value is held
 * locally and committed (debounced) to the search filters so we refetch once
 * the user settles rather than per pixel. The live value reads out in the mint
 * machine-evidence voice, three decimals.
 */
function MinMatchSlider({
	value,
	onCommit,
}: {
	value: number;
	onCommit: (nextValue: number) => void;
}) {
	const [draftValue, setDraftValue] = useState(value);
	const onCommitRef = useRef(onCommit);
	useEffect(() => {
		onCommitRef.current = onCommit;
	}, [onCommit]);
	// Reflect programmatic resets (e.g. the empty-state "clear threshold").
	useEffect(() => {
		setDraftValue(value);
	}, [value]);
	// Debounce the commit so dragging doesn't fire a request per step.
	useEffect(() => {
		if (draftValue === value) {
			return;
		}
		const timerId = window.setTimeout(() => {
			onCommitRef.current(draftValue);
		}, MIN_SCORE_COMMIT_DEBOUNCE_MS);
		return () => window.clearTimeout(timerId);
	}, [draftValue, value]);
	return (
		<label
			htmlFor="filter-min-score"
			className="flex items-center gap-1.5 text-xs text-ink-400"
		>
			<span className="microlabel">min match</span>
			<input
				id="filter-min-score"
				type="range"
				min={0}
				max={MIN_SCORE_SLIDER_MAX}
				step={MIN_SCORE_SLIDER_STEP}
				value={draftValue}
				onChange={(event) => setDraftValue(Number(event.target.value))}
				aria-valuetext={formatScoreForDisplay(draftValue)}
				className="h-1 w-28 cursor-pointer appearance-none rounded-full bg-ink-700 accent-score-500"
			/>
			<span className="w-10 font-mono text-[11px] text-score-400 tabular-nums">
				{formatScoreForDisplay(draftValue)}
			</span>
		</label>
	);
}

function SearchSkeletonGrid() {
	return (
		<div className="grid grid-cols-[repeat(auto-fill,minmax(300px,1fr))] gap-4">
			{SKELETON_CARD_KEYS.map((skeletonKey) => (
				<EpisodeCardSkeleton key={skeletonKey} />
			))}
		</div>
	);
}

function NotIndexedNotice({
	dataset,
	onNavigateToDatasets,
}: {
	dataset: DatasetSummary;
	onNavigateToDatasets: () => void;
}) {
	const statusForViewing = datasetStatusForViewing(dataset);
	switch (statusForViewing) {
		case "unindexed":
			return (
				<CenteredNoticeCard
					title={`${displayDatasetName(dataset.id)} is not indexed yet`}
					body="Index the dataset to embed its frames and make them searchable."
					actionLabel="Go to datasets"
					onAction={onNavigateToDatasets}
				/>
			);
		case "indexing":
			return (
				<CenteredNoticeCard
					title={`${displayDatasetName(dataset.id)} will be available soon`}
					body="Search will open when indexing finishes."
					actionLabel="View datasets"
					onAction={onNavigateToDatasets}
				/>
			);
		case "failed":
			return (
				<CenteredNoticeCard
					title={`Indexing failed for ${displayDatasetName(dataset.id)}`}
					body="Retry indexing from the datasets page."
					actionLabel="Go to datasets"
					onAction={onNavigateToDatasets}
				/>
			);
		case "indexed":
			return null;
		default:
			return assertUnreachableVariant(statusForViewing);
	}
}

/** Dataset-ready hero for a single-dataset scope: its stats and task chips. */
function SingleDatasetHero({
	datasetSummary,
	suggestedTasks,
	onSubmitSearch,
}: {
	datasetSummary: DatasetSummary;
	suggestedTasks: readonly string[];
	onSubmitSearch: (queryText: string) => void;
}) {
	return (
		<section className="mx-auto mt-12 flex max-w-2xl flex-col items-center gap-4 text-center">
			<div>
				<h1 className="font-mono text-xl font-semibold text-ink-100">
					{displayDatasetName(datasetSummary.id)}
				</h1>
			</div>
			<dl className="flex flex-wrap justify-center gap-x-6 gap-y-2 font-mono text-xs text-ink-300 tabular-nums">
				<div className="flex items-baseline gap-1.5">
					<dt className="microlabel text-ink-500">episodes</dt>
					<dd>
						{datasetSummary.total_episodes === null ||
						datasetSummary.total_episodes === undefined
							? "—"
							: formatCount(datasetSummary.total_episodes)}
					</dd>
				</div>
				<div className="flex items-baseline gap-1.5">
					<dt className="microlabel text-ink-500">frames indexed</dt>
					<dd>
						{datasetSummary.total_frames_indexed === null ||
						datasetSummary.total_frames_indexed === undefined
							? "—"
							: formatCount(datasetSummary.total_frames_indexed)}
					</dd>
				</div>
				<div className="flex items-baseline gap-1.5">
					<dt className="microlabel text-ink-500">cameras</dt>
					<dd>{datasetSummary.cameras_indexed?.length ?? "—"}</dd>
				</div>
				{datasetSummary.embedding_model_id === null ||
				datasetSummary.embedding_model_id === undefined ? null : (
					<div className="flex items-baseline gap-1.5">
						<dt className="microlabel text-ink-500">model</dt>
						<dd>{datasetSummary.embedding_model_id}</dd>
					</div>
				)}
			</dl>
			{suggestedTasks.length > 0 ? (
				<div className="flex flex-col items-center gap-2">
					<p className="microlabel text-ink-500">
						or start from a dataset task
					</p>
					<div className="flex flex-wrap justify-center gap-1.5">
						{suggestedTasks.map((taskText) => (
							<button
								key={taskText}
								type="button"
								onClick={() => onSubmitSearch(taskText)}
								title={taskText}
								className="max-w-64 truncate rounded-md border border-ink-700 px-3 py-1 text-xs text-ink-300 transition-colors hover:border-score-500/60 hover:text-score-300"
							>
								{taskText}
							</button>
						))}
					</div>
				</div>
			) : null}
		</section>
	);
}

/**
 * Aggregate hero for a multi-dataset scope: totals over every complete or
 * checkpoint-searchable dataset (all scope), or the selected subset (list).
 */
function MultiDatasetHero({
	scope,
	datasetSummaries,
}: {
	scope: ActiveScope;
	datasetSummaries: readonly DatasetSummary[];
}) {
	const selectedDatasetIds = selectedDatasetIdsOfScope(scope);
	const scopedDatasets =
		scope.kind === "all"
			? datasetSummaries.filter(isDatasetSummarySearchable)
			: datasetSummaries.filter(
					(dataset) =>
						selectedDatasetIds.includes(dataset.id) &&
						isDatasetSummarySearchable(dataset),
				);
	const totalEpisodes = scopedDatasets.reduce(
		(runningTotal, dataset) => runningTotal + (dataset.total_episodes ?? 0),
		0,
	);
	const totalFramesIndexed = scopedDatasets.reduce(
		(runningTotal, dataset) =>
			runningTotal + (dataset.total_frames_indexed ?? 0),
		0,
	);
	const heading =
		scope.kind === "all"
			? "all datasets"
			: `${formatCount(scopedDatasets.length)} datasets`;
	const scopeNote =
		scope.kind === "all"
			? "Searching across every compatible dataset at once. Pick datasets in the top bar to narrow the scope."
			: "Searching across the selected datasets. Adjust the selection in the top bar.";
	return (
		<section className="mx-auto mt-12 flex max-w-2xl flex-col items-center gap-4 text-center">
			<div>
				<h1 className="font-mono text-xl font-semibold text-ink-100">
					{heading}
				</h1>
			</div>
			<dl className="flex flex-wrap justify-center gap-x-6 gap-y-2 font-mono text-xs text-ink-300 tabular-nums">
				<div className="flex items-baseline gap-1.5">
					<dt className="microlabel text-ink-500">datasets</dt>
					<dd>{formatCount(scopedDatasets.length)}</dd>
				</div>
				<div className="flex items-baseline gap-1.5">
					<dt className="microlabel text-ink-500">episodes</dt>
					<dd>{formatCount(totalEpisodes)}</dd>
				</div>
				<div className="flex items-baseline gap-1.5">
					<dt className="microlabel text-ink-500">frames indexed</dt>
					<dd>{formatCount(totalFramesIndexed)}</dd>
				</div>
			</dl>
			<p className="max-w-md text-sm text-ink-400">{scopeNote}</p>
		</section>
	);
}

/**
 * The episode-mode results surface: dataset-ready hero before the first query,
 * then a filter row plus a ranked grid of episode cards with evidence frames.
 * In the all-datasets scope results can span datasets, so cards carry a dataset
 * chip and each opened episode carries its own dataset id.
 */
function EpisodeSearchResults({
	activeScope,
	datasetSummaries,
	submittedSearch,
	filters,
	onFiltersChange,
	onSubmitSearch,
	onOpenEpisode,
	onNavigateToDatasets,
}: {
	activeScope: ActiveScope;
	datasetSummaries: readonly DatasetSummary[];
	submittedSearch: SubmittedSearch | null;
	filters: SearchFilters;
	onFiltersChange: (filters: SearchFilters) => void;
	onSubmitSearch: (queryText: string) => void;
	onOpenEpisode: (
		datasetId: string,
		episodeIndex: number,
		scoreFromSearch: number,
	) => void;
	onNavigateToDatasets: () => void;
}) {
	const { isEpisodeSelected, toggleEpisodeSelection } = useEpisodeSelection();

	const singleDatasetId = singleDatasetIdOfScope(activeScope);
	const singleDatasetSummary =
		singleDatasetId === null
			? null
			: (datasetSummaries.find((dataset) => dataset.id === singleDatasetId) ??
				null);

	const isSearchRunnable =
		submittedSearch !== null &&
		isScopeSearchable(activeScope, datasetSummaries);

	const searchQuery = useQuery({
		...searchResultsQueryOptions({
			scope: activeScope,
			datasetSummaries,
			queryText: submittedSearch?.queryText ?? "",
			filters,
		}),
		enabled: isSearchRunnable,
	});
	const datasetDetailQuery = useQuery({
		...datasetDetailQueryOptions(singleDatasetId ?? "none"),
		enabled: singleDatasetId !== null,
	});
	// Annotations are a per-dataset concept, so they only load (and only show
	// on cards) in the single-dataset scope; cross-dataset results omit them.
	const annotationsQuery = useQuery({
		...datasetAnnotationsQueryOptions(singleDatasetId ?? "none"),
		enabled:
			singleDatasetId !== null &&
			singleDatasetSummary !== null &&
			isDatasetSummarySearchable(singleDatasetSummary),
	});
	const annotationKeysByEpisode = useMemo(
		() =>
			groupAnnotationKeysByEpisode(annotationsQuery.data?.annotations ?? []),
		[annotationsQuery.data],
	);

	// Scope-specific readiness gates and pre-search heroes. Both scopes fall
	// through to the shared results surface once a search has been submitted.
	if (activeScope.kind === "one") {
		if (singleDatasetSummary === null) {
			return (
				<CenteredNoticeCard
					title="Pick a dataset"
					body="Choose a dataset in the top bar, or manage datasets to index a new one."
					actionLabel="Go to datasets"
					onAction={onNavigateToDatasets}
				/>
			);
		}
		if (!isDatasetSummarySearchable(singleDatasetSummary)) {
			return (
				<NotIndexedNotice
					dataset={singleDatasetSummary}
					onNavigateToDatasets={onNavigateToDatasets}
				/>
			);
		}
		if (submittedSearch === null) {
			return (
				<SingleDatasetHero
					datasetSummary={singleDatasetSummary}
					suggestedTasks={(datasetDetailQuery.data?.tasks ?? []).slice(
						0,
						SUGGESTED_TASKS_SHOWN,
					)}
					onSubmitSearch={onSubmitSearch}
				/>
			);
		}
	} else if (activeScope.kind === "all" || activeScope.kind === "list") {
		if (!isScopeSearchable(activeScope, datasetSummaries)) {
			return activeScope.kind === "all" ? (
				<CenteredNoticeCard
					title="No datasets are indexed yet"
					body="Index at least one dataset to search across all of them."
					actionLabel="Go to datasets"
					onAction={onNavigateToDatasets}
				/>
			) : (
				<CenteredNoticeCard
					title="Some selected datasets aren't indexed"
					body="Every selected dataset must be indexed to search the subset. Deselect the unindexed ones in the top bar, or index them first."
					actionLabel="Go to datasets"
					onAction={onNavigateToDatasets}
				/>
			);
		}
		if (submittedSearch === null) {
			return (
				<MultiDatasetHero
					scope={activeScope}
					datasetSummaries={datasetSummaries}
				/>
			);
		}
	} else {
		return assertUnreachableVariant(activeScope);
	}

	// Unreachable: both scope branches return their hero when there is no query.
	// The guard narrows `submittedSearch` for the results surface below.
	if (submittedSearch === null) {
		return null;
	}

	const cameraOptions =
		singleDatasetSummary?.cameras_indexed ??
		datasetDetailQuery.data?.cameras_indexed ??
		[];
	const searchResponse = searchQuery.data;
	const distinctDatasetCount =
		searchResponse === undefined
			? 0
			: new Set(searchResponse.episodes.map((episodeHit) => episodeHit.dataset))
					.size;
	// Chips only earn their space when results actually span multiple datasets.
	const showDatasetChips =
		(activeScope.kind === "all" || activeScope.kind === "list") &&
		distinctDatasetCount > 1;
	// Selection/export is single-dataset only, so cards are selectable only then.
	const isSingleDatasetScope = activeScope.kind === "one";
	const summaryText =
		searchResponse === undefined
			? ""
			: `${distinctDatasetCount > 1 ? `${formatCount(distinctDatasetCount)} datasets · ` : ""}${formatCount(searchResponse.episodes.length)} episodes · ${formatCount(searchResponse.total_frame_hits)} frame hits`;

	return (
		<div className="flex flex-col gap-4">
			<div className="flex flex-wrap items-center gap-x-4 gap-y-2">
				{isSingleDatasetScope ? (
					<label
						htmlFor="filter-camera"
						className="flex items-center gap-1.5 text-xs text-ink-400"
					>
						<span className="microlabel">camera</span>
						<select
							id="filter-camera"
							value={filters.cameraKey ?? ""}
							onChange={(event) =>
								onFiltersChange({
									...filters,
									cameraKey:
										event.target.value === "" ? null : event.target.value,
								})
							}
							className={filterInputClassName}
						>
							<option value="">all</option>
							{cameraOptions.map((cameraKey) => (
								<option key={cameraKey} value={cameraKey}>
									{cameraKey}
								</option>
							))}
						</select>
					</label>
				) : null}
				<label
					htmlFor="filter-task-contains"
					className="flex items-center gap-1.5 text-xs text-ink-400"
				>
					<span className="microlabel">task contains</span>
					<CommittedTextFilterInput
						inputId="filter-task-contains"
						value={filters.taskContains}
						onCommit={(committedValue) =>
							onFiltersChange({
								...filters,
								taskContains: committedValue,
								exactTask: null,
							})
						}
						placeholder="e.g. sponge"
					/>
				</label>
				<label className="inline-flex cursor-pointer items-center gap-2 rounded border border-ink-700 px-2 py-1 font-mono text-[10px] text-ink-300">
					<input
						type="checkbox"
						checked={filters.flaggedOnly}
						onChange={(event) =>
							onFiltersChange({
								...filters,
								flaggedOnly: event.target.checked,
							})
						}
						className="accent-mark-500"
					/>
					flagged only
				</label>
				<MinMatchSlider
					value={filters.minScore}
					onCommit={(nextValue) =>
						onFiltersChange({ ...filters, minScore: nextValue })
					}
				/>
				<details className="group">
					<summary className="microlabel cursor-pointer list-none rounded px-1 py-0.5 text-ink-400 transition-colors hover:text-ink-200">
						advanced{" "}
						<span
							aria-hidden="true"
							className="inline-block transition-transform group-open:rotate-90"
						>
							›
						</span>
					</summary>
					<span className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-2">
						<label
							htmlFor="filter-limit-episodes"
							className="flex items-center gap-1.5 text-xs text-ink-400"
						>
							<span className="microlabel">episodes</span>
							<CommittedNumberFilterInput
								inputId="filter-limit-episodes"
								value={filters.limitEpisodes}
								onCommit={(committedValue) =>
									onFiltersChange({ ...filters, limitEpisodes: committedValue })
								}
							/>
						</label>
						<label
							htmlFor="filter-frames-per-episode"
							className="flex items-center gap-1.5 text-xs text-ink-400"
						>
							<span className="microlabel">frames / episode</span>
							<CommittedNumberFilterInput
								inputId="filter-frames-per-episode"
								value={filters.framesPerEpisode}
								onCommit={(committedValue) =>
									onFiltersChange({
										...filters,
										framesPerEpisode: committedValue,
									})
								}
							/>
						</label>
					</span>
				</details>
				<span className="ml-auto font-mono text-[11px] text-ink-400 tabular-nums">
					{searchQuery.isFetching ? "searching…" : summaryText}
				</span>
			</div>

			<p className="text-[11px] text-ink-500">
				Cross-modal scores run small — a strong match is often ~0.1–0.3.
			</p>

			{searchQuery.isError ? (
				<ErrorBanner error={searchQuery.error} title="Search failed" />
			) : searchResponse === undefined ? (
				<SearchSkeletonGrid />
			) : searchResponse.episodes.length === 0 ? (
				filters.flaggedOnly ? (
					<section className="mx-auto mt-12 max-w-md text-center">
						<p className="font-mono text-sm text-ink-200">
							No flagged episodes matched this search.
						</p>
						<button
							type="button"
							onClick={() =>
								onFiltersChange({ ...filters, flaggedOnly: false })
							}
							className="mt-3 rounded-md border border-mark-500/50 px-3 py-1.5 font-mono text-xs text-mark-300 transition-colors hover:bg-mark-500/10"
						>
							Show all episodes
						</button>
					</section>
				) : filters.minScore > 0 ? (
					<section className="mx-auto mt-12 max-w-md text-center">
						<p className="font-mono text-sm text-ink-200">
							No episodes above{" "}
							<span className="text-score-400">
								{formatScoreForDisplay(filters.minScore)}
							</span>
							.
						</p>
						<p className="mt-2 text-sm text-ink-400">
							Lower the min-match threshold to see more results.
						</p>
						<button
							type="button"
							onClick={() => onFiltersChange({ ...filters, minScore: 0 })}
							className="mt-3 rounded-md border border-score-500/50 px-3 py-1.5 font-mono text-xs text-score-300 transition-colors hover:bg-score-500/10"
						>
							Clear threshold
						</button>
					</section>
				) : (
					<section className="mx-auto mt-12 max-w-md text-center">
						<p className="font-mono text-sm text-ink-200">
							No episodes matched “{submittedSearch.queryText}”.
						</p>
						<p className="mt-2 text-sm text-ink-400">
							Try a broader query, or clear the camera and task filters.
						</p>
					</section>
				)
			) : (
				<div
					className={`grid grid-cols-[repeat(auto-fill,minmax(300px,1fr))] gap-4 ${
						searchQuery.isFetching ? "opacity-60 transition-opacity" : ""
					}`}
				>
					{searchResponse.episodes.map((episodeHit) => (
						<EpisodeCard
							key={`${episodeHit.dataset}#${episodeHit.episode_index}`}
							episodeCard={buildSearchEpisodeCardModel(episodeHit)}
							annotationKeys={
								isSingleDatasetScope
									? (annotationKeysByEpisode.get(episodeHit.episode_index) ??
										[])
									: []
							}
							datasetChipLabel={showDatasetChips ? episodeHit.dataset : null}
							selection={
								isSingleDatasetScope
									? {
											isSelected: isEpisodeSelected(episodeHit.episode_index),
											onToggleSelection: () =>
												toggleEpisodeSelection(episodeHit.episode_index),
										}
									: null
							}
							onOpenEpisode={() =>
								onOpenEpisode(
									episodeHit.dataset,
									episodeHit.episode_index,
									episodeHit.score,
								)
							}
						/>
					))}
				</div>
			)}
		</div>
	);
}

/** Pre-query hero for datasets mode: what ranking datasets does, per scope. */
function DatasetsModePrompt({
	scope,
	datasetSummaries,
}: {
	scope: ActiveScope;
	datasetSummaries: readonly DatasetSummary[];
}) {
	const searchableDatasetCount = datasetSummaries.filter(
		isDatasetSummarySearchable,
	).length;
	const selectedDatasetCount = selectedDatasetIdsOfScope(scope).length;
	const heading =
		scope.kind === "one"
			? displayDatasetName(scope.datasetId)
			: scope.kind === "list"
				? `${formatCount(selectedDatasetCount)} datasets`
				: "all datasets";
	const promptNote =
		scope.kind === "one"
			? "Score how well this dataset matches a query, then open it to search its episodes."
			: scope.kind === "list"
				? `Rank the ${formatCount(selectedDatasetCount)} selected datasets by how well their episodes match your query, then drill into the best one.`
				: `Rank ${formatCount(searchableDatasetCount)} searchable dataset${
						searchableDatasetCount === 1 ? "" : "s"
					} by how well their episodes match your query, then drill into the best one.`;
	return (
		<section className="mx-auto mt-12 flex max-w-2xl flex-col items-center gap-4 text-center">
			<div>
				<h1 className="font-mono text-xl font-semibold text-ink-100">
					{heading}
				</h1>
			</div>
			<p className="max-w-md text-sm text-ink-400">{promptNote}</p>
		</section>
	);
}

/**
 * The datasets-mode results surface: with ~100 datasets, rank whole datasets by
 * how well their best episodes match, then drill into one. The min-match slider
 * applies a dataset-level threshold; clicking a card hands off to episode search
 * inside that dataset for the same query. Readiness gates mirror episode mode.
 */
function DatasetSearchResults({
	activeScope,
	datasetSummaries,
	submittedSearch,
	filters,
	onFiltersChange,
	onDrillIntoDataset,
	onNavigateToDatasets,
}: {
	activeScope: ActiveScope;
	datasetSummaries: readonly DatasetSummary[];
	submittedSearch: SubmittedSearch | null;
	filters: SearchFilters;
	onFiltersChange: (filters: SearchFilters) => void;
	onDrillIntoDataset: (datasetId: string) => void;
	onNavigateToDatasets: () => void;
}) {
	const singleDatasetId = singleDatasetIdOfScope(activeScope);
	const singleDatasetSummary =
		singleDatasetId === null
			? null
			: (datasetSummaries.find((dataset) => dataset.id === singleDatasetId) ??
				null);

	const isSearchRunnable =
		submittedSearch !== null &&
		isScopeSearchable(activeScope, datasetSummaries);

	const datasetSearchQuery = useQuery({
		...datasetSearchQueryOptions({
			scope: activeScope,
			datasetSummaries,
			queryText: submittedSearch?.queryText ?? "",
			filters,
		}),
		enabled: isSearchRunnable,
	});

	// Scope-specific readiness gates, mirroring episode mode. Both scopes fall
	// through to the shared results surface once a search has been submitted.
	if (activeScope.kind === "one") {
		if (singleDatasetSummary === null) {
			return (
				<CenteredNoticeCard
					title="Pick a dataset"
					body="Choose a dataset in the top bar, or manage datasets to index a new one."
					actionLabel="Go to datasets"
					onAction={onNavigateToDatasets}
				/>
			);
		}
		if (!isDatasetSummarySearchable(singleDatasetSummary)) {
			return (
				<NotIndexedNotice
					dataset={singleDatasetSummary}
					onNavigateToDatasets={onNavigateToDatasets}
				/>
			);
		}
	} else if (activeScope.kind === "all" || activeScope.kind === "list") {
		if (!isScopeSearchable(activeScope, datasetSummaries)) {
			return activeScope.kind === "all" ? (
				<CenteredNoticeCard
					title="No datasets are indexed yet"
					body="Index at least one dataset to rank across all of them."
					actionLabel="Go to datasets"
					onAction={onNavigateToDatasets}
				/>
			) : (
				<CenteredNoticeCard
					title="Some selected datasets aren't indexed"
					body="Every selected dataset must be indexed to rank the subset. Deselect the unindexed ones in the top bar, or index them first."
					actionLabel="Go to datasets"
					onAction={onNavigateToDatasets}
				/>
			);
		}
	} else {
		return assertUnreachableVariant(activeScope);
	}

	if (submittedSearch === null) {
		return (
			<DatasetsModePrompt
				scope={activeScope}
				datasetSummaries={datasetSummaries}
			/>
		);
	}

	const searchResponse = datasetSearchQuery.data;
	const summaryText =
		searchResponse === undefined
			? ""
			: `${formatCount(searchResponse.total_dataset_hits)} dataset${
					searchResponse.total_dataset_hits === 1 ? "" : "s"
				} matched`;

	return (
		<div className="flex flex-col gap-4">
			<div className="flex flex-wrap items-center gap-x-4 gap-y-2">
				<MinMatchSlider
					value={filters.minScore}
					onCommit={(nextValue) =>
						onFiltersChange({ ...filters, minScore: nextValue })
					}
				/>
				<span className="ml-auto font-mono text-[11px] text-ink-400 tabular-nums">
					{datasetSearchQuery.isFetching ? "searching…" : summaryText}
				</span>
			</div>

			<p className="text-[11px] text-ink-500">
				Cross-modal scores run small — a strong match is often ~0.1–0.3.
			</p>

			{datasetSearchQuery.isError ? (
				<ErrorBanner
					error={datasetSearchQuery.error}
					title="Dataset search failed"
				/>
			) : searchResponse === undefined ? (
				<SearchSkeletonGrid />
			) : searchResponse.datasets.length === 0 ? (
				filters.minScore > 0 ? (
					<section className="mx-auto mt-12 max-w-md text-center">
						<p className="font-mono text-sm text-ink-200">
							No datasets above{" "}
							<span className="text-score-400">
								{formatScoreForDisplay(filters.minScore)}
							</span>
							.
						</p>
						<p className="mt-2 text-sm text-ink-400">
							Lower the min-match threshold to rank more datasets.
						</p>
						<button
							type="button"
							onClick={() => onFiltersChange({ ...filters, minScore: 0 })}
							className="mt-3 rounded-md border border-score-500/50 px-3 py-1.5 font-mono text-xs text-score-300 transition-colors hover:bg-score-500/10"
						>
							Clear threshold
						</button>
					</section>
				) : (
					<section className="mx-auto mt-12 max-w-md text-center">
						<p className="font-mono text-sm text-ink-200">
							No datasets matched “{submittedSearch.queryText}”.
						</p>
						<p className="mt-2 text-sm text-ink-400">
							Broaden the query to rank more datasets.
						</p>
					</section>
				)
			) : (
				<div
					className={`grid grid-cols-[repeat(auto-fill,minmax(300px,1fr))] gap-4 ${
						datasetSearchQuery.isFetching ? "opacity-60 transition-opacity" : ""
					}`}
				>
					{searchResponse.datasets.map((datasetHit) => (
						<DatasetResultCard
							key={datasetHit.dataset}
							datasetHit={datasetHit}
							onDrillIn={() => onDrillIntoDataset(datasetHit.dataset)}
						/>
					))}
				</div>
			)}
		</div>
	);
}

/**
 * Search entry point: a mode toggle over the shared query box, then the ranked
 * results for the active mode. Episodes ranks episodes within the scope;
 * datasets ranks whole datasets and drills into one on click. With no datasets
 * registered at all neither mode can search, so we surface the register prompt.
 */
export function SearchView({
	searchMode,
	onSearchModeChange,
	onDrillIntoDataset,
	activeScope,
	datasetSummaries,
	submittedSearch,
	filters,
	onFiltersChange,
	onSubmitSearch,
	onOpenEpisode,
	onNavigateToDatasets,
}: {
	searchMode: SearchMode;
	onSearchModeChange: (mode: SearchMode) => void;
	onDrillIntoDataset: (datasetId: string) => void;
	activeScope: ActiveScope;
	datasetSummaries: readonly DatasetSummary[];
	submittedSearch: SubmittedSearch | null;
	filters: SearchFilters;
	onFiltersChange: (filters: SearchFilters) => void;
	onSubmitSearch: (queryText: string) => void;
	onOpenEpisode: (
		datasetId: string,
		episodeIndex: number,
		scoreFromSearch: number,
	) => void;
	onNavigateToDatasets: () => void;
}) {
	if (datasetSummaries.length === 0) {
		return (
			<CenteredNoticeCard
				title="No datasets registered"
				body="Pareto searches LeRobot episode datasets by what happens on camera. Register a dataset root to index it and start searching."
				actionLabel="Add a dataset"
				onAction={onNavigateToDatasets}
			/>
		);
	}

	const renderModeResults = () => {
		switch (searchMode) {
			case "episodes":
				return (
					<EpisodeSearchResults
						activeScope={activeScope}
						datasetSummaries={datasetSummaries}
						submittedSearch={submittedSearch}
						filters={filters}
						onFiltersChange={onFiltersChange}
						onSubmitSearch={onSubmitSearch}
						onOpenEpisode={onOpenEpisode}
						onNavigateToDatasets={onNavigateToDatasets}
					/>
				);
			case "datasets":
				return (
					<DatasetSearchResults
						activeScope={activeScope}
						datasetSummaries={datasetSummaries}
						submittedSearch={submittedSearch}
						filters={filters}
						onFiltersChange={onFiltersChange}
						onDrillIntoDataset={onDrillIntoDataset}
						onNavigateToDatasets={onNavigateToDatasets}
					/>
				);
			default:
				return assertUnreachableVariant(searchMode);
		}
	};

	return (
		<div className="flex flex-col gap-4">
			<div className="flex items-center">
				<SearchModeToggle mode={searchMode} onModeChange={onSearchModeChange} />
			</div>
			{renderModeResults()}
		</div>
	);
}

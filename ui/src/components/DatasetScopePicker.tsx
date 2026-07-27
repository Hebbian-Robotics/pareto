import { DatasetBountySlot, datasetBountyAvailable } from "@edition";
import {
	CheckIcon,
	ChevronDownIcon,
	Cross2Icon,
	MagnifyingGlassIcon,
	PlusIcon,
} from "@radix-ui/react-icons";
import { Popover } from "radix-ui";
import { useRef, useState } from "react";
import type { DatasetSummary } from "../client/types.gen";
import { displayDatasetName } from "../lib/datasetDisplayNames";
import {
	datasetStatusForViewing,
	isDatasetSummaryReadyForViewing,
} from "../lib/datasetReadiness";
import { formatCount } from "../lib/formatters";
import {
	type ActiveScope,
	scopeFromSelectedDatasetIds,
	selectedDatasetIdsOfScope,
} from "../state/activeScopeContext";
import { DatasetTagChip, userFacingDatasetTags } from "./DatasetTags";

/** The trigger-button label for the current scope. */
function scopeTriggerLabel(
	scope: ActiveScope,
	selectedCount: number,
	hasSelectedScope: boolean,
): string {
	if (!hasSelectedScope) {
		return "Choose datasets";
	}
	switch (scope.kind) {
		case "all":
			return "All datasets";
		case "one":
			return displayDatasetName(scope.datasetId);
		case "list":
			return `${formatCount(selectedCount)} datasets`;
	}
}

/**
 * The top-bar dataset scope picker: a MULTI-SELECT popover over the registry.
 * Choosing the explicit All option searches every compatible dataset (`all`),
 * exactly one checked dataset pins it (`one`), and two or more rank across just
 * that subset (`list`). Clearing the choice is a separate parent-owned state in
 * which no scope has been chosen yet. The parent owns scope persistence; this
 * component only presents choices and reports the requested transition.
 *
 * Non-indexed datasets stay visible so their status is clear, but remain
 * disabled until indexing completes.
 */
export function DatasetScopePicker({
	datasetSummaries,
	activeScope,
	onScopeChange,
	onClearScopeSelection,
	disabled,
	hasSelectedScope = true,
	appearance = "toolbar",
}: {
	datasetSummaries: readonly DatasetSummary[];
	activeScope: ActiveScope;
	onScopeChange: (scope: ActiveScope) => void;
	onClearScopeSelection?: () => void;
	disabled: boolean;
	hasSelectedScope?: boolean;
	appearance?: "toolbar" | "onboarding";
}) {
	const selectedDatasetIds = selectedDatasetIdsOfScope(activeScope);
	const selectedDatasetIdSet = new Set(selectedDatasetIds);
	const isAllScope = hasSelectedScope && activeScope.kind === "all";
	const [tagFilter, setTagFilter] = useState<string | null>(null);
	const [datasetSearchText, setDatasetSearchText] = useState("");
	const [isDatasetPickerOpen, setIsDatasetPickerOpen] = useState(false);
	const [isDatasetBountyDialogOpen, setIsDatasetBountyDialogOpen] =
		useState(false);
	const datasetScopePickerButtonRef = useRef<HTMLButtonElement | null>(null);
	const availableTags = Array.from(
		new Set(
			datasetSummaries.flatMap((dataset) =>
				userFacingDatasetTags(dataset.tags),
			),
		),
	).sort();
	const normalizedDatasetSearchText = datasetSearchText
		.trim()
		.toLocaleLowerCase();
	const visibleDatasetSummaries = datasetSummaries.filter((dataset) => {
		if (tagFilter !== null && !dataset.tags.includes(tagFilter)) {
			return false;
		}
		if (normalizedDatasetSearchText === "") {
			return true;
		}
		const searchableDatasetText = [
			displayDatasetName(dataset.id),
			dataset.id,
			...userFacingDatasetTags(dataset.tags),
		]
			.join(" ")
			.toLocaleLowerCase();
		return searchableDatasetText.includes(normalizedDatasetSearchText);
	});
	// Present available (selectable) datasets first, then unavailable ones, each
	// group alphabetical by display name. Selection still derives from the
	// registry order (see toggleDataset), so display order stays cosmetic.
	const orderedDatasetSummaries = [...visibleDatasetSummaries].sort(
		(firstDataset, secondDataset) => {
			const firstReady = isDatasetSummaryReadyForViewing(firstDataset);
			const secondReady = isDatasetSummaryReadyForViewing(secondDataset);
			if (firstReady !== secondReady) {
				return firstReady ? -1 : 1;
			}
			return displayDatasetName(firstDataset.id).localeCompare(
				displayDatasetName(secondDataset.id),
			);
		},
	);

	// Toggling one dataset re-derives the selection from the registry order (not
	// click order) so the persisted list stays stable and readable.
	const toggleDataset = (datasetId: string) => {
		const nextSelectedIds = datasetSummaries
			.map((dataset) => dataset.id)
			.filter((registryId) =>
				registryId === datasetId
					? !selectedDatasetIdSet.has(registryId)
					: selectedDatasetIdSet.has(registryId),
			);
		onScopeChange(scopeFromSelectedDatasetIds(nextSelectedIds));
	};

	const selectAllDatasets = () => {
		onScopeChange({ kind: "all" });
	};

	const clearDatasetSelection = () => {
		onClearScopeSelection?.();
		setIsDatasetPickerOpen(false);
	};

	const openDatasetBountyDialog = () => {
		setIsDatasetPickerOpen(false);
		setIsDatasetBountyDialogOpen(true);
	};

	return (
		<div
			className={
				appearance === "onboarding"
					? "relative block"
					: "relative hidden shrink-0 sm:block"
			}
		>
			<Popover.Root
				open={isDatasetPickerOpen}
				onOpenChange={setIsDatasetPickerOpen}
			>
				<Popover.Trigger asChild>
					<button
						ref={datasetScopePickerButtonRef}
						type="button"
						disabled={disabled}
						aria-label="Search scope"
						title="Choose which datasets to search"
						className={
							appearance === "onboarding"
								? "inline-flex min-w-56 items-center justify-between gap-3 rounded-md border border-mark-500/70 bg-mark-500/10 px-4 py-3 font-mono text-sm font-semibold text-mark-200 shadow-lg shadow-ink-950/30 transition-colors hover:border-mark-400 hover:bg-mark-500/15 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-mark-400/70 disabled:cursor-not-allowed disabled:opacity-50"
								: "inline-flex h-8 w-64 max-w-[35vw] items-center gap-1.5 rounded-md border border-ink-700 bg-ink-900 px-2 font-mono text-xs text-ink-200 transition-colors hover:border-ink-500 disabled:cursor-not-allowed disabled:opacity-50"
						}
					>
						<span className="flex min-w-0 flex-1 items-center gap-1 overflow-hidden">
							{hasSelectedScope &&
							activeScope.kind !== "all" &&
							selectedDatasetIds.length > 1 ? (
								<>
									{selectedDatasetIds.slice(0, 2).map((datasetId) => (
										<span
											key={datasetId}
											className="max-w-24 shrink-0 truncate rounded-sm bg-ink-800 px-1.5 py-0.5 text-[10px]"
										>
											{displayDatasetName(datasetId)}
										</span>
									))}
									{selectedDatasetIds.length > 2 ? (
										<span className="shrink-0 text-[10px] text-ink-400">
											+{selectedDatasetIds.length - 2}
										</span>
									) : null}
								</>
							) : (
								<span className="truncate">
									{scopeTriggerLabel(
										activeScope,
										selectedDatasetIds.length,
										hasSelectedScope,
									)}
								</span>
							)}
						</span>
						<ChevronDownIcon aria-hidden="true" className="shrink-0" />
					</button>
				</Popover.Trigger>
				<Popover.Portal>
					<Popover.Content
						aria-label="Datasets to search"
						align={appearance === "onboarding" ? "center" : "start"}
						sideOffset={4}
						collisionPadding={8}
						className="z-40 flex max-h-80 w-[min(32rem,calc(100vw-1rem))] flex-col overflow-y-auto rounded-md border border-ink-700 bg-ink-950 py-1 shadow-lg"
					>
						{hasSelectedScope && onClearScopeSelection !== undefined ? (
							<>
								<button
									type="button"
									onClick={clearDatasetSelection}
									className="flex w-full items-center gap-2 px-3 py-1.5 text-left font-mono text-[11px] text-ink-400 outline-none transition-colors hover:bg-ink-800/60 hover:text-ink-200 focus-visible:bg-ink-800/60 focus-visible:text-ink-200 focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-mark-400/80"
								>
									<Cross2Icon aria-hidden="true" />
									Clear selection
								</button>
								<div className="my-1 border-t border-ink-800" />
							</>
						) : null}
						<button
							type="button"
							aria-pressed={isAllScope}
							onClick={selectAllDatasets}
							className={`flex w-full items-center gap-2 px-3 py-1.5 text-left font-mono text-[11px] outline-none transition-colors focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-mark-400/80 ${
								isAllScope
									? "bg-ink-800 text-ink-100"
									: "text-ink-400 hover:bg-ink-800/60 hover:text-ink-200 focus-visible:bg-ink-800/60 focus-visible:text-ink-200"
							}`}
						>
							<span
								aria-hidden="true"
								className={`flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-sm border text-[9px] ${
									isAllScope
										? "border-mark-500 bg-mark-500 text-ink-950"
										: "border-ink-600"
								}`}
							>
								{isAllScope ? <CheckIcon /> : null}
							</span>
							All datasets
						</button>
						<div className="my-1 border-t border-ink-800" />
						<div className="relative mx-2 mb-1">
							<MagnifyingGlassIcon
								aria-hidden="true"
								className="pointer-events-none absolute top-1/2 left-2 -translate-y-1/2 text-ink-500"
							/>
							<input
								type="search"
								value={datasetSearchText}
								onChange={(event) =>
									setDatasetSearchText(event.currentTarget.value)
								}
								placeholder="Search datasets"
								aria-label="Search datasets"
								className="h-7 w-full rounded border border-ink-700 bg-ink-900 pr-8 pl-7 font-mono text-[10px] text-ink-200 outline-none placeholder:text-ink-500 focus:border-mark-500"
							/>
							{datasetSearchText === "" ? null : (
								<button
									type="button"
									onClick={() => setDatasetSearchText("")}
									aria-label="Clear dataset search"
									className="absolute top-1/2 right-1 flex size-5 -translate-y-1/2 items-center justify-center rounded text-ink-500 transition-colors hover:bg-ink-800 hover:text-ink-200"
								>
									<Cross2Icon aria-hidden="true" />
								</button>
							)}
						</div>
						{availableTags.length === 0 ? null : (
							<div className="px-2 pb-1">
								<label className="flex items-center gap-2 font-mono text-[9px] text-ink-500">
									<span className="shrink-0 uppercase tracking-wide">tag</span>
									<select
										value={tagFilter ?? ""}
										onChange={(event) =>
											setTagFilter(event.target.value || null)
										}
										className="min-w-0 flex-1 rounded border border-ink-700 bg-ink-900 px-1.5 py-1 text-[10px] text-ink-200 outline-none focus:border-mark-500"
									>
										<option value="">all tags</option>
										{availableTags.map((tag) => (
											<option key={tag} value={tag}>
												{tag}
											</option>
										))}
									</select>
								</label>
							</div>
						)}
						{datasetSummaries.length === 0 ? (
							<p className="px-3 py-1.5 font-mono text-[11px] text-ink-500">
								No datasets registered
							</p>
						) : visibleDatasetSummaries.length === 0 ? (
							<p className="px-3 py-1.5 font-mono text-[11px] text-ink-500">
								No datasets match these filters
							</p>
						) : (
							orderedDatasetSummaries.map((dataset) => {
								const isChecked = selectedDatasetIdSet.has(dataset.id);
								const isReadyForViewing =
									isDatasetSummaryReadyForViewing(dataset);
								const statusForViewing = datasetStatusForViewing(dataset);
								const visibleTags = userFacingDatasetTags(dataset.tags);
								return (
									<button
										type="button"
										key={dataset.id}
										aria-pressed={isChecked}
										disabled={!isReadyForViewing}
										onClick={() => toggleDataset(dataset.id)}
										className={`flex w-full items-center gap-2 px-3 py-1.5 text-left font-mono text-[11px] outline-none transition-colors focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-mark-400/80 ${
											!isReadyForViewing
												? "cursor-not-allowed text-ink-500 opacity-60"
												: isChecked
													? "bg-ink-800 text-ink-100"
													: "text-ink-400 hover:bg-ink-800/60 hover:text-ink-200 focus-visible:bg-ink-800/60 focus-visible:text-ink-200"
										}`}
									>
										<span
											aria-hidden="true"
											className={`flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-sm border text-[9px] ${
												isChecked
													? "border-mark-500 bg-mark-500 text-ink-950"
													: "border-ink-600"
											}`}
										>
											{isChecked ? <CheckIcon /> : null}
										</span>
										<span className="min-w-0 flex-1">
											<span className="block break-words">
												{displayDatasetName(dataset.id)}
											</span>
											{visibleTags.length === 0 ? null : (
												<span className="mt-0.5 flex flex-wrap gap-0.5">
													{visibleTags.slice(0, 3).map((tag) => (
														<DatasetTagChip key={tag} tag={tag} />
													))}
												</span>
											)}
										</span>
										{statusForViewing === "indexed" ? null : (
											<span className="ml-auto shrink-0 text-ink-500">
												{statusForViewing}
											</span>
										)}
									</button>
								);
							})
						)}
						{datasetBountyAvailable ? (
							<div className="sticky bottom-[-0.25rem] mt-1 border-t border-ink-800 bg-ink-950 pt-1 pb-1">
								<button
									type="button"
									onClick={openDatasetBountyDialog}
									className="flex w-full items-center gap-2 px-3 py-2 text-left font-mono text-[11px] font-semibold text-mark-400 outline-none transition-colors hover:bg-mark-500/10 hover:text-mark-300 focus-visible:bg-mark-500/10 focus-visible:text-mark-300 focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-mark-400/80"
								>
									<PlusIcon aria-hidden="true" />
									Add new dataset
								</button>
							</div>
						) : null}
					</Popover.Content>
				</Popover.Portal>
			</Popover.Root>
			<DatasetBountySlot
				isOpen={isDatasetBountyDialogOpen}
				onOpenChange={setIsDatasetBountyDialogOpen}
				returnFocusRef={datasetScopePickerButtonRef}
			/>
		</div>
	);
}

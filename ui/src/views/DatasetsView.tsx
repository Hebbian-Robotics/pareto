import {
	DatasetBountySlot,
	datasetBountyActionLabel,
	datasetBountyAvailable,
} from "@edition";
import { PlusIcon } from "@radix-ui/react-icons";
import { useQuery } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { datasetListQueryOptions } from "../api/queries";
import { DatasetTable } from "../components/DatasetTable";
import { ErrorBanner } from "../components/ErrorBanner";
import { useAccess } from "../state/accessContext";
import {
	singleDatasetIdOfScope,
	useActiveScope,
} from "../state/activeScopeContext";

/**
 * Dataset management: the registry table with statuses and counts.
 */
export function DatasetsView({
	onOpenDatasetInSearch,
}: {
	onOpenDatasetInSearch: (datasetId: string) => void;
}) {
	const { activeScope } = useActiveScope();
	// The registry highlights the pinned dataset; in the all scope none is.
	const activeDatasetId = singleDatasetIdOfScope(activeScope);
	const { canCurate } = useAccess();
	const datasetsQuery = useQuery(datasetListQueryOptions());

	const [isDatasetBountyDialogOpen, setIsDatasetBountyDialogOpen] =
		useState(false);
	const datasetBountyButtonRef = useRef<HTMLButtonElement | null>(null);

	const datasets = datasetsQuery.data?.datasets;

	return (
		<div className="flex flex-col gap-5">
			<header>
				<h1 className="font-mono text-lg font-semibold text-ink-100">
					Datasets
				</h1>
				<p className="mt-1 text-sm text-ink-400">
					Browse indexed datasets for semantic search.
				</p>
			</header>

			{datasetsQuery.isError ? (
				<ErrorBanner
					error={datasetsQuery.error}
					title="Could not load datasets"
				/>
			) : null}
			<div className="flex flex-col gap-4">
				{datasetBountyAvailable ? (
					<div className="flex justify-end">
						<button
							ref={datasetBountyButtonRef}
							type="button"
							onClick={() => setIsDatasetBountyDialogOpen(true)}
							className="inline-flex items-center gap-2 rounded-md bg-mark-500 px-3 py-2 font-mono text-xs font-semibold text-ink-950 transition-colors hover:bg-mark-400"
						>
							<PlusIcon aria-hidden="true" />
							{datasetBountyActionLabel}
						</button>
					</div>
				) : null}

				{datasets === undefined ? (
					datasetsQuery.isError ? null : (
						<div className="h-40 rounded-lg border border-ink-700 bg-ink-900 motion-safe:animate-pulse" />
					)
				) : datasets.length === 0 ? (
					<section className="border-l-2 border-ink-600 px-5 py-3">
						<h2 className="font-mono text-sm font-semibold text-ink-100">
							No datasets yet
						</h2>
						<p className="mt-2 max-w-lg text-sm text-ink-300">
							No datasets are currently available.
						</p>
					</section>
				) : (
					<DatasetTable
						datasets={datasets}
						activeDatasetId={activeDatasetId}
						canCurate={canCurate}
						onOpenDatasetInSearch={onOpenDatasetInSearch}
					/>
				)}
			</div>

			<DatasetBountySlot
				isOpen={isDatasetBountyDialogOpen}
				onOpenChange={setIsDatasetBountyDialogOpen}
				returnFocusRef={datasetBountyButtonRef}
			/>
		</div>
	);
}

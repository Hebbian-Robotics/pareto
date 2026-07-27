import { Tooltip } from "radix-ui";
import type { DatasetSummary } from "../client/types.gen";
import { displayDatasetName } from "../lib/datasetDisplayNames";
import { datasetStatusForViewing } from "../lib/datasetReadiness";
import { formatCount } from "../lib/formatters";
import { DatasetStatusBadge } from "./Badge";
import { DatasetTagEditor } from "./DatasetTags";

function RowActionButton({
	label,
	onClick,
	emphasis,
	disabledReason,
}: {
	label: string;
	onClick: () => void;
	emphasis: "primary" | "quiet";
	/** When set, the button is disabled and the reason becomes its tooltip. */
	disabledReason?: string | null;
}) {
	const isUnavailable = disabledReason != null;
	const actionButton = (
		<button
			type="button"
			onClick={() => {
				if (!isUnavailable) {
					onClick();
				}
			}}
			aria-disabled={isUnavailable || undefined}
			className={`rounded-md border px-2.5 py-1 font-mono text-[11px] transition-colors ${
				emphasis === "primary"
					? "border-mark-500/60 text-mark-400"
					: "border-ink-600 text-ink-300"
			} ${
				isUnavailable
					? "cursor-not-allowed opacity-50"
					: emphasis === "primary"
						? "hover:bg-mark-500/10"
						: "hover:bg-ink-800"
			}`}
		>
			{label}
		</button>
	);
	if (disabledReason == null) {
		return actionButton;
	}
	return (
		<Tooltip.Provider delayDuration={300}>
			<Tooltip.Root>
				<Tooltip.Trigger asChild>{actionButton}</Tooltip.Trigger>
				<Tooltip.Portal>
					<Tooltip.Content
						side="top"
						sideOffset={6}
						collisionPadding={12}
						className="z-50 max-w-64 rounded-md border border-ink-700 bg-ink-850 px-2.5 py-2 text-[11px] leading-relaxed text-ink-200 shadow-lg"
					>
						{disabledReason}
					</Tooltip.Content>
				</Tooltip.Portal>
			</Tooltip.Root>
		</Tooltip.Provider>
	);
}

function DatasetCameraList({
	cameraNames,
}: {
	cameraNames: readonly string[] | null | undefined;
}) {
	if (
		cameraNames === null ||
		cameraNames === undefined ||
		cameraNames.length === 0
	) {
		return "—";
	}
	const cameraListLabel = cameraNames.join(", ");
	return (
		<Tooltip.Provider delayDuration={250}>
			<Tooltip.Root>
				<Tooltip.Trigger className="block max-w-44 cursor-help truncate rounded text-left outline-none focus-visible:ring-2 focus-visible:ring-mark-400/70">
					{cameraListLabel}
				</Tooltip.Trigger>
				<Tooltip.Portal>
					<Tooltip.Content
						side="top"
						sideOffset={6}
						collisionPadding={12}
						className="z-50 max-w-sm rounded-md border border-ink-700 bg-ink-850 px-2.5 py-2 font-mono text-[11px] leading-relaxed text-ink-200 shadow-lg"
					>
						{cameraListLabel}
					</Tooltip.Content>
				</Tooltip.Portal>
			</Tooltip.Root>
		</Tooltip.Provider>
	);
}

function DatasetRowActions({
	dataset,
	onOpenDatasetInSearch,
}: {
	dataset: DatasetSummary;
	onOpenDatasetInSearch: (datasetId: string) => void;
}) {
	const statusForViewing = datasetStatusForViewing(dataset);
	if (statusForViewing !== "indexed") {
		return null;
	}
	return (
		<RowActionButton
			label="Search"
			emphasis="primary"
			onClick={() => onOpenDatasetInSearch(dataset.id)}
		/>
	);
}

export function DatasetTable({
	datasets,
	activeDatasetId,
	canCurate,
	onOpenDatasetInSearch,
}: {
	datasets: readonly DatasetSummary[];
	activeDatasetId: string | null;
	canCurate: boolean;
	onOpenDatasetInSearch: (datasetId: string) => void;
}) {
	return (
		<div className="scrollbar-slim overflow-x-auto rounded-lg border border-ink-700">
			<table className="w-full border-collapse text-left text-sm">
				<thead>
					<tr className="border-b border-ink-700 bg-ink-900">
						<th className="microlabel px-3 py-2 font-normal text-ink-400">
							dataset
						</th>
						<th className="microlabel px-3 py-2 font-normal text-ink-400">
							status
						</th>
						<th className="microlabel px-3 py-2 text-right font-normal text-ink-400">
							episodes
						</th>
						<th className="microlabel px-3 py-2 text-right font-normal text-ink-400">
							frames
						</th>
						<th className="microlabel px-3 py-2 font-normal text-ink-400">
							cameras
						</th>
						<th className="px-3 py-2">
							<span className="sr-only">Actions</span>
						</th>
					</tr>
				</thead>
				<tbody>
					{datasets.map((dataset) => {
						const isActiveDataset = dataset.id === activeDatasetId;
						const statusForViewing = datasetStatusForViewing(dataset);
						return (
							<tr
								key={dataset.id}
								className={`border-b border-ink-800 last:border-b-0 ${
									isActiveDataset ? "bg-mark-500/5" : "hover:bg-ink-850"
								}`}
							>
								<td className="max-w-72 px-3 py-2.5">
									<span className="flex items-center gap-2">
										{isActiveDataset ? (
											<span
												aria-hidden="true"
												title="Active dataset"
												className="h-4 w-0.5 shrink-0 rounded-full bg-mark-500"
											/>
										) : null}
										<span className="min-w-0">
											<span className="block truncate font-mono text-[13px] text-ink-100">
												{displayDatasetName(dataset.id)}
											</span>
											<DatasetTagEditor
												datasetId={dataset.id}
												tags={dataset.tags}
												canCurate={canCurate}
											/>
										</span>
									</span>
								</td>
								<td className="px-3 py-2.5">
									<DatasetStatusBadge status={statusForViewing} />
								</td>
								<td className="px-3 py-2.5 text-right font-mono text-[13px] text-ink-200 tabular-nums">
									{statusForViewing === "indexing" ||
									dataset.total_episodes === null ||
									dataset.total_episodes === undefined
										? "—"
										: formatCount(dataset.total_episodes)}
								</td>
								<td className="px-3 py-2.5 text-right font-mono text-[13px] text-ink-200 tabular-nums">
									{statusForViewing === "indexing" ||
									dataset.total_frames_indexed === null ||
									dataset.total_frames_indexed === undefined
										? "—"
										: formatCount(dataset.total_frames_indexed)}
								</td>
								<td className="max-w-44 px-3 py-2.5 font-mono text-[11px] text-ink-300">
									<DatasetCameraList cameraNames={dataset.cameras_indexed} />
								</td>
								<td className="px-3 py-2.5 text-right">
									<DatasetRowActions
										dataset={dataset}
										onOpenDatasetInSearch={onOpenDatasetInSearch}
									/>
								</td>
							</tr>
						);
					})}
				</tbody>
			</table>
		</div>
	);
}

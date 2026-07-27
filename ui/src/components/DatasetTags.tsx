import { useMutation, useQueryClient } from "@tanstack/react-query";
import { type KeyboardEvent, useState } from "react";
import {
	listDatasetsQueryKey,
	updateDatasetTagsMutation,
} from "../client/@tanstack/react-query.gen";
import { displayDatasetName } from "../lib/datasetDisplayNames";
import { ErrorBanner } from "./ErrorBanner";

const DATASET_TAGS_HIDDEN_FROM_USERS = new Set(["partial"]);

/** Catalog tags that describe internal ingestion state are not product labels. */
export function userFacingDatasetTags(tags: readonly string[]): string[] {
	return tags.filter((tag) => !DATASET_TAGS_HIDDEN_FROM_USERS.has(tag));
}

export function DatasetTagChip({ tag }: { tag: string }) {
	return (
		<span className="max-w-32 truncate rounded-full border border-mark-500/30 bg-mark-500/10 px-1.5 py-0.5 font-mono text-[9px] text-mark-300">
			{tag}
		</span>
	);
}

/** Small replace-set editor backed by the dataset registry catalog. */
export function DatasetTagEditor({
	datasetId,
	tags,
	canCurate,
}: {
	datasetId: string;
	tags: readonly string[];
	canCurate: boolean;
}) {
	const queryClient = useQueryClient();
	const updateTagsMutation = useMutation(updateDatasetTagsMutation());
	const [draftTag, setDraftTag] = useState("");
	const visibleTags = userFacingDatasetTags(tags);

	const replaceTags = (nextTags: readonly string[]) => {
		updateTagsMutation.mutate(
			{
				path: { id: datasetId },
				body: { tags: [...nextTags] },
			},
			{
				onSuccess: () => {
					setDraftTag("");
					void queryClient.invalidateQueries({
						queryKey: listDatasetsQueryKey(),
					});
				},
			},
		);
	};

	const addDraftTag = () => {
		const normalizedTag = draftTag.trim().toLowerCase();
		if (normalizedTag === "" || tags.includes(normalizedTag)) {
			setDraftTag("");
			return;
		}
		replaceTags([...tags, normalizedTag]);
	};

	const handleDraftKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
		if (event.key === "Enter") {
			event.preventDefault();
			addDraftTag();
		} else if (event.key === "Escape") {
			setDraftTag("");
		}
	};

	return (
		<div className="mt-1.5">
			<div className="flex flex-wrap items-center gap-1">
				{visibleTags.map((tag) =>
					canCurate ? (
						<button
							key={tag}
							type="button"
							disabled={updateTagsMutation.isPending}
							onClick={() =>
								replaceTags(tags.filter((candidate) => candidate !== tag))
							}
							title={`Remove dataset tag ${tag}`}
							className="group/tag inline-flex max-w-36 items-center gap-1 rounded-full border border-mark-500/30 bg-mark-500/10 px-1.5 py-0.5 font-mono text-[9px] text-mark-300 disabled:cursor-wait disabled:opacity-50"
						>
							<span className="truncate">{tag}</span>
							<Cross2Icon
								aria-hidden="true"
								className="text-mark-500 group-hover/tag:text-alert-300"
							/>
						</button>
					) : (
						<DatasetTagChip key={tag} tag={tag} />
					),
				)}
				{canCurate ? (
					<input
						type="text"
						value={draftTag}
						onChange={(event) => setDraftTag(event.target.value)}
						onKeyDown={handleDraftKeyDown}
						onBlur={addDraftTag}
						disabled={updateTagsMutation.isPending}
						aria-label={`Add a tag to ${displayDatasetName(datasetId)}`}
						placeholder="+ tag"
						className="w-16 rounded-md border border-ink-700 bg-transparent px-1.5 py-0.5 font-mono text-[9px] text-ink-300 outline-none placeholder:text-ink-600 focus:w-28 focus:border-mark-500/60"
					/>
				) : null}
			</div>
			{updateTagsMutation.isError ? (
				<div className="mt-1.5">
					<ErrorBanner
						error={updateTagsMutation.error}
						title="Could not update tags"
					/>
				</div>
			) : null}
		</div>
	);
}

import { Cross2Icon } from "@radix-ui/react-icons";

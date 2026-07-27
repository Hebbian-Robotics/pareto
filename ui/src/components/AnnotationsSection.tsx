import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useState } from "react";
import { datasetAnnotationsQueryOptions } from "../api/queries";
import {
	createAnnotationMutation,
	listAnnotationsQueryKey,
	removeAnnotationMutation,
} from "../client/@tanstack/react-query.gen";
import type {
	AnnotationDto,
	CreateAnnotationRequest,
} from "../client/types.gen";
import {
	formatAnnotationValueForDisplay,
	parseAnnotationKeyInput,
	parseAnnotationValueInput,
} from "../lib/annotations";
import { formatRelativeTime } from "../lib/relativeTime";
import { useNowMilliseconds } from "../lib/useNowMilliseconds";
import { useAccess } from "../state/accessContext";
import { ActorBadge, AnnotationKeyChip } from "./Badge";
import { ErrorBanner } from "./ErrorBanner";
import { SurfaceSection } from "./SurfaceSection";

const RELATIVE_TIME_TICK_MS = 30_000;

const annotationInputClassName =
	"rounded-md border border-ink-700 bg-ink-950 px-2.5 py-1.5 font-mono text-xs text-ink-100 outline-none placeholder:text-ink-500 focus:border-mark-500/70";

function AnnotationRow({
	annotation,
	nowMs,
	canRemove,
	isRemovalPending,
	onRemove,
}: {
	annotation: AnnotationDto;
	nowMs: number;
	/** Guests (gated, no token) see annotations read-only — no remove button. */
	canRemove: boolean;
	isRemovalPending: boolean;
	onRemove: () => void;
}) {
	return (
		<li className="flex flex-wrap items-center gap-x-2.5 gap-y-1 rounded-md border border-ink-700 bg-ink-900 px-2.5 py-1.5">
			<AnnotationKeyChip annotationKey={annotation.key} />
			<span className="font-mono text-xs text-ink-100">
				= {formatAnnotationValueForDisplay(annotation.value)}
			</span>
			{annotation.note === null ||
			annotation.note === undefined ||
			annotation.note === "" ? null : (
				<span
					className="min-w-0 max-w-md truncate text-xs text-ink-400 italic"
					title={annotation.note}
				>
					{annotation.note}
				</span>
			)}
			<span className="ml-auto flex shrink-0 items-center gap-2">
				<ActorBadge actor={annotation.actor} />
				<span className="font-mono text-[10px] text-ink-500 tabular-nums">
					{formatRelativeTime(annotation.created_unix_secs * 1000, nowMs)}
				</span>
				{canRemove ? (
					<button
						type="button"
						onClick={onRemove}
						disabled={isRemovalPending}
						aria-label={`Remove annotation ${annotation.key}`}
						title="Remove annotation"
						className="rounded p-1 text-ink-500 transition-colors hover:text-alert-400 disabled:cursor-not-allowed disabled:opacity-50"
					>
						<Cross2Icon aria-hidden="true" />
					</button>
				) : null}
			</span>
		</li>
	);
}

/**
 * Human curation on one episode: the live annotation list plus an add form.
 * The key is parsed against the server's `namespace/key` rule at the form
 * boundary; the value is parsed as a JSON scalar with a plain-string
 * fallback. All annotation state flows through the one dataset-level query,
 * which the event bus also invalidates on annotation events.
 */
export function AnnotationsSection({
	datasetId,
	episodeIndex,
}: {
	datasetId: string;
	episodeIndex: number;
}) {
	const queryClient = useQueryClient();
	const { canCurate } = useAccess();
	const annotationsQuery = useQuery(datasetAnnotationsQueryOptions(datasetId));
	const addAnnotationMutation = useMutation(createAnnotationMutation());
	const removeAnnotationMutationState = useMutation(removeAnnotationMutation());
	const nowMs = useNowMilliseconds(RELATIVE_TIME_TICK_MS);

	const [keyText, setKeyText] = useState("");
	const [valueText, setValueText] = useState("");
	const [noteText, setNoteText] = useState("");
	const [validationError, setValidationError] = useState<string | null>(null);

	const invalidateDatasetAnnotations = () => {
		void queryClient.invalidateQueries({
			queryKey: listAnnotationsQueryKey({ query: { dataset: datasetId } }),
		});
	};

	const episodeAnnotationsNewestFirst = (
		annotationsQuery.data?.annotations ?? []
	)
		.filter((annotation) => annotation.episode_index === episodeIndex)
		.reverse();

	const handleAddAnnotation = (event: FormEvent<HTMLFormElement>) => {
		event.preventDefault();
		const keyOutcome = parseAnnotationKeyInput(keyText);
		if (keyOutcome.kind === "invalid") {
			setValidationError(keyOutcome.reason);
			return;
		}
		if (valueText.trim() === "") {
			setValidationError("Value is required — e.g. true, 0.8, or free text.");
			return;
		}
		setValidationError(null);
		const scalarValue = parseAnnotationValueInput(valueText);
		const trimmedNote = noteText.trim();
		addAnnotationMutation.mutate(
			{
				body: {
					dataset: datasetId,
					episode_index: episodeIndex,
					key: keyOutcome.key,
					// The generated schema types serde_json values as objects, but
					// the server accepts (and returns) JSON scalars only — the parse
					// above guarantees a scalar, so the cast is safe.
					value: scalarValue as unknown as CreateAnnotationRequest["value"],
					note: trimmedNote === "" ? undefined : trimmedNote,
				},
			},
			{
				onSuccess: () => {
					setKeyText("");
					setValueText("");
					setNoteText("");
					invalidateDatasetAnnotations();
				},
			},
		);
	};

	return (
		<SurfaceSection
			title="Annotations"
			description="Attach structured facts and review existing episode metadata."
			initiallyOpen={false}
			headerAccessory={
				<span className="font-mono text-[11px] text-ink-500 tabular-nums">
					{episodeAnnotationsNewestFirst.length === 0
						? ""
						: `${episodeAnnotationsNewestFirst.length} on this episode`}
				</span>
			}
		>
			{annotationsQuery.isError ? (
				<ErrorBanner
					error={annotationsQuery.error}
					title="Could not load annotations"
				/>
			) : annotationsQuery.data === undefined ? (
				<div className="h-9 w-full max-w-xl rounded-md bg-ink-800 motion-safe:animate-pulse" />
			) : episodeAnnotationsNewestFirst.length === 0 ? (
				<p className="text-sm text-ink-400">
					{canCurate ? (
						<>
							No annotations yet — tag this episode with namespace/key facts,
							e.g.{" "}
							<span className="font-mono text-xs text-ink-300">
								quality/blurry=true
							</span>
							.
						</>
					) : (
						"No annotations on this episode."
					)}
				</p>
			) : (
				<ul className="flex flex-col gap-1.5">
					{episodeAnnotationsNewestFirst.map((annotation) => (
						<AnnotationRow
							key={annotation.id}
							annotation={annotation}
							nowMs={nowMs}
							canRemove={canCurate}
							isRemovalPending={removeAnnotationMutationState.isPending}
							onRemove={() =>
								removeAnnotationMutationState.mutate(
									{
										path: {
											dataset_id: datasetId,
											annotation_id: annotation.id,
										},
									},
									{ onSuccess: invalidateDatasetAnnotations },
								)
							}
						/>
					))}
				</ul>
			)}

			{removeAnnotationMutationState.isError ? (
				<div className="mt-2">
					<ErrorBanner
						error={removeAnnotationMutationState.error}
						title="Could not remove annotation"
					/>
				</div>
			) : null}

			{canCurate ? (
				<form
					onSubmit={handleAddAnnotation}
					className="mt-3 flex flex-wrap items-center gap-2"
				>
					<label htmlFor="annotation-key" className="sr-only">
						Annotation key
					</label>
					<input
						id="annotation-key"
						type="text"
						value={keyText}
						onChange={(event) => setKeyText(event.target.value)}
						placeholder="namespace/key"
						className={`${annotationInputClassName} w-48`}
					/>
					<label htmlFor="annotation-value" className="sr-only">
						Annotation value
					</label>
					<input
						id="annotation-value"
						type="text"
						value={valueText}
						onChange={(event) => setValueText(event.target.value)}
						placeholder="value (true · 0.8 · text)"
						className={`${annotationInputClassName} w-44`}
					/>
					<label htmlFor="annotation-note" className="sr-only">
						Annotation note
					</label>
					<input
						id="annotation-note"
						type="text"
						value={noteText}
						onChange={(event) => setNoteText(event.target.value)}
						placeholder="note (optional)"
						className={`${annotationInputClassName} min-w-40 flex-1`}
					/>
					<button
						type="submit"
						disabled={addAnnotationMutation.isPending}
						className="rounded-md border border-mark-500/60 px-3 py-1.5 font-mono text-xs font-semibold text-mark-400 transition-colors hover:bg-mark-500/10 disabled:cursor-not-allowed disabled:opacity-60"
					>
						{addAnnotationMutation.isPending ? "Adding…" : "Add annotation"}
					</button>
				</form>
			) : null}

			{canCurate && validationError !== null ? (
				<p role="alert" className="mt-2 text-sm text-alert-400">
					{validationError}
				</p>
			) : null}
			{canCurate && addAnnotationMutation.isError ? (
				<div className="mt-2">
					<ErrorBanner
						error={addAnnotationMutation.error}
						title="Could not add annotation"
					/>
				</div>
			) : null}
		</SurfaceSection>
	);
}

import { Cross2Icon } from "@radix-ui/react-icons";

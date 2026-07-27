export type DescribedApiError = {
	/** Machine-readable code such as `not_indexed` when the server sent one. */
	errorCode: string | null;
	/** Human-readable message, surfaced verbatim when the server sent one. */
	message: string;
};

/**
 * The generated client throws the parsed `{ code, message }` error body on
 * API failures, the raw response text on unparseable bodies, and a
 * `TypeError` when the server is unreachable. Normalize all of those into
 * something the UI can render verbatim.
 */
export function describeApiError(error: unknown): DescribedApiError {
	if (typeof error === "object" && error !== null) {
		const candidate = error as { code?: unknown; message?: unknown };
		if (typeof candidate.message === "string" && candidate.message.length > 0) {
			return {
				errorCode: typeof candidate.code === "string" ? candidate.code : null,
				message: candidate.message,
			};
		}
	}
	if (typeof error === "string" && error.length > 0) {
		return { errorCode: null, message: error };
	}
	return { errorCode: null, message: "Unexpected error." };
}

/**
 * The 404/409 codes the browse endpoints answer when an explicitly selected
 * dataset is unknown or its index is not servable yet. These are scope
 * availability outcomes, not faults: the browse view shows the available-soon
 * notice for them instead of a retryable error.
 */
const DATASET_UNAVAILABLE_ERROR_CODES = new Set([
	"dataset_not_found",
	"not_indexed",
	"indexing_in_progress",
	"index_failed",
]);

export function isDatasetUnavailableApiError(error: unknown): boolean {
	const { errorCode } = describeApiError(error);
	return errorCode !== null && DATASET_UNAVAILABLE_ERROR_CODES.has(errorCode);
}

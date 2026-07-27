import { describeApiError } from "../api/apiErrors";

/** Surfaces API error messages verbatim, with the machine code alongside. */
export function ErrorBanner({
	error,
	title = "Request failed",
}: {
	error: unknown;
	title?: string;
}) {
	const describedError = describeApiError(error);
	return (
		<div
			role="alert"
			className="rounded-md border border-alert-500/40 bg-alert-500/10 px-4 py-3"
		>
			<p className="microlabel text-alert-400">
				{title}
				{describedError.errorCode === null
					? ""
					: ` — ${describedError.errorCode}`}
			</p>
			<p className="mt-1 text-sm text-ink-100">{describedError.message}</p>
		</div>
	);
}

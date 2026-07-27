/** Shared readiness and recovery prompt used when a route cannot show content. */
export function CenteredNoticeCard({
	title,
	body,
	actionLabel,
	onAction,
}: {
	title: string;
	body: string;
	actionLabel: string;
	onAction: () => void;
}) {
	return (
		<section className="mx-auto mt-16 flex max-w-md flex-col items-start gap-3 rounded-lg border border-ink-700 bg-ink-900 p-6">
			<h2 className="font-mono text-sm font-semibold text-ink-100">{title}</h2>
			<p className="text-sm text-ink-300">{body}</p>
			<button
				type="button"
				onClick={onAction}
				className="rounded-md bg-mark-500 px-3 py-1.5 font-mono text-xs font-semibold text-ink-950 transition-colors hover:bg-mark-400"
			>
				{actionLabel}
			</button>
		</section>
	);
}

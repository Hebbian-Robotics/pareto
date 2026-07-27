/**
 * Full-page placeholder for a scope naming a dataset that is not viewable yet
 * (unknown to the registry or still indexing). Rendered by route views and by
 * the browse grid's availability-error path.
 */
export function DatasetAvailableSoonNotice() {
	return (
		<section className="mx-auto flex min-h-96 max-w-lg flex-col items-center justify-center px-4 pb-16 text-center">
			<p className="microlabel text-mark-400">available soon</p>
			<h1 className="mt-3 font-mono text-xl font-semibold text-ink-100">
				This dataset is still being prepared
			</h1>
			<p className="mt-3 max-w-md text-sm leading-relaxed text-ink-400">
				It will become available to browse and search when indexing finishes.
			</p>
		</section>
	);
}

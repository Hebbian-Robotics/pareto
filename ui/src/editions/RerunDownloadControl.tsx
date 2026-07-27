import { DownloadIcon } from "@radix-ui/react-icons";

const controlClassName =
	"inline-flex shrink-0 items-center gap-1.5 rounded-md border border-ink-700 px-2.5 py-1.5 font-mono text-[11px] text-ink-300 transition-colors hover:border-ink-500 hover:text-ink-100";

function RerunDownloadControlContent() {
	return (
		<>
			<DownloadIcon aria-hidden="true" />
			Rerun .rrd
		</>
	);
}

/** Real recording download used by editions whose server exposes the export. */
export function RerunDownloadLink({
	href,
	downloadName,
}: {
	href: string;
	downloadName: string;
}) {
	return (
		<a
			href={href}
			download={downloadName}
			title="Download this episode as a Rerun .rrd for deeper analysis — every camera plus the joint state/action timelines. Open with `rerun <file>` or drag into app.rerun.io."
			className={controlClassName}
		>
			<RerunDownloadControlContent />
		</a>
	);
}

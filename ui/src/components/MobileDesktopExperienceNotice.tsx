import { Cross2Icon, DesktopIcon } from "@radix-ui/react-icons";
import { useState } from "react";

/** Mobile-only guidance for a workspace designed around dense desktop tools. */
export function MobileDesktopExperienceNotice() {
	const [isNoticeVisible, setIsNoticeVisible] = useState(true);

	if (!isNoticeVisible) {
		return null;
	}

	return (
		<aside
			aria-label="Desktop experience recommendation"
			className="border-t border-ink-700 bg-ink-900 px-3 py-2.5 md:hidden"
		>
			<div className="mx-auto flex max-w-[1400px] items-start gap-3 border-l-2 border-mark-500 pl-3">
				<DesktopIcon
					aria-hidden="true"
					className="mt-0.5 size-4 shrink-0 text-mark-400"
				/>
				<div className="min-w-0 flex-1">
					<p className="microlabel text-mark-400">Desktop recommended</p>
					<p className="mt-0.5 text-xs leading-relaxed text-ink-300">
						Pareto is best experienced on desktop. This mobile view is for quick
						checks, not full dataset analysis.
					</p>
				</div>
				<button
					type="button"
					onClick={() => setIsNoticeVisible(false)}
					aria-label="Dismiss desktop experience recommendation"
					className="-mt-0.5 shrink-0 rounded p-1 text-ink-500 transition-colors hover:bg-ink-800 hover:text-ink-200 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-mark-400"
				>
					<Cross2Icon aria-hidden="true" />
				</button>
			</div>
		</aside>
	);
}

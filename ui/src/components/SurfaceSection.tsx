import { ChevronDownIcon } from "@radix-ui/react-icons";
import { type ReactNode, useId, useState } from "react";

type SurfaceSectionTone = "neutral" | "alert";

const SURFACE_SECTION_TONE_STYLES: Record<
	SurfaceSectionTone,
	{
		shell: string;
		headerHover: string;
		title: string;
		toggle: string;
		divider: string;
	}
> = {
	neutral: {
		shell: "border-ink-700 bg-ink-900/40",
		headerHover: "hover:bg-ink-900/80",
		title: "text-ink-300",
		toggle: "text-ink-400",
		divider: "border-ink-700",
	},
	alert: {
		shell: "border-alert-500/30 bg-alert-500/5",
		headerHover: "hover:bg-alert-500/5",
		title: "text-alert-400",
		toggle: "text-alert-400",
		divider: "border-alert-500/20",
	},
};

/**
 * Shared frame for secondary tools and report sections. Passing `initiallyOpen`
 * makes the section collapsible; omitting it keeps the body visible while
 * preserving the same header, spacing, and surface treatment.
 */
export function SurfaceSection({
	title,
	description,
	children,
	headerAccessory = null,
	initiallyOpen,
	tone = "neutral",
}: {
	title: string;
	description: string;
	children: ReactNode;
	headerAccessory?: ReactNode;
	initiallyOpen?: boolean;
	tone?: SurfaceSectionTone;
}) {
	const headingId = useId();
	const contentId = useId();
	const isCollapsible = initiallyOpen !== undefined;
	const [isOpen, setIsOpen] = useState(initiallyOpen ?? true);
	const toneStyles = SURFACE_SECTION_TONE_STYLES[tone];
	const staticHeadingContent = (
		<div className="min-w-0">
			<h2 id={headingId} className={`microlabel ${toneStyles.title}`}>
				{title}
			</h2>
			<span className="mt-0.5 block text-xs text-ink-500">{description}</span>
		</div>
	);

	return (
		<section
			aria-labelledby={headingId}
			className={`overflow-hidden rounded-lg border ${toneStyles.shell}`}
		>
			{isCollapsible ? (
				<div className={`relative transition-colors ${toneStyles.headerHover}`}>
					<div className="pointer-events-none flex flex-wrap items-center justify-between gap-4 px-4 py-3">
						{staticHeadingContent}
						<span className="ml-auto inline-flex shrink-0 items-center gap-3">
							{headerAccessory}
							<span
								className={`inline-flex items-center gap-2 font-mono text-[11px] ${toneStyles.toggle}`}
							>
								{isOpen ? "Hide details" : "Show details"}
								<ChevronDownIcon
									aria-hidden="true"
									className={`transition-transform ${isOpen ? "rotate-180" : ""}`}
								/>
							</span>
						</span>
					</div>
					<button
						type="button"
						onClick={() => setIsOpen((currentIsOpen) => !currentIsOpen)}
						aria-expanded={isOpen}
						aria-controls={contentId}
						aria-label={`${isOpen ? "Collapse" : "Expand"} ${title}`}
						className="absolute inset-0 rounded-t-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-mark-400"
					/>
				</div>
			) : (
				<div className="flex flex-wrap items-center justify-between gap-4 px-4 py-3">
					{staticHeadingContent}
					{headerAccessory}
				</div>
			)}

			{isOpen ? (
				<div
					id={contentId}
					className={`border-t px-4 py-4 ${toneStyles.divider}`}
				>
					{children}
				</div>
			) : null}
		</section>
	);
}

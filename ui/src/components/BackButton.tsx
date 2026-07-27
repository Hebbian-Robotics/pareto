import { ArrowLeftIcon } from "@radix-ui/react-icons";

/**
 * Page-level back affordance: a real bordered button so the escape route is
 * visible at a glance instead of being discovered on hover.
 */
export function BackButton({
	label,
	onClick,
	className,
}: {
	label: string;
	onClick: () => void;
	className?: string;
}) {
	return (
		<button
			type="button"
			onClick={onClick}
			className={`inline-flex items-center gap-1.5 rounded-md border border-ink-600 bg-ink-900 px-3 py-1.5 font-mono text-xs font-semibold text-ink-200 transition-colors hover:border-mark-500/60 hover:bg-ink-800 hover:text-mark-300 ${className ?? ""}`}
		>
			<ArrowLeftIcon aria-hidden="true" />
			{label}
		</button>
	);
}

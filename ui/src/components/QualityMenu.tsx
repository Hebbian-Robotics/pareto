import { CheckIcon, MixerHorizontalIcon } from "@radix-ui/react-icons";
import { DropdownMenu } from "radix-ui";
import {
	type QualityPreference,
	qualityHeightLabel,
} from "../lib/videoQuality";

/**
 * A small settings popover for choosing preview quality: "Auto" (connection
 * estimate) plus each available rung. The parent owns the preference and its
 * persistence; this component only presents the options. `resolvedHeight` is the
 * height "Auto" currently resolves to, shown as a hint next to "Auto".
 */
export function QualityMenu({
	availableHeights,
	preference,
	resolvedHeight,
	onChange,
}: {
	availableHeights: readonly number[];
	preference: QualityPreference;
	resolvedHeight: number | null;
	onChange: (preference: QualityPreference) => void;
}) {
	const autoHint =
		resolvedHeight === null ? "" : ` (${qualityHeightLabel(resolvedHeight)})`;
	const triggerLabel =
		preference === "auto" ? `Auto${autoHint}` : qualityHeightLabel(preference);
	const options: QualityPreference[] = ["auto", ...availableHeights];

	const selectOption = (selectedOptionValue: string) => {
		const selectedOption = options.find(
			(option) => String(option) === selectedOptionValue,
		);
		if (selectedOption !== undefined) {
			onChange(selectedOption);
		}
	};

	return (
		<div className="relative">
			<DropdownMenu.Root>
				<DropdownMenu.Trigger asChild>
					<button
						type="button"
						aria-label="Preview quality"
						title="Preview quality"
						className="inline-flex items-center gap-1.5 rounded-md border border-ink-700 px-2.5 py-1.5 font-mono text-[11px] text-ink-300 transition-colors hover:border-ink-500 hover:text-ink-100"
					>
						<MixerHorizontalIcon aria-hidden="true" className="shrink-0" />
						{triggerLabel}
					</button>
				</DropdownMenu.Trigger>
				<DropdownMenu.Portal>
					<DropdownMenu.Content
						align="end"
						sideOffset={4}
						collisionPadding={8}
						className="z-40 flex min-w-[7rem] flex-col overflow-hidden rounded-md border border-ink-700 bg-ink-950 py-1 shadow-lg"
					>
						<DropdownMenu.RadioGroup
							value={String(preference)}
							onValueChange={selectOption}
						>
							{options.map((option) => {
								const isActive = option === preference;
								// Show the resolved height beside "Auto" (e.g. "Auto (720p)"),
								// the same convention YouTube uses; the separate pinnable
								// rungs below it are intentional, not duplicates.
								const optionLabel =
									option === "auto"
										? `Auto${autoHint}`
										: qualityHeightLabel(option);
								return (
									<DropdownMenu.RadioItem
										key={String(option)}
										value={String(option)}
										className={`flex w-full items-center justify-between gap-3 px-3 py-1.5 text-left font-mono text-[11px] outline-none transition-colors ${
											isActive
												? "bg-ink-800 text-ink-100"
												: "text-ink-400 hover:bg-ink-800/60 hover:text-ink-200 data-[highlighted]:bg-ink-800/60 data-[highlighted]:text-ink-200"
										}`}
									>
										{optionLabel}
										<DropdownMenu.ItemIndicator aria-hidden="true">
											<CheckIcon />
										</DropdownMenu.ItemIndicator>
									</DropdownMenu.RadioItem>
								);
							})}
						</DropdownMenu.RadioGroup>
					</DropdownMenu.Content>
				</DropdownMenu.Portal>
			</DropdownMenu.Root>
		</div>
	);
}

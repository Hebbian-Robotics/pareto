import { MagnifyingGlassIcon } from "@radix-ui/react-icons";
import type { FormEvent, RefObject } from "react";
import { KeyCap } from "./Badge";

/**
 * The hero control: one wide query input in the top bar. `/` focuses it
 * (wired globally in App), Enter submits.
 */
export function SearchBar({
	searchInputRef,
	queryText,
	onQueryTextChange,
	onSubmitSearch,
	isSearchAvailable,
	unavailableHint,
}: {
	searchInputRef: RefObject<HTMLInputElement | null>;
	queryText: string;
	onQueryTextChange: (queryText: string) => void;
	onSubmitSearch: (queryText: string) => void;
	isSearchAvailable: boolean;
	unavailableHint: string;
}) {
	const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
		event.preventDefault();
		const trimmedQueryText = queryText.trim();
		if (trimmedQueryText !== "" && isSearchAvailable) {
			onSubmitSearch(trimmedQueryText);
		}
	};

	return (
		<form
			onSubmit={handleSubmit}
			className="flex min-w-0 flex-1 items-center gap-2 rounded-md border border-ink-700 bg-ink-900 px-3 py-1.5 transition-colors focus-within:border-mark-500/70"
		>
			<MagnifyingGlassIcon
				aria-hidden="true"
				className="shrink-0 text-ink-400"
			/>
			<input
				ref={searchInputRef}
				type="search"
				value={queryText}
				onChange={(event) => onQueryTextChange(event.target.value)}
				disabled={!isSearchAvailable}
				placeholder={
					isSearchAvailable
						? 'Describe the moment — "gripper grasps the red block"'
						: unavailableHint
				}
				aria-label="Search episodes"
				className="min-w-0 flex-1 bg-transparent text-sm text-ink-100 outline-none placeholder:text-ink-500 disabled:cursor-not-allowed"
			/>
			<span className="hidden shrink-0 items-center gap-1 sm:flex">
				<KeyCap label="/" />
				<KeyCap label="⏎" />
			</span>
		</form>
	);
}

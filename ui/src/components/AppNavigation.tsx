import {
	ActivityLogIcon,
	ArchiveIcon,
	BarChartIcon,
	DoubleArrowLeftIcon,
	DoubleArrowRightIcon,
	ExternalLinkIcon,
	GitHubLogoIcon,
	GlobeIcon,
	MagnifyingGlassIcon,
	QuestionMarkCircledIcon,
	ReaderIcon,
	ViewGridIcon,
} from "@radix-ui/react-icons";
import { Link } from "@tanstack/react-router";
import { DropdownMenu, Tooltip } from "radix-ui";
import type { ComponentType, ReactNode } from "react";
import type { AppRouteSearch, EpisodeOriginPath } from "../state/routerSearch";

type AppNavigationPath = "/browse" | "/search" | "/datasets" | "/consistency";

type AppNavigationDestination = {
	label: string;
	mobileLabel: string;
	path: AppNavigationPath;
	Icon: ComponentType<{ "aria-hidden": true; className?: string }>;
};

export type PrimaryNavigationDisplayState = "expanded" | "collapsed";

export type AppNavigationModel = {
	destinations: readonly AppNavigationDestination[];
	activeDestinationPath: AppNavigationPath | null;
};

const APP_NAVIGATION_DESTINATIONS = [
	{
		label: "Browse",
		mobileLabel: "Browse",
		path: "/browse",
		Icon: ViewGridIcon,
	},
	{
		label: "Search",
		mobileLabel: "Search",
		path: "/search",
		Icon: MagnifyingGlassIcon,
	},
	{
		label: "Datasets",
		mobileLabel: "Data",
		path: "/datasets",
		Icon: ArchiveIcon,
	},
	{
		label: "Consistency",
		mobileLabel: "Review",
		path: "/consistency",
		Icon: BarChartIcon,
	},
] satisfies readonly AppNavigationDestination[];

// Named once because the repository is reachable from three places: the
// desktop rail footer, the mobile header button, and the resources menu.
const PARETO_REPOSITORY_URL = "https://github.com/Hebbian-Robotics/pareto";

const REPOSITORY_LINK_LABEL = "Open source";

const EXTERNAL_RESOURCES = [
	{
		label: "Open-source Pareto",
		description: "View the public repository",
		href: PARETO_REPOSITORY_URL,
		Icon: GitHubLogoIcon,
	},
	{
		label: "Hebbian Robotics",
		description: "Learn about the team",
		href: "https://hebbianrobotics.com",
		Icon: GlobeIcon,
	},
	{
		label: "Hebbian blog",
		description: "Read our latest writing",
		href: "https://hebbianrobotics.com/blog",
		Icon: ReaderIcon,
	},
] as const;

function parseTopLevelNavigationPath(
	currentPathname: string,
): AppNavigationPath | null {
	switch (currentPathname) {
		case "/browse":
		case "/search":
		case "/datasets":
		case "/consistency":
			return currentPathname;
		default:
			return null;
	}
}

export function buildAppNavigationModel({
	currentPathname,
	episodeOriginPathname,
}: {
	currentPathname: string;
	episodeOriginPathname: EpisodeOriginPath | null;
}): AppNavigationModel {
	return {
		destinations: APP_NAVIGATION_DESTINATIONS,
		activeDestinationPath:
			currentPathname === "/episode"
				? episodeOriginPathname
				: parseTopLevelNavigationPath(currentPathname),
	};
}

export function parsePrimaryNavigationDisplayState(
	storedDisplayState: string | null,
): PrimaryNavigationDisplayState | null {
	switch (storedDisplayState) {
		case "expanded":
		case "collapsed":
			return storedDisplayState;
		// Preserve the preference written by the pre-domain-model implementation.
		case "true":
			return "expanded";
		case "false":
			return "collapsed";
		default:
			return null;
	}
}

export function togglePrimaryNavigationDisplayState(
	currentDisplayState: PrimaryNavigationDisplayState,
): PrimaryNavigationDisplayState {
	switch (currentDisplayState) {
		case "expanded":
			return "collapsed";
		case "collapsed":
			return "expanded";
	}
}

export function ParetoProductWordmark({
	showLabel = true,
}: {
	showLabel?: boolean;
}) {
	return (
		<Link
			to="/"
			search={{}}
			title="Pareto — semantic episode search"
			aria-label="Pareto home"
			className="flex min-w-0 shrink-0 items-center gap-2 rounded px-1 py-0.5"
		>
			<span
				aria-hidden="true"
				className="grid h-5 w-5 place-items-center rounded bg-accent-500 font-mono text-xs font-bold text-ink-950"
			>
				P
			</span>
			{showLabel ? (
				<span className="truncate font-mono text-[15px] font-semibold tracking-tight text-ink-100">
					Pareto
				</span>
			) : null}
		</Link>
	);
}

// Shared chrome for the labels the rail can only show as tooltips once it is
// collapsed to icons.
function CollapsedRailTooltip({
	label,
	children,
}: {
	label: string;
	children: ReactNode;
}) {
	return (
		<Tooltip.Root>
			<Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
			<Tooltip.Portal>
				<Tooltip.Content
					side="right"
					sideOffset={8}
					className="z-50 rounded border border-ink-600 bg-ink-900 px-2 py-1 font-mono text-[11px] text-ink-100 shadow-xl shadow-ink-950/60"
				>
					{label}
				</Tooltip.Content>
			</Tooltip.Portal>
		</Tooltip.Root>
	);
}

function DesktopNavigationDestinationLink({
	destination,
	routeSearch,
	navigationDisplayState,
	isActive,
}: {
	destination: AppNavigationDestination;
	routeSearch: AppRouteSearch;
	navigationDisplayState: PrimaryNavigationDisplayState;
	isActive: boolean;
}) {
	const { Icon } = destination;
	const isNavigationExpanded = navigationDisplayState === "expanded";
	const navigationLink = (
		<Link
			to={destination.path}
			search={routeSearch}
			aria-label={isNavigationExpanded ? undefined : destination.label}
			aria-current={isActive ? "page" : undefined}
			className={`group relative flex h-10 items-center rounded-md transition-colors ${
				isNavigationExpanded ? "gap-3 px-3" : "justify-center px-2"
			} ${
				isActive
					? "bg-mark-500/12 text-mark-300"
					: "text-ink-400 hover:bg-ink-800/80 hover:text-ink-100"
			}`}
		>
			{isActive ? (
				<span
					aria-hidden="true"
					className="absolute inset-y-2 left-0 w-0.5 rounded-r-full bg-mark-500"
				/>
			) : null}
			<Icon aria-hidden={true} className="size-[17px] shrink-0" />
			{isNavigationExpanded ? (
				<span className="truncate font-mono text-xs font-medium">
					{destination.label}
				</span>
			) : null}
		</Link>
	);

	if (isNavigationExpanded) {
		return navigationLink;
	}
	return (
		<CollapsedRailTooltip label={destination.label}>
			{navigationLink}
		</CollapsedRailTooltip>
	);
}

// The repository's permanent home in the shell. It previously appeared only
// inside the resources dropdown, whose question-mark trigger reads as "help" —
// the wrong affordance for source code, so nobody looking for the repo found it.
function RepositoryRailLink({
	navigationDisplayState,
}: {
	navigationDisplayState: PrimaryNavigationDisplayState;
}) {
	const isNavigationExpanded = navigationDisplayState === "expanded";
	const repositoryLink = (
		<a
			href={PARETO_REPOSITORY_URL}
			target="_blank"
			rel="noreferrer"
			aria-label={isNavigationExpanded ? undefined : REPOSITORY_LINK_LABEL}
			className={`group flex h-10 items-center rounded-md text-ink-400 transition-colors hover:bg-ink-800/80 hover:text-ink-100 ${
				isNavigationExpanded ? "gap-3 px-3" : "justify-center px-2"
			}`}
		>
			<GitHubLogoIcon aria-hidden="true" className="size-[17px] shrink-0" />
			{isNavigationExpanded ? (
				<>
					<span className="truncate font-mono text-xs font-medium">
						{REPOSITORY_LINK_LABEL}
					</span>
					<ExternalLinkIcon
						aria-hidden="true"
						className="ml-auto shrink-0 text-ink-600 transition-colors group-hover:text-ink-400"
					/>
				</>
			) : null}
		</a>
	);

	if (isNavigationExpanded) {
		return repositoryLink;
	}
	return (
		<CollapsedRailTooltip label={REPOSITORY_LINK_LABEL}>
			{repositoryLink}
		</CollapsedRailTooltip>
	);
}

// Mobile counterpart to [`RepositoryRailLink`]: below `md` there is no rail, so
// the header carries the link at the same weight as the other utility buttons.
export function RepositoryIconButton() {
	return (
		<a
			href={PARETO_REPOSITORY_URL}
			target="_blank"
			rel="noreferrer"
			aria-label={REPOSITORY_LINK_LABEL}
			title={REPOSITORY_LINK_LABEL}
			className="flex size-8 shrink-0 items-center justify-center rounded-md border border-ink-600 bg-ink-850 text-ink-400 transition-colors hover:border-ink-500 hover:bg-ink-800 hover:text-ink-100 md:hidden"
		>
			<GitHubLogoIcon aria-hidden="true" />
		</a>
	);
}

export function DesktopNavigationRail({
	navigationModel,
	routeSearch,
	navigationDisplayState,
	onToggleNavigation,
}: {
	navigationModel: AppNavigationModel;
	routeSearch: AppRouteSearch;
	navigationDisplayState: PrimaryNavigationDisplayState;
	onToggleNavigation: () => void;
}) {
	const isNavigationExpanded = navigationDisplayState === "expanded";
	return (
		<Tooltip.Provider delayDuration={250}>
			<aside
				aria-label="Primary navigation"
				className={`sticky top-0 hidden h-screen shrink-0 flex-col border-r border-ink-700 bg-ink-900/75 backdrop-blur transition-[width] duration-200 motion-reduce:transition-none md:flex ${
					isNavigationExpanded ? "w-52" : "w-16"
				}`}
			>
				<div
					className={`relative flex h-[58px] shrink-0 items-center border-b border-ink-700 px-3 ${
						isNavigationExpanded ? "justify-start" : "justify-center"
					}`}
				>
					<ParetoProductWordmark showLabel={isNavigationExpanded} />
					<button
						type="button"
						onClick={onToggleNavigation}
						aria-label={
							isNavigationExpanded ? "Collapse navigation" : "Expand navigation"
						}
						title={
							isNavigationExpanded ? "Collapse navigation" : "Expand navigation"
						}
						className={`z-40 flex size-7 shrink-0 items-center justify-center rounded-md border border-ink-600 bg-ink-900 text-ink-400 shadow-sm shadow-ink-950/60 transition-colors hover:border-ink-500 hover:bg-ink-800 hover:text-ink-100 ${
							isNavigationExpanded
								? "ml-auto"
								: "absolute top-[14px] -right-3.5"
						}`}
					>
						{isNavigationExpanded ? (
							<DoubleArrowLeftIcon aria-hidden="true" />
						) : (
							<DoubleArrowRightIcon aria-hidden="true" />
						)}
					</button>
				</div>

				<nav aria-label="Views" className="flex flex-1 flex-col gap-1 p-2">
					{navigationModel.destinations.map((destination) => (
						<DesktopNavigationDestinationLink
							key={destination.path}
							destination={destination}
							routeSearch={routeSearch}
							navigationDisplayState={navigationDisplayState}
							isActive={
								destination.path === navigationModel.activeDestinationPath
							}
						/>
					))}
				</nav>

				<div className="shrink-0 border-t border-ink-700 p-2">
					<RepositoryRailLink navigationDisplayState={navigationDisplayState} />
				</div>
			</aside>
		</Tooltip.Provider>
	);
}

export function MobileBottomNavigation({
	navigationModel,
	routeSearch,
}: {
	navigationModel: AppNavigationModel;
	routeSearch: AppRouteSearch;
}) {
	return (
		<nav
			aria-label="Primary navigation"
			className="fixed inset-x-0 bottom-0 z-30 grid h-16 grid-cols-4 border-t border-ink-700 bg-ink-950/95 px-2 pb-[env(safe-area-inset-bottom)] backdrop-blur md:hidden"
		>
			{navigationModel.destinations.map((destination) => {
				const { Icon } = destination;
				const isActive =
					destination.path === navigationModel.activeDestinationPath;
				return (
					<Link
						key={destination.path}
						to={destination.path}
						search={routeSearch}
						aria-current={isActive ? "page" : undefined}
						className={`relative flex min-w-0 flex-col items-center justify-center gap-1 rounded-md font-mono text-[10px] transition-colors ${
							isActive ? "text-mark-300" : "text-ink-500 hover:text-ink-200"
						}`}
					>
						<Icon aria-hidden={true} className="size-[18px]" />
						<span className="truncate">{destination.mobileLabel}</span>
						{isActive ? (
							<span
								aria-hidden="true"
								className="absolute inset-x-5 top-0 h-0.5 rounded-b-full bg-mark-500"
							/>
						) : null}
					</Link>
				);
			})}
		</nav>
	);
}

export function ActivityFeedButton({
	isActivityFeedOpen,
	onToggleActivityFeed,
}: {
	isActivityFeedOpen: boolean;
	onToggleActivityFeed: () => void;
}) {
	return (
		<button
			type="button"
			onClick={onToggleActivityFeed}
			aria-pressed={isActivityFeedOpen}
			aria-label="Toggle activity feed"
			title="Toggle activity feed (a)"
			className={`flex size-8 shrink-0 items-center justify-center rounded-md border transition-colors ${
				isActivityFeedOpen
					? "border-mark-500/60 bg-mark-500/10 text-mark-300"
					: "border-ink-600 bg-ink-850 text-ink-400 hover:border-ink-500 hover:bg-ink-800 hover:text-ink-100"
			}`}
		>
			<ActivityLogIcon aria-hidden="true" />
		</button>
	);
}

export function ExternalResourcesMenu() {
	return (
		<DropdownMenu.Root>
			<DropdownMenu.Trigger asChild>
				<button
					type="button"
					aria-label="Open Pareto resources"
					title="Pareto resources"
					className="flex size-8 shrink-0 items-center justify-center rounded-md border border-ink-600 bg-ink-850 text-ink-400 transition-colors hover:border-ink-500 hover:bg-ink-800 hover:text-ink-100 data-[state=open]:border-mark-500/60 data-[state=open]:bg-mark-500/10 data-[state=open]:text-mark-300"
				>
					<QuestionMarkCircledIcon aria-hidden="true" />
				</button>
			</DropdownMenu.Trigger>
			<DropdownMenu.Portal>
				<DropdownMenu.Content
					align="end"
					sideOffset={8}
					className="z-50 w-72 rounded-lg border border-ink-600 bg-ink-900 p-1.5 shadow-xl shadow-ink-950/70"
				>
					<div className="px-2.5 py-2">
						<p className="font-mono text-[11px] font-semibold tracking-wide text-ink-100 uppercase">
							Pareto resources
						</p>
						<p className="mt-1 text-xs leading-relaxed text-ink-500">
							Code, company, and system design.
						</p>
					</div>
					<DropdownMenu.Separator className="my-1 h-px bg-ink-700" />
					{EXTERNAL_RESOURCES.map(({ label, description, href, Icon }) => (
						<DropdownMenu.Item key={href} asChild>
							<a
								href={href}
								target="_blank"
								rel="noreferrer"
								className="group flex cursor-pointer items-center gap-3 rounded-md px-2.5 py-2.5 outline-none transition-colors data-[highlighted]:bg-ink-800"
							>
								<span className="flex size-8 shrink-0 items-center justify-center rounded-md border border-ink-700 bg-ink-850 text-ink-400 group-data-[highlighted]:border-mark-500/40 group-data-[highlighted]:text-mark-300">
									<Icon aria-hidden="true" />
								</span>
								<span className="min-w-0 flex-1">
									<span className="block font-mono text-xs font-semibold text-ink-200 group-data-[highlighted]:text-ink-50">
										{label}
									</span>
									<span className="mt-0.5 block text-[11px] text-ink-500">
										{description}
									</span>
								</span>
								<ExternalLinkIcon
									aria-hidden="true"
									className="shrink-0 text-ink-600 group-data-[highlighted]:text-ink-400"
								/>
							</a>
						</DropdownMenu.Item>
					))}
				</DropdownMenu.Content>
			</DropdownMenu.Portal>
		</DropdownMenu.Root>
	);
}

export function WorkspaceUtilityGroup({ children }: { children: ReactNode }) {
	return <div className="flex shrink-0 items-center gap-2">{children}</div>;
}

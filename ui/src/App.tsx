import {
	AgentChatSlot,
	activityFeedAvailable,
	DatasetBountySlot,
	datasetBountyActionLabel,
	datasetBountyAvailable,
} from "@edition";
import { ArrowUpIcon } from "@radix-ui/react-icons";
import { useQuery } from "@tanstack/react-query";
import {
	getRouteApi,
	Outlet,
	useNavigate,
	useRouterState,
} from "@tanstack/react-router";
import {
	type CSSProperties,
	createContext,
	lazy,
	type ReactNode,
	Suspense,
	useCallback,
	useContext,
	useEffect,
	useMemo,
	useRef,
	useState,
} from "react";
import { describeApiError } from "./api/apiErrors";
import { EventBusProvider } from "./api/eventBus";
import { datasetListQueryOptions } from "./api/queries";
import {
	type FollowedAgentSearch,
	useFollowAgentSearches,
} from "./api/useFollowAgent";
import type { DatasetSummary } from "./client/types.gen";
import {
	ActivityFeed,
	type SearchHitNavigation,
} from "./components/ActivityFeed";
import {
	ActivityFeedButton,
	buildAppNavigationModel,
	DesktopNavigationRail,
	ExternalResourcesMenu,
	MobileBottomNavigation,
	ParetoProductWordmark,
	type PrimaryNavigationDisplayState,
	parsePrimaryNavigationDisplayState,
	RepositoryIconButton,
	togglePrimaryNavigationDisplayState,
	WorkspaceUtilityGroup,
} from "./components/AppNavigation";
import { DatasetAvailableSoonNotice } from "./components/DatasetAvailableSoonNotice";
import { DatasetScopePicker } from "./components/DatasetScopePicker";
import { EpisodeBrowseGrid } from "./components/EpisodeBrowseGrid";
import { MobileDesktopExperienceNotice } from "./components/MobileDesktopExperienceNotice";
import { SearchBar } from "./components/SearchBar";
import { SelectionBar } from "./components/SelectionBar";
import { TaskFacetPanel } from "./components/TaskFacetPanel";
import {
	isDatasetSummarySearchable,
	isScopeSearchable,
} from "./lib/scopeSearchability";
import { AccessProvider } from "./state/accessContext";
import {
	type ActiveScope,
	ActiveScopeProvider,
	scopeFromSelectedDatasetIds,
	selectedDatasetIdsOfScope,
	singleDatasetIdOfScope,
} from "./state/activeScopeContext";
import {
	EpisodeSelectionProvider,
	useEpisodeSelection,
} from "./state/episodeSelectionContext";
import {
	readStringFromLocalStorage,
	writeStringToLocalStorage,
} from "./state/persistentStorage";
import {
	type AppRouteSearch,
	activeScopeFromRouteSearch,
	type EpisodeOriginPath,
	episodeModeFromRouteSearch,
	episodeOriginPathForNavigation,
	hasDatasetScopeSelection,
	routeSearchForEpisodeNavigation,
	routeSearchWithActiveScope,
	routeSearchWithoutActiveScope,
	routeSearchWithoutEpisode,
	routeSearchWithSearchFilters,
	searchFiltersFromRouteSearch,
	searchModeFromRouteSearch,
	submittedSearchFromRouteSearch,
} from "./state/routerSearch";
import type {
	ConsistencyOutlierReason,
	EpisodeViewMode,
	SearchFilters,
	SearchMode,
	SubmittedSearch,
} from "./state/viewState";

const ConsistencyView = lazy(() =>
	import("./views/ConsistencyView").then(({ ConsistencyView }) => ({
		default: ConsistencyView,
	})),
);
const DatasetsView = lazy(() =>
	import("./views/DatasetsView").then(({ DatasetsView }) => ({
		default: DatasetsView,
	})),
);
const EpisodeView = lazy(() =>
	import("./views/EpisodeView").then(({ EpisodeView }) => ({
		default: EpisodeView,
	})),
);
const SearchView = lazy(() =>
	import("./views/SearchView").then(({ SearchView }) => ({
		default: SearchView,
	})),
);

function RouteViewLoadingFallback() {
	return (
		<section
			aria-busy="true"
			aria-label="Loading view"
			className="mx-auto mt-8 h-48 w-full max-w-6xl rounded-lg border border-ink-700 bg-ink-900 motion-safe:animate-pulse"
		/>
	);
}

function LazyRouteView({ children }: { children: ReactNode }) {
	return (
		<Suspense fallback={<RouteViewLoadingFallback />}>{children}</Suspense>
	);
}

const ACTIVITY_FEED_OPEN_STORAGE_KEY = "pareto.activityFeedOpen";
const FOLLOW_AGENT_STORAGE_KEY = "pareto.followAgent";
const PRIMARY_NAVIGATION_DISPLAY_STATE_STORAGE_KEY =
	"pareto.primaryNavigationDisplayState";
const LEGACY_PRIMARY_NAVIGATION_EXPANDED_STORAGE_KEY =
	"pareto.primaryNavigationExpanded";

function documentTitleForApplicationPathname(
	applicationPathname: string,
): string {
	switch (applicationPathname) {
		case "/browse":
			return "Browse — Pareto";
		case "/search":
			return "Search — Pareto";
		case "/datasets":
			return "Datasets — Pareto";
		case "/consistency":
			return "Consistency — Pareto";
		case "/episode":
			return "Episode — Pareto";
		default:
			return "Pareto — episode search";
	}
}

type ApplicationShellStyle = CSSProperties & {
	"--app-navigation-width": string;
};

declare module "@tanstack/history" {
	interface HistoryState {
		paretoSearchScore?: number;
		paretoConsistencyReason?: ConsistencyOutlierReason;
		paretoEpisodeOrigin?: EpisodeOriginPath;
	}
}

function ConnectionErrorCard({
	error,
	onRetry,
}: {
	error: unknown;
	onRetry: () => void;
}) {
	const describedError = describeApiError(error);
	return (
		<section className="mx-auto mt-20 flex max-w-md flex-col items-start gap-3 rounded-lg border border-alert-500/40 bg-ink-900 p-6">
			<h2 className="microlabel text-alert-400">connection error</h2>
			<p className="text-sm text-ink-100">
				Can't reach the Pareto server. Check the configured API URL and confirm
				the server is running.
			</p>
			<p className="font-mono text-xs text-ink-400">{describedError.message}</p>
			<button
				type="button"
				onClick={onRetry}
				className="rounded-md bg-mark-500 px-3 py-1.5 font-mono text-xs font-semibold text-ink-950 transition-colors hover:bg-mark-400"
			>
				Retry
			</button>
		</section>
	);
}

function DatasetScopeOnboarding({
	datasetSummaries,
	isDatasetRegistryLoading,
	onScopeChange,
}: {
	datasetSummaries: readonly DatasetSummary[];
	isDatasetRegistryLoading: boolean;
	onScopeChange: (scope: ActiveScope) => void;
}) {
	return (
		<section className="relative mx-auto flex min-h-128 w-full items-center justify-center pb-16 text-center">
			<div className="absolute -top-5 left-0 hidden w-36 flex-col items-center gap-1.5 text-center text-ink-500 sm:flex">
				<ArrowUpIcon aria-hidden="true" className="size-5 text-mark-400" />
				<p className="microlabel leading-relaxed">
					change anytime in the top bar
				</p>
			</div>
			<div className="flex max-w-xl flex-col items-center px-4">
				<h1 className="mt-3 font-mono text-2xl font-semibold tracking-tight text-ink-100 sm:text-3xl">
					Choose to start
				</h1>
				<div className="mt-7">
					<DatasetScopePicker
						datasetSummaries={datasetSummaries}
						activeScope={{ kind: "all" }}
						onScopeChange={onScopeChange}
						disabled={isDatasetRegistryLoading}
						hasSelectedScope={false}
						appearance="onboarding"
					/>
				</div>
			</div>
		</section>
	);
}

/**
 * The main column; reads the selection only for the bottom padding that
 * keeps content clear of the selection tray.
 */
function MainWithSelectionPadding({ children }: { children: ReactNode }) {
	const { selectedEpisodeIndices } = useEpisodeSelection();
	return (
		<main
			className={`mx-auto w-full max-w-[1400px] min-w-0 flex-1 px-4 py-5 ${
				selectedEpisodeIndices.length > 0 ? "pb-28" : ""
			}`}
		>
			{children}
		</main>
	);
}

type EpisodeNavigation = {
	datasetId: string;
	episodeIndex: number;
	scoreFromSearch?: number;
	mode?: EpisodeViewMode;
	consistencyReason?: ConsistencyOutlierReason;
};

type AppRouteContextValue = {
	activeScope: ActiveScope;
	hasSelectedDatasetScope: boolean;
	datasets: readonly DatasetSummary[];
	isDatasetRegistryLoading: boolean;
	routeSearch: AppRouteSearch;
	submittedSearch: SubmittedSearch | null;
	searchFilters: SearchFilters;
	searchMode: SearchMode;
	onSearchModeChange: (searchMode: SearchMode) => void;
	onSearchFiltersChange: (searchFilters: SearchFilters) => void;
	onSelectDatasetScope: (scope: ActiveScope) => void;
	onSubmitSearch: (queryText: string) => void;
	onDrillIntoDataset: (datasetId: string) => void;
	onNavigateToDatasets: () => void;
	onNavigateToBrowse: () => void;
	onNavigateToEpisode: (episodeNavigation: EpisodeNavigation) => void;
};

const AppRouteContext = createContext<AppRouteContextValue | null>(null);

function useAppRouteContext(): AppRouteContextValue {
	const contextValue = useContext(AppRouteContext);
	if (contextValue === null) {
		throw new Error("route views require AppRouteContext");
	}
	return contextValue;
}

const rootRouteApi = getRouteApi("__root__");

function AppShell() {
	const routeSearch = rootRouteApi.useSearch();
	const navigate = useNavigate();
	const currentPathname = useRouterState({
		select: (routerState) => routerState.location.pathname,
	});
	const currentHistoryState = useRouterState({
		select: (routerState) => routerState.location.state,
	});
	const activeScope = useMemo(
		() => activeScopeFromRouteSearch(routeSearch),
		[routeSearch],
	);
	const hasSelectedDatasetScope = hasDatasetScopeSelection(routeSearch);
	const singleDatasetId = singleDatasetIdOfScope(activeScope);
	const submittedSearch = useMemo(
		() => submittedSearchFromRouteSearch(routeSearch),
		[routeSearch],
	);
	const searchFilters = useMemo(
		() => searchFiltersFromRouteSearch(routeSearch),
		[routeSearch],
	);
	const primaryNavigationRouteSearch = routeSearchWithoutEpisode(routeSearch);
	const searchMode = searchModeFromRouteSearch(routeSearch);
	const datasetsQuery = useQuery(datasetListQueryOptions());
	const [searchDraftText, setSearchDraftText] = useState(routeSearch.q ?? "");

	const [isActivityFeedOpen, setIsActivityFeedOpen] = useState(
		() =>
			activityFeedAvailable &&
			readStringFromLocalStorage(ACTIVITY_FEED_OPEN_STORAGE_KEY) === "true",
	);
	const [isDatasetBountyDialogOpen, setIsDatasetBountyDialogOpen] =
		useState(false);
	const [isFollowAgentEnabled, setIsFollowAgentEnabled] = useState(
		() => readStringFromLocalStorage(FOLLOW_AGENT_STORAGE_KEY) === "true",
	);
	const [primaryNavigationDisplayState, setPrimaryNavigationDisplayState] =
		useState<PrimaryNavigationDisplayState>(() => {
			const storedNavigationState = parsePrimaryNavigationDisplayState(
				readStringFromLocalStorage(
					PRIMARY_NAVIGATION_DISPLAY_STATE_STORAGE_KEY,
				) ??
					readStringFromLocalStorage(
						LEGACY_PRIMARY_NAVIGATION_EXPANDED_STORAGE_KEY,
					),
			);
			if (storedNavigationState !== null) {
				return storedNavigationState;
			}
			return window.matchMedia("(min-width: 1280px)").matches
				? "expanded"
				: "collapsed";
		});
	/** Actor of the last followed search — drives the banner over the grid. */
	const [followedSearchActor, setFollowedSearchActor] = useState<string | null>(
		null,
	);

	const searchInputRef = useRef<HTMLInputElement | null>(null);
	const datasetBountyButtonRef = useRef<HTMLButtonElement | null>(null);
	const hasAppliedInitialRoutingRef = useRef(false);

	useEffect(() => {
		setSearchDraftText(routeSearch.q ?? "");
	}, [routeSearch.q]);

	useEffect(() => {
		document.title = documentTitleForApplicationPathname(currentPathname);
	}, [currentPathname]);

	const setActivityFeedOpenAndPersist = useCallback((nextIsOpen: boolean) => {
		setIsActivityFeedOpen(nextIsOpen);
		writeStringToLocalStorage(
			ACTIVITY_FEED_OPEN_STORAGE_KEY,
			String(nextIsOpen),
		);
	}, []);

	const setFollowAgentEnabledAndPersist = useCallback(
		(nextIsEnabled: boolean) => {
			setIsFollowAgentEnabled(nextIsEnabled);
			writeStringToLocalStorage(
				FOLLOW_AGENT_STORAGE_KEY,
				String(nextIsEnabled),
			);
			if (!nextIsEnabled) {
				setFollowedSearchActor(null);
			}
		},
		[],
	);

	const togglePrimaryNavigationAndPersist = useCallback(() => {
		setPrimaryNavigationDisplayState((currentDisplayState) => {
			const nextDisplayState =
				togglePrimaryNavigationDisplayState(currentDisplayState);
			writeStringToLocalStorage(
				PRIMARY_NAVIGATION_DISPLAY_STATE_STORAGE_KEY,
				nextDisplayState,
			);
			writeStringToLocalStorage(
				LEGACY_PRIMARY_NAVIGATION_EXPANDED_STORAGE_KEY,
				null,
			);
			return nextDisplayState;
		});
	}, []);

	const navigateToBrowse = useCallback(() => {
		void navigate({
			to: "/browse",
			search: routeSearchWithoutEpisode(routeSearch),
		});
	}, [navigate, routeSearch]);

	const navigateToDatasets = useCallback(() => {
		void navigate({
			to: "/datasets",
			search: routeSearchWithoutEpisode(routeSearch),
		});
	}, [navigate, routeSearch]);

	const navigateToEpisode = useCallback(
		(episodeNavigation: EpisodeNavigation) => {
			const episodeOrigin = episodeOriginPathForNavigation({
				currentPathname,
				routeSearch,
				previousEpisodeOrigin: currentHistoryState.paretoEpisodeOrigin,
			});
			void navigate({
				to: "/episode",
				search: {
					...routeSearchForEpisodeNavigation(routeSearch, episodeOrigin),
					ds: episodeNavigation.datasetId,
					ep: episodeNavigation.episodeIndex,
					mode: episodeNavigation.mode ?? "normal",
				},
				state: (previousHistoryState) => ({
					...previousHistoryState,
					paretoSearchScore: episodeNavigation.scoreFromSearch,
					paretoConsistencyReason: episodeNavigation.consistencyReason,
					paretoEpisodeOrigin: episodeOrigin,
				}),
			});
		},
		[
			currentHistoryState.paretoEpisodeOrigin,
			currentPathname,
			navigate,
			routeSearch,
		],
	);

	const navigateOnCurrentRoute = useCallback(
		(
			nextRouteSearch: AppRouteSearch,
			navigationOptions: { replace: boolean; resetScroll?: boolean },
		) => {
			const { replace, resetScroll } = navigationOptions;
			switch (currentPathname) {
				case "/browse":
					void navigate({
						to: "/browse",
						search: nextRouteSearch,
						replace,
						resetScroll,
					});
					return;
				case "/search":
					void navigate({
						to: "/search",
						search: nextRouteSearch,
						replace,
						resetScroll,
					});
					return;
				case "/datasets":
					void navigate({
						to: "/datasets",
						search: nextRouteSearch,
						replace,
						resetScroll,
					});
					return;
				case "/consistency":
					void navigate({
						to: "/consistency",
						search: nextRouteSearch,
						replace,
						resetScroll,
					});
					return;
				case "/episode":
					void navigate({
						to: "/episode",
						search: nextRouteSearch,
						state: true,
						replace,
						resetScroll,
					});
					return;
				default:
					void navigate({
						to: "/browse",
						search: routeSearchWithoutEpisode(nextRouteSearch),
						replace,
						resetScroll,
					});
			}
		},
		[currentPathname, navigate],
	);

	const updateScopeOnCurrentRoute = useCallback(
		(nextActiveScope: ActiveScope, replace = false) => {
			const nextSearchFilters = { ...searchFilters, cameraKey: null };
			const scopeSearch = routeSearchWithActiveScope(
				routeSearchWithSearchFilters(routeSearch, nextSearchFilters),
				nextActiveScope,
			);
			navigateOnCurrentRoute(scopeSearch, { replace });
		},
		[navigateOnCurrentRoute, routeSearch, searchFilters],
	);

	const handleHeaderScopeSelected = useCallback(
		(nextActiveScope: ActiveScope) => {
			updateScopeOnCurrentRoute(nextActiveScope);
		},
		[updateScopeOnCurrentRoute],
	);

	const handleHeaderScopeCleared = useCallback(() => {
		const nextSearchFilters = { ...searchFilters, cameraKey: null };
		const routeSearchWithoutScope = routeSearchWithoutActiveScope(
			routeSearchWithSearchFilters(routeSearch, nextSearchFilters),
		);
		navigateOnCurrentRoute(routeSearchWithoutScope, { replace: false });
	}, [navigateOnCurrentRoute, routeSearch, searchFilters]);

	const handleSearchFiltersChange = useCallback(
		(nextSearchFilters: SearchFilters) => {
			void navigate({
				to: "/search",
				search: routeSearchWithSearchFilters(routeSearch, nextSearchFilters),
				replace: true,
				resetScroll: false,
			});
		},
		[navigate, routeSearch],
	);

	const handleExactTaskChange = useCallback(
		(exactTask: string | null) => {
			const nextSearchFilters: SearchFilters = {
				...searchFilters,
				exactTask,
				// Exact selection and free-text substring filtering are mutually
				// exclusive debugger states.
				taskContains: "",
			};
			navigateOnCurrentRoute(
				routeSearchWithSearchFilters(routeSearch, nextSearchFilters),
				{ replace: true, resetScroll: false },
			);
		},
		[navigateOnCurrentRoute, routeSearch, searchFilters],
	);

	const handleSearchModeChange = useCallback(
		(nextSearchMode: SearchMode) => {
			void navigate({
				to: "/search",
				search: {
					...routeSearchWithoutEpisode(routeSearch),
					smode: nextSearchMode,
				},
			});
		},
		[navigate, routeSearch],
	);

	const handleSearchDraftChange = useCallback(
		(nextDraftText: string) => {
			setSearchDraftText(nextDraftText);
			// Clearing the box retires the submitted query right away so a stale
			// `q` never lingers in the URL and resurfaces as frame hits later.
			// resetScroll:false — a live URL tweak must not teleport the page.
			if (nextDraftText.trim() === "" && routeSearch.q !== undefined) {
				navigateOnCurrentRoute(
					{ ...routeSearch, q: undefined },
					{ replace: true, resetScroll: false },
				);
			}
		},
		[navigateOnCurrentRoute, routeSearch],
	);

	const handleSubmitSearch = useCallback(
		(queryText: string) => {
			setFollowedSearchActor(null);
			setSearchDraftText(queryText);
			void navigate({
				to: "/search",
				search: {
					...routeSearchWithoutEpisode(routeSearch),
					q: queryText,
				},
			});
		},
		[navigate, routeSearch],
	);

	const handleDrillIntoDataset = useCallback(
		(datasetId: string) => {
			setFollowedSearchActor(null);
			const nextSearchFilters = { ...searchFilters, cameraKey: null };
			void navigate({
				to: "/search",
				search: {
					...routeSearchWithoutEpisode(
						routeSearchWithActiveScope(
							routeSearchWithSearchFilters(routeSearch, nextSearchFilters),
							{ kind: "one", datasetId },
						),
					),
					smode: "episodes",
				},
			});
		},
		[navigate, routeSearch, searchFilters],
	);

	// Follow mode: mirror agent searches through the normal search flow so
	// the grid shows what the agent just saw (including its camera and task
	// filters — they shape the results the agent got).
	const applyFollowedSearch = useCallback(
		(followedSearch: FollowedAgentSearch) => {
			const followedSearchFilters = {
				...searchFilters,
				cameraKey: followedSearch.cameraKey,
				taskContains: followedSearch.taskContains,
				exactTask: followedSearch.exactTask,
				flaggedOnly: followedSearch.flaggedOnly,
			};
			setSearchDraftText(followedSearch.queryText);
			setFollowedSearchActor(followedSearch.actor);
			void navigate({
				to: "/search",
				search: {
					...routeSearchWithoutEpisode(
						routeSearchWithActiveScope(
							routeSearchWithSearchFilters(routeSearch, followedSearchFilters),
							{ kind: "one", datasetId: followedSearch.datasetId },
						),
					),
					q: followedSearch.queryText,
					smode: "episodes",
				},
			});
		},
		[navigate, routeSearch, searchFilters],
	);

	useFollowAgentSearches({
		enabled: activityFeedAvailable && isFollowAgentEnabled,
		onApplyFollowedSearch: applyFollowedSearch,
	});

	const datasets = datasetsQuery.data?.datasets;

	// Reconcile an explicit (one/list) scope against the server's registry: drop
	// any named datasets that are no longer registered and re-canonicalize the
	// survivors (a list that collapses to one member becomes the `one` scope). If
	// none survive, fall back to an indexed dataset, then any, then all. The all
	// scope needs no reconciliation — it is valid for any registry.
	useEffect(() => {
		if (datasets === undefined || activeScope.kind === "all") {
			return;
		}
		const registryDatasetIds = new Set(datasets.map((dataset) => dataset.id));
		const selectedDatasetIds = selectedDatasetIdsOfScope(activeScope);
		const survivingDatasetIds = selectedDatasetIds.filter((datasetId) =>
			registryDatasetIds.has(datasetId),
		);
		if (survivingDatasetIds.length === selectedDatasetIds.length) {
			return;
		}
		if (survivingDatasetIds.length === 0) {
			const fallbackDataset =
				datasets.find(isDatasetSummarySearchable) ?? datasets[0];
			updateScopeOnCurrentRoute(
				fallbackDataset === undefined
					? { kind: "all" }
					: { kind: "one", datasetId: fallbackDataset.id },
				true,
			);
			return;
		}
		updateScopeOnCurrentRoute(
			scopeFromSelectedDatasetIds(survivingDatasetIds),
			true,
		);
	}, [datasets, activeScope, updateScopeOnCurrentRoute]);

	// First load with an empty registry lands on the datasets page.
	useEffect(() => {
		if (hasAppliedInitialRoutingRef.current || datasets === undefined) {
			return;
		}
		hasAppliedInitialRoutingRef.current = true;
		if (datasets.length === 0) {
			void navigate({
				to: "/datasets",
				search: routeSearchWithoutEpisode(routeSearch),
				replace: true,
			});
		}
	}, [datasets, navigate, routeSearch]);

	// Global keys: "/" focuses the search input, "a" toggles the activity feed.
	useEffect(() => {
		const handleKeyDown = (event: KeyboardEvent) => {
			if (event.defaultPrevented) {
				return;
			}
			const eventTarget = event.target as HTMLElement | null;
			if (
				eventTarget !== null &&
				(eventTarget.tagName === "INPUT" ||
					eventTarget.tagName === "TEXTAREA" ||
					eventTarget.tagName === "SELECT" ||
					eventTarget.isContentEditable)
			) {
				return;
			}
			if (event.key === "/") {
				event.preventDefault();
				searchInputRef.current?.focus();
				searchInputRef.current?.select();
			} else if (
				activityFeedAvailable &&
				event.key === "a" &&
				!event.ctrlKey &&
				!event.metaKey &&
				!event.altKey
			) {
				event.preventDefault();
				setActivityFeedOpenAndPersist(!isActivityFeedOpen);
			}
		};
		window.addEventListener("keydown", handleKeyDown);
		return () => window.removeEventListener("keydown", handleKeyDown);
	}, [isActivityFeedOpen, setActivityFeedOpenAndPersist]);

	// A clicked top-episode chip in the feed: jump to that episode with the
	// event's query active so the frame-hit timeline matches what the agent
	// (or CLI) was looking at.
	const handleOpenSearchHitFromFeed = (searchHit: SearchHitNavigation) => {
		const feedSearchFilters = { ...searchFilters, cameraKey: null };
		setSearchDraftText(searchHit.queryText);
		void navigate({
			to: "/episode",
			search: {
				...routeSearchWithActiveScope(
					routeSearchWithSearchFilters(routeSearch, feedSearchFilters),
					{ kind: "one", datasetId: searchHit.datasetId },
				),
				q: searchHit.queryText,
				ds: searchHit.datasetId,
				ep: searchHit.episodeIndex,
				mode: "normal",
			},
			state: (previousHistoryState) => ({
				...previousHistoryState,
				paretoSearchScore: searchHit.score,
				paretoConsistencyReason: undefined,
				paretoEpisodeOrigin: "/search",
			}),
		});
	};

	const appRouteContextValue = useMemo<AppRouteContextValue>(
		() => ({
			activeScope,
			hasSelectedDatasetScope,
			datasets: datasets ?? [],
			isDatasetRegistryLoading: datasets === undefined,
			routeSearch,
			submittedSearch,
			searchFilters,
			searchMode,
			onSearchModeChange: handleSearchModeChange,
			onSearchFiltersChange: handleSearchFiltersChange,
			onSelectDatasetScope: handleHeaderScopeSelected,
			onSubmitSearch: handleSubmitSearch,
			onDrillIntoDataset: handleDrillIntoDataset,
			onNavigateToDatasets: navigateToDatasets,
			onNavigateToBrowse: navigateToBrowse,
			onNavigateToEpisode: navigateToEpisode,
		}),
		[
			activeScope,
			hasSelectedDatasetScope,
			datasets,
			routeSearch,
			submittedSearch,
			searchFilters,
			searchMode,
			handleSearchModeChange,
			handleSearchFiltersChange,
			handleHeaderScopeSelected,
			handleSubmitSearch,
			handleDrillIntoDataset,
			navigateToDatasets,
			navigateToBrowse,
			navigateToEpisode,
		],
	);

	const isServerUnreachable =
		datasetsQuery.isError && datasetsQuery.data === undefined;
	const episodeOrigin =
		currentHistoryState.paretoEpisodeOrigin ??
		(routeSearch.q === undefined ? "/browse" : "/search");
	const navigationModel = buildAppNavigationModel({
		currentPathname,
		episodeOriginPathname: episodeOrigin,
	});
	const applicationShellStyle: ApplicationShellStyle = {
		"--app-navigation-width":
			primaryNavigationDisplayState === "expanded" ? "13rem" : "4rem",
	};
	// Inside a cluster drill-down the task filter makes no sense — clustering
	// is task-scoped, so the cluster has exactly one task (shown in its header).
	// The noise bucket spans tasks, so its drill-down keeps the filter.
	const isInsideClusterDrillDown =
		currentPathname === "/browse" &&
		routeSearch.cluster !== undefined &&
		routeSearch.cluster !== "noise";
	const showsTaskDebugger =
		(currentPathname === "/browse" ||
			currentPathname === "/search" ||
			currentPathname === "/consistency") &&
		!isInsideClusterDrillDown;

	// The selection provider is keyed INSIDE the shell so switching datasets
	// swaps selections cleanly without remounting the shell — follow mode and
	// feed navigation rely on search/view state surviving a dataset switch.
	// In the all scope there is no single dataset, so selection is inert.
	return (
		<ActiveScopeProvider
			activeScope={activeScope}
			onActiveScopeChange={(nextActiveScope) =>
				updateScopeOnCurrentRoute(nextActiveScope)
			}
		>
			<AppRouteContext.Provider value={appRouteContextValue}>
				<div className="flex min-h-screen" style={applicationShellStyle}>
					<DesktopNavigationRail
						navigationModel={navigationModel}
						routeSearch={primaryNavigationRouteSearch}
						navigationDisplayState={primaryNavigationDisplayState}
						onToggleNavigation={togglePrimaryNavigationAndPersist}
					/>

					<div className="flex min-w-0 flex-1 flex-col pb-16 md:pb-0">
						<header className="sticky top-0 z-30 border-b border-ink-700 bg-ink-950/95 backdrop-blur">
							<div className="mx-auto grid w-full max-w-[1400px] grid-cols-[auto_1fr] items-center gap-2 px-3 py-2 md:flex md:h-[57px] md:gap-3 md:px-4 md:py-0">
								<div className="md:hidden">
									<ParetoProductWordmark />
								</div>

								<div className="col-start-2 row-start-1 justify-self-end md:order-3 md:col-auto md:row-auto md:justify-self-auto">
									<WorkspaceUtilityGroup>
										{activityFeedAvailable ? (
											<ActivityFeedButton
												isActivityFeedOpen={isActivityFeedOpen}
												onToggleActivityFeed={() =>
													setActivityFeedOpenAndPersist(!isActivityFeedOpen)
												}
											/>
										) : null}
										<RepositoryIconButton />
										<ExternalResourcesMenu />
										<AgentChatSlot
											activeScope={activeScope}
											selectedTask={searchFilters.exactTask}
										/>
										{datasetBountyAvailable ? (
											<button
												ref={datasetBountyButtonRef}
												type="button"
												onClick={() => setIsDatasetBountyDialogOpen(true)}
												className="h-8 shrink-0 rounded-md border border-mark-500/60 bg-mark-500/10 px-3 font-mono text-xs font-semibold text-mark-300 transition-colors hover:border-mark-400 hover:bg-mark-500/20 hover:text-mark-200"
											>
												{datasetBountyActionLabel}
											</button>
										) : null}
									</WorkspaceUtilityGroup>
									<DatasetBountySlot
										isOpen={isDatasetBountyDialogOpen}
										onOpenChange={setIsDatasetBountyDialogOpen}
										returnFocusRef={datasetBountyButtonRef}
									/>
								</div>

								<div className="col-span-2 row-start-2 flex min-w-0 items-center gap-2 md:order-2 md:col-auto md:row-auto md:flex-1 md:gap-3">
									<DatasetScopePicker
										datasetSummaries={datasets ?? []}
										activeScope={activeScope}
										onScopeChange={handleHeaderScopeSelected}
										onClearScopeSelection={handleHeaderScopeCleared}
										disabled={datasets === undefined}
										hasSelectedScope={hasSelectedDatasetScope}
									/>
									<SearchBar
										searchInputRef={searchInputRef}
										queryText={searchDraftText}
										onQueryTextChange={handleSearchDraftChange}
										onSubmitSearch={handleSubmitSearch}
										isSearchAvailable={
											hasSelectedDatasetScope &&
											isScopeSearchable(activeScope, datasets ?? [])
										}
										unavailableHint={
											!hasSelectedDatasetScope
												? "Choose datasets to start searching"
												: datasets !== undefined && datasets.length === 0
													? "Register a dataset to start searching"
													: activeScope.kind === "all"
														? "No datasets are indexed yet"
														: activeScope.kind === "list"
															? "Some selected datasets are not indexed yet"
															: "The selected dataset is not indexed yet"
										}
									/>
								</div>
							</div>
							<MobileDesktopExperienceNotice />
						</header>

						<EpisodeSelectionProvider
							key={singleDatasetId ?? "no-dataset"}
							datasetId={singleDatasetId}
						>
							<div className="flex flex-1 items-stretch">
								<MainWithSelectionPadding>
									{showsTaskDebugger && hasSelectedDatasetScope ? (
										<TaskFacetPanel
											activeScope={activeScope}
											datasetSummaries={datasets ?? []}
											selectedTask={searchFilters.exactTask}
											onSelectedTaskChange={handleExactTaskChange}
										/>
									) : null}
									{followedSearchActor !== null &&
									currentPathname === "/search" ? (
										<div className="mb-4 flex items-center gap-2.5 rounded-md border border-mark-500/40 bg-mark-500/10 px-3 py-2">
											<span
												aria-hidden="true"
												className="h-1.5 w-1.5 shrink-0 rounded-full bg-mark-500"
											/>
											<p className="min-w-0 flex-1 truncate font-mono text-xs text-mark-300">
												following{" "}
												<span className="font-semibold">
													{followedSearchActor}
												</span>{" "}
												— showing their latest search
											</p>
											<button
												type="button"
												onClick={() => setFollowAgentEnabledAndPersist(false)}
												className="shrink-0 rounded border border-mark-500/50 px-2 py-0.5 font-mono text-[11px] text-mark-300 transition-colors hover:bg-mark-500/20"
											>
												stop
											</button>
										</div>
									) : null}
									{isServerUnreachable ? (
										<ConnectionErrorCard
											error={datasetsQuery.error}
											onRetry={() => {
												void datasetsQuery.refetch();
											}}
										/>
									) : (
										<Outlet />
									)}
								</MainWithSelectionPadding>

								{activityFeedAvailable && isActivityFeedOpen ? (
									<ActivityFeed
										isFollowAgentEnabled={isFollowAgentEnabled}
										onToggleFollowAgent={() =>
											setFollowAgentEnabledAndPersist(!isFollowAgentEnabled)
										}
										onOpenSearchHit={handleOpenSearchHitFromFeed}
										onClose={() => setActivityFeedOpenAndPersist(false)}
									/>
								) : null}
							</div>

							{singleDatasetId === null ? null : (
								<SelectionBar datasetId={singleDatasetId} />
							)}
						</EpisodeSelectionProvider>

						<MobileBottomNavigation
							navigationModel={navigationModel}
							routeSearch={primaryNavigationRouteSearch}
						/>
					</div>
				</div>
			</AppRouteContext.Provider>
		</ActiveScopeProvider>
	);
}

export function App() {
	return (
		<AccessProvider>
			<EventBusProvider>
				<AppShell />
			</EventBusProvider>
		</AccessProvider>
	);
}

export function SearchRouteView() {
	const routeContext = useAppRouteContext();
	if (!routeContext.hasSelectedDatasetScope) {
		return (
			<DatasetScopeOnboarding
				datasetSummaries={routeContext.datasets}
				isDatasetRegistryLoading={routeContext.isDatasetRegistryLoading}
				onScopeChange={(scope) => routeContext.onSelectDatasetScope(scope)}
			/>
		);
	}
	return (
		<LazyRouteView>
			<SearchView
				searchMode={routeContext.searchMode}
				onSearchModeChange={routeContext.onSearchModeChange}
				onDrillIntoDataset={routeContext.onDrillIntoDataset}
				activeScope={routeContext.activeScope}
				datasetSummaries={routeContext.datasets}
				submittedSearch={routeContext.submittedSearch}
				filters={routeContext.searchFilters}
				onFiltersChange={routeContext.onSearchFiltersChange}
				onSubmitSearch={routeContext.onSubmitSearch}
				onOpenEpisode={(datasetId, episodeIndex, scoreFromSearch) =>
					routeContext.onNavigateToEpisode({
						datasetId,
						episodeIndex,
						scoreFromSearch,
					})
				}
				onNavigateToDatasets={routeContext.onNavigateToDatasets}
			/>
		</LazyRouteView>
	);
}

export function DatasetsRouteView() {
	const routeContext = useAppRouteContext();
	return (
		<LazyRouteView>
			<DatasetsView onOpenDatasetInSearch={routeContext.onDrillIntoDataset} />
		</LazyRouteView>
	);
}

export function ConsistencyRouteView() {
	const routeContext = useAppRouteContext();
	return (
		<LazyRouteView>
			<ConsistencyView
				exactTask={routeContext.searchFilters.exactTask}
				onOpenEpisode={(datasetId, episodeIndex, consistencyReason) =>
					routeContext.onNavigateToEpisode({
						datasetId,
						episodeIndex,
						mode: "normal",
						consistencyReason,
					})
				}
				onNavigateToDatasets={routeContext.onNavigateToDatasets}
			/>
		</LazyRouteView>
	);
}

export function BrowseRouteView() {
	const routeContext = useAppRouteContext();
	if (!routeContext.hasSelectedDatasetScope) {
		return (
			<DatasetScopeOnboarding
				datasetSummaries={routeContext.datasets}
				isDatasetRegistryLoading={routeContext.isDatasetRegistryLoading}
				onScopeChange={(scope) => routeContext.onSelectDatasetScope(scope)}
			/>
		);
	}
	// The grid mounts without waiting for /api/datasets so its browse/cluster
	// queries fire in parallel with the registry fetch. Scope availability is
	// still registry-owned: once /api/datasets settles, the grid gates explicit
	// scopes on isScopeSearchable (a partially indexed dataset answers 200 with
	// partial data, so a 404/409 check alone cannot express readiness).
	const explicitlySelectedDatasetIds = new Set(
		selectedDatasetIdsOfScope(routeContext.activeScope),
	);
	const isScopeIndexing = routeContext.datasets.some(
		(dataset) =>
			dataset.status === "indexing" &&
			(routeContext.activeScope.kind === "all" ||
				explicitlySelectedDatasetIds.has(dataset.id)),
	);
	return (
		<EpisodeBrowseGrid
			activeScope={routeContext.activeScope}
			datasetSummaries={routeContext.datasets}
			isDatasetRegistryLoading={routeContext.isDatasetRegistryLoading}
			exactTask={routeContext.searchFilters.exactTask}
			isScopeIndexing={isScopeIndexing}
			selectedClusterRouteParameter={routeContext.routeSearch.cluster}
			selectedClusterDatasetRouteParameter={
				routeContext.routeSearch.cluster_dataset
			}
		/>
	);
}

export function EpisodeRouteView() {
	const routeContext = useAppRouteContext();
	const navigate = useNavigate();
	const historyState = useRouterState({
		select: (routerState) => routerState.location.state,
	});
	const datasetId = routeContext.routeSearch.ds;
	const episodeIndex = routeContext.routeSearch.ep;
	const mode = episodeModeFromRouteSearch(routeContext.routeSearch);
	const episodeOrigin = episodeOriginPathForNavigation({
		currentPathname: "/episode",
		routeSearch: routeContext.routeSearch,
		previousEpisodeOrigin: historyState.paretoEpisodeOrigin,
	});

	if (datasetId === undefined || episodeIndex === undefined) {
		return (
			<section className="mx-auto mt-16 flex max-w-md flex-col items-start gap-3 rounded-lg border border-alert-500/40 bg-ink-900 p-6">
				<h1 className="font-mono text-sm font-semibold text-alert-400">
					Invalid episode link
				</h1>
				<p className="text-sm text-ink-300">
					An episode link needs both a dataset and a non-negative episode index.
				</p>
				<button
					type="button"
					onClick={routeContext.onNavigateToBrowse}
					className="rounded-md bg-mark-500 px-3 py-1.5 font-mono text-xs font-semibold text-ink-950 transition-colors hover:bg-mark-400"
				>
					Browse episodes
				</button>
			</section>
		);
	}
	if (routeContext.isDatasetRegistryLoading) {
		return (
			<div className="mx-auto mt-16 h-32 w-full max-w-md rounded-lg border border-ink-700 bg-ink-900 motion-safe:animate-pulse" />
		);
	}
	const episodeDatasetSummary = routeContext.datasets.find(
		(dataset) => dataset.id === datasetId,
	);
	if (
		episodeDatasetSummary !== undefined &&
		!isDatasetSummarySearchable(episodeDatasetSummary)
	) {
		return <DatasetAvailableSoonNotice />;
	}

	const navigateBackToOrigin = () => {
		void navigate({
			to: episodeOrigin,
			search: routeSearchWithoutEpisode(routeContext.routeSearch),
		});
	};
	const setActiveQuery = (queryText: string | null) => {
		void navigate({
			to: "/episode",
			search: { ...routeContext.routeSearch, q: queryText ?? undefined },
			// The search-result score belongs to the query the user arrived
			// with; changing or clearing the query retires it.
			state: (previousHistoryState) => ({
				...previousHistoryState,
				paretoSearchScore: undefined,
			}),
			replace: true,
			resetScroll: false,
		});
	};
	const backDestinationLabel =
		episodeOrigin === "/browse"
			? "browse"
			: episodeOrigin === "/consistency"
				? "consistency"
				: routeContext.submittedSearch === null
					? "search"
					: "results";

	return (
		<LazyRouteView>
			<EpisodeView
				key={`${datasetId}#${episodeIndex}`}
				datasetId={datasetId}
				episodeIndex={episodeIndex}
				activeQueryText={routeContext.submittedSearch?.queryText ?? null}
				onActiveQueryChange={setActiveQuery}
				scoreFromSearch={historyState.paretoSearchScore ?? null}
				mode={mode}
				onModeChange={(nextMode) => {
					void navigate({
						to: "/episode",
						search: { ...routeContext.routeSearch, mode: nextMode },
						state: true,
					});
				}}
				consistencyReason={historyState.paretoConsistencyReason}
				datasetSummaries={routeContext.datasets}
				exactTask={routeContext.searchFilters.exactTask}
				isSelectionEnabled={
					routeContext.activeScope.kind === "one" &&
					routeContext.activeScope.datasetId === datasetId
				}
				onOpenEpisode={(neighborDatasetId, neighborEpisodeIndex) =>
					routeContext.onNavigateToEpisode({
						datasetId: neighborDatasetId,
						episodeIndex: neighborEpisodeIndex,
					})
				}
				onBackToResults={navigateBackToOrigin}
				backDestinationLabel={backDestinationLabel}
			/>
		</LazyRouteView>
	);
}

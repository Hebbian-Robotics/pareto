import {
	createRootRoute,
	createRoute,
	createRouter,
	Navigate,
} from "@tanstack/react-router";
import {
	App,
	BrowseRouteView,
	ConsistencyRouteView,
	DatasetsRouteView,
	EpisodeRouteView,
	SearchRouteView,
} from "./App";
import { validateAppRouteSearch } from "./state/routerSearch";

const rootRoute = createRootRoute({
	component: App,
	validateSearch: validateAppRouteSearch,
});

const indexRoute = createRoute({
	getParentRoute: () => rootRoute,
	path: "/",
	component: () => (
		<Navigate to="/browse" search={(currentSearch) => currentSearch} replace />
	),
});

const browseRoute = createRoute({
	getParentRoute: () => rootRoute,
	path: "/browse",
	component: BrowseRouteView,
});

const searchRoute = createRoute({
	getParentRoute: () => rootRoute,
	path: "/search",
	component: SearchRouteView,
});

const datasetsRoute = createRoute({
	getParentRoute: () => rootRoute,
	path: "/datasets",
	component: DatasetsRouteView,
});

const consistencyRoute = createRoute({
	getParentRoute: () => rootRoute,
	path: "/consistency",
	component: ConsistencyRouteView,
});

const episodeRoute = createRoute({
	getParentRoute: () => rootRoute,
	path: "/episode",
	component: EpisodeRouteView,
});

const routeTree = rootRoute.addChildren([
	indexRoute,
	browseRoute,
	searchRoute,
	datasetsRoute,
	consistencyRoute,
	episodeRoute,
]);

export const router = createRouter({ routeTree });

declare module "@tanstack/react-router" {
	interface Register {
		router: typeof router;
	}
}

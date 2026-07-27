import { describe, expect, it } from "vitest";
import {
	buildAppNavigationModel,
	parsePrimaryNavigationDisplayState,
	togglePrimaryNavigationDisplayState,
} from "./AppNavigation";

describe("buildAppNavigationModel", () => {
	it("marks a top-level destination active", () => {
		const navigationModel = buildAppNavigationModel({
			currentPathname: "/datasets",
			episodeOriginPathname: null,
		});

		expect(navigationModel.activeDestinationPath).toBe("/datasets");
	});

	it("keeps the originating area active while an episode is open", () => {
		const navigationModel = buildAppNavigationModel({
			currentPathname: "/episode",
			episodeOriginPathname: "/consistency",
		});

		expect(navigationModel.activeDestinationPath).toBe("/consistency");
	});

	it("represents an unknown route without inventing an active destination", () => {
		const navigationModel = buildAppNavigationModel({
			currentPathname: "/unknown",
			episodeOriginPathname: null,
		});

		expect(navigationModel.activeDestinationPath).toBeNull();
	});
});

describe("primary navigation display state", () => {
	it("parses current and legacy persisted states at the storage boundary", () => {
		expect(parsePrimaryNavigationDisplayState("expanded")).toBe("expanded");
		expect(parsePrimaryNavigationDisplayState("collapsed")).toBe("collapsed");
		expect(parsePrimaryNavigationDisplayState("true")).toBe("expanded");
		expect(parsePrimaryNavigationDisplayState("false")).toBe("collapsed");
		expect(parsePrimaryNavigationDisplayState("unexpected")).toBeNull();
		expect(parsePrimaryNavigationDisplayState(null)).toBeNull();
	});

	it("toggles between the only two valid display states", () => {
		expect(togglePrimaryNavigationDisplayState("expanded")).toBe("collapsed");
		expect(togglePrimaryNavigationDisplayState("collapsed")).toBe("expanded");
	});
});

import { describe, expect, it } from "vitest";
import type { PreviewRenditionDto } from "../client/types.gen";
import {
	type AutomaticQualityEnvironmentSnapshot,
	collectQualityHeights,
	estimateAutomaticQualityBudgetHeight,
	nextLowerQualityBudgetHeight,
	resolveBudgetHeight,
	selectPlayableLadder,
	selectRenditionForBudgetHeight,
	selectRenditionForPreference,
	selectUsableRenditionForBudgetHeight,
} from "./videoQuality";

/** An ascending h264 rendition ladder like the server sends per camera. */
function ladder(...heights: number[]): PreviewRenditionDto[] {
	return heights.map((height) => ({
		height,
		codec: "h264" as const,
		url: `previews/ep00000-cam-${height}p.mp4`,
	}));
}

function rendition(
	height: number,
	codec: PreviewRenditionDto["codec"],
): PreviewRenditionDto {
	return {
		height,
		codec,
		url: `previews/ep00000-cam-${height}p-${codec}.mp4`,
	};
}

function automaticQualityEnvironment(
	overrides: Partial<AutomaticQualityEnvironmentSnapshot> = {},
): AutomaticQualityEnvironmentSnapshot {
	return {
		connectionQuality: { kind: "unknown" },
		dataSaverEnabled: false,
		devicePixelRatio: 1,
		...overrides,
	};
}

describe("selectRenditionForPreference", () => {
	const renditions = ladder(360, 720, 1080);

	it("pins the exact rung for a manual height", () => {
		expect(selectRenditionForPreference(renditions, 720)?.height).toBe(720);
	});

	it("picks the highest rung within a manual budget between rungs", () => {
		// 900 is between 720 and 1080: pick the highest that still fits (720).
		expect(selectRenditionForPreference(renditions, 900)?.height).toBe(720);
	});

	it("falls back to the lowest rung when the budget is below every rung", () => {
		expect(selectRenditionForPreference(renditions, 200)?.height).toBe(360);
	});

	it("returns null for an empty ladder", () => {
		expect(selectRenditionForPreference([], "auto")).toBeNull();
	});
});

describe("resolveBudgetHeight", () => {
	it("uses the auto-budget snapshot for the auto preference", () => {
		expect(resolveBudgetHeight("auto", 720)).toBe(720);
	});

	it("pins the exact height for a manual preference, ignoring the snapshot", () => {
		expect(resolveBudgetHeight(1080, 360)).toBe(1080);
	});
});

describe("selectRenditionForBudgetHeight", () => {
	const renditions = ladder(360, 720, 1080);

	it("picks the highest rung within the budget", () => {
		expect(selectRenditionForBudgetHeight(renditions, 900)?.height).toBe(720);
	});

	it("is stable: a FIXED budget always yields the same rung", () => {
		// The chosen rung depends only on the ladder + budget, never on wall-clock
		// or playhead state — so a src derived from it does not churn as
		// `currentTimeSec` updates ~60fps during playback. Repeated calls with the
		// same budget return the identical rung/url.
		const first = selectRenditionForBudgetHeight(renditions, 720);
		const second = selectRenditionForBudgetHeight(renditions, 720);
		expect(first?.url).toBe(second?.url);
		expect(first?.height).toBe(720);
	});

	it("only shifts when the budget crosses a rung boundary", () => {
		expect(selectRenditionForBudgetHeight(renditions, 700)?.height).toBe(360);
		expect(selectRenditionForBudgetHeight(renditions, 720)?.height).toBe(720);
	});
});

describe("selectUsableRenditionForBudgetHeight", () => {
	const renditions = ladder(360, 720, 1080);

	it("falls through failed sources from the preferred rung toward lower rungs", () => {
		const unavailableUrls = new Set([renditions[2]?.url ?? ""]);
		expect(
			selectUsableRenditionForBudgetHeight(renditions, 1080, unavailableUrls)
				?.height,
		).toBe(720);
	});

	it("never recovers by exceeding the viewer's quality budget", () => {
		const unavailableUrls = new Set([
			renditions[0]?.url ?? "",
			renditions[1]?.url ?? "",
		]);
		expect(
			selectUsableRenditionForBudgetHeight(renditions, 720, unavailableUrls),
		).toBeNull();
	});
});

describe("nextLowerQualityBudgetHeight", () => {
	const availableQualityHeights = [360, 720, 1080];

	it("drops one rung below the rendition selected by the current budget", () => {
		expect(nextLowerQualityBudgetHeight(availableQualityHeights, 1080)).toBe(
			720,
		);
		expect(nextLowerQualityBudgetHeight(availableQualityHeights, 900)).toBe(
			360,
		);
	});

	it("returns null when the current selection is already the floor", () => {
		expect(
			nextLowerQualityBudgetHeight(availableQualityHeights, 360),
		).toBeNull();
		expect(
			nextLowerQualityBudgetHeight(availableQualityHeights, 200),
		).toBeNull();
	});
});

describe("estimateAutomaticQualityBudgetHeight", () => {
	it("shares measured bandwidth across the active camera grid", () => {
		const measuredEnvironment = automaticQualityEnvironment({
			connectionQuality: { kind: "measured_downlink", downlinkMbps: 7 },
		});
		expect(
			estimateAutomaticQualityBudgetHeight({
				environment: measuredEnvironment,
				activeCameraCount: 1,
				cameraTargetWidthCssPixels: 2000,
			}),
		).toBe(1080);
		expect(
			estimateAutomaticQualityBudgetHeight({
				environment: measuredEnvironment,
				activeCameraCount: 2,
				cameraTargetWidthCssPixels: 2000,
			}),
		).toBe(720);
		expect(
			estimateAutomaticQualityBudgetHeight({
				environment: measuredEnvironment,
				activeCameraCount: 4,
				cameraTargetWidthCssPixels: 2000,
			}),
		).toBe(360);
	});

	it("keeps bandwidth headroom even with one active camera", () => {
		expect(
			estimateAutomaticQualityBudgetHeight({
				environment: automaticQualityEnvironment({
					connectionQuality: {
						kind: "measured_downlink",
						downlinkMbps: 6,
					},
				}),
				activeCameraCount: 1,
				cameraTargetWidthCssPixels: 2000,
			}),
		).toBe(720);
	});

	it("uses a conservative multi-camera fallback without network information", () => {
		expect(
			estimateAutomaticQualityBudgetHeight({
				environment: automaticQualityEnvironment(),
				activeCameraCount: 3,
				cameraTargetWidthCssPixels: 2000,
			}),
		).toBe(480);
	});

	it("honors data saver before considering a fast measured connection", () => {
		expect(
			estimateAutomaticQualityBudgetHeight({
				environment: automaticQualityEnvironment({
					connectionQuality: {
						kind: "measured_downlink",
						downlinkMbps: 100,
					},
					dataSaverEnabled: true,
				}),
				activeCameraCount: 1,
				cameraTargetWidthCssPixels: 2000,
			}),
		).toBe(360);
	});

	it("caps the budget near the configured tile's physical pixel size", () => {
		const budgetHeight = estimateAutomaticQualityBudgetHeight({
			environment: automaticQualityEnvironment({
				connectionQuality: {
					kind: "measured_downlink",
					downlinkMbps: 100,
				},
				devicePixelRatio: 2,
			}),
			activeCameraCount: 1,
			cameraTargetWidthCssPixels: 420,
		});
		expect(budgetHeight).toBe(840);
		expect(
			selectRenditionForBudgetHeight(ladder(480, 720, 1080), budgetHeight)
				?.height,
		).toBe(720);
	});
});

describe("collectQualityHeights", () => {
	it("unions distinct heights across cameras, ascending", () => {
		const camerasRenditions = [ladder(360, 720), ladder(360, 1080)];
		expect(collectQualityHeights(camerasRenditions)).toEqual([360, 720, 1080]);
	});

	it("is empty when no camera has renditions", () => {
		expect(collectQualityHeights([[], []])).toEqual([]);
	});
});

describe("selectPlayableLadder", () => {
	const av1Capable = { av1: true };
	const safari = { av1: false };

	it("hides AV1-only rungs from a browser that cannot decode AV1", () => {
		// The live shape after native-rung recompaction: one rung, two codecs.
		const renditions = [rendition(480, "av1"), rendition(480, "h264")];
		expect(selectPlayableLadder(renditions, safari)).toEqual([
			rendition(480, "h264"),
		]);
	});

	it("prefers AV1 when the browser decodes it, because it is far smaller", () => {
		const renditions = [rendition(480, "av1"), rendition(480, "h264")];
		expect(selectPlayableLadder(renditions, av1Capable)).toEqual([
			rendition(480, "av1"),
		]);
	});

	it("drops a rung offered only in AV1 for Safari rather than stalling on it", () => {
		// The Safari top-rung case: an AV1 720 native over an h264 480 rung.
		// Safari must see only the 480 and pick it, not reach for the 720.
		const renditions = [rendition(480, "h264"), rendition(720, "av1")];
		expect(selectPlayableLadder(renditions, safari)).toEqual([
			rendition(480, "h264"),
		]);
		expect(selectPlayableLadder(renditions, av1Capable)).toEqual([
			rendition(480, "h264"),
			rendition(720, "av1"),
		]);
	});

	it("keeps unknown-codec renditions for every browser as a last resort", () => {
		// Pre-codec rows: excluding them would leave legacy ladders unplayable,
		// and a wrong guess is recoverable through the failed-URL fallback.
		const legacy = [rendition(480, "unknown")];
		expect(selectPlayableLadder(legacy, safari)).toEqual(legacy);
		expect(selectPlayableLadder(legacy, av1Capable)).toEqual(legacy);
	});

	it("prefers a known codec over an unknown one at the same rung", () => {
		const renditions = [rendition(480, "unknown"), rendition(480, "h264")];
		expect(selectPlayableLadder(renditions, safari)).toEqual([
			rendition(480, "h264"),
		]);
	});

	it("returns an ascending ladder with one rendition per rung", () => {
		const renditions = [
			rendition(720, "av1"),
			rendition(360, "h264"),
			rendition(720, "h264"),
			rendition(480, "h264"),
		];
		expect(
			selectPlayableLadder(renditions, av1Capable).map(
				(playable) => playable.height,
			),
		).toEqual([360, 480, 720]);
	});
});

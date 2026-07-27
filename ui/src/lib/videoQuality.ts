import type { PreviewCodecDto, PreviewRenditionDto } from "../client/types.gen";

/**
 * The viewer's preview-quality choice: `"auto"` estimates the connection and
 * picks the highest affordable rung; a number pins a target height (px).
 */
export type QualityPreference = "auto" | number;

/** localStorage key holding the per-viewer quality choice. */
const QUALITY_PREFERENCE_STORAGE_KEY = "pareto.viewerQuality";

/**
 * Fallback target heights when the connection cannot be estimated. A single
 * camera gets the middle rung; a grid starts conservatively because every
 * camera downloads independently.
 */
const DEFAULT_AUTO_BUDGET_HEIGHT = 720;
const MULTI_CAMERA_DEFAULT_AUTO_BUDGET_HEIGHT = 480;

/** Leave headroom for latency, bandwidth variance, and non-media traffic. */
const AUTOMATIC_BANDWIDTH_SAFETY_FACTOR = 0.8;

/** Minimal shape of the (non-standard) Network Information API we read. */
type NetworkInformationLike = {
	effectiveType?: string;
	downlink?: number;
	saveData?: boolean;
};

type ConnectionQualityEstimate =
	| { kind: "measured_downlink"; downlinkMbps: number }
	| {
			kind: "effective_type";
			effectiveType: "slow-2g" | "2g" | "3g" | "4g";
	  }
	| { kind: "unknown"; rawEffectiveType?: string };

export type AutomaticQualityEnvironmentSnapshot = {
	connectionQuality: ConnectionQualityEstimate;
	dataSaverEnabled: boolean;
	devicePixelRatio: number;
};

export type AutomaticQualityBudgetInputs = {
	environment: AutomaticQualityEnvironmentSnapshot;
	activeCameraCount: number;
	cameraTargetWidthCssPixels: number;
};

function parseConnectionQualityEstimate(
	connection: NetworkInformationLike | undefined,
): ConnectionQualityEstimate {
	if (
		typeof connection?.downlink === "number" &&
		Number.isFinite(connection.downlink) &&
		connection.downlink > 0
	) {
		return {
			kind: "measured_downlink",
			downlinkMbps: connection.downlink,
		};
	}
	const rawEffectiveType = connection?.effectiveType;
	switch (rawEffectiveType) {
		case "slow-2g":
		case "2g":
		case "3g":
		case "4g":
			return {
				kind: "effective_type",
				effectiveType: rawEffectiveType,
			};
		case undefined:
			return { kind: "unknown" };
		default:
			return {
				kind: "unknown",
				rawEffectiveType,
			};
	}
}

/**
 * Captures browser/device hints once so transient connection estimates never
 * rewrite active `<video src>` values between explicit viewer decisions.
 */
export function captureAutomaticQualityEnvironment(): AutomaticQualityEnvironmentSnapshot {
	if (typeof navigator === "undefined") {
		return {
			connectionQuality: { kind: "unknown" },
			dataSaverEnabled: false,
			devicePixelRatio: 1,
		};
	}
	const connection = (
		navigator as Navigator & { connection?: NetworkInformationLike }
	).connection;
	return {
		connectionQuality: parseConnectionQualityEstimate(connection),
		dataSaverEnabled: connection?.saveData === true,
		devicePixelRatio:
			typeof window === "undefined" ||
			!Number.isFinite(window.devicePixelRatio) ||
			window.devicePixelRatio <= 0
				? 1
				: window.devicePixelRatio,
	};
}

function measuredDownlinkBudgetHeight(
	downlinkMbps: number,
	activeCameraCount: number,
): number {
	const usableDownlinkPerCamera =
		(downlinkMbps * AUTOMATIC_BANDWIDTH_SAFETY_FACTOR) / activeCameraCount;
	if (usableDownlinkPerCamera >= 5) {
		return 1080;
	}
	if (usableDownlinkPerCamera >= 1.5) {
		return 720;
	}
	return 360;
}

function effectiveConnectionTypeBudgetHeight(
	effectiveType: "slow-2g" | "2g" | "3g" | "4g",
	activeCameraCount: number,
): number {
	switch (effectiveType) {
		case "4g":
			return activeCameraCount === 1
				? 1080
				: activeCameraCount === 2
					? 720
					: 480;
		case "3g":
			return activeCameraCount === 1 ? 480 : 360;
		case "2g":
		case "slow-2g":
			return 360;
	}
}

/**
 * Estimates one stable height budget for the entire synchronized camera grid.
 * It shares measured bandwidth across cameras, honors data saver, and caps the
 * result near the configured tile's physical pixel width so small tiles do not
 * request visibly wasteful rungs. The width is a stable user preference rather
 * than a live resize measurement, avoiding source churn while the layout moves.
 */
export function estimateAutomaticQualityBudgetHeight({
	environment,
	activeCameraCount,
	cameraTargetWidthCssPixels,
}: AutomaticQualityBudgetInputs): number {
	const normalizedActiveCameraCount = Math.max(1, activeCameraCount);
	const normalizedCameraTargetWidthCssPixels =
		Number.isFinite(cameraTargetWidthCssPixels) &&
		cameraTargetWidthCssPixels > 0
			? cameraTargetWidthCssPixels
			: Number.POSITIVE_INFINITY;
	const connectionBudgetHeight = environment.dataSaverEnabled
		? 360
		: environment.connectionQuality.kind === "measured_downlink"
			? measuredDownlinkBudgetHeight(
					environment.connectionQuality.downlinkMbps,
					normalizedActiveCameraCount,
				)
			: environment.connectionQuality.kind === "effective_type"
				? effectiveConnectionTypeBudgetHeight(
						environment.connectionQuality.effectiveType,
						normalizedActiveCameraCount,
					)
				: normalizedActiveCameraCount === 1
					? DEFAULT_AUTO_BUDGET_HEIGHT
					: MULTI_CAMERA_DEFAULT_AUTO_BUDGET_HEIGHT;
	const maximumUsefulRenditionHeight = Math.max(
		2,
		Math.ceil(
			normalizedCameraTargetWidthCssPixels *
				Math.max(1, environment.devicePixelRatio),
		),
	);
	return Math.min(connectionBudgetHeight, maximumUsefulRenditionHeight);
}

/**
 * Estimates the legacy single-camera target. Prefer capturing an environment
 * once and calling {@link estimateAutomaticQualityBudgetHeight} for a viewer.
 */
function estimateConnectionBudgetHeight(): number {
	return estimateAutomaticQualityBudgetHeight({
		environment: captureAutomaticQualityEnvironment(),
		activeCameraCount: 1,
		cameraTargetWidthCssPixels: Number.POSITIVE_INFINITY,
	});
}

/**
 * Resolves a preference to a concrete target height (px). `"auto"` uses the
 * supplied connection-budget snapshot; a pinned number is its own budget. The
 * snapshot is passed in (not re-read here) so callers can capture the connection
 * estimate ONCE and keep a chosen rendition stable across renders — a live
 * re-read that oscillated around a bandwidth threshold would otherwise rewrite
 * `<video src>` mid-playback. Pure so the mapping is unit-testable.
 */
export function resolveBudgetHeight(
	preference: QualityPreference,
	autoBudgetHeight: number,
): number {
	return preference === "auto" ? autoBudgetHeight : preference;
}

/**
 * Whether this browser can decode AV1. Safari cannot; Chrome and Firefox can.
 * Read once and passed around, so a ladder never reshuffles mid-playback.
 */
export type CodecSupport = { av1: boolean };

/** Probes the browser's AV1 support via `canPlayType`. */
export function detectCodecSupport(): CodecSupport {
	if (typeof document === "undefined") {
		return { av1: false };
	}
	const probe = document.createElement("video");
	// "probably"/"maybe" both indicate support; only "" is a hard no.
	return { av1: probe.canPlayType('video/mp4; codecs="av01.0.05M.08"') !== "" };
}

/**
 * Codec preference, most preferred first, for a browser.
 *
 * AV1 leads when the browser decodes it: our AV1 renditions are stream copies
 * of the source and are typically FAR smaller than the h264 twin encoded from
 * them (~6x on synthetic footage). `unknown` predates codec recording and may
 * be either, so it is a fallback rather than a first choice — and it stays
 * eligible for AV1-less browsers, since excluding it would leave legacy
 * ladders with nothing to play.
 */
function codecPreferenceOrder(support: CodecSupport): PreviewCodecDto[] {
	return support.av1 ? ["av1", "h264", "unknown"] : ["h264", "unknown"];
}

/**
 * Reduces a camera's renditions to the ones this browser can decode, keeping
 * ONE per rung — the most preferred codec available at that height — so the
 * height-budget selection below stays a simple ascending-ladder walk.
 *
 * A rung offered only in AV1 disappears entirely for Safari, which is the
 * point: Safari then picks a rung it can actually play instead of stalling on
 * one it cannot.
 */
export function selectPlayableLadder(
	renditions: readonly PreviewRenditionDto[],
	support: CodecSupport,
): PreviewRenditionDto[] {
	const preference = codecPreferenceOrder(support);
	const bestRenditionPerHeight = new Map<number, PreviewRenditionDto>();
	for (const rendition of renditions) {
		const rank = preference.indexOf(rendition.codec);
		if (rank === -1) {
			continue;
		}
		const incumbent = bestRenditionPerHeight.get(rendition.height);
		if (incumbent === undefined || rank < preference.indexOf(incumbent.codec)) {
			bestRenditionPerHeight.set(rendition.height, rendition);
		}
	}
	return [...bestRenditionPerHeight.values()].sort(
		(left, right) => left.height - right.height,
	);
}

/**
 * Picks the rendition from ONE camera's ascending ladder for a concrete target
 * budget height: the highest rung within budget, falling back to the lowest rung
 * when every rung exceeds it. Returns `null` only for an empty ladder. Pure and
 * time-independent — the same ladder + budget always yields the same rung.
 *
 * Pass a ladder already reduced by {@link selectPlayableLadder}; this function
 * is codec-blind by design, so rung choice and codec choice stay independent.
 */
export function selectRenditionForBudgetHeight(
	renditions: readonly PreviewRenditionDto[],
	budgetHeight: number,
): PreviewRenditionDto | null {
	if (renditions.length === 0) {
		return null;
	}
	let bestWithinBudget: PreviewRenditionDto | null = null;
	for (const rendition of renditions) {
		if (rendition.height <= budgetHeight) {
			// Ladders are ascending, so the last within budget is the highest.
			bestWithinBudget = rendition;
		}
	}
	// Every rung exceeds the budget: fall back to the lowest (first) rung.
	return bestWithinBudget ?? renditions[0] ?? null;
}

/**
 * Selects the preferred rendition, skipping URLs that already failed during
 * this episode. Recovery only walks downward: a failed low-bandwidth choice is
 * never replaced with a more expensive source behind the viewer's back.
 */
export function selectUsableRenditionForBudgetHeight(
	renditions: readonly PreviewRenditionDto[],
	budgetHeight: number,
	unavailableUrls: ReadonlySet<string>,
): PreviewRenditionDto | null {
	const preferredRendition = selectRenditionForBudgetHeight(
		renditions,
		budgetHeight,
	);
	if (preferredRendition === null) {
		return null;
	}
	const preferredRenditionIndex = renditions.indexOf(preferredRendition);
	for (
		let renditionIndex = preferredRenditionIndex;
		renditionIndex >= 0;
		renditionIndex -= 1
	) {
		const rendition = renditions[renditionIndex];
		if (rendition !== undefined && !unavailableUrls.has(rendition.url)) {
			return rendition;
		}
	}
	return null;
}

/** The next lower shared height budget, or `null` when already at the floor. */
export function nextLowerQualityBudgetHeight(
	availableQualityHeights: readonly number[],
	currentBudgetHeight: number,
): number | null {
	if (availableQualityHeights.length === 0) {
		return null;
	}
	let selectedHeightIndex = 0;
	for (
		let heightIndex = 0;
		heightIndex < availableQualityHeights.length;
		heightIndex += 1
	) {
		const availableHeight = availableQualityHeights[heightIndex];
		if (
			availableHeight === undefined ||
			availableHeight > currentBudgetHeight
		) {
			break;
		}
		selectedHeightIndex = heightIndex;
	}
	return selectedHeightIndex === 0
		? null
		: (availableQualityHeights[selectedHeightIndex - 1] ?? null);
}

/**
 * Picks the rendition for a preference from ONE camera's ascending ladder,
 * estimating the connection budget LIVE for `"auto"`. Prefer capturing the
 * estimate once and calling {@link selectRenditionForBudgetHeight} in render
 * paths that update frequently; this convenience is for one-off resolutions.
 */
export function selectRenditionForPreference(
	renditions: readonly PreviewRenditionDto[],
	preference: QualityPreference,
): PreviewRenditionDto | null {
	return selectRenditionForBudgetHeight(
		renditions,
		resolveBudgetHeight(preference, estimateConnectionBudgetHeight()),
	);
}

/**
 * The distinct rung heights offered across every camera's ladder, ascending, for
 * building the quality menu (a rung a single camera lacks is still offered; that
 * camera resolves to its nearest available rung via
 * [`selectRenditionForPreference`]).
 */
export function collectQualityHeights(
	camerasRenditions: readonly (readonly PreviewRenditionDto[])[],
): number[] {
	const heights = new Set<number>();
	for (const renditions of camerasRenditions) {
		for (const rendition of renditions) {
			heights.add(rendition.height);
		}
	}
	return [...heights].sort((left, right) => left - right);
}

/** Loads the persisted quality preference, defaulting to `"auto"`. */
export function loadQualityPreference(): QualityPreference {
	if (typeof localStorage === "undefined") {
		return "auto";
	}
	const stored = localStorage.getItem(QUALITY_PREFERENCE_STORAGE_KEY);
	if (stored === null || stored === "auto") {
		return "auto";
	}
	const parsedHeight = Number.parseInt(stored, 10);
	return Number.isFinite(parsedHeight) && parsedHeight > 0
		? parsedHeight
		: "auto";
}

/** Persists the quality preference for the next viewer session. */
export function saveQualityPreference(preference: QualityPreference): void {
	if (typeof localStorage === "undefined") {
		return;
	}
	localStorage.setItem(
		QUALITY_PREFERENCE_STORAGE_KEY,
		preference === "auto" ? "auto" : String(preference),
	);
}

/** Human label for a rung height, e.g. `720` -> `"720p"`. */
export function qualityHeightLabel(height: number): string {
	return `${height}p`;
}

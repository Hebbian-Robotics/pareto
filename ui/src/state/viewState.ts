/**
 * Which episode drill-down tab is open. `normal` retains the wire value used by
 * existing viewer links and contains the complete episode inspection (the
 * "View" tab), including localized dataset-consistency evidence.
 * `recommendations` is the frontend-only smart-recommendations workspace (the
 * "Recommendations" tab).
 */
export type EpisodeViewMode = "normal" | "recommendations";

export const defaultEpisodeViewMode: EpisodeViewMode = "normal";

/**
 * Why the dataset-level consistency report surfaced an episode, threaded into
 * the episode's Viewer tab. The report flags whole-episode/visual
 * metrics (duration, visual deviation, low-side IQR outliers) that produce NO
 * localized time span, so the per-episode `/consistency` read can legitimately
 * return zero segments. Carrying the reason lets the panel state WHY the episode
 * was surfaced instead of falsely claiming it "tracks the dataset norm".
 */
export type ConsistencyOutlierReason = {
	/** Dataset-level trajectory-metric IQR flags (may be empty for a pure
	 * visual outlier). */
	trajectoryFlags: readonly string[];
	/** Dataset-level START/END agreement flags (`start_pose`, `end_pose`,
	 * `visual_start`, `visual_end`); threaded to the viewer so it can localize
	 * the offending start/end span and name the reason. */
	endpointFlags: readonly string[];
	/** `1 - cosine(pooled vector, dataset centroid)`. */
	visualDeviation: number;
	/** The blended rank score the list ordered by. */
	combinedOutlierScore: number;
};

export type SubmittedSearch = {
	queryText: string;
};

/**
 * Which entity the shared query box ranks. `episodes` is the original behavior
 * (rank episodes within the active scope); `datasets` ranks whole datasets so a
 * user with ~100 datasets can find the relevant ones before drilling into one.
 */
export type SearchMode = "episodes" | "datasets";

export const defaultSearchMode: SearchMode = "episodes";

export type SearchFilters = {
	/** `null` means all cameras. */
	cameraKey: string | null;
	/** Case-insensitive substring filter on the episode task ("" = off). */
	taskContains: string;
	/** Exact, case-sensitive task selected from the debugger facet panel. */
	exactTask: string | null;
	/** Show only episodes carrying any curation flag. */
	flaggedOnly: boolean;
	/**
	 * Minimum episode match score (cosine). `0` disables the threshold; any
	 * value above 0 maps to the search `min_score` param.
	 */
	minScore: number;
	limitEpisodes: number;
	framesPerEpisode: number;
	/** `null` lets the server select its configured retrieval budget. */
	candidateFrames: number | null;
};

export const defaultSearchFilters: SearchFilters = {
	cameraKey: null,
	taskContains: "",
	exactTask: null,
	flaggedOnly: false,
	minScore: 0,
	limitEpisodes: 20,
	framesPerEpisode: 5,
	candidateFrames: null,
};

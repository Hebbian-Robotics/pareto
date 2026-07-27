use std::collections::BTreeMap;

/// Parameters shared by every semantic-search result shape.
///
/// There is no `Default` implementation: the caller must make every retrieval
/// and result-shaping choice explicit. HTTP callers normally omit optional
/// query parameters so their server owns those choices.
#[derive(Debug, Clone)]
pub struct SearchParams<Ranking> {
    /// Natural-language query text. Must not be empty or whitespace only.
    pub query: String,
    /// Maximum evidence frames returned for each matching episode.
    pub frames_per_episode: usize,
    /// Number of nearest frames fetched from the vector search before grouping
    /// by episode.
    pub candidate_frames: usize,
    /// Restrict hits to one camera key (original `LeRobot` key, e.g.
    /// `observation.images.up`), applied as a `LanceDB` prefilter.
    pub camera: Option<String>,
    /// Case-insensitive substring match against the denormalized `task`
    /// column. Applied as a post-filter in Rust (not a `LIKE` filter) so
    /// substrings containing SQL wildcard characters keep exact semantics.
    pub task_contains: Option<String>,
    /// Exact, case-sensitive match against one of the episode's natural-language
    /// tasks. When present, this takes precedence over `task_contains`. Applied
    /// as a post-filter against the newline-joined frame `task` column.
    pub task_exact: Option<String>,
    /// Drop results whose blended (cosine) score is below this threshold.
    /// `None` returns top results regardless of absolute score. Cross-modal
    /// cosine scores are small and query-dependent, so this is a
    /// calibrate-by-eye filter, not a universal cutoff.
    pub min_score: Option<f32>,
    /// Result-shape-specific limits and filters.
    pub ranking: Ranking,
}

/// Episode-ranking choices for [`SearchParams`].
#[derive(Debug, Clone)]
pub struct EpisodeSearchOptions {
    /// Maximum number of episodes returned.
    pub limit_episodes: usize,
    /// Restrict hits to these episode indices. `Some(vec![])` matches nothing.
    pub episode_indices: Option<Vec<u32>>,
    /// Optional dataset-specific episode allowlists. When present, a target
    /// absent from the map matches no episodes. If `episode_indices` is also
    /// present, the two are intersected.
    pub episode_indices_by_dataset: Option<BTreeMap<String, Vec<u32>>>,
}

/// Dataset-ranking choices for [`SearchParams`].
#[derive(Debug, Clone)]
pub struct DatasetSearchOptions {
    /// Maximum number of datasets returned, ranked by dataset score.
    pub limit_datasets: usize,
    /// Evidence episodes kept per returned dataset (the best-matching ones).
    pub episodes_per_dataset: usize,
}

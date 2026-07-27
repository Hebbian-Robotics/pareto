use std::collections::BTreeMap;

/// One frame-level hit: the evidence backing an [`EpisodeHit`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct FrameHit {
    /// Unique frame id, also the thumbnail asset key.
    pub frame_id: String,
    pub episode_index: u32,
    /// Original `LeRobot` camera key (e.g. `observation.images.up`).
    pub camera: String,
    /// Episode-relative timestamp in seconds (0 = episode start).
    pub t_sec: f32,
    /// Frame number within the episode at the dataset fps.
    pub frame_index: i64,
    /// Cosine similarity between the query and this frame, in `[-1, 1]`.
    pub score: f32,
    /// Thumbnail path relative to the index assets directory
    /// ([`pareto_index::OpenedIndex::assets_dir`]).
    pub thumb_rel_path: String,
}

/// One ranked episode with its top evidence frames.
#[derive(Debug, Clone, serde::Serialize)]
pub struct EpisodeHit {
    /// Id of the dataset this episode came from. In a single-dataset
    /// [`crate::search`] this is the one dataset id; across a
    /// [`crate::search_across`] it disambiguates which dataset each ranked
    /// episode belongs to (episode indices are only unique within a dataset).
    pub dataset: String,
    pub episode_index: u32,
    /// Blended episode score: `0.7 * max(frame scores) + 0.3 * mean(top 3
    /// frame scores)` over ALL candidate frames of this episode.
    pub score: f32,
    /// Natural-language tasks from the dataset metadata.
    pub tasks: Vec<String>,
    /// Episode length in dataset frames (at the dataset fps).
    pub length_frames: u64,
    /// Episode duration in seconds (`length_frames / dataset fps`).
    pub duration_secs: f64,
    /// Cameras indexed for this episode (original `LeRobot` keys).
    pub cameras: Vec<String>,
    /// Top `frames_per_episode` frame hits, sorted by descending score.
    pub frames: Vec<FrameHit>,
    /// Camera key -> preview clip path relative to the index assets
    /// directory, for every camera in `cameras`.
    pub preview_rel_paths: BTreeMap<String, String>,
}

/// Episode-ranked results of one [`crate::search`] call.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SearchResults {
    /// The query text as given.
    pub query: String,
    /// Candidate frame rows remaining after all filters (grouping input).
    pub total_frame_hits: usize,
    /// Ranked episodes, best first, at most `limit_episodes` long.
    pub episodes: Vec<EpisodeHit>,
}

/// One dataset ranked by how well its best episodes match the query, with a
/// handful of those episodes as evidence.
#[derive(Debug, Clone, serde::Serialize)]
pub struct DatasetHit {
    /// Id of the ranked dataset.
    pub dataset: String,
    /// Blended dataset score: `0.7 * max(episode scores) + 0.3 * mean(top 3
    /// episode scores)` over the dataset's matching episodes (the same
    /// presence blend used one level down for frames -> episodes).
    pub score: f32,
    /// Episodes with >= 1 frame hit after filters (before evidence
    /// truncation) — how broadly the dataset matched, not just how well.
    pub matching_episode_count: usize,
    /// Top `episodes_per_dataset` evidence episodes, best first, fully
    /// enriched (each truncated to `frames_per_episode` evidence frames).
    pub episodes: Vec<EpisodeHit>,
}

/// Dataset-ranked results of one [`crate::search_datasets`] call.
#[derive(Debug, Clone, serde::Serialize)]
pub struct DatasetSearchResults {
    /// The query text as given.
    pub query: String,
    /// Datasets with any matching episode, before the `min_score` and
    /// `limit_datasets` steps (mirrors `SearchResults::total_frame_hits`).
    pub total_dataset_hits: usize,
    /// Ranked datasets, best first, at most `limit_datasets` long.
    pub datasets: Vec<DatasetHit>,
}

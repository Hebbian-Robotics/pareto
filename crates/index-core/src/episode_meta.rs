//! Denormalized per-episode metadata persisted alongside the index so the
//! SERVE path (search, browse, most analytics) needs nothing from the raw
//! `LeRobot` dataset at query time and does not need a frames-table scan for
//! neutral episode-card previews.
//!
//! These DTOs are stored in the episode-metadata Lance table.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Episode averages derived from the metadata already loaded with an index.
///
/// Only the average native frame length is represented. Average duration is
/// the same fact expressed in seconds, so callers derive it from the metadata
/// FPS instead of maintaining a second value that could drift.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetEpisodeAverages {
    pub average_length_frames: f64,
}

impl DatasetEpisodeAverages {
    /// Builds the whole-dataset average from the validated totals in
    /// `meta/info.json`, or `None` for an empty dataset.
    #[must_use]
    pub fn from_dataset_totals(total_frames: u64, total_episodes: u32) -> Option<Self> {
        if total_episodes == 0 {
            return None;
        }
        // Dataset frame counts fit comfortably in an f64 mantissa for real
        // datasets, while the quotient intentionally retains fractional frames.
        #[allow(clippy::cast_precision_loss)]
        let average_length_frames = total_frames as f64 / f64::from(total_episodes);
        Some(Self {
            average_length_frames,
        })
    }

    /// Derives the average from the indexed episode metadata without reading
    /// or writing a separate aggregate artifact.
    #[must_use]
    pub fn from_indexed_episodes(episodes: &[EpisodeMeta]) -> Option<Self> {
        let total_episodes = u32::try_from(episodes.len()).ok()?;
        let total_frames = episodes.iter().try_fold(0_u64, |total, episode| {
            total.checked_add(episode.length_frames)
        })?;
        Self::from_dataset_totals(total_frames, total_episodes)
    }

    /// Average episode duration for the dataset FPS, or zero when the FPS is
    /// non-positive/non-finite (matching individual episode duration handling).
    #[must_use]
    pub fn average_duration_secs(self, dataset_fps: f64) -> f64 {
        if !dataset_fps.is_finite() || dataset_fps <= 0.0 {
            return 0.0;
        }
        self.average_length_frames / dataset_fps
    }
}

/// The video codec of one preview rendition. Which codec a rendition carries
/// is a PLAYABILITY fact, not a quality one: Safari cannot decode AV1 at all,
/// while every current browser decodes h264. A camera therefore needs at least
/// one h264 rendition to be universally viewable, independent of its rungs.
///
/// Ingest stream-copies the source for the native rung, so that rung's codec is
/// whatever the dataset shipped; every rung encoded below it is `h264_nvenc`.
/// Variant order is the ladder's intra-rung order (least to most specific
/// guarantee), so a rung listing two codecs is deterministic across reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreviewCodec {
    /// Not yet determined. Rows written before the codec was recorded
    /// deserialize to this. A client cannot pre-filter on it and must simply
    /// try the rendition — which is exactly the pre-codec behaviour, so an
    /// unprobed rendition is never worse than it was. A previews backfill
    /// resolves it for free: it already probes the source to choose an NVDEC
    /// decoder.
    #[default]
    Unknown,
    Av1,
    H264,
}

impl PreviewCodec {
    /// Whether every browser pareto targets can decode this rendition.
    /// `Unknown` is NOT universal — it may turn out to be AV1.
    #[must_use]
    pub const fn is_universally_playable(self) -> bool {
        matches!(self, Self::H264)
    }

    /// Classifies an ffprobe `codec_name` (`pareto_media::VideoInfo::codec`).
    /// Anything pareto does not serve a browser-relevant distinction for stays
    /// [`Self::Unknown`] rather than being guessed at.
    #[must_use]
    pub fn from_source_codec_name(codec_name: &str) -> Self {
        match codec_name {
            "av1" => Self::Av1,
            "h264" | "avc1" => Self::H264,
            _ => Self::Unknown,
        }
    }
}

/// One preview-clip rendition of a camera.
///
/// Identity is `(height, codec)`, NOT height alone. Two renditions of the same
/// rung in different codecs coexist: the browser picks one it can decode, and
/// AV1 stays available to the browsers that prefer it (it is typically far
/// smaller). Recording an h264 twin is therefore an ADDITION — nothing is
/// replaced, and no object is ever orphaned by one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreviewRendition {
    /// Rung height in pixels (even; `<=` the source height at build time).
    pub height: u32,
    /// Codec of this rendition. Absent from rows written before it was
    /// recorded, which deserialize as [`PreviewCodec::Unknown`].
    #[serde(default, skip_serializing_if = "PreviewCodec::is_unknown")]
    pub codec: PreviewCodec,
    /// Preview clip path relative to the `assets/` prefix, e.g.
    /// `previews/ep00003-observation-images-side-720p.mp4`. Read it from storage
    /// at the key `assets/{rel_path}`.
    pub rel_path: String,
}

impl PreviewCodec {
    /// Serde skip predicate: keeps pre-codec rows byte-identical on rewrite.
    #[must_use]
    pub const fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }
}

/// The ONE rendition a lightweight card should link for a camera: the lowest
/// rung, preferring a universally playable codec at that rung. See
/// [`EpisodeMeta::card_preview_rendition`] for why cards get a single URL.
#[must_use]
pub fn card_preview_rendition(renditions: &[PreviewRendition]) -> Option<&PreviewRendition> {
    let lowest_rung_height = renditions.iter().map(|rendition| rendition.height).min()?;
    let mut lowest_rung = renditions
        .iter()
        .filter(|rendition| rendition.height == lowest_rung_height)
        .peekable();
    let first_of_rung = *lowest_rung.peek()?;
    Some(
        lowest_rung
            .find(|rendition| rendition.codec.is_universally_playable())
            .unwrap_or(first_of_rung),
    )
}

/// One neutral, query-free frame used to preview an episode card.
///
/// These references are denormalized into the metadata table so the serve
/// path can render cards without scanning the remote frames table. They are
/// not search evidence and intentionally carry no similarity score.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepresentativePreviewFrame {
    pub frame_id: String,
    /// Original `LeRobot` camera key.
    pub camera: String,
    /// Episode-relative timestamp in seconds (0 = episode start).
    pub t_sec: f32,
    /// Frame number within the episode at the dataset fps.
    pub frame_index: i64,
}

/// The denormalized metadata the serve path needs for ONE episode, captured at
/// index time so no raw-dataset read is needed to enrich a search hit or an
/// episode-detail response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EpisodeMeta {
    pub episode_index: u32,
    /// Natural-language tasks from the dataset metadata.
    pub tasks: Vec<String>,
    /// Episode length in dataset frames (at the dataset fps).
    pub length_frames: u64,
    /// Cameras indexed for this episode (original `LeRobot` keys): the
    /// manifest's indexed cameras the episode actually has a video segment for.
    pub cameras: Vec<String>,
    /// DEPTH cameras this episode has a video segment for. Never indexed or
    /// embedded — they exist so the previews backfill can generate colorized
    /// depth renditions (into [`Self::preview_renditions`], same map) and so
    /// the episode UI can offer depth views. Absent from serialized rows when
    /// empty, so RGB-only datasets keep their pre-depth row bytes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depth_cameras: Vec<String>,
    /// Available preview renditions per camera key, ASCENDING by height,
    /// captured at build time so the dataset-free serve path can offer the whole
    /// quality ladder without touching raw files.
    pub preview_renditions: BTreeMap<String, Vec<PreviewRendition>>,
    /// Up to five chronological frames from this episode's first indexed
    /// camera. Empty only when the episode has no sampled frames.
    pub representative_preview_frames: Vec<RepresentativePreviewFrame>,
}

impl EpisodeMeta {
    /// The ascending preview renditions recorded for one camera, or an empty
    /// slice when that camera has no recorded rendition.
    #[must_use]
    pub fn renditions_for(&self, camera: &str) -> &[PreviewRendition] {
        self.preview_renditions
            .get(camera)
            .map_or(&[], Vec::as_slice)
    }

    /// The ONE rendition a lightweight card should link for `camera`: the
    /// lowest rung, preferring a universally playable codec at that rung.
    ///
    /// Cards get a single URL rather than a ladder (it rides browse, search,
    /// and outlier payloads, and the CLI's JSON contract), so the server must
    /// choose without knowing the viewer's browser. It therefore chooses the
    /// rendition that plays EVERYWHERE. A Chrome viewer consequently fetches
    /// the h264 twin on hover even though it could decode the smaller AV1 rung
    /// — the price of one URL for every browser. The episode detail view has
    /// no such constraint: it receives the whole ladder with codecs and picks
    /// per browser.
    #[must_use]
    pub fn card_preview_rendition(&self, camera: &str) -> Option<&PreviewRendition> {
        card_preview_rendition(self.renditions_for(camera))
    }

    /// Materialized representative frames when they belong to `camera`.
    /// Cards currently use the first indexed camera, so any other camera has
    /// no representative strip in this sidecar.
    #[must_use]
    pub fn representative_preview_frames_for(&self, camera: &str) -> &[RepresentativePreviewFrame] {
        self.representative_preview_frames
            .first()
            .filter(|first_frame| first_frame.camera == camera)
            .map_or(&[], |_| self.representative_preview_frames.as_slice())
    }
}

/// The loaded metadata snapshot: dataset fps plus one [`EpisodeMeta`] per
/// indexed episode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IndexEpisodeMeta {
    /// The DATASET fps (frames per second of episode video), used to derive
    /// each episode's duration as `length_frames / fps`. Stored here because
    /// the manifest's `sample_fps` is the INDEXING sample rate, not the dataset
    /// rate.
    pub fps: f64,
    pub episodes: Vec<EpisodeMeta>,
}

impl IndexEpisodeMeta {
    /// The metadata for one episode, or `None` when this sidecar does not carry
    /// it (an index built over a different episode selection).
    #[cfg(test)]
    #[must_use]
    pub fn episode(&self, episode_index: u32) -> Option<&EpisodeMeta> {
        self.episodes
            .iter()
            .find(|episode| episode.episode_index == episode_index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example_sidecar() -> IndexEpisodeMeta {
        IndexEpisodeMeta {
            fps: 30.0,
            episodes: vec![
                EpisodeMeta {
                    episode_index: 0,
                    tasks: vec!["pick the brick".to_owned()],
                    length_frames: 303,
                    cameras: vec![
                        "observation.images.up".to_owned(),
                        "observation.images.side".to_owned(),
                    ],
                    depth_cameras: vec!["observation.depth.up".to_owned()],
                    preview_renditions: BTreeMap::from([
                        (
                            "observation.images.up".to_owned(),
                            vec![
                                PreviewRendition {
                                    height: 360,
                                    codec: PreviewCodec::H264,
                                    rel_path: "previews/ep00000-observation-images-up-360p.mp4"
                                        .to_owned(),
                                },
                                PreviewRendition {
                                    height: 720,
                                    codec: PreviewCodec::Av1,
                                    rel_path: "previews/ep00000-observation-images-up-720p.mp4"
                                        .to_owned(),
                                },
                            ],
                        ),
                        (
                            "observation.images.side".to_owned(),
                            // No codec recorded: the pre-codec row shape.
                            vec![PreviewRendition {
                                height: 360,
                                codec: PreviewCodec::Unknown,
                                rel_path: "previews/ep00000-observation-images-side-360p.mp4"
                                    .to_owned(),
                            }],
                        ),
                    ]),
                    representative_preview_frames: vec![RepresentativePreviewFrame {
                        frame_id: "ep00000-observation-images-up-00000".to_owned(),
                        camera: "observation.images.up".to_owned(),
                        t_sec: 0.0,
                        frame_index: 0,
                    }],
                },
                EpisodeMeta {
                    episode_index: 2,
                    tasks: vec![],
                    length_frames: 120,
                    cameras: vec!["observation.images.up".to_owned()],
                    depth_cameras: Vec::new(),
                    preview_renditions: BTreeMap::new(),
                    representative_preview_frames: Vec::new(),
                },
            ],
        }
    }

    #[test]
    fn dataset_episode_averages_preserve_fractional_frames_and_derive_duration() {
        let metadata = example_sidecar();
        let averages = DatasetEpisodeAverages::from_indexed_episodes(&metadata.episodes)
            .expect("a non-empty dataset has averages");

        assert!((averages.average_length_frames - 211.5).abs() < f64::EPSILON);
        assert!((averages.average_duration_secs(30.0) - 7.05).abs() < f64::EPSILON);
        assert!(averages.average_duration_secs(0.0).abs() < f64::EPSILON);
        assert!(DatasetEpisodeAverages::from_dataset_totals(0, 0).is_none());
    }

    #[test]
    fn episode_lookup_finds_present_indices_and_misses_absent_ones() {
        let sidecar = example_sidecar();
        assert_eq!(sidecar.episode(0).expect("episode 0").length_frames, 303);
        assert_eq!(sidecar.episode(2).expect("episode 2").cameras.len(), 1);
        // Episode 1 was not indexed, so the sidecar does not carry it.
        assert!(sidecar.episode(1).is_none());
    }

    #[test]
    fn renditions_for_returns_the_ascending_ladder_or_empty() {
        let sidecar = example_sidecar();
        let episode_0 = sidecar.episode(0).expect("episode 0");
        let up_renditions = episode_0.renditions_for("observation.images.up");
        assert_eq!(
            up_renditions.iter().map(|r| r.height).collect::<Vec<_>>(),
            vec![360, 720],
            "renditions come back ascending by height"
        );
        assert!(
            episode_0
                .renditions_for("observation.images.wrist")
                .is_empty(),
            "a camera without recorded renditions yields an empty slice"
        );
    }

    #[test]
    fn representative_preview_frames_are_available_only_for_the_materialized_camera() {
        let sidecar = example_sidecar();
        let episode_0 = sidecar.episode(0).expect("episode 0");

        assert_eq!(
            episode_0
                .representative_preview_frames_for("observation.images.up")
                .len(),
            1
        );
        assert!(
            episode_0
                .representative_preview_frames_for("observation.images.side")
                .is_empty()
        );
    }
}

//! Endpoint contact sheet: the paired FIRST and LAST sampled frame of every
//! indexed episode, per camera, ranked by how unusual the episode's start/end
//! frame looks for the dataset.
//!
//! The frame ids come from one streamed scan of the frames table (`frame_id`,
//! `episode_index`, `camera`, `t_sec`) — NO vectors decoded, so the scan is
//! cheap and works on a stateless `gs://` pod that hosts only the index. The
//! endpoint frames are a convention, not a marker column: for each
//! (episode, camera) the earliest `t_sec` is the first frame and the latest is
//! the literal last frame the ingest appends.
//!
//! The RANK comes from the precomputed [`EpisodeEndpointDeviation`] scores the
//! consistency report carries (`consistency.json` sidecar), so the contact sheet
//! reads them instead of re-deriving centroids per request, and a contact-sheet
//! rank agrees with a consistency `visual_start`/`visual_end` flag. Episodes
//! without a precomputed score sort last (deviation `0`).

use std::collections::{BTreeMap, BTreeSet};

use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use pareto_index::OpenedIndex;

use crate::consistency::EpisodeEndpointDeviation;
use crate::episode_selection::EpisodeSelection;
use crate::error::AnalyticsError;
use crate::pooled::{require_f32_column, require_int64_column, require_string_column};

/// One (episode, camera)'s endpoint frame ids: the FIRST and LAST sampled frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraEndpointFrames {
    /// The `LeRobot` video key (e.g. `observation.images.up`).
    pub camera: String,
    /// The thumbnail asset key of the episode's FIRST sampled frame for this
    /// camera (`frame_id`, which the index maps to `assets/thumbs/{id}.jpg`).
    pub first_frame_id: String,
    /// The thumbnail asset key of the episode's LAST sampled frame.
    pub last_frame_id: String,
}

/// One episode's endpoint frames across its cameras, plus its visual endpoint
/// deviation (the contact-sheet rank key).
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeEndpointFrames {
    pub episode_index: u32,
    /// `1 - cosine(first frame, dataset centroid-of-firsts)`; higher = more
    /// unusual START frame. `0` when no precomputed score exists.
    pub visual_start_deviation: f32,
    /// `1 - cosine(last frame, dataset centroid-of-lasts)`; higher = more
    /// unusual END frame. `0` when no precomputed score exists.
    pub visual_end_deviation: f32,
    /// The rank key: the larger of the start / end deviations.
    pub endpoint_deviation: f32,
    /// Endpoint frames per camera, sorted by camera key.
    pub cameras: Vec<CameraEndpointFrames>,
}

/// A dataset's endpoint contact sheet: every indexed episode's first/last frame
/// per camera, ranked most-unusual-endpoint first.
#[derive(Debug, Clone, PartialEq)]
pub struct EndpointContactSheet {
    /// The union of cameras across the dataset's episodes, sorted, so the UI can
    /// offer a camera selector.
    pub cameras: Vec<String>,
    /// Episodes ranked by `endpoint_deviation` descending (ties broken by the
    /// lower episode index for a deterministic order).
    pub episodes: Vec<EpisodeEndpointFrames>,
}

/// The earliest/latest sampled frame id for one (episode, camera), tracked by
/// episode-relative `t_sec` during the single frames-table scan.
struct CameraEndpointExtremes {
    earliest_t_sec: f32,
    earliest_frame_id: String,
    latest_t_sec: f32,
    latest_frame_id: String,
}

/// Builds the [`EndpointContactSheet`] for `index`, ranking episodes by the
/// precomputed `endpoint_deviations` (from the consistency report / sidecar).
///
/// # Errors
///
/// Returns [`AnalyticsError::Internal`] when the frames table cannot be opened,
/// queried, or decoded.
pub async fn endpoint_contact_sheet(
    index: &OpenedIndex,
    endpoint_deviations: &[EpisodeEndpointDeviation],
) -> Result<EndpointContactSheet, AnalyticsError> {
    endpoint_contact_sheet_in_selection(index, endpoint_deviations, &EpisodeSelection::All).await
}

/// Builds an endpoint contact sheet using only episodes in `selection`.
///
/// # Errors
///
/// Returns [`AnalyticsError::Internal`] when the frames table cannot be opened,
/// queried, or decoded.
pub async fn endpoint_contact_sheet_in_selection(
    index: &OpenedIndex,
    endpoint_deviations: &[EpisodeEndpointDeviation],
    selection: &EpisodeSelection,
) -> Result<EndpointContactSheet, AnalyticsError> {
    let mut extremes = scan_endpoint_frame_ids(index).await?;
    extremes.retain(|(episode_index, _camera), _extreme| selection.includes(*episode_index));
    let deviations_by_episode: BTreeMap<u32, EpisodeEndpointDeviation> = endpoint_deviations
        .iter()
        .filter(|deviation| selection.includes(deviation.episode_index))
        .map(|deviation| (deviation.episode_index, *deviation))
        .collect();
    Ok(assemble_contact_sheet(extremes, &deviations_by_episode))
}

/// Streams the frames table once (no vectors), tracking each (episode, camera)'s
/// earliest and latest sampled frame id by `t_sec`.
async fn scan_endpoint_frame_ids(
    index: &OpenedIndex,
) -> Result<BTreeMap<(u32, String), CameraEndpointExtremes>, AnalyticsError> {
    let mut batches = index
        .table()
        .query()
        .select(Select::Columns(vec![
            "frame_id".to_owned(),
            "episode_index".to_owned(),
            "camera".to_owned(),
            "t_sec".to_owned(),
        ]))
        .execute()
        .await?;

    let mut extremes: BTreeMap<(u32, String), CameraEndpointExtremes> = BTreeMap::new();
    while let Some(batch) = batches.try_next().await? {
        let frame_ids = require_string_column(&batch, "frame_id")?;
        let episode_indices = require_int64_column(&batch, "episode_index")?;
        let cameras = require_string_column(&batch, "camera")?;
        let timestamps = require_f32_column(&batch, "t_sec")?;
        for row in 0..batch.num_rows() {
            let Ok(episode_index) = u32::try_from(episode_indices.value(row)) else {
                continue;
            };
            let t_sec = timestamps.value(row);
            let frame_id = frame_ids.value(row);
            let key = (episode_index, cameras.value(row).to_owned());
            match extremes.get_mut(&key) {
                None => {
                    extremes.insert(
                        key,
                        CameraEndpointExtremes {
                            earliest_t_sec: t_sec,
                            earliest_frame_id: frame_id.to_owned(),
                            latest_t_sec: t_sec,
                            latest_frame_id: frame_id.to_owned(),
                        },
                    );
                }
                Some(entry) => {
                    if t_sec < entry.earliest_t_sec {
                        entry.earliest_t_sec = t_sec;
                        frame_id.clone_into(&mut entry.earliest_frame_id);
                    }
                    if t_sec > entry.latest_t_sec {
                        entry.latest_t_sec = t_sec;
                        frame_id.clone_into(&mut entry.latest_frame_id);
                    }
                }
            }
        }
    }
    Ok(extremes)
}

/// Folds the per-(episode, camera) endpoint frame ids into the ranked contact
/// sheet, joining each episode with its precomputed endpoint deviation.
fn assemble_contact_sheet(
    extremes: BTreeMap<(u32, String), CameraEndpointExtremes>,
    deviations_by_episode: &BTreeMap<u32, EpisodeEndpointDeviation>,
) -> EndpointContactSheet {
    let mut cameras_by_episode: BTreeMap<u32, Vec<CameraEndpointFrames>> = BTreeMap::new();
    let mut all_cameras: BTreeSet<String> = BTreeSet::new();

    for ((episode_index, camera), entry) in extremes {
        all_cameras.insert(camera.clone());
        cameras_by_episode
            .entry(episode_index)
            .or_default()
            .push(CameraEndpointFrames {
                camera,
                first_frame_id: entry.earliest_frame_id,
                last_frame_id: entry.latest_frame_id,
            });
    }

    let mut episodes: Vec<EpisodeEndpointFrames> = cameras_by_episode
        .into_iter()
        .map(|(episode_index, mut cameras)| {
            cameras.sort_by(|left, right| left.camera.cmp(&right.camera));
            let deviation = deviations_by_episode.get(&episode_index);
            let visual_start_deviation =
                deviation.map_or(0.0, |deviation| deviation.visual_start_deviation);
            let visual_end_deviation =
                deviation.map_or(0.0, |deviation| deviation.visual_end_deviation);
            EpisodeEndpointFrames {
                episode_index,
                visual_start_deviation,
                visual_end_deviation,
                endpoint_deviation: deviation.map_or(0.0, EpisodeEndpointDeviation::magnitude),
                cameras,
            }
        })
        .collect();

    // Most-unusual-endpoint first; ties resolve to the lower episode index.
    episodes.sort_by(|left, right| {
        right
            .endpoint_deviation
            .total_cmp(&left.endpoint_deviation)
            .then(left.episode_index.cmp(&right.episode_index))
    });

    EndpointContactSheet {
        cameras: all_cameras.into_iter().collect(),
        episodes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extreme(first: &str, last: &str) -> CameraEndpointExtremes {
        CameraEndpointExtremes {
            earliest_t_sec: 0.0,
            earliest_frame_id: first.to_owned(),
            latest_t_sec: 9.0,
            latest_frame_id: last.to_owned(),
        }
    }

    fn deviation(episode_index: u32, start: f32, end: f32) -> EpisodeEndpointDeviation {
        EpisodeEndpointDeviation {
            episode_index,
            visual_start_deviation: start,
            visual_end_deviation: end,
        }
    }

    #[test]
    fn episodes_rank_by_precomputed_endpoint_deviation_descending() {
        let mut extremes = BTreeMap::new();
        for episode_index in 0..3 {
            extremes.insert(
                (episode_index, "cam".to_owned()),
                extreme(
                    &format!("ep{episode_index:05}-cam-00000"),
                    &format!("ep{episode_index:05}-cam-00009"),
                ),
            );
        }
        let mut deviations = BTreeMap::new();
        deviations.insert(1, deviation(1, 0.1, 0.5));
        deviations.insert(2, deviation(2, 0.2, 0.05));
        // Episode 0 has no precomputed score → deviation 0 → sorts last.

        let sheet = assemble_contact_sheet(extremes, &deviations);

        assert_eq!(sheet.cameras, vec!["cam".to_owned()]);
        let order: Vec<u32> = sheet
            .episodes
            .iter()
            .map(|episode| episode.episode_index)
            .collect();
        assert_eq!(
            order,
            vec![1, 2, 0],
            "highest deviation first, unscored last"
        );
        assert!((sheet.episodes[0].endpoint_deviation - 0.5).abs() < 1e-6);
        assert_eq!(
            sheet.episodes[0].cameras[0].first_frame_id,
            "ep00001-cam-00000"
        );
        assert_eq!(
            sheet.episodes[0].cameras[0].last_frame_id,
            "ep00001-cam-00009"
        );
    }
}

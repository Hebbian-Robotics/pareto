//! Shared episode preview-asset URL construction for API handlers.

use std::collections::BTreeMap;

use pareto_index::EpisodeMeta;

use crate::dto::asset_url;
use crate::state::OpenedDataset;

/// Per-camera preview-clip URLs for one episode, one per camera, for
/// lightweight browse/outlier cards. Rendition choice lives in
/// [`EpisodeMeta::card_preview_rendition`] so search results and these
/// handlers cannot pick differently.
///
/// The denormalized index sidecar is authoritative: an episode without a
/// metadata row, or a camera without a recorded rendition, simply has no
/// preview (matching depth previews, which also have no fallback).
pub(crate) fn episode_preview_urls(
    opened_dataset: &OpenedDataset,
    dataset_id: &str,
    episode_index: u32,
    asset_version: u64,
) -> BTreeMap<String, String> {
    opened_dataset
        .index
        .episode_meta(episode_index)
        .map(|episode_meta| {
            episode_preview_urls_from_metadata(episode_meta, dataset_id, asset_version)
        })
        .unwrap_or_default()
}

/// Per-camera preview URLs when the caller already holds the episode metadata.
/// This avoids a second index lookup while hydrating a paginated browse item.
/// Cameras without a recorded rendition are omitted.
pub(crate) fn episode_preview_urls_from_metadata(
    episode_metadata: &EpisodeMeta,
    dataset_id: &str,
    asset_version: u64,
) -> BTreeMap<String, String> {
    episode_metadata
        .cameras
        .iter()
        .filter_map(|camera| {
            let rendition = episode_metadata.card_preview_rendition(camera)?;
            Some((
                camera.clone(),
                asset_url(dataset_id, &rendition.rel_path, asset_version),
            ))
        })
        .collect()
}

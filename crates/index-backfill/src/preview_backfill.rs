//! Deferred downscaled preview-rendition generation for complete indexes.
//!
//! Ingest records only native, stream-copied previews. This module owns the
//! GPU follow-up: encode configured rungs below each source's native height
//! (NVDEC-decode + `h264_nvenc`, no CPU fallback), recover a missing native rung
//! by stream-copying it, recompact a lone stream-copied native into a compact
//! h264 twin at a new object key when no rung below it exists or is configured
//! (see `native_rendition_needing_compact_rung`), upload the results, then
//! atomically merge them into the episode metadata table.
//! The completeness manifest is deliberately never touched.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use pareto_lerobot::{Dataset, Episode};
use pareto_storage::{PutOutcome, Storage};

use pareto_media::{PreviewLadderError, PreviewRungHeights};

use crate::config::{default_preview_heights, parse_preview_settings};
use crate::episode_meta::{PreviewCodec, PreviewRendition};
use crate::error::IndexError;
use crate::opened::OpenedIndex;
use crate::paths;

/// How many episodes' preview-rendition records fold into ONE Lance commit.
/// Per-episode commits at fleet concurrency starved Lance's manifest commit
/// loop (observed as `commit timed out after 1800s` on a 20k-episode
/// fan-out); batching divides the commit rate by this factor while bounding
/// how many episodes' records a crashed worker re-derives on retry (the
/// rendition blobs themselves are create-if-absent and survive any crash).
const METADATA_COMMIT_BATCH: usize = 64;

/// Settings for deferred downscaled preview generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviewBackfillSettings {
    preview_heights: PreviewRungHeights,
    preview_crf: u32,
}

impl PreviewBackfillSettings {
    /// Parses a preview ladder at the command/job boundary. Sorting and
    /// deduplication happen inside [`PreviewRungHeights::parse`].
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::InvalidConfig`] for an empty ladder, an odd or
    /// sub-2-pixel rung, or an h264 CRF outside `0..=51`.
    pub fn new(preview_heights: Vec<u32>, preview_crf: u32) -> Result<Self, IndexError> {
        Ok(Self {
            preview_heights: parse_preview_settings(&preview_heights, preview_crf)?,
            preview_crf,
        })
    }

    /// The parsed, ascending, deduplicated downscale ladder.
    #[must_use]
    pub fn preview_heights(&self) -> &[u32] {
        self.preview_heights.heights()
    }

    /// The validated h264 constant-rate factor in `0..=51`.
    #[must_use]
    pub fn preview_crf(&self) -> u32 {
        self.preview_crf
    }

    /// Rungs strictly below the source: the deferred downscale work. Empty
    /// when the source sits at or under the ladder's bottom rung.
    fn downscaled_rungs_for_source(&self, source_height: u32) -> Vec<u32> {
        self.preview_heights
            .downscale_rungs_for_source(source_height)
            .map_or_else(Vec::new, |downscales| downscales.heights().to_vec())
    }
}

impl Default for PreviewBackfillSettings {
    fn default() -> Self {
        Self {
            preview_heights: default_preview_heights(),
            preview_crf: 20,
        }
    }
}

/// Outcome of backfilling one indexed episode's preview ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewBackfillStatus {
    /// The native rendition and every configured downscale were already stored
    /// and recorded.
    AlreadyComplete { episode_index: u32 },
    /// This run stored and/or recorded one or more renditions.
    Written {
        episode_index: u32,
        /// New preview objects created by this run. A concurrent worker may
        /// have won an upload race, so this can be lower than `renditions_recorded`.
        renditions_created: u64,
        /// Renditions newly recorded in episode metadata by this run.
        renditions_recorded: u64,
    },
}

/// Aggregate outcome of a whole-index preview backfill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreviewBackfillReport {
    pub episodes: u64,
    pub episodes_updated: u64,
    pub renditions_created: u64,
    pub renditions_recorded: u64,
}

struct CameraPreviewBackfillOutcome {
    additions: Vec<PreviewRendition>,
    renditions_created: u64,
}

/// What a multi-episode preview backfill does when a requested episode is not
/// in the index metadata: an explicitly named episode must exist (anything
/// else is an operator error), while a range legitimately spans quarantined
/// or never-indexed indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MissingEpisodePolicy {
    Fail,
    Skip,
}

/// Backfills every episode named by the loaded index metadata.
///
/// # Errors
///
/// Returns an error when the index has no episode metadata, a selected episode
/// or camera is absent from the raw dataset, ffmpeg fails, or storage cannot be
/// read or updated.
pub async fn backfill_previews(
    index: &OpenedIndex,
    dataset: &Dataset,
    settings: &PreviewBackfillSettings,
) -> Result<PreviewBackfillReport, IndexError> {
    let episode_indices =
        index
            .indexed_episode_indices()
            .ok_or_else(|| IndexError::ArtifactBackfill {
                detail: "cannot backfill previews: the index has no episode metadata".to_owned(),
            })?;
    backfill_episodes_previews_with_policy(
        index,
        dataset,
        &episode_indices,
        settings,
        MissingEpisodePolicy::Skip,
    )
    .await
}

/// Backfills the given episodes, folding their metadata records into batched
/// Lance commits ([`METADATA_COMMIT_BATCH`] episodes per commit). This is the
/// durable worker's fan-out grain: one bounded range of episodes per job,
/// instead of one commit-storming job per episode.
///
/// Episode indices absent from the index metadata (quarantined or never
/// indexed) are skipped, so a plain index range is a valid input.
///
/// # Errors
///
/// Returns an error when the index has no episode metadata, a selected episode
/// or camera is absent from the raw dataset, ffmpeg fails, or storage cannot be
/// read or updated.
pub async fn backfill_episodes_previews(
    index: &OpenedIndex,
    dataset: &Dataset,
    episode_indices: &[u32],
    settings: &PreviewBackfillSettings,
) -> Result<PreviewBackfillReport, IndexError> {
    backfill_episodes_previews_with_policy(
        index,
        dataset,
        episode_indices,
        settings,
        MissingEpisodePolicy::Skip,
    )
    .await
}

/// Backfills the configured downscaled preview rungs for one indexed episode,
/// also recovering its native stream-copy if that ingest artifact is missing.
///
/// Uploaded objects are create-if-absent and re-running after success is a
/// no-op; re-running after a crash between upload and metadata publication
/// adopts the already uploaded objects without re-encoding them.
///
/// # Errors
///
/// Returns an error when the episode is absent from the index or raw dataset,
/// a selected camera has no source segment, ffmpeg fails, or storage cannot be
/// read or atomically updated.
pub async fn backfill_episode_previews(
    index: &OpenedIndex,
    dataset: &Dataset,
    episode_index: u32,
    settings: &PreviewBackfillSettings,
) -> Result<PreviewBackfillStatus, IndexError> {
    let report = backfill_episodes_previews_with_policy(
        index,
        dataset,
        &[episode_index],
        settings,
        MissingEpisodePolicy::Fail,
    )
    .await?;
    if report.renditions_created == 0 && report.renditions_recorded == 0 {
        Ok(PreviewBackfillStatus::AlreadyComplete { episode_index })
    } else {
        Ok(PreviewBackfillStatus::Written {
            episode_index,
            renditions_created: report.renditions_created,
            renditions_recorded: report.renditions_recorded,
        })
    }
}

/// The one preview-backfill implementation every public entry point funnels
/// into: per-episode GPU/upload work through the shared camera helpers, with
/// metadata records accumulated and flushed once per [`METADATA_COMMIT_BATCH`]
/// episodes.
async fn backfill_episodes_previews_with_policy(
    index: &OpenedIndex,
    dataset: &Dataset,
    episode_indices: &[u32],
    settings: &PreviewBackfillSettings,
    missing_policy: MissingEpisodePolicy,
) -> Result<PreviewBackfillReport, IndexError> {
    let sidecar =
        index
            .episode_metadata_snapshot()
            .ok_or_else(|| IndexError::ArtifactBackfill {
                detail: "cannot backfill previews: the index has no episode metadata".to_owned(),
            })?;
    let indexed_by_episode: BTreeMap<u32, &crate::EpisodeMeta> = sidecar
        .episodes
        .iter()
        .map(|episode_metadata| (episode_metadata.episode_index, episode_metadata))
        .collect();
    // This job reads metadata rows in order to write them back whole, so it
    // must never fold into a cached snapshot of one.
    let metadata_connection =
        crate::opened::connect_lance_read_modify_write(index.storage()).await?;

    let mut report = PreviewBackfillReport {
        episodes: 0,
        episodes_updated: 0,
        renditions_created: 0,
        renditions_recorded: 0,
    };
    let mut pending_additions: BTreeMap<u32, BTreeMap<String, Vec<PreviewRendition>>> =
        BTreeMap::new();
    // Episodes of the CURRENT batch with freshly created blobs: they count as
    // updated even when the flush finds their records already present.
    let mut pending_created_episodes: BTreeSet<u32> = BTreeSet::new();

    for &episode_index in episode_indices {
        let Some(indexed_episode) = indexed_by_episode.get(&episode_index) else {
            match missing_policy {
                MissingEpisodePolicy::Skip => continue,
                MissingEpisodePolicy::Fail => {
                    return Err(IndexError::ArtifactBackfill {
                        detail: format!(
                            "cannot backfill previews for episode {episode_index}: it is not \
                             present in the index metadata"
                        ),
                    });
                }
            }
        };
        let episode = dataset
            .episode(episode_index)
            .ok_or(IndexError::EpisodeNotFound {
                index: episode_index,
            })?;
        report.episodes += 1;

        let episode_work = backfill_indexed_episode_previews(
            index.storage(),
            dataset,
            episode,
            indexed_episode,
            settings,
        )
        .await?;
        report.renditions_created += episode_work.renditions_created;
        if episode_work.renditions_created > 0 {
            pending_created_episodes.insert(episode_index);
        }
        if !episode_work.additions_by_camera.values().all(Vec::is_empty) {
            pending_additions.insert(episode_index, episode_work.additions_by_camera);
        }
        if pending_additions.len() >= METADATA_COMMIT_BATCH {
            flush_pending_preview_records(
                &metadata_connection,
                index.storage(),
                &mut pending_additions,
                &mut pending_created_episodes,
                &mut report,
            )
            .await?;
        }
    }
    flush_pending_preview_records(
        &metadata_connection,
        index.storage(),
        &mut pending_additions,
        &mut pending_created_episodes,
        &mut report,
    )
    .await?;
    Ok(report)
}

/// The blob work of one indexed episode: new create-if-absent objects and the
/// renditions that still need recording in the metadata table.
struct EpisodePreviewWork {
    additions_by_camera: BTreeMap<String, Vec<PreviewRendition>>,
    renditions_created: u64,
}

/// Runs the RGB and depth camera preview helpers for one indexed episode,
/// accumulating their additions per camera.
async fn backfill_indexed_episode_previews(
    storage: &Storage,
    dataset: &Dataset,
    episode: &Episode,
    indexed_episode: &crate::EpisodeMeta,
    settings: &PreviewBackfillSettings,
) -> Result<EpisodePreviewWork, IndexError> {
    let mut additions_by_camera: BTreeMap<String, Vec<PreviewRendition>> = BTreeMap::new();
    let mut renditions_created = 0_u64;
    for camera in &indexed_episode.cameras {
        let camera_outcome = backfill_episode_camera_previews(
            storage,
            dataset,
            episode,
            camera,
            indexed_episode.renditions_for(camera),
            settings,
        )
        .await?;
        renditions_created += camera_outcome.renditions_created;
        if !camera_outcome.additions.is_empty() {
            additions_by_camera
                .entry(camera.clone())
                .or_default()
                .extend(camera_outcome.additions);
        }
    }
    for depth_camera in &indexed_episode.depth_cameras {
        let camera_outcome = backfill_episode_depth_camera_previews(
            storage,
            dataset,
            episode,
            depth_camera,
            indexed_episode.renditions_for(depth_camera),
            settings,
        )
        .await?;
        renditions_created += camera_outcome.renditions_created;
        if !camera_outcome.additions.is_empty() {
            additions_by_camera
                .entry(depth_camera.clone())
                .or_default()
                .extend(camera_outcome.additions);
        }
    }
    // Native-rung recompaction: an RGB camera whose ladder is a lone
    // stream-copied native (no re-encoded rung below it, none configured) gets
    // ONE compact h264 twin at native height. This runs AFTER the per-camera
    // pass so a native blob that pass just recovered from source is compacted
    // within the same run.
    for (camera, native_rendition) in
        rgb_cameras_needing_native_recompaction(indexed_episode, settings)
    {
        let camera_outcome = recompact_native_rendition(
            storage,
            episode.episode_index,
            camera,
            native_rendition,
            settings.preview_crf,
        )
        .await?;
        renditions_created += camera_outcome.renditions_created;
        if !camera_outcome.additions.is_empty() {
            additions_by_camera
                .entry(camera.to_owned())
                .or_default()
                .extend(camera_outcome.additions);
        }
    }
    Ok(EpisodePreviewWork {
        additions_by_camera,
        renditions_created,
    })
}

async fn backfill_episode_camera_previews(
    storage: &Storage,
    dataset: &Dataset,
    episode: &Episode,
    camera: &str,
    recorded_renditions: &[PreviewRendition],
    settings: &PreviewBackfillSettings,
) -> Result<CameraPreviewBackfillOutcome, IndexError> {
    let episode_index = episode.episode_index;

    // Fast path: a lower rung is just a downscale of an already-stored taller
    // rendition (usually the native). Deriving it from that stored rendition
    // avoids downloading the raw source segment entirely — the native rendition
    // already carries the source pixels, and the GPU decodes it as cheaply as it
    // would the source. Fall through to the source path only when it cannot
    // satisfy the work (no recorded rendition reveals the source height, or the
    // native blob is absent and must be recovered).
    if let Some(outcome) = backfill_episode_camera_previews_from_existing_rendition(
        storage,
        episode_index,
        camera,
        recorded_renditions,
        settings,
    )
    .await?
    {
        return Ok(outcome);
    }

    let segment =
        episode
            .video_segments
            .get(camera)
            .ok_or_else(|| IndexError::MissingCameraSegment {
                episode_index,
                camera: camera.to_owned(),
            })?;
    let segment_file = dataset.ensure_segment_local(segment).await?;
    let source = probe_source_video(segment_file.clone()).await?;
    let source_height = source.height;
    let recorded_heights: BTreeSet<u32> = recorded_renditions
        .iter()
        .map(|rendition| rendition.height)
        .collect();
    let mut additions = Vec::new();
    let mut renditions_created = 0_u64;

    let native_preview_key = paths::preview_storage_key(episode_index, camera, source_height);
    if !storage.exists(&native_preview_key).await? {
        let native_preview_bytes = copy_native_preview(
            segment_file.clone(),
            segment.from_timestamp,
            segment.to_timestamp,
            source_height,
        )
        .await?;
        if storage
            .put_if_absent(&native_preview_key, native_preview_bytes)
            .await?
            == PutOutcome::Created
        {
            renditions_created += 1;
        }
    }
    if !recorded_heights.contains(&source_height) {
        additions.push(PreviewRendition {
            height: source_height,
            // A stream copy, so the source's codec IS this rung's codec.
            codec: source.codec,
            rel_path: paths::preview_rel_path(episode_index, camera, source_height),
        });
    }

    let mut rungs_needing_encode = Vec::new();
    for rung_height in settings.downscaled_rungs_for_source(source_height) {
        let preview_key = paths::preview_storage_key(episode_index, camera, rung_height);
        if !storage.exists(&preview_key).await? {
            rungs_needing_encode.push(rung_height);
        }
        if !recorded_heights.contains(&rung_height) {
            additions.push(PreviewRendition {
                height: rung_height,
                // Every downscale rung is an `h264_nvenc` re-encode.
                codec: PreviewCodec::H264,
                rel_path: paths::preview_rel_path(episode_index, camera, rung_height),
            });
        }
    }
    let encoded_renditions = encode_preview_rungs(
        segment_file,
        segment.from_timestamp,
        segment.to_timestamp,
        rungs_needing_encode,
        settings.preview_crf,
    )
    .await?;
    for (rung_height, preview_bytes) in encoded_renditions {
        let preview_key = paths::preview_storage_key(episode_index, camera, rung_height);
        if storage.put_if_absent(&preview_key, preview_bytes).await? == PutOutcome::Created {
            renditions_created += 1;
        }
    }
    Ok(CameraPreviewBackfillOutcome {
        additions,
        renditions_created,
    })
}

/// The depth twin of [`backfill_episode_camera_previews`]: DEPTH cameras have
/// no browser-playable native stream copy (the source is high-bit-depth gray,
/// e.g. HEVC `gray12le`), so ingest records the camera without renditions and
/// this backfill produces the ENTIRE ladder — the native-height rung included —
/// as viridis-colorized h264 re-encodes.
///
/// The fast path is shared with RGB: once the colorized native rung exists it
/// is plain h264, so missing lower rungs are GPU downscales of the stored
/// rendition, never touching the raw depth source again.
async fn backfill_episode_depth_camera_previews(
    storage: &Storage,
    dataset: &Dataset,
    episode: &Episode,
    camera: &str,
    recorded_renditions: &[PreviewRendition],
    settings: &PreviewBackfillSettings,
) -> Result<CameraPreviewBackfillOutcome, IndexError> {
    let episode_index = episode.episode_index;
    if let Some(outcome) = backfill_episode_camera_previews_from_existing_rendition(
        storage,
        episode_index,
        camera,
        recorded_renditions,
        settings,
    )
    .await?
    {
        return Ok(outcome);
    }

    let segment =
        episode
            .video_segments
            .get(camera)
            .ok_or_else(|| IndexError::MissingCameraSegment {
                episode_index,
                camera: camera.to_owned(),
            })?;
    let segment_file = dataset.ensure_segment_local(segment).await?;
    let source_height = probe_source_video(segment_file.clone()).await?.height;
    let recorded_heights: BTreeSet<u32> = recorded_renditions
        .iter()
        .map(|rendition| rendition.height)
        .collect();

    // Native-height rung first, then the configured downscales: every depth
    // rung is a colorized re-encode of the source (one ffmpeg run, one decode).
    let mut ladder_heights = vec![source_height];
    ladder_heights.extend(settings.downscaled_rungs_for_source(source_height));
    let mut additions = Vec::new();
    let mut rungs_needing_encode = Vec::new();
    for rung_height in ladder_heights {
        let preview_key = paths::preview_storage_key(episode_index, camera, rung_height);
        if !storage.exists(&preview_key).await? {
            rungs_needing_encode.push(rung_height);
        }
        if !recorded_heights.contains(&rung_height) {
            additions.push(PreviewRendition {
                height: rung_height,
                // Depth has no stream copy: EVERY rung, native height included,
                // is a colorized h264 re-encode.
                codec: PreviewCodec::H264,
                rel_path: paths::preview_rel_path(episode_index, camera, rung_height),
            });
        }
    }
    let encoded_renditions = encode_depth_preview_rungs(
        segment_file,
        segment.from_timestamp,
        segment.to_timestamp,
        rungs_needing_encode,
        settings.preview_crf,
    )
    .await?;
    let mut renditions_created = 0_u64;
    for (rung_height, preview_bytes) in encoded_renditions {
        let preview_key = paths::preview_storage_key(episode_index, camera, rung_height);
        if storage.put_if_absent(&preview_key, preview_bytes).await? == PutOutcome::Created {
            renditions_created += 1;
        }
    }
    Ok(CameraPreviewBackfillOutcome {
        additions,
        renditions_created,
    })
}

/// Attempts to satisfy an episode-camera's missing downscale rungs by
/// re-encoding them from an already-stored taller rendition, never touching the
/// raw source segment.
///
/// Returns `Some(outcome)` when the work is fully doable from stored renditions
/// (including the already-complete and metadata-only cases), and `None` when the
/// source segment is required: no recorded rendition reveals the native height,
/// or the native rendition blob is absent (the slow path both recovers it and
/// re-encodes from source). Deferring whenever the native blob is missing keeps
/// the slow path's native-recovery guarantee intact.
async fn backfill_episode_camera_previews_from_existing_rendition(
    storage: &Storage,
    episode_index: u32,
    camera: &str,
    recorded_renditions: &[PreviewRendition],
    settings: &PreviewBackfillSettings,
) -> Result<Option<CameraPreviewBackfillOutcome>, IndexError> {
    // The tallest recorded rendition is the native stream copy; without one we
    // cannot learn the source height, so the source segment is required.
    let Some(native_height) = recorded_renditions
        .iter()
        .map(|rendition| rendition.height)
        .max()
    else {
        return Ok(None);
    };

    // A missing native blob means the slow path must recover it from source, so
    // it owns this camera regardless of what else is needed.
    let native_preview_key = paths::preview_storage_key(episode_index, camera, native_height);
    if !storage.exists(&native_preview_key).await? {
        return Ok(None);
    }

    let recorded_heights: BTreeSet<u32> = recorded_renditions
        .iter()
        .map(|rendition| rendition.height)
        .collect();
    let mut additions = Vec::new();
    let mut rungs_needing_encode = Vec::new();
    for rung_height in settings.downscaled_rungs_for_source(native_height) {
        let preview_key = paths::preview_storage_key(episode_index, camera, rung_height);
        if !storage.exists(&preview_key).await? {
            rungs_needing_encode.push(rung_height);
        }
        if !recorded_heights.contains(&rung_height) {
            additions.push(PreviewRendition {
                height: rung_height,
                // Downscales from a stored rendition are `h264_nvenc` too.
                codec: PreviewCodec::H264,
                rel_path: paths::preview_rel_path(episode_index, camera, rung_height),
            });
        }
    }

    if rungs_needing_encode.is_empty() {
        // Every ladder rung blob already exists; only metadata additions (rungs
        // present but unrecorded) may remain. No encode, no source download.
        return Ok(Some(CameraPreviewBackfillOutcome {
            additions,
            renditions_created: 0,
        }));
    }

    let Some(native_preview_bytes) = storage.get_bytes(&native_preview_key).await? else {
        // Raced with a delete between the exists check and the read; let the
        // source path handle recovery.
        return Ok(None);
    };
    let encoded_renditions = encode_rungs_from_rendition(
        native_preview_bytes,
        rungs_needing_encode,
        settings.preview_crf,
    )
    .await?;
    let mut renditions_created = 0_u64;
    for (rung_height, preview_bytes) in encoded_renditions {
        let preview_key = paths::preview_storage_key(episode_index, camera, rung_height);
        if storage.put_if_absent(&preview_key, preview_bytes).await? == PutOutcome::Created {
            renditions_created += 1;
        }
    }
    Ok(Some(CameraPreviewBackfillOutcome {
        additions,
        renditions_created,
    }))
}

/// The RGB cameras of one indexed episode whose ladder needs native-rung
/// recompaction, paired with the stream-copied native rendition each compact
/// rung derives from. Depth cameras are structurally exempt: every recorded
/// depth rung — the native-height one included — is already a colorized h264
/// re-encode, so there is no stream copy to replace.
fn rgb_cameras_needing_native_recompaction<'episode>(
    indexed_episode: &'episode crate::EpisodeMeta,
    settings: &PreviewBackfillSettings,
) -> Vec<(&'episode str, &'episode PreviewRendition)> {
    indexed_episode
        .cameras
        .iter()
        .filter_map(|camera| {
            native_rendition_needing_compact_rung(indexed_episode.renditions_for(camera), settings)
                .map(|native_rendition| (camera.as_str(), native_rendition))
        })
        .collect()
}

/// The lone stream-copied native rendition a compact h264 twin must be derived
/// from, or `None` when the recorded ladder needs no recompaction.
///
/// Ingest stream-copies exactly one native rung per RGB camera in the SOURCE
/// codec (AV1 for `LeRobot`) at an uncontrolled bitrate, deferring re-encodes
/// to this backfill — but the downscale ladder only produces rungs BELOW
/// native, so a camera whose native height does not exceed the smallest
/// configured rung would keep that stream copy as its ONLY rendition: huge,
/// and unplayable in Safari.
///
/// The twin is an ADDITION at `(native_height, H264)`, never a replacement:
/// the AV1 rung stays recorded and stays the better choice for the browsers
/// that can decode it (it is typically far smaller). The completion marker is
/// therefore the EXISTENCE of an h264 rendition at that height — a recorded
/// fact — rather than a suffix on a filename.
///
/// A ladder is exempt when it already has a universally playable rendition,
/// or is about to get one: an h264 rung at any height, or any configured rung
/// resolving below native (the same run encodes it as h264). Renditions of
/// unknown codec cannot prove playability, so they do not exempt a ladder;
/// they are resolved for free the next time this backfill probes the source.
fn native_rendition_needing_compact_rung<'ladder>(
    recorded_renditions: &'ladder [PreviewRendition],
    settings: &PreviewBackfillSettings,
) -> Option<&'ladder PreviewRendition> {
    let native_rendition = recorded_renditions
        .iter()
        .max_by_key(|rendition| rendition.height)?;
    let has_universally_playable_rendition = recorded_renditions
        .iter()
        .any(|rendition| rendition.codec.is_universally_playable());
    // A rendition recorded BELOW native predates codec recording (every rung
    // this pipeline encodes below native is h264), so it proves playability
    // even while its codec reads as unknown.
    let has_recorded_rung_below_native = recorded_renditions
        .iter()
        .any(|rendition| rendition.height < native_rendition.height);
    let gains_configured_rung_below_native = !settings
        .downscaled_rungs_for_source(native_rendition.height)
        .is_empty();
    // h264/yuv420p needs even dimensions; an odd-height stream copy (never
    // produced by real yuv420 sources) stays untouched instead of failing the
    // whole backfill in the encoder's argument validation.
    let native_height_encodable =
        native_rendition.height >= 2 && native_rendition.height.is_multiple_of(2);
    if has_universally_playable_rendition
        || has_recorded_rung_below_native
        || gains_configured_rung_below_native
        || !native_height_encodable
    {
        return None;
    }
    Some(native_rendition)
}

/// Produces the compact h264 twin of a lone stream-copied native rendition:
/// GPU-decode the STORED rendition (never the raw source segment), re-encode
/// it with `h264_nvenc` at the SAME height, upload it, and emit the twin as a
/// NEW rendition beside the original.
///
/// The twin lands at its own codec-suffixed object key (see
/// [`paths::h264_preview_rel_path`]), which is also what keeps the immutable,
/// build-pinned `asset_version` honest: the AV1 rung's URL never changes
/// meaning. The object is written FIRST and the rendition entry rides the
/// batched metadata flush afterwards, so a crash in between leaves an object
/// the next run adopts without re-encoding.
///
/// The AV1 rung is NOT superseded. It stays recorded and stays preferable for
/// browsers that decode AV1 — it is typically several times smaller. Only
/// Safari, which cannot decode AV1 at all, pays for the h264 bytes.
async fn recompact_native_rendition(
    storage: &Storage,
    episode_index: u32,
    camera: &str,
    native_rendition: &PreviewRendition,
    preview_crf: u32,
) -> Result<CameraPreviewBackfillOutcome, IndexError> {
    let native_height = native_rendition.height;
    let compact_preview_key = paths::h264_preview_storage_key(episode_index, camera, native_height);
    let mut renditions_created = 0_u64;
    if !storage.exists(&compact_preview_key).await? {
        let native_preview_key = paths::preview_storage_key(episode_index, camera, native_height);
        let Some(native_preview_bytes) = storage.get_bytes(&native_preview_key).await? else {
            // The stream-copied native blob is missing; recovering it from the
            // raw source is the per-camera slow path's job, and the run after
            // that recovery compacts it. Skipping keeps this path source-free.
            return Ok(CameraPreviewBackfillOutcome {
                additions: Vec::new(),
                renditions_created: 0,
            });
        };
        let encoded_renditions =
            encode_rungs_from_rendition(native_preview_bytes, vec![native_height], preview_crf)
                .await?;
        for (_rung_height, preview_bytes) in encoded_renditions {
            if storage
                .put_if_absent(&compact_preview_key, preview_bytes)
                .await?
                == PutOutcome::Created
            {
                renditions_created += 1;
            }
        }
    }
    // The entry is emitted even when the object already existed: a crash
    // between upload and metadata flush leaves exactly that state, and
    // recording the twin is what re-runs must converge on.
    Ok(CameraPreviewBackfillOutcome {
        additions: vec![PreviewRendition {
            height: native_height,
            codec: PreviewCodec::H264,
            rel_path: paths::h264_preview_rel_path(episode_index, camera, native_height),
        }],
        renditions_created,
    })
}

/// Re-encodes an in-memory preview rendition into the given rungs on the GPU,
/// returning `(height, bytes)` per rung. The input is the already-stored
/// whole-episode native rendition — for `LeRobot` that is AV1 (a stream copy of
/// the source), so [`pareto_media::extract_preview_ladder`] NVDEC-decodes it on
/// the GPU (its codec is probed, so an already-h264 rendition works too) and
/// re-encodes each rung with `h264_nvenc`. This is why the fast path never needs
/// the raw dataset source: the native rendition already carries the source
/// pixels, and decoding it on the GPU is as cheap as decoding the source would
/// be — without the download.
///
/// Rungs AT the rendition's own height are valid too: ffmpeg's `scale_cuda`
/// passes frames through untouched when the target dimensions equal the
/// source's, so the native-height compact re-encode
/// ([`recompact_native_rendition`]) shares this one pipeline with the
/// downscales.
async fn encode_rungs_from_rendition(
    rendition_bytes: Vec<u8>,
    rung_heights: Vec<u32>,
    preview_crf: u32,
) -> Result<Vec<(u32, Vec<u8>)>, IndexError> {
    let Some(rung_heights) = ladder_still_to_encode(rung_heights)? else {
        return Ok(Vec::new());
    };
    tokio::task::spawn_blocking(move || {
        let temp_dir = tempfile::tempdir().map_err(|source| IndexError::Io {
            path: std::env::temp_dir(),
            source,
        })?;
        let source_path = temp_dir.path().join("rendition.mp4");
        std::fs::write(&source_path, &rendition_bytes).map_err(|source| IndexError::Io {
            path: source_path.clone(),
            source,
        })?;
        let source_info = pareto_media::probe(&source_path)?;
        let encoded_paths = pareto_media::extract_preview_ladder(
            &source_path,
            0.0,
            source_info.duration_sec,
            &rung_heights,
            preview_crf,
            temp_dir.path(),
        )?;
        encoded_paths
            .into_iter()
            .map(|(rung_height, rendition_path)| {
                let encoded_bytes =
                    std::fs::read(&rendition_path).map_err(|source| IndexError::Io {
                        path: rendition_path,
                        source,
                    })?;
                Ok((rung_height, encoded_bytes))
            })
            .collect()
    })
    .await
    .map_err(|join_error| IndexError::TaskJoin {
        detail: join_error.to_string(),
    })?
}

/// Turns the rungs a camera still owes into a ladder the encoders accept.
///
/// The two failure modes of an unparsed rung list mean opposite things here,
/// which is exactly why this sits between the callers and the encoders:
/// `NoRungs` means every rung is already stored — the successful no-op that
/// makes the backfill resumable — while a rung that is odd or sub-2-pixel came
/// from a source whose probed height ffmpeg could never encode, and must fail
/// the episode. `IndexError::InvalidConfig` is terminal, matching how the old
/// in-encoder `MediaError::InvalidArguments` was classified.
fn ladder_still_to_encode(
    rung_heights: Vec<u32>,
) -> Result<Option<PreviewRungHeights>, IndexError> {
    match PreviewRungHeights::parse(rung_heights) {
        Ok(ladder) => Ok(Some(ladder)),
        Err(PreviewLadderError::NoRungs) => Ok(None),
        Err(rung_error @ PreviewLadderError::RungNotEvenAtLeastTwo { .. }) => {
            Err(IndexError::InvalidConfig {
                detail: rung_error.to_string(),
            })
        }
    }
}

/// The source facts a camera's ladder is derived from. The codec matters
/// because the native rung is a STREAM COPY of this source, so the source's
/// codec is the native rendition's codec.
struct SourceVideoFacts {
    height: u32,
    codec: PreviewCodec,
}

async fn probe_source_video(segment_file: PathBuf) -> Result<SourceVideoFacts, IndexError> {
    tokio::task::spawn_blocking(move || {
        let source_info = pareto_media::probe(&segment_file)?;
        Ok(SourceVideoFacts {
            height: source_info.height,
            codec: PreviewCodec::from_source_codec_name(&source_info.codec),
        })
    })
    .await
    .map_err(|join_error| IndexError::TaskJoin {
        detail: join_error.to_string(),
    })?
}

async fn encode_preview_rungs(
    segment_file: PathBuf,
    from_timestamp: f64,
    to_timestamp: f64,
    rung_heights: Vec<u32>,
    preview_crf: u32,
) -> Result<Vec<(u32, Vec<u8>)>, IndexError> {
    let Some(rung_heights) = ladder_still_to_encode(rung_heights)? else {
        return Ok(Vec::new());
    };
    tokio::task::spawn_blocking(move || {
        let temp_dir = tempfile::tempdir().map_err(|source| IndexError::Io {
            path: std::env::temp_dir(),
            source,
        })?;
        let encoded_paths = pareto_media::extract_preview_ladder(
            &segment_file,
            from_timestamp,
            to_timestamp,
            &rung_heights,
            preview_crf,
            temp_dir.path(),
        )?;
        encoded_paths
            .into_iter()
            .map(|(rung_height, rendition_path)| {
                let rendition_bytes =
                    std::fs::read(&rendition_path).map_err(|source| IndexError::Io {
                        path: rendition_path,
                        source,
                    })?;
                Ok((rung_height, rendition_bytes))
            })
            .collect()
    })
    .await
    .map_err(|join_error| IndexError::TaskJoin {
        detail: join_error.to_string(),
    })?
}

async fn encode_depth_preview_rungs(
    segment_file: PathBuf,
    from_timestamp: f64,
    to_timestamp: f64,
    rung_heights: Vec<u32>,
    preview_crf: u32,
) -> Result<Vec<(u32, Vec<u8>)>, IndexError> {
    let Some(rung_heights) = ladder_still_to_encode(rung_heights)? else {
        return Ok(Vec::new());
    };
    tokio::task::spawn_blocking(move || {
        let temp_dir = tempfile::tempdir().map_err(|source| IndexError::Io {
            path: std::env::temp_dir(),
            source,
        })?;
        let encoded_paths = pareto_media::extract_depth_preview_ladder(
            &segment_file,
            from_timestamp,
            to_timestamp,
            &rung_heights,
            preview_crf,
            temp_dir.path(),
        )?;
        encoded_paths
            .into_iter()
            .map(|(rung_height, rendition_path)| {
                let rendition_bytes =
                    std::fs::read(&rendition_path).map_err(|source| IndexError::Io {
                        path: rendition_path,
                        source,
                    })?;
                Ok((rung_height, rendition_bytes))
            })
            .collect()
    })
    .await
    .map_err(|join_error| IndexError::TaskJoin {
        detail: join_error.to_string(),
    })?
}

async fn copy_native_preview(
    segment_file: PathBuf,
    from_timestamp: f64,
    to_timestamp: f64,
    source_height: u32,
) -> Result<Vec<u8>, IndexError> {
    tokio::task::spawn_blocking(move || {
        crate::preview_artifact::copy_native_preview_bytes(
            &segment_file,
            from_timestamp,
            to_timestamp,
            source_height,
        )
    })
    .await
    .map_err(|join_error| IndexError::TaskJoin {
        detail: join_error.to_string(),
    })?
}

/// What one fold of a batch's additions into freshly loaded rows produced. An
/// empty `rows_to_write` means the rows already carry every addition, so the
/// batch has nothing to commit.
struct PendingRecordFold {
    rows_to_write: Vec<crate::EpisodeMeta>,
    renditions_recorded: u64,
    changed_episodes: BTreeSet<u32>,
}

/// Folds a batch's additions into the rows just loaded from the table. Pure:
/// the caller owns both the read that produced `fresh_rows` and the write that
/// lands the result.
///
/// # Errors
///
/// Returns an error when an episode holding additions has no metadata row.
fn fold_pending_records_into_fresh_rows(
    fresh_rows: &mut BTreeMap<u32, crate::EpisodeMeta>,
    pending_additions: &BTreeMap<u32, BTreeMap<String, Vec<PreviewRendition>>>,
) -> Result<PendingRecordFold, IndexError> {
    let mut fold = PendingRecordFold {
        rows_to_write: Vec::new(),
        renditions_recorded: 0,
        changed_episodes: BTreeSet::new(),
    };
    for (episode_index, additions_by_camera) in pending_additions {
        let Some(fresh_row) = fresh_rows.get_mut(episode_index) else {
            return Err(IndexError::ArtifactBackfill {
                detail: format!(
                    "cannot record previews for episode {episode_index}: it is absent \
                     from the index metadata"
                ),
            });
        };
        let renditions_recorded = merge_preview_renditions(fresh_row, additions_by_camera);
        if renditions_recorded > 0 {
            fold.renditions_recorded += renditions_recorded;
            fold.changed_episodes.insert(*episode_index);
            fold.rows_to_write.push(fresh_row.clone());
        }
    }
    Ok(fold)
}

/// Records one batch of episodes' new preview renditions in the metadata
/// table: reload the touched rows STRONGLY CONSISTENTLY, fold the additions
/// in, and land every changed row in ONE Lance commit.
///
/// # Writer concurrency contract (why this needs no per-row CAS)
///
/// The metadata row is written whole (`when_matched_update_all`), so this is
/// safe only while no two live writers hold the same row. Two things make that
/// true, and BOTH are load-bearing:
///
/// 1. Admission excludes overlap. A previews backfill whose episodes intersect
///    a live previews backfill on the same dataset is rejected before it
///    starts — see `BackfillSpec::contends_for_episode_metadata_with`. Fanned
///    out shards therefore partition the dataset rather than racing on it.
/// 2. The reload is strongly consistent
///    ([`pareto_index_core::connect_lance_read_modify_write`]). A read served
///    from lance's stale-read cache would fold this batch into a row that
///    predates another writer's commit and write that back, dropping work that
///    was already durable.
///
/// A read-back verification pass is deliberately NOT the mechanism here: it
/// cannot be. A stale whole-row write destroys entries its writer never read,
/// so the clobber is invisible to the clobberer, and the victim — having
/// already seen its own entries land — has no reason to look again. Only
/// preventing the concurrent writer works, which is why rule 1 is enforced at
/// admission rather than repaired afterwards.
///
/// Per-row CAS stays deleted: it committed once per episode, which is exactly
/// what starved Lance's manifest commit loop at fleet concurrency.
async fn flush_pending_preview_records(
    metadata_connection: &lancedb::Connection,
    storage: &Storage,
    pending_additions: &mut BTreeMap<u32, BTreeMap<String, Vec<PreviewRendition>>>,
    pending_created_episodes: &mut BTreeSet<u32>,
    report: &mut PreviewBackfillReport,
) -> Result<(), IndexError> {
    let mut updated_episodes = std::mem::take(pending_created_episodes);
    if !pending_additions.is_empty() {
        let episode_indices: Vec<u32> = pending_additions.keys().copied().collect();
        let mut fresh_rows = pareto_index_core::load_episode_metadata_table_episodes(
            metadata_connection,
            &episode_indices,
        )
        .await?
        .ok_or_else(|| IndexError::ArtifactBackfill {
            detail: format!(
                "cannot record previews: the index has no {} table",
                pareto_index_core::EPISODE_METADATA_TABLE
            ),
        })?;
        let fold = fold_pending_records_into_fresh_rows(&mut fresh_rows, pending_additions)?;
        report.renditions_recorded += fold.renditions_recorded;
        updated_episodes.extend(fold.changed_episodes);

        if fold.rows_to_write.is_empty() {
            // Nothing to add: this batch re-derived only records that already
            // exist. Keep the serve revision marker current anyway — a prior
            // crash may have committed rows without publishing it.
            pareto_index_core::synchronize_episode_metadata_revision(metadata_connection, storage)
                .await?;
        } else {
            pareto_index_core::merge_episode_metadata_table_rows(
                metadata_connection,
                storage,
                &fold.rows_to_write,
            )
            .await?;
        }
        pending_additions.clear();
    }
    report.episodes_updated += updated_episodes.len() as u64;
    Ok(())
}

/// Folds one camera-keyed batch of additions into an episode row, returning how
/// many entries changed.
///
/// A rendition's identity is `(height, codec)`, so this is purely ADDITIVE: an
/// h264 twin of an AV1 rung is a new entry beside it, never a replacement.
/// Nothing a previous run recorded is ever unlinked, so no stored object is
/// orphaned and no client's chosen rendition disappears from under it.
///
/// The one non-additive case is learning the codec of a rendition already
/// recorded at that path: an entry whose codec is still
/// [`PreviewCodec::Unknown`] is upgraded in place when a producer now knows it.
/// That resolves legacy rows without duplicating them, and it converges — a
/// known codec is never downgraded back to unknown.
fn merge_preview_renditions(
    episode_metadata: &mut crate::EpisodeMeta,
    additions_by_camera: &BTreeMap<String, Vec<PreviewRendition>>,
) -> u64 {
    let mut renditions_recorded = 0_u64;
    for (camera, additions) in additions_by_camera {
        let existing_renditions = episode_metadata
            .preview_renditions
            .entry(camera.clone())
            .or_default();
        for addition in additions {
            if let Some(recorded_rendition) = existing_renditions
                .iter_mut()
                .find(|rendition| rendition.rel_path == addition.rel_path)
            {
                // Same object: at most its codec is newly known.
                if recorded_rendition.codec.is_unknown() && !addition.codec.is_unknown() {
                    recorded_rendition.codec = addition.codec;
                    renditions_recorded += 1;
                }
            } else if existing_renditions.iter().any(|rendition| {
                rendition.height == addition.height && rendition.codec == addition.codec
            }) {
                // Same rung in the same codec at a different path: keep what is
                // recorded. Two objects cannot both be "the" (height, codec)
                // rendition, and the recorded one is the one clients hold URLs
                // for.
            } else {
                existing_renditions.push(addition.clone());
                renditions_recorded += 1;
            }
        }
        // Ascending by height, then by the codec's declared order, so a rung
        // offering two codecs reads the same on every load.
        existing_renditions.sort_by(|left, right| {
            left.height
                .cmp(&right.height)
                .then_with(|| left.codec.cmp(&right.codec))
        });
    }
    renditions_recorded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EpisodeMeta;

    #[test]
    fn settings_resolve_only_downscaled_rungs() {
        let settings = PreviewBackfillSettings::new(vec![1080, 480, 720, 720], 20).unwrap();
        assert_eq!(settings.preview_heights(), [480, 720, 1080]);
        assert_eq!(settings.downscaled_rungs_for_source(1080), vec![480, 720]);
        assert_eq!(settings.downscaled_rungs_for_source(600), vec![480]);
        assert!(settings.downscaled_rungs_for_source(480).is_empty());
    }

    #[test]
    fn metadata_merge_is_idempotent_and_keeps_each_camera_ascending() {
        let mut episode_metadata = EpisodeMeta {
            episode_index: 7,
            tasks: Vec::new(),
            length_frames: 30,
            cameras: vec!["cam".to_owned()],
            depth_cameras: Vec::new(),
            preview_renditions: BTreeMap::from([(
                "cam".to_owned(),
                vec![PreviewRendition {
                    height: 1080,
                    codec: PreviewCodec::Av1,
                    rel_path: "previews/native.mp4".to_owned(),
                }],
            )]),
            representative_preview_frames: Vec::new(),
        };
        let additions = BTreeMap::from([(
            "cam".to_owned(),
            vec![
                PreviewRendition {
                    height: 720,
                    codec: PreviewCodec::H264,
                    rel_path: "previews/720.mp4".to_owned(),
                },
                PreviewRendition {
                    height: 480,
                    codec: PreviewCodec::H264,
                    rel_path: "previews/480.mp4".to_owned(),
                },
                PreviewRendition {
                    height: 1080,
                    codec: PreviewCodec::Av1,
                    rel_path: "previews/native.mp4".to_owned(),
                },
            ],
        )]);

        assert_eq!(
            merge_preview_renditions(&mut episode_metadata, &additions),
            2
        );
        assert_eq!(
            episode_metadata
                .renditions_for("cam")
                .iter()
                .map(|rendition| rendition.height)
                .collect::<Vec<_>>(),
            vec![480, 720, 1080]
        );
        assert_eq!(
            merge_preview_renditions(&mut episode_metadata, &additions),
            0
        );
    }

    /// The h264 twin JOINS the AV1 rung at the same height; it never replaces
    /// it. Replacing would orphan a stored object, break any client holding its
    /// URL, and force every AV1-capable browser onto the larger file.
    #[test]
    fn a_compact_twin_joins_the_av1_rung_at_the_same_height_instead_of_replacing_it() {
        let camera = "observation.images.base";
        let mut episode_metadata = EpisodeMeta {
            episode_index: 7,
            tasks: Vec::new(),
            length_frames: 30,
            cameras: vec![camera.to_owned()],
            depth_cameras: Vec::new(),
            preview_renditions: BTreeMap::from([(
                camera.to_owned(),
                vec![PreviewRendition {
                    height: 480,
                    codec: PreviewCodec::Av1,
                    rel_path: paths::preview_rel_path(7, camera, 480),
                }],
            )]),
            representative_preview_frames: Vec::new(),
        };
        let compact_twin = BTreeMap::from([(
            camera.to_owned(),
            vec![PreviewRendition {
                height: 480,
                codec: PreviewCodec::H264,
                rel_path: paths::h264_preview_rel_path(7, camera, 480),
            }],
        )]);

        assert_eq!(
            merge_preview_renditions(&mut episode_metadata, &compact_twin),
            1
        );
        assert_eq!(
            episode_metadata.renditions_for(camera),
            &[
                PreviewRendition {
                    height: 480,
                    codec: PreviewCodec::Av1,
                    rel_path: paths::preview_rel_path(7, camera, 480),
                },
                PreviewRendition {
                    height: 480,
                    codec: PreviewCodec::H264,
                    rel_path: paths::h264_preview_rel_path(7, camera, 480),
                },
            ],
            "both codecs of the rung must remain offered"
        );
        assert_eq!(
            merge_preview_renditions(&mut episode_metadata, &compact_twin),
            0,
            "re-merging the twin must be a no-op"
        );
    }

    /// Legacy rows carry no codec. A producer that now knows one upgrades the
    /// recorded entry in place rather than recording a duplicate of the same
    /// object, and the upgrade converges.
    #[test]
    fn merging_resolves_an_unknown_codec_in_place_without_duplicating_the_rendition() {
        let camera = "observation.images.base";
        let mut episode_metadata = EpisodeMeta {
            episode_index: 7,
            tasks: Vec::new(),
            length_frames: 30,
            cameras: vec![camera.to_owned()],
            depth_cameras: Vec::new(),
            preview_renditions: BTreeMap::from([(
                camera.to_owned(),
                vec![PreviewRendition {
                    height: 480,
                    codec: PreviewCodec::Unknown,
                    rel_path: paths::preview_rel_path(7, camera, 480),
                }],
            )]),
            representative_preview_frames: Vec::new(),
        };
        let probed = BTreeMap::from([(
            camera.to_owned(),
            vec![PreviewRendition {
                height: 480,
                codec: PreviewCodec::Av1,
                rel_path: paths::preview_rel_path(7, camera, 480),
            }],
        )]);

        assert_eq!(merge_preview_renditions(&mut episode_metadata, &probed), 1);
        assert_eq!(
            episode_metadata.renditions_for(camera),
            &[PreviewRendition {
                height: 480,
                codec: PreviewCodec::Av1,
                rel_path: paths::preview_rel_path(7, camera, 480),
            }]
        );
        assert_eq!(merge_preview_renditions(&mut episode_metadata, &probed), 0);
    }

    fn preview_episode(episode_index: u32) -> EpisodeMeta {
        EpisodeMeta {
            episode_index,
            tasks: vec!["fold towel".to_owned()],
            length_frames: 90,
            cameras: vec![TEST_CAMERA.to_owned()],
            depth_cameras: Vec::new(),
            preview_renditions: BTreeMap::new(),
            representative_preview_frames: Vec::new(),
        }
    }

    const TEST_CAMERA: &str = "observation.images.base";

    fn additions_for(
        episode_indices: &[u32],
        height: u32,
        rel_path: &str,
    ) -> BTreeMap<u32, BTreeMap<String, Vec<PreviewRendition>>> {
        episode_indices
            .iter()
            .map(|episode_index| {
                (
                    *episode_index,
                    BTreeMap::from([(
                        TEST_CAMERA.to_owned(),
                        vec![PreviewRendition {
                            height,
                            codec: PreviewCodec::H264,
                            rel_path: rel_path.to_owned(),
                        }],
                    )]),
                )
            })
            .collect()
    }

    fn empty_report() -> PreviewBackfillReport {
        PreviewBackfillReport {
            episodes: 0,
            episodes_updated: 0,
            renditions_created: 0,
            renditions_recorded: 0,
        }
    }

    #[test]
    fn a_fold_that_changes_nothing_is_the_proof_that_a_batch_is_already_durable() {
        let mut fresh_rows = BTreeMap::from([(4, preview_episode(4))]);
        let pending = additions_for(&[4], 480, "previews/ep00004-base-480p.mp4");

        let first = fold_pending_records_into_fresh_rows(&mut fresh_rows, &pending).expect("fold");
        assert_eq!(first.renditions_recorded, 1);
        assert_eq!(first.changed_episodes, BTreeSet::from([4]));
        assert_eq!(first.rows_to_write.len(), 1);

        // Re-folding into the rows the first pass produced reports nothing left
        // to write. That emptiness is exactly the signal the flush loop treats
        // as "these additions are recorded" — so it must never be produced by a
        // row that is still missing them.
        let verifying = fold_pending_records_into_fresh_rows(&mut fresh_rows, &pending)
            .expect("verifying fold");
        assert_eq!(verifying.renditions_recorded, 0);
        assert!(verifying.rows_to_write.is_empty());
    }

    #[test]
    fn a_fold_for_an_episode_without_a_metadata_row_is_an_error() {
        let mut fresh_rows = BTreeMap::from([(4, preview_episode(4))]);
        let pending = additions_for(&[4, 5], 480, "previews/480p.mp4");

        assert!(matches!(
            fold_pending_records_into_fresh_rows(&mut fresh_rows, &pending),
            Err(IndexError::ArtifactBackfill { .. })
        ));
    }

    async fn metadata_table_with_episodes(
        root: &std::path::Path,
        episode_indices: &[u32],
    ) -> (Storage, lancedb::Connection) {
        let parsed_root = pareto_storage::parse_storage_root(root.to_str().expect("utf-8 tempdir"))
            .expect("parse local storage root");
        let storage = Storage::open(&parsed_root, &pareto_storage::GcsAuth::Default)
            .expect("open local storage");
        let connection = crate::opened::connect_lance_read_modify_write(&storage)
            .await
            .expect("connect lance");
        let metadata = pareto_index_core::IndexEpisodeMeta {
            fps: 30.0,
            episodes: episode_indices
                .iter()
                .copied()
                .map(preview_episode)
                .collect(),
        };
        connection
            .create_table(
                pareto_index_core::EPISODE_METADATA_TABLE,
                vec![
                    pareto_index_core::episode_metadata_record_batch(&metadata)
                        .expect("metadata record batch"),
                ],
            )
            .execute()
            .await
            .expect("create metadata table");
        (storage, connection)
    }

    async fn recorded_heights(connection: &lancedb::Connection, episode_index: u32) -> Vec<u32> {
        pareto_index_core::load_episode_metadata_table_episodes(connection, &[episode_index])
            .await
            .expect("load metadata rows")
            .expect("current-format table")
            .get(&episode_index)
            .expect("episode row")
            .renditions_for(TEST_CAMERA)
            .iter()
            .map(|rendition| rendition.height)
            .collect()
    }

    /// A batch must land as ONE Lance commit however many episodes it carries:
    /// per-episode commits are what starved Lance's manifest commit loop at
    /// fleet concurrency.
    #[tokio::test]
    async fn a_batch_of_episodes_lands_as_exactly_one_lance_commit() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let (storage, connection) = metadata_table_with_episodes(temp_dir.path(), &[1, 2]).await;
        let table = connection
            .open_table(pareto_index_core::EPISODE_METADATA_TABLE)
            .execute()
            .await
            .expect("open metadata table");
        let version_before_flush = table.version().await.expect("table version");

        let mut pending = additions_for(&[1, 2], 480, "previews/480p.mp4");
        let mut created_episodes = BTreeSet::new();
        let mut report = empty_report();
        flush_pending_preview_records(
            &connection,
            &storage,
            &mut pending,
            &mut created_episodes,
            &mut report,
        )
        .await
        .expect("flush pending preview records");

        table.checkout_latest().await.expect("refresh table handle");
        assert_eq!(
            table.version().await.expect("table version"),
            version_before_flush + 1,
            "an uncontended batch must land as exactly one Lance commit"
        );
        assert_eq!(report.renditions_recorded, 2);
        assert_eq!(report.episodes_updated, 2);
        assert!(pending.is_empty());
        assert_eq!(recorded_heights(&connection, 1).await, vec![480]);
        assert_eq!(recorded_heights(&connection, 2).await, vec![480]);
    }

    /// Re-flushing a batch a peer already recorded must add nothing and must
    /// not inflate the report.
    #[tokio::test]
    async fn a_batch_another_writer_already_recorded_is_a_no_op() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let (storage, connection) = metadata_table_with_episodes(temp_dir.path(), &[1]).await;

        for expected_recorded in [1, 0] {
            let mut pending = additions_for(&[1], 480, "previews/480p.mp4");
            let mut created_episodes = BTreeSet::new();
            let mut report = empty_report();
            flush_pending_preview_records(
                &connection,
                &storage,
                &mut pending,
                &mut created_episodes,
                &mut report,
            )
            .await
            .expect("flush pending preview records");
            assert_eq!(report.renditions_recorded, expected_recorded);
        }
        assert_eq!(recorded_heights(&connection, 1).await, vec![480]);
    }

    /// A writer must fold into what is CURRENTLY committed, not into a cached
    /// snapshot. Reading the row through lance's stale-read window and writing
    /// it back whole is what silently drops a peer's already-durable entries —
    /// the failure admission exclusion cannot catch, because it happens inside
    /// a single writer.
    #[tokio::test]
    async fn a_flush_folds_into_renditions_a_peer_committed_after_this_writer_started() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let (storage, connection) = metadata_table_with_episodes(temp_dir.path(), &[1]).await;

        // A peer records the 720 rung and commits.
        let mut peer_pending = additions_for(&[1], 720, "previews/720p.mp4");
        flush_pending_preview_records(
            &connection,
            &storage,
            &mut peer_pending,
            &mut BTreeSet::new(),
            &mut empty_report(),
        )
        .await
        .expect("peer flush");

        // This writer now records the 480 rung through the same connection. A
        // stale read here would write back a row without the peer's 720.
        let mut pending = additions_for(&[1], 480, "previews/480p.mp4");
        flush_pending_preview_records(
            &connection,
            &storage,
            &mut pending,
            &mut BTreeSet::new(),
            &mut empty_report(),
        )
        .await
        .expect("flush");

        assert_eq!(
            recorded_heights(&connection, 1).await,
            vec![480, 720],
            "a committed peer rendition must survive this writer's whole-row merge"
        );
    }

    fn stream_copied_native(episode_index: u32, camera: &str, height: u32) -> PreviewRendition {
        PreviewRendition {
            height,
            codec: PreviewCodec::Av1,
            rel_path: paths::preview_rel_path(episode_index, camera, height),
        }
    }

    #[test]
    fn a_lone_stream_copied_native_needs_recompaction_only_below_the_smallest_configured_rung() {
        let settings = PreviewBackfillSettings::new(vec![480, 720, 1080], 20).unwrap();
        let camera = "observation.images.base";

        // The live gap: a single native stream copy at (or below) the smallest
        // configured rung gains no downscale, so it needs the compact twin.
        for native_height in [480, 360] {
            let ladder = vec![stream_copied_native(3, camera, native_height)];
            assert_eq!(
                native_rendition_needing_compact_rung(&ladder, &settings),
                Some(&ladder[0]),
                "{native_height}p"
            );
        }

        // A recorded rung below native is already a playable h264 re-encode.
        let ladder_with_downscale = vec![
            PreviewRendition {
                height: 480,
                codec: PreviewCodec::H264,
                rel_path: paths::preview_rel_path(3, camera, 480),
            },
            stream_copied_native(3, camera, 720),
        ];
        assert_eq!(
            native_rendition_needing_compact_rung(&ladder_with_downscale, &settings),
            None
        );

        // A taller lone native gains configured downscales in this same run.
        let tall_lone_native = vec![stream_copied_native(3, camera, 720)];
        assert_eq!(
            native_rendition_needing_compact_rung(&tall_lone_native, &settings),
            None
        );

        // An h264 rendition ALREADY RECORDED at the rung is the completion
        // marker — the recorded fact, not a filename suffix. The AV1 rung it
        // was derived from stays in the ladder and must not re-trigger.
        let already_recompacted = vec![
            stream_copied_native(3, camera, 480),
            PreviewRendition {
                height: 480,
                codec: PreviewCodec::H264,
                rel_path: paths::h264_preview_rel_path(3, camera, 480),
            },
        ];
        assert_eq!(
            native_rendition_needing_compact_rung(&already_recompacted, &settings),
            None
        );

        // A rendition of unknown codec cannot prove playability, so a legacy
        // lone native still needs a twin.
        let legacy_lone_native = vec![PreviewRendition {
            height: 480,
            codec: PreviewCodec::Unknown,
            rel_path: paths::preview_rel_path(3, camera, 480),
        }];
        assert_eq!(
            native_rendition_needing_compact_rung(&legacy_lone_native, &settings),
            Some(&legacy_lone_native[0])
        );

        // No recorded rendition reveals no native to compact, and an odd
        // height cannot be h264/yuv420p-encoded.
        assert_eq!(native_rendition_needing_compact_rung(&[], &settings), None);
        let odd_native = vec![PreviewRendition {
            height: 479,
            codec: PreviewCodec::Av1,
            rel_path: paths::preview_rel_path(3, camera, 479),
        }];
        assert_eq!(
            native_rendition_needing_compact_rung(&odd_native, &settings),
            None
        );
    }

    #[test]
    fn recompaction_selects_rgb_cameras_and_never_depth_cameras() {
        let settings = PreviewBackfillSettings::new(vec![480, 720, 1080], 20).unwrap();
        let episode_metadata = EpisodeMeta {
            episode_index: 3,
            tasks: Vec::new(),
            length_frames: 30,
            cameras: vec!["observation.images.base".to_owned()],
            depth_cameras: vec!["observation.depth.base".to_owned()],
            preview_renditions: BTreeMap::from([
                (
                    "observation.images.base".to_owned(),
                    vec![stream_copied_native(3, "observation.images.base", 480)],
                ),
                // Shaped exactly like a compaction candidate, but a depth
                // camera's lone native rung is already an h264 re-encode.
                (
                    "observation.depth.base".to_owned(),
                    vec![stream_copied_native(3, "observation.depth.base", 480)],
                ),
            ]),
            representative_preview_frames: Vec::new(),
        };

        let selected_cameras: Vec<&str> =
            rgb_cameras_needing_native_recompaction(&episode_metadata, &settings)
                .into_iter()
                .map(|(camera, _)| camera)
                .collect();
        assert_eq!(selected_cameras, vec!["observation.images.base"]);
    }
}

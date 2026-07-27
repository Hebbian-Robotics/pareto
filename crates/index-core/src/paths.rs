//! Naming scheme for frame ids and derived asset paths. Centralized so the
//! build pipeline and [`crate::OpenedIndex`] can never disagree.

pub const ASSETS_DIR_NAME: &str = "assets";
pub const THUMBS_DIR_NAME: &str = "thumbs";
pub const PREVIEWS_DIR_NAME: &str = "previews";
/// Directory (relative to the assets directory) holding one precomputed Rerun
/// recording sidecar per episode (`rrd/ep{episode_index:05}.rrd`), written by
/// the deferred Rerun backfill.
pub const RRD_DIR_NAME: &str = "rrd";
pub const LANCE_TABLE_DIR_NAME: &str = "frames.lance";
pub const EPISODES_LANCE_TABLE_DIR_NAME: &str = "episodes.lance";
/// Small durable checkpoint used to resume an interrupted build without
/// scanning the growing frames table.
pub const BUILD_CHECKPOINT_FILE_NAME: &str = "build_checkpoint.json";
/// Directory (relative to the index root) holding one downsampled state/action
/// series object per episode (`series/ep{episode_index:05}.json`).
pub const SERIES_DIR_NAME: &str = "series";
/// Storage key (relative to the index root) of the precomputed dataset
/// consistency report sidecar. Written after ingestion so the serve path reads a
/// small JSON instead of rescanning every parquet plus the pooled table.
pub const CONSISTENCY_FILE_NAME: &str = "consistency.json";
/// Storage key (relative to the index root) of the episode-ordering curation
/// sidecar. Holds the representativeness ranking the serve path reads for the
/// "most representative first" homescreen ordering (see [`crate::ordering`]).
pub const EPISODE_ORDERING_FILE_NAME: &str = "curation/ordering.json";

/// Replaces every non-alphanumeric character with `-` so camera keys are safe
/// inside file names (`observation.images.up` -> `observation-images-up`).
pub fn sanitize_camera_key(camera: &str) -> String {
    camera
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character
            } else {
                '-'
            }
        })
        .collect()
}

/// Unique frame id: `ep{episode_index:05}-{camera_sanitized}-{sample_ordinal:05}`.
pub fn frame_id(episode_index: u32, camera: &str, sample_ordinal: u32) -> String {
    let camera_sanitized = sanitize_camera_key(camera);
    format!("ep{episode_index:05}-{camera_sanitized}-{sample_ordinal:05}")
}

/// Thumbnail path relative to the assets directory.
pub fn thumb_rel_path(frame_id: &str) -> String {
    format!("{THUMBS_DIR_NAME}/{frame_id}.jpg")
}

/// Preview clip file name for one (episode, camera) rendition, carrying the
/// rung height as a suffix, e.g. `ep00003-observation-images-side-720p.mp4`.
pub fn preview_file_name(episode_index: u32, camera: &str, height: u32) -> String {
    let camera_sanitized = sanitize_camera_key(camera);
    format!("ep{episode_index:05}-{camera_sanitized}-{height}p.mp4")
}

/// Preview clip path relative to the assets directory, for one rendition.
pub fn preview_rel_path(episode_index: u32, camera: &str, height: u32) -> String {
    let preview_file_name = preview_file_name(episode_index, camera, height);
    format!("{PREVIEWS_DIR_NAME}/{preview_file_name}")
}

/// Codec-suffixed file-name ending of a compact h264 re-encode stored BESIDE
/// (never over) the stream-copied rendition of the same height. A distinct
/// object key is mandatory, not cosmetic: preview assets are served immutable
/// (`max-age` one year) under an `asset_version` pinned to the published
/// build's creation time, which a backfill cannot bump — rewriting the
/// stream-copy key would leave browsers replaying the cached original-codec
/// bytes for up to a year.
const H264_PREVIEW_NAME_SUFFIX: &str = "-h264.mp4";

/// File name of the compact h264 re-encode of one (episode, camera, height)
/// rendition, e.g. `ep00003-observation-images-side-480p-h264.mp4`.
pub fn h264_preview_file_name(episode_index: u32, camera: &str, height: u32) -> String {
    let camera_sanitized = sanitize_camera_key(camera);
    format!("ep{episode_index:05}-{camera_sanitized}-{height}p{H264_PREVIEW_NAME_SUFFIX}")
}

/// Compact h264 preview clip path relative to the assets directory.
pub fn h264_preview_rel_path(episode_index: u32, camera: &str, height: u32) -> String {
    let h264_preview_file_name = h264_preview_file_name(episode_index, camera, height);
    format!("{PREVIEWS_DIR_NAME}/{h264_preview_file_name}")
}

/// Whether a recorded rendition `rel_path` names a compact h264 re-encode.
/// The codec suffix doubles as the durable completion marker of native-rung
/// recompaction: a native entry already pointing at an h264 object needs no
/// further work.
pub fn is_h264_preview_rel_path(rel_path: &str) -> bool {
    rel_path.ends_with(H264_PREVIEW_NAME_SUFFIX)
}

/// Storage key of a thumbnail, relative to the index root:
/// `assets/thumbs/{frame_id}.jpg`. Derived from [`thumb_rel_path`] so the build
/// pipeline and the asset layout stay a single source of truth.
pub fn thumb_storage_key(frame_id: &str) -> String {
    format!("{ASSETS_DIR_NAME}/{}", thumb_rel_path(frame_id))
}

/// Storage key of one preview rendition, relative to the index root:
/// `assets/previews/ep{episode_index:05}-{camera_sanitized}-{height}p.mp4`.
pub fn preview_storage_key(episode_index: u32, camera: &str, height: u32) -> String {
    format!(
        "{ASSETS_DIR_NAME}/{}",
        preview_rel_path(episode_index, camera, height)
    )
}

/// Storage key of one compact h264 preview rendition, relative to the index
/// root: `assets/previews/ep{episode_index:05}-{camera_sanitized}-{height}p-h264.mp4`.
pub fn h264_preview_storage_key(episode_index: u32, camera: &str, height: u32) -> String {
    format!(
        "{ASSETS_DIR_NAME}/{}",
        h264_preview_rel_path(episode_index, camera, height)
    )
}

/// Storage key of one episode's downsampled state/action series, relative to
/// the index root: `series/ep{episode_index:05}.json`.
pub fn series_storage_key(episode_index: u32) -> String {
    format!("{SERIES_DIR_NAME}/ep{episode_index:05}.json")
}

/// Storage key of one episode's precomputed Rerun recording sidecar, relative
/// to the index root: `assets/rrd/ep{episode_index:05}.rrd`. Living under
/// `assets/` keeps it inside the pareto-owned prefix an overwrite rebuild
/// already cleans.
pub fn rrd_storage_key(episode_index: u32) -> String {
    format!("{ASSETS_DIR_NAME}/{RRD_DIR_NAME}/ep{episode_index:05}.rrd")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_camera_key_replaces_every_non_alphanumeric_character() {
        assert_eq!(
            sanitize_camera_key("observation.images.up"),
            "observation-images-up"
        );
        assert_eq!(sanitize_camera_key("cam_0/left view"), "cam-0-left-view");
        assert_eq!(sanitize_camera_key("plain123"), "plain123");
        assert_eq!(sanitize_camera_key(""), "");
    }

    #[test]
    fn frame_id_zero_pads_episode_and_ordinal_to_five_digits() {
        assert_eq!(
            frame_id(7, "observation.images.up", 42),
            "ep00007-observation-images-up-00042"
        );
        assert_eq!(frame_id(12345, "cam", 0), "ep12345-cam-00000");
    }

    #[test]
    fn thumb_rel_path_points_into_the_thumbs_directory() {
        assert_eq!(
            thumb_rel_path("ep00007-observation-images-up-00042"),
            "thumbs/ep00007-observation-images-up-00042.jpg"
        );
    }

    #[test]
    fn preview_rel_path_points_into_the_previews_directory_with_a_rung_suffix() {
        assert_eq!(
            preview_rel_path(3, "observation.images.side", 720),
            "previews/ep00003-observation-images-side-720p.mp4"
        );
        assert_eq!(
            preview_rel_path(3, "observation.images.side", 360),
            "previews/ep00003-observation-images-side-360p.mp4"
        );
    }

    #[test]
    fn h264_preview_names_add_a_codec_suffix_that_doubles_as_the_recompaction_marker() {
        assert_eq!(
            h264_preview_file_name(3, "observation.images.side", 480),
            "ep00003-observation-images-side-480p-h264.mp4"
        );
        assert_eq!(
            h264_preview_rel_path(3, "observation.images.side", 480),
            "previews/ep00003-observation-images-side-480p-h264.mp4"
        );
        assert_eq!(
            h264_preview_storage_key(3, "observation.images.side", 480),
            "assets/previews/ep00003-observation-images-side-480p-h264.mp4"
        );
        assert!(is_h264_preview_rel_path(&h264_preview_rel_path(
            3,
            "observation.images.side",
            480
        )));
        assert!(!is_h264_preview_rel_path(&preview_rel_path(
            3,
            "observation.images.side",
            480
        )));
        // A camera key merely containing "h264" is not a compact re-encode.
        assert!(!is_h264_preview_rel_path(&preview_rel_path(
            3, "cam.h264", 480
        )));
    }

    #[test]
    fn series_storage_key_zero_pads_the_episode_index() {
        assert_eq!(series_storage_key(0), "series/ep00000.json");
        assert_eq!(series_storage_key(42), "series/ep00042.json");
        assert_eq!(series_storage_key(12345), "series/ep12345.json");
    }

    #[test]
    fn rrd_storage_key_lives_under_assets_and_zero_pads_the_episode_index() {
        assert_eq!(rrd_storage_key(0), "assets/rrd/ep00000.rrd");
        assert_eq!(rrd_storage_key(12345), "assets/rrd/ep12345.rrd");
    }

    #[test]
    fn storage_keys_prepend_the_assets_prefix_to_the_rel_paths() {
        assert_eq!(
            thumb_storage_key("ep00007-observation-images-up-00042"),
            "assets/thumbs/ep00007-observation-images-up-00042.jpg"
        );
        assert_eq!(
            preview_storage_key(3, "observation.images.side", 720),
            "assets/previews/ep00003-observation-images-side-720p.mp4"
        );
    }
}

use std::fmt::Write as _;
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use pareto_lerobot::{
    CameraVideoWriteResult, Dataset, SourceSegment, TimestampRange, VideoSegmentWriter,
    WrittenVideo, export_subset, export_subset_preserving_packed_videos,
};

const RGB_CAMERA: &str = "observation.rgb.top";
/// Neutral name that misses every classification heuristic except the `names`
/// axis list.
const CHANNEL_FIRST_RGB_CAMERA: &str = "cam_high";
const WRIST_RGB_CAMERA: &str = "observation.rgb.wrist";
const DEPTH_CAMERA: &str = "observation.depth.top";
const RGB_VIDEO_BYTES: &[u8] = b"packed source video bytes remain unchanged";
const DEPTH_VIDEO_BYTES: &[u8] = b"packed depth video bytes remain unchanged";

/// Stands in for real media tooling in re-encoding exports: writes placeholder
/// bytes and reports one contiguous one-second range per input segment.
struct FakeReencodingVideoWriter;

impl VideoSegmentWriter for FakeReencodingVideoWriter {
    fn write_camera_video(
        &self,
        _camera: &str,
        segments: &[SourceSegment],
        dest_mp4: &Path,
    ) -> Result<CameraVideoWriteResult, Box<dyn std::error::Error + Send + Sync>> {
        fs::write(dest_mp4, b"fake re-encoded video bytes")?;
        let segment_ranges = segments
            .iter()
            .scan(0.0_f64, |next_start_timestamp, _| {
                let from_timestamp = *next_start_timestamp;
                *next_start_timestamp += 1.0;
                Some(TimestampRange {
                    from_timestamp,
                    to_timestamp: *next_start_timestamp,
                })
            })
            .collect();
        Ok(CameraVideoWriteResult {
            segment_ranges,
            written_video: WrittenVideo {
                codec: "h264".to_owned(),
                width: 8,
                height: 8,
            },
        })
    }
}

fn int64_column(name: impl Into<String>, values: Vec<i64>) -> (String, ArrayRef) {
    (name.into(), Arc::new(Int64Array::from(values)) as ArrayRef)
}

fn float64_column(name: impl Into<String>, values: Vec<f64>) -> (String, ArrayRef) {
    (
        name.into(),
        Arc::new(Float64Array::from(values)) as ArrayRef,
    )
}

fn string_column(name: impl Into<String>, values: Vec<&str>) -> (String, ArrayRef) {
    (name.into(), Arc::new(StringArray::from(values)) as ArrayRef)
}

fn write_parquet(path: &Path, columns: Vec<(String, ArrayRef)>) {
    let batch = RecordBatch::try_from_iter(columns).expect("valid synthetic batch");
    fs::create_dir_all(path.parent().expect("parquet path has a parent")).unwrap();
    let mut writer =
        ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn build_packed_video_dataset(root: &Path) {
    build_packed_video_dataset_with_rgb_cameras(root, &[RGB_CAMERA]);
}

fn build_packed_video_dataset_with_rgb_cameras(root: &Path, rgb_cameras: &[&str]) {
    fs::create_dir_all(root.join("meta")).unwrap();
    let rgb_feature_declarations: String =
        rgb_cameras
            .iter()
            .fold(String::new(), |mut declarations, rgb_camera| {
                write!(
                    declarations,
                    r#""{rgb_camera}": {{
                        "dtype": "video",
                        "shape": [8, 8, 3],
                        "info": {{ "is_depth_map": false, "video.codec": "av1" }}
                    }},
                    "#
                )
                .expect("writing to a String cannot fail");
                declarations
            });
    fs::write(
        root.join("meta/info.json"),
        format!(
            r#"{{
                "codebase_version": "v3.0",
                "robot_type": null,
                "total_episodes": 2,
                "total_frames": 4,
                "total_tasks": 2,
                "fps": 30,
                "splits": {{ "train": "0:2" }},
                "data_path": "data/chunk-{{chunk_index:03d}}/file-{{file_index:03d}}.parquet",
                "video_path": "videos/{{video_key}}/chunk-{{chunk_index:03d}}/file-{{file_index:03d}}.mp4",
                "features": {{
                    {rgb_feature_declarations}"{DEPTH_CAMERA}": {{
                        "dtype": "video",
                        "shape": [8, 8, 1],
                        "info": {{ "is_depth_map": true, "video.codec": "ffv1" }}
                    }}
                }}
            }}"#
        ),
    )
    .unwrap();
    fs::write(root.join("meta/stats.json"), r#"{"source_only": true}"#).unwrap();

    let mut tasks_builder = ListBuilder::new(StringBuilder::new());
    tasks_builder.values().append_value("first task");
    tasks_builder.append(true);
    tasks_builder.values().append_value("second task");
    tasks_builder.append(true);
    let mut episode_columns = vec![
        int64_column("episode_index", vec![0, 1]),
        (
            "tasks".to_owned(),
            Arc::new(tasks_builder.finish()) as ArrayRef,
        ),
        int64_column("length", vec![2, 2]),
        int64_column("dataset_from_index", vec![0, 2]),
        int64_column("dataset_to_index", vec![2, 4]),
        int64_column("data/chunk_index", vec![0, 0]),
        int64_column("data/file_index", vec![3, 3]),
    ];
    for camera in rgb_cameras.iter().copied().chain([DEPTH_CAMERA]) {
        episode_columns.extend([
            int64_column(format!("videos/{camera}/chunk_index"), vec![2, 2]),
            int64_column(format!("videos/{camera}/file_index"), vec![7, 7]),
            float64_column(format!("videos/{camera}/from_timestamp"), vec![0.0, 1.0]),
            float64_column(format!("videos/{camera}/to_timestamp"), vec![1.0, 2.0]),
        ]);
    }
    write_parquet(
        &root.join("meta/episodes/chunk-000/file-000.parquet"),
        episode_columns,
    );
    write_parquet(
        &root.join("meta/tasks.parquet"),
        vec![
            int64_column("task_index", vec![0, 1]),
            string_column("task", vec!["first task", "second task"]),
        ],
    );
    write_parquet(
        &root.join("data/chunk-000/file-003.parquet"),
        vec![
            int64_column("episode_index", vec![0, 0, 1, 1]),
            int64_column("frame_index", vec![0, 1, 0, 1]),
            int64_column("index", vec![0, 1, 2, 3]),
            int64_column("task_index", vec![0, 0, 1, 1]),
            int64_column("value", vec![10, 11, 20, 21]),
        ],
    );

    for (camera, video_bytes) in rgb_cameras
        .iter()
        .copied()
        .zip(std::iter::repeat(RGB_VIDEO_BYTES))
        .chain([(DEPTH_CAMERA, DEPTH_VIDEO_BYTES)])
    {
        let video_path = root.join(format!("videos/{camera}/chunk-002/file-007.mp4"));
        fs::create_dir_all(video_path.parent().unwrap()).unwrap();
        fs::write(video_path, video_bytes).unwrap();
    }
}

/// Rewrites one camera declaration into the channel-first form only the
/// `names` axis list can classify as RGB: shape `[3, h, w]`, no explicit
/// depth marker, and (paired with a neutral camera name) no name heuristic.
fn rewrite_camera_declaration_to_channel_first(root: &Path, camera: &str) {
    let info_path = root.join("meta/info.json");
    let mut info_document: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&info_path).unwrap()).unwrap();
    info_document["features"][camera] = serde_json::json!({
        "dtype": "video",
        "shape": [3, 8, 8],
        "names": ["channels", "height", "width"],
        "info": { "video.codec": "av1" }
    });
    fs::write(
        &info_path,
        serde_json::to_string_pretty(&info_document).unwrap(),
    )
    .unwrap();
}

/// Upgrades the built fixture into a canonical (Pareto-extended) source: the
/// info document gains a primary camera plus an episode-annotation sidecar
/// declaration, and the sidecar rows for both episodes are written.
fn write_pareto_canonical_extension(root: &Path, primary_camera: &str) {
    let info_path = root.join("meta/info.json");
    let mut info_document: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&info_path).unwrap()).unwrap();
    info_document.as_object_mut().unwrap().insert(
        "pareto".to_owned(),
        serde_json::json!({
            "schema_version": 1,
            "primary_camera": primary_camera,
            "episode_annotations_path": "meta/pareto/episodes.parquet",
        }),
    );
    fs::write(
        &info_path,
        serde_json::to_string_pretty(&info_document).unwrap(),
    )
    .unwrap();

    write_parquet(
        &root.join("meta/pareto/episodes.parquet"),
        vec![
            int64_column("episode_index", vec![0, 1]),
            int64_column("source_episode_index", vec![5, 9]),
            string_column("task_family", vec!["pick", "place"]),
            string_column(
                "instruction",
                vec!["pick up the red block", "place the block in the bin"],
            ),
        ],
    );
}

#[test]
fn packed_export_is_reindexed_lossless_and_excludes_unretained_video_modalities() {
    let workspace = tempfile::tempdir().unwrap();
    let source_root = workspace.path().join("source");
    build_packed_video_dataset(&source_root);
    let source = Dataset::open(&source_root).unwrap();
    let destination_root = workspace.path().join("normalized");

    let export_episodes =
        pareto_lerobot::ExportEpisodes::try_from(vec![1, 0]).expect("non-empty export episodes");
    let inputs_materialized =
        pareto_lerobot::ExportInputsMaterialized::for_local_source(&source).unwrap();
    let report = export_subset_preserving_packed_videos(
        &source,
        &export_episodes,
        &[RGB_CAMERA.to_owned()],
        &destination_root,
        inputs_materialized,
    )
    .unwrap();

    assert_eq!(report.episodes_written, 2);
    assert_eq!(report.frames_written, 4);
    assert_eq!(
        fs::read(destination_root.join(format!("videos/{RGB_CAMERA}/chunk-002/file-007.mp4")))
            .unwrap(),
        RGB_VIDEO_BYTES
    );
    assert!(
        !destination_root
            .join(format!("videos/{DEPTH_CAMERA}/chunk-002/file-007.mp4"))
            .exists()
    );
    assert!(!destination_root.join("meta/stats.json").exists());

    let normalized = Dataset::open(&destination_root).unwrap();
    assert_eq!(normalized.video_keys(), &[RGB_CAMERA.to_owned()]);
    assert_eq!(normalized.episodes()[0].tasks, ["second task".to_owned()]);
    assert_eq!(normalized.episodes()[1].tasks, ["first task".to_owned()]);
    let first_normalized_segment = &normalized.episodes()[0].video_segments[RGB_CAMERA];
    assert_eq!(first_normalized_segment.chunk_index, 2);
    assert_eq!(first_normalized_segment.file_index, 7);
    assert!((first_normalized_segment.from_timestamp - 1.0).abs() < f64::EPSILON);
    assert!((first_normalized_segment.to_timestamp - 2.0).abs() < f64::EPSILON);

    let data_reader = ParquetRecordBatchReaderBuilder::try_new(
        File::open(destination_root.join("data/chunk-000/file-000.parquet")).unwrap(),
    )
    .unwrap()
    .build()
    .unwrap();
    let mut values: Vec<i64> = Vec::new();
    let mut episode_indices: Vec<i64> = Vec::new();
    for batch in data_reader {
        let batch = batch.unwrap();
        values.extend(
            batch
                .column_by_name("value")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .iter()
                .copied(),
        );
        episode_indices.extend(
            batch
                .column_by_name("episode_index")
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .iter()
                .copied(),
        );
    }
    assert_eq!(values, [20, 21, 10, 11]);
    assert_eq!(episode_indices, [0, 0, 1, 1]);
}

#[test]
fn opened_dataset_exposes_depth_segments_but_keeps_embeddable_video_keys_rgb() {
    let workspace = tempfile::tempdir().unwrap();
    let source_root = workspace.path().join("source");
    build_packed_video_dataset(&source_root);
    let source = Dataset::open(&source_root).unwrap();

    assert_eq!(source.video_keys(), &[RGB_CAMERA.to_owned()]);
    assert_eq!(source.depth_video_keys(), vec![DEPTH_CAMERA.to_owned()]);
    assert_eq!(
        source.all_video_keys(),
        vec![RGB_CAMERA.to_owned(), DEPTH_CAMERA.to_owned()]
    );
    for episode in source.episodes() {
        let depth_segment = &episode.video_segments[DEPTH_CAMERA];
        assert_eq!(depth_segment.chunk_index, 2);
        assert_eq!(depth_segment.file_index, 7);
    }
}

#[test]
fn packed_export_retaining_all_views_copies_depth_video_whole() {
    let workspace = tempfile::tempdir().unwrap();
    let source_root = workspace.path().join("source");
    build_packed_video_dataset(&source_root);
    let source = Dataset::open(&source_root).unwrap();
    let destination_root = workspace.path().join("normalized");

    let export_episodes =
        pareto_lerobot::ExportEpisodes::try_from(vec![0, 1]).expect("non-empty export episodes");
    let inputs_materialized =
        pareto_lerobot::ExportInputsMaterialized::for_local_source(&source).unwrap();
    let report = export_subset_preserving_packed_videos(
        &source,
        &export_episodes,
        &[RGB_CAMERA.to_owned(), DEPTH_CAMERA.to_owned()],
        &destination_root,
        inputs_materialized,
    )
    .unwrap();
    assert_eq!(report.episodes_written, 2);

    assert_eq!(
        fs::read(destination_root.join(format!("videos/{DEPTH_CAMERA}/chunk-002/file-007.mp4")))
            .unwrap(),
        DEPTH_VIDEO_BYTES
    );

    // The re-opened export carries depth segments while the embeddable
    // video-key surface stays RGB-only.
    let normalized = Dataset::open(&destination_root).unwrap();
    assert_eq!(normalized.video_keys(), &[RGB_CAMERA.to_owned()]);
    assert_eq!(normalized.depth_video_keys(), vec![DEPTH_CAMERA.to_owned()]);
    let depth_segment = &normalized.episodes()[0].video_segments[DEPTH_CAMERA];
    assert_eq!(depth_segment.chunk_index, 2);
    assert_eq!(depth_segment.file_index, 7);
}

#[test]
fn reencoding_export_drops_depth_declarations_and_reopens_rgb_only() {
    let workspace = tempfile::tempdir().unwrap();
    let source_root = workspace.path().join("source");
    build_packed_video_dataset(&source_root);
    let source = Dataset::open(&source_root).unwrap();
    let destination_root = workspace.path().join("reencoded");

    let export_episodes =
        pareto_lerobot::ExportEpisodes::try_from(vec![0, 1]).expect("non-empty export episodes");
    let inputs_materialized =
        pareto_lerobot::ExportInputsMaterialized::for_local_source(&source).unwrap();
    let report = export_subset(
        &source,
        &export_episodes,
        &destination_root,
        &FakeReencodingVideoWriter,
        inputs_materialized,
    )
    .unwrap();
    assert_eq!(report.episodes_written, 2);

    // A re-encoding export writes only the RGB surface; keeping the depth
    // declaration would dangle and make the export unreadable.
    let exported_info: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(destination_root.join("meta/info.json")).unwrap())
            .unwrap();
    assert!(exported_info["features"].get(DEPTH_CAMERA).is_none());
    assert_eq!(
        exported_info["features"][RGB_CAMERA]["info"]["video.codec"],
        "h264"
    );

    let reencoded = Dataset::open(&destination_root).unwrap();
    assert_eq!(reencoded.video_keys(), &[RGB_CAMERA.to_owned()]);
    assert!(reencoded.depth_video_keys().is_empty());
}

#[test]
fn reencoding_export_of_channel_first_source_reopens_with_channel_last_names() {
    let workspace = tempfile::tempdir().unwrap();
    let source_root = workspace.path().join("source");
    build_packed_video_dataset_with_rgb_cameras(&source_root, &[CHANNEL_FIRST_RGB_CAMERA]);
    rewrite_camera_declaration_to_channel_first(&source_root, CHANNEL_FIRST_RGB_CAMERA);
    // Declaring the channel-first camera as the primary camera makes a stale
    // `names` list fatal on reopen instead of merely dropping the camera.
    write_pareto_canonical_extension(&source_root, CHANNEL_FIRST_RGB_CAMERA);
    let source = Dataset::open(&source_root).unwrap();
    assert_eq!(source.video_keys(), &[CHANNEL_FIRST_RGB_CAMERA.to_owned()]);
    let destination_root = workspace.path().join("reencoded");

    let export_episodes =
        pareto_lerobot::ExportEpisodes::try_from(vec![0, 1]).expect("non-empty export episodes");
    let inputs_materialized =
        pareto_lerobot::ExportInputsMaterialized::for_local_source(&source).unwrap();
    export_subset(
        &source,
        &export_episodes,
        &destination_root,
        &FakeReencodingVideoWriter,
        inputs_materialized,
    )
    .unwrap();

    // The re-encoded video is channel-last, so the declaration's `names` must
    // be rewritten together with `shape`; a stale channel-first list would
    // misclassify the camera on reopen.
    let exported_info: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(destination_root.join("meta/info.json")).unwrap())
            .unwrap();
    let exported_camera_feature = &exported_info["features"][CHANNEL_FIRST_RGB_CAMERA];
    assert_eq!(
        exported_camera_feature["shape"],
        serde_json::json!([8, 8, 3])
    );
    assert_eq!(
        exported_camera_feature["names"],
        serde_json::json!(["height", "width", "channels"])
    );

    let reencoded = Dataset::open(&destination_root).unwrap();
    assert_eq!(
        reencoded.video_keys(),
        &[CHANNEL_FIRST_RGB_CAMERA.to_owned()]
    );
    assert_eq!(
        reencoded.info().primary_camera.as_deref(),
        Some(CHANNEL_FIRST_RGB_CAMERA)
    );
}

#[test]
fn packed_export_of_canonical_source_remaps_the_annotation_sidecar() {
    let workspace = tempfile::tempdir().unwrap();
    let source_root = workspace.path().join("source");
    build_packed_video_dataset(&source_root);
    write_pareto_canonical_extension(&source_root, RGB_CAMERA);
    let source = Dataset::open(&source_root).unwrap();
    let destination_root = workspace.path().join("normalized");

    let export_episodes =
        pareto_lerobot::ExportEpisodes::try_from(vec![1, 0]).expect("non-empty export episodes");
    let inputs_materialized =
        pareto_lerobot::ExportInputsMaterialized::for_local_source(&source).unwrap();
    export_subset_preserving_packed_videos(
        &source,
        &export_episodes,
        &[RGB_CAMERA.to_owned()],
        &destination_root,
        inputs_materialized,
    )
    .unwrap();

    let normalized = Dataset::open(&destination_root).unwrap();
    assert_eq!(
        normalized.info().primary_camera.as_deref(),
        Some(RGB_CAMERA)
    );
    // Episode indices remap to export order while the source-of-origin facts
    // travel verbatim: destination episode 0 is source episode 1.
    let first_annotation = normalized.episodes()[0].annotation.as_ref().unwrap();
    assert_eq!(first_annotation.source_episode_index, 9);
    assert_eq!(first_annotation.task_family, "place");
    assert_eq!(first_annotation.instruction, "place the block in the bin");
    let second_annotation = normalized.episodes()[1].annotation.as_ref().unwrap();
    assert_eq!(second_annotation.source_episode_index, 5);
    assert_eq!(second_annotation.task_family, "pick");
    assert_eq!(second_annotation.instruction, "pick up the red block");
}

#[test]
fn reencoding_export_of_canonical_source_remaps_the_annotation_sidecar() {
    let workspace = tempfile::tempdir().unwrap();
    let source_root = workspace.path().join("source");
    build_packed_video_dataset(&source_root);
    write_pareto_canonical_extension(&source_root, RGB_CAMERA);
    let source = Dataset::open(&source_root).unwrap();
    let destination_root = workspace.path().join("reencoded");

    let export_episodes =
        pareto_lerobot::ExportEpisodes::try_from(vec![1, 0]).expect("non-empty export episodes");
    let inputs_materialized =
        pareto_lerobot::ExportInputsMaterialized::for_local_source(&source).unwrap();
    export_subset(
        &source,
        &export_episodes,
        &destination_root,
        &FakeReencodingVideoWriter,
        inputs_materialized,
    )
    .unwrap();

    let reencoded = Dataset::open(&destination_root).unwrap();
    let first_annotation = reencoded.episodes()[0].annotation.as_ref().unwrap();
    assert_eq!(first_annotation.source_episode_index, 9);
    assert_eq!(first_annotation.task_family, "place");
    let second_annotation = reencoded.episodes()[1].annotation.as_ref().unwrap();
    assert_eq!(second_annotation.source_episode_index, 5);
    assert_eq!(second_annotation.task_family, "pick");
}

#[test]
fn packed_export_retaining_only_a_non_primary_camera_drops_the_primary_pointer() {
    let workspace = tempfile::tempdir().unwrap();
    let source_root = workspace.path().join("source");
    build_packed_video_dataset_with_rgb_cameras(&source_root, &[RGB_CAMERA, WRIST_RGB_CAMERA]);
    write_pareto_canonical_extension(&source_root, RGB_CAMERA);
    let source = Dataset::open(&source_root).unwrap();
    let destination_root = workspace.path().join("normalized");

    let export_episodes =
        pareto_lerobot::ExportEpisodes::try_from(vec![0, 1]).expect("non-empty export episodes");
    let inputs_materialized =
        pareto_lerobot::ExportInputsMaterialized::for_local_source(&source).unwrap();
    export_subset_preserving_packed_videos(
        &source,
        &export_episodes,
        &[WRIST_RGB_CAMERA.to_owned()],
        &destination_root,
        inputs_materialized,
    )
    .unwrap();

    // The export dropped the feature the primary-camera pointer names; keeping
    // the pointer would make `Dataset::open` reject the export.
    let exported_info: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(destination_root.join("meta/info.json")).unwrap())
            .unwrap();
    assert!(exported_info["pareto"].get("primary_camera").is_none());

    let normalized = Dataset::open(&destination_root).unwrap();
    assert!(normalized.info().primary_camera.is_none());
    assert_eq!(normalized.video_keys(), &[WRIST_RGB_CAMERA.to_owned()]);
}

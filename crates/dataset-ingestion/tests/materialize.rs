use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use pareto_dataset_ingestion::{
    CameraSelection, CanonicalEpisodeAnnotation, DatasetAdapter, EpisodeSelection,
    PackedSubsetPlan, SourceDatasetRevision, build_packed_subset_plan, finalize_packed_subset_meta,
    inventory_dataset, materialize_packed_subset, materialize_packed_subset_range,
};
use pareto_lerobot::Dataset;

const PRIMARY_CAMERA: &str = "observation.images.top";
const DEPTH_CAMERA: &str = "observation.depth.top";
const SOURCE_VIDEO_BYTES: &[u8] = b"source packed video";
const SOURCE_DEPTH_VIDEO_BYTES: &[u8] = b"source packed depth video";

fn int64_column(name: impl Into<String>, values: Vec<i64>) -> (String, ArrayRef) {
    (name.into(), Arc::new(Int64Array::from(values)) as ArrayRef)
}

fn write_parquet(path: &Path, columns: Vec<(String, ArrayRef)>) {
    let batch = RecordBatch::try_from_iter(columns).expect("valid synthetic batch");
    fs::create_dir_all(path.parent().expect("parquet path has a parent")).unwrap();
    let mut writer =
        ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn build_source_dataset(root: &Path) {
    fs::create_dir_all(root.join("meta")).unwrap();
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
                    "{PRIMARY_CAMERA}": {{
                        "dtype": "video",
                        "shape": [8, 8, 3],
                        "info": {{ "is_depth_map": false, "video.codec": "av1" }}
                    }},
                    "{DEPTH_CAMERA}": {{
                        "dtype": "video",
                        "shape": [8, 8, 1],
                        "info": {{ "is_depth_map": true, "video.codec": "ffv1" }}
                    }}
                }}
            }}"#
        ),
    )
    .unwrap();

    let mut tasks_builder = ListBuilder::new(StringBuilder::new());
    tasks_builder.values().append_value("source family a");
    tasks_builder.append(true);
    tasks_builder.values().append_value("source family b");
    tasks_builder.append(true);
    write_parquet(
        &root.join("meta/episodes/chunk-000/file-000.parquet"),
        vec![
            int64_column("episode_index", vec![0, 1]),
            (
                "tasks".to_owned(),
                Arc::new(tasks_builder.finish()) as ArrayRef,
            ),
            int64_column("length", vec![2, 2]),
            int64_column("dataset_from_index", vec![0, 2]),
            int64_column("dataset_to_index", vec![2, 4]),
            int64_column("data/chunk_index", vec![0, 0]),
            int64_column("data/file_index", vec![0, 0]),
            int64_column(format!("videos/{PRIMARY_CAMERA}/chunk_index"), vec![0, 0]),
            int64_column(format!("videos/{PRIMARY_CAMERA}/file_index"), vec![0, 0]),
            (
                format!("videos/{PRIMARY_CAMERA}/from_timestamp"),
                Arc::new(arrow_array::Float64Array::from(vec![0.0, 1.0])) as ArrayRef,
            ),
            (
                format!("videos/{PRIMARY_CAMERA}/to_timestamp"),
                Arc::new(arrow_array::Float64Array::from(vec![1.0, 2.0])) as ArrayRef,
            ),
            int64_column(format!("videos/{DEPTH_CAMERA}/chunk_index"), vec![0, 0]),
            int64_column(format!("videos/{DEPTH_CAMERA}/file_index"), vec![0, 0]),
            (
                format!("videos/{DEPTH_CAMERA}/from_timestamp"),
                Arc::new(arrow_array::Float64Array::from(vec![0.0, 1.0])) as ArrayRef,
            ),
            (
                format!("videos/{DEPTH_CAMERA}/to_timestamp"),
                Arc::new(arrow_array::Float64Array::from(vec![1.0, 2.0])) as ArrayRef,
            ),
        ],
    );
    write_parquet(
        &root.join("meta/tasks.parquet"),
        vec![
            int64_column("task_index", vec![0, 1]),
            (
                "task".to_owned(),
                Arc::new(StringArray::from(vec![
                    "source family a",
                    "source family b",
                ])) as ArrayRef,
            ),
        ],
    );
    write_parquet(
        &root.join("data/chunk-000/file-000.parquet"),
        vec![
            int64_column("episode_index", vec![0, 0, 1, 1]),
            int64_column("frame_index", vec![0, 1, 0, 1]),
            int64_column("index", vec![0, 1, 2, 3]),
            int64_column("task_index", vec![0, 0, 1, 1]),
            int64_column("value", vec![10, 11, 20, 21]),
        ],
    );
    let video_path = root.join(format!("videos/{PRIMARY_CAMERA}/chunk-000/file-000.mp4"));
    fs::create_dir_all(video_path.parent().unwrap()).unwrap();
    fs::write(video_path, SOURCE_VIDEO_BYTES).unwrap();
    let depth_video_path = root.join(format!("videos/{DEPTH_CAMERA}/chunk-000/file-000.mp4"));
    fs::create_dir_all(depth_video_path.parent().unwrap()).unwrap();
    fs::write(depth_video_path, SOURCE_DEPTH_VIDEO_BYTES).unwrap();
}

fn plan_source_dataset(dataset: &Dataset) -> PackedSubsetPlan {
    let source_inventory = inventory_dataset(dataset).unwrap();
    build_packed_subset_plan(
        SourceDatasetRevision {
            repository: "owner/source-dataset".to_owned(),
            revision: "0123456789abcdef0123456789abcdef01234567".to_owned(),
            adapter: DatasetAdapter::GenericLerobotV3,
        },
        "integration-test selection",
        &source_inventory,
        &[
            EpisodeSelection {
                source_episode_index: 0,
                annotation: CanonicalEpisodeAnnotation {
                    task_family: "family_a".to_owned(),
                    instruction: "place the red block".to_owned(),
                },
            },
            EpisodeSelection {
                source_episode_index: 1,
                annotation: CanonicalEpisodeAnnotation {
                    task_family: "family_b".to_owned(),
                    instruction: "place the blue block".to_owned(),
                },
            },
        ],
        // All views (RGB primary + depth) so every materialization path in
        // this file carries a depth stream end to end.
        &CameraSelection::all_views(dataset.info(), PRIMARY_CAMERA).unwrap(),
    )
    .unwrap()
}

#[test]
fn materialization_writes_a_reopenable_dataset_and_canonical_sidecars() {
    let workspace = tempfile::tempdir().unwrap();
    let source_root = workspace.path().join("source");
    build_source_dataset(&source_root);
    let source_dataset = Dataset::open(&source_root).unwrap();
    let plan = plan_source_dataset(&source_dataset);
    let destination_root = workspace.path().join("normalized");

    let report = materialize_packed_subset(&source_dataset, &plan, &destination_root).unwrap();

    assert_eq!(report.episodes_written, 2);
    assert_eq!(report.frames_written, 4);
    assert_eq!(report.source_data_files_read, 1);
    assert_eq!(report.source_video_files_copied, 2);
    assert_eq!(
        fs::read(destination_root.join(format!("videos/{PRIMARY_CAMERA}/chunk-000/file-000.mp4")))
            .unwrap(),
        SOURCE_VIDEO_BYTES
    );
    assert_eq!(
        fs::read(destination_root.join(format!("videos/{DEPTH_CAMERA}/chunk-000/file-000.mp4")))
            .unwrap(),
        SOURCE_DEPTH_VIDEO_BYTES
    );

    let written_plan: PackedSubsetPlan = serde_json::from_slice(
        &fs::read(destination_root.join("meta/pareto/provenance.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(written_plan, plan);
    let info_document: serde_json::Value =
        serde_json::from_slice(&fs::read(destination_root.join("meta/info.json")).unwrap())
            .unwrap();
    assert_eq!(info_document["pareto"]["primary_camera"], PRIMARY_CAMERA);
    assert_eq!(
        info_document["pareto"]["aggregate_stats_status"],
        "not_computed_for_subset"
    );

    let annotation_reader = ParquetRecordBatchReaderBuilder::try_new(
        File::open(destination_root.join("meta/pareto/episodes.parquet")).unwrap(),
    )
    .unwrap()
    .build()
    .unwrap();
    let annotation_batches: Vec<RecordBatch> = annotation_reader.collect::<Result<_, _>>().unwrap();
    let task_families = annotation_batches[0]
        .column_by_name("task_family")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(task_families.value(0), "family_a");
    assert_eq!(task_families.value(1), "family_b");
    let normalized_dataset = Dataset::open(&destination_root).unwrap();
    assert_eq!(normalized_dataset.episodes().len(), 2);
    assert_eq!(
        normalized_dataset.default_video_keys(),
        vec![PRIMARY_CAMERA.to_owned()]
    );
    let first_episode = &normalized_dataset.episodes()[0];
    let first_annotation = first_episode.annotation.as_ref().unwrap();
    assert_eq!(first_annotation.source_episode_index, 0);
    assert_eq!(first_annotation.task_family, "family_a");
    assert_eq!(first_annotation.instruction, "place the red block");
    assert_eq!(first_episode.task_group_key(), "family_a");
    assert_eq!(
        first_episode.searchable_task_text(),
        "family_a\nplace the red block\nsource family a"
    );
}

#[test]
fn stale_plan_is_rejected_before_creating_a_destination() {
    let workspace = tempfile::tempdir().unwrap();
    let source_root = workspace.path().join("source");
    build_source_dataset(&source_root);
    let source_dataset = Dataset::open(&source_root).unwrap();
    let mut plan = plan_source_dataset(&source_dataset);
    plan.episodes[0].length_frames += 1;
    let destination_root = workspace.path().join("normalized");

    let error = materialize_packed_subset(&source_dataset, &plan, &destination_root).unwrap_err();

    assert!(error.to_string().contains("do not match"));
    assert!(!destination_root.exists());
}

#[test]
fn reordered_saved_plan_is_rejected_before_creating_a_destination() {
    let workspace = tempfile::tempdir().unwrap();
    let source_root = workspace.path().join("source");
    build_source_dataset(&source_root);
    let source_dataset = Dataset::open(&source_root).unwrap();
    let mut plan = plan_source_dataset(&source_dataset);
    plan.episodes.swap(0, 1);
    plan.episodes[0].canonical_episode_index = 0;
    plan.episodes[1].canonical_episode_index = 1;
    let destination_root = workspace.path().join("normalized");

    let error = materialize_packed_subset(&source_dataset, &plan, &destination_root).unwrap_err();

    assert!(error.to_string().contains("deterministic ascending order"));
    assert!(!destination_root.exists());
}

#[test]
fn range_materialization_assembles_the_same_dataset_as_the_whole_pass() {
    let workspace = tempfile::tempdir().unwrap();
    let source_root = workspace.path().join("source");
    build_source_dataset(&source_root);
    let source_dataset = Dataset::open(&source_root).unwrap();
    let plan = plan_source_dataset(&source_dataset);

    // Whole-pass reference.
    let whole_root = workspace.path().join("whole");
    materialize_packed_subset(&source_dataset, &plan, &whole_root).unwrap();

    // Two single-episode ranges export final-shaped artifacts into their
    // own scratch dirs (as chunk workers do), which are then "published"
    // into one destination with create-if-absent semantics; one finalize
    // writes info (assembled totals), the SOURCE task table verbatim
    // (ranges preserved source task indices), and the sidecars.
    let ranged_root = workspace.path().join("ranged");
    let first_scratch = workspace.path().join("range-0");
    let second_scratch = workspace.path().join("range-1");
    let first_range =
        materialize_packed_subset_range(&source_dataset, &plan, 0, 0..1, &first_scratch).unwrap();
    let second_range =
        materialize_packed_subset_range(&source_dataset, &plan, 1, 1..2, &second_scratch).unwrap();
    assert_eq!(
        first_range.episodes_written + second_range.episodes_written,
        2
    );
    publish_tree_if_absent(&first_scratch, &ranged_root);
    publish_tree_if_absent(&second_scratch, &ranged_root);
    fs::copy(
        source_root.join("meta/tasks.parquet"),
        ranged_root.join("meta/tasks.parquet"),
    )
    .unwrap();
    pareto_lerobot::write_packed_subset_info_json(
        &source_dataset,
        plan.episodes.len(),
        plan.total_frames,
        2,
        &plan.retained_cameras,
        &ranged_root,
    )
    .unwrap();
    finalize_packed_subset_meta(&plan, &ranged_root).unwrap();

    // The assembled dataset reopens and matches the whole pass episode for
    // episode; the data lives in two per-range files and the shared packed
    // video landed exactly once at its source-relative key.
    let whole_dataset = Dataset::open(&whole_root).unwrap();
    let ranged_dataset = Dataset::open(&ranged_root).unwrap();
    assert_eq!(
        ranged_dataset.episodes().len(),
        whole_dataset.episodes().len()
    );
    for (ranged_episode, whole_episode) in ranged_dataset
        .episodes()
        .iter()
        .zip(whole_dataset.episodes())
    {
        assert_eq!(ranged_episode.episode_index, whole_episode.episode_index);
        assert_eq!(ranged_episode.length_frames, whole_episode.length_frames);
        assert_eq!(ranged_episode.tasks, whole_episode.tasks);
    }
    assert!(ranged_root.join("data/chunk-000/file-000.parquet").exists());
    assert!(ranged_root.join("data/chunk-000/file-001.parquet").exists());
    assert_eq!(
        fs::read(ranged_root.join(format!("videos/{PRIMARY_CAMERA}/chunk-000/file-000.mp4")))
            .unwrap(),
        SOURCE_VIDEO_BYTES
    );
    assert_eq!(
        fs::read(ranged_root.join(format!("videos/{DEPTH_CAMERA}/chunk-000/file-000.mp4")))
            .unwrap(),
        SOURCE_DEPTH_VIDEO_BYTES
    );
}

/// The prepared finalize step assembles meta into a directory it just created
/// fresh — nothing has made `meta/` before the info writer runs (regression:
/// robot-dataset finalize failed with ENOENT once chunk exports stopped sharing
/// the finalize directory). Mirrors the exact prod write order.
#[test]
fn finalize_meta_assembles_into_a_fresh_destination_root() {
    let workspace = tempfile::tempdir().unwrap();
    let source_root = workspace.path().join("source");
    build_source_dataset(&source_root);
    let source_dataset = Dataset::open(&source_root).unwrap();
    let plan = plan_source_dataset(&source_dataset);

    let fresh_root = workspace.path().join("finalize-dataset");
    fs::create_dir_all(&fresh_root).unwrap();
    pareto_lerobot::write_packed_subset_info_json(
        &source_dataset,
        plan.episodes.len(),
        plan.total_frames,
        2,
        &plan.retained_cameras,
        &fresh_root,
    )
    .unwrap();
    fs::copy(
        source_root.join("meta/tasks.parquet"),
        fresh_root.join("meta/tasks.parquet"),
    )
    .unwrap();
    finalize_packed_subset_meta(&plan, &fresh_root).unwrap();

    assert!(fresh_root.join("meta/info.json").exists());
    assert!(fresh_root.join("meta/tasks.parquet").exists());
    assert!(fresh_root.join("meta/pareto/episodes.parquet").exists());
    assert!(fresh_root.join("meta/pareto/provenance.json").exists());
}

/// Test stand-in for the durable publish: every file lands at its
/// dataset-relative key create-if-absent (identical bytes race harmlessly,
/// exactly like `put_file_if_absent`).
fn publish_tree_if_absent(scratch_root: &Path, destination_root: &Path) {
    fn visit(directory: &Path, scratch_root: &Path, destination_root: &Path) {
        for entry in fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit(&path, scratch_root, destination_root);
                continue;
            }
            if path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with(".pareto-export"))
            {
                continue;
            }
            let relative = path.strip_prefix(scratch_root).unwrap();
            let destination = destination_root.join(relative);
            fs::create_dir_all(destination.parent().unwrap()).unwrap();
            if destination.exists() {
                assert_eq!(
                    fs::read(&destination).unwrap(),
                    fs::read(&path).unwrap(),
                    "shared file {} must be byte-identical across ranges",
                    relative.display()
                );
                continue;
            }
            fs::copy(&path, &destination).unwrap();
        }
    }
    visit(scratch_root, scratch_root, destination_root);
}

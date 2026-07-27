//! Exercises the `DatasetSource::ObjectStore` reading path WITHOUT real GCS, by
//! backing it with a `LocalFileSystem` object store rooted at a temp directory
//! laid out as a `LeRobot` v3 dataset. This proves the object-store branch:
//! metadata is materialized into a SEPARATE local cache at open, and the data
//! parquet is downloaded on demand when a reader resolves it.

// The synthetic frame counts are tiny integers; the i64<->usize/f32 casts here
// are exact.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::path::Path;
use std::sync::{Arc, Mutex};

use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::types::Float32Type;
use arrow_array::{ArrayRef, FixedSizeListArray, Float64Array, Int64Array, RecordBatch};
use parquet::arrow::ArrowWriter;
use pareto_lerobot::{Dataset, DatasetOpenProgress, DatasetSource};
use pareto_storage::{GcsAuth, Storage, parse_storage_root};

const FRAMES_PER_EPISODE: i64 = 3;
const CAMERA_KEY: &str = "observation.images.front";
const VIDEO_BYTES: &[u8] = b"synthetic video object";

/// Writes the smallest v3 dataset with one episode, one video object, and a
/// shared data parquet carrying a per-frame `action` vector, so both lazy
/// object-materialization seams can be exercised.
fn write_minimal_dataset(dataset_root: &Path) {
    let meta_dir = dataset_root.join("meta");
    let episodes_chunk_dir = meta_dir.join("episodes").join("chunk-000");
    std::fs::create_dir_all(&episodes_chunk_dir).expect("create meta dirs");

    std::fs::write(
        meta_dir.join("info.json"),
        serde_json::json!({
            "codebase_version": "v3.0",
            "robot_type": "test-arm",
            "total_episodes": 1,
            "total_frames": FRAMES_PER_EPISODE,
            "fps": 30.0,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": {
                "observation.images.front": { "dtype": "video" }
            }
        })
        .to_string(),
    )
    .expect("write info.json");

    let mut tasks_builder = ListBuilder::new(StringBuilder::new());
    tasks_builder.values().append_value("pick the brick");
    tasks_builder.append(true);
    let int64_column = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
    let float64_column = |values: Vec<f64>| Arc::new(Float64Array::from(values)) as ArrayRef;
    let episode_batch = RecordBatch::try_from_iter(vec![
        ("episode_index", int64_column(vec![0])),
        ("length", int64_column(vec![FRAMES_PER_EPISODE])),
        ("tasks", Arc::new(tasks_builder.finish()) as ArrayRef),
        ("dataset_from_index", int64_column(vec![0])),
        ("dataset_to_index", int64_column(vec![FRAMES_PER_EPISODE])),
        ("data/chunk_index", int64_column(vec![0])),
        ("data/file_index", int64_column(vec![0])),
        (
            "videos/observation.images.front/chunk_index",
            int64_column(vec![0]),
        ),
        (
            "videos/observation.images.front/file_index",
            int64_column(vec![0]),
        ),
        (
            "videos/observation.images.front/from_timestamp",
            float64_column(vec![0.0]),
        ),
        (
            "videos/observation.images.front/to_timestamp",
            float64_column(vec![0.1]),
        ),
    ])
    .expect("episode batch");
    write_parquet(&episodes_chunk_dir.join("file-000.parquet"), &episode_batch);

    // The shared data parquet the readers resolve lazily.
    let data_chunk_dir = dataset_root.join("data").join("chunk-000");
    std::fs::create_dir_all(&data_chunk_dir).expect("create data dirs");
    let action_values: Vec<Option<Vec<Option<f32>>>> = (0..FRAMES_PER_EPISODE)
        .map(|frame| Some(vec![Some(frame as f32)]))
        .collect();
    let data_batch = RecordBatch::try_from_iter(vec![
        (
            "episode_index",
            int64_column(vec![0; FRAMES_PER_EPISODE as usize]),
        ),
        (
            "action",
            Arc::new(FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(action_values, 1))
                as ArrayRef,
        ),
    ])
    .expect("data batch");
    write_parquet(&data_chunk_dir.join("file-000.parquet"), &data_batch);

    let video_chunk_dir = dataset_root
        .join("videos")
        .join(CAMERA_KEY)
        .join("chunk-000");
    std::fs::create_dir_all(&video_chunk_dir).expect("create video dirs");
    std::fs::write(video_chunk_dir.join("file-000.mp4"), VIDEO_BYTES).expect("write video object");
}

fn write_parquet(path: &Path, batch: &RecordBatch) {
    let file = std::fs::File::create(path).expect("create parquet");
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).expect("arrow writer");
    writer.write(batch).expect("write batch");
    writer.close().expect("close parquet");
}

/// Opens a `Storage` over `dataset_root` as if it were an object store, then
/// wraps it as an object-store dataset source.
fn object_store_source(dataset_root: &Path, uri: &str) -> DatasetSource {
    let root =
        parse_storage_root(dataset_root.to_str().expect("utf-8 path")).expect("local root parses");
    let storage = Storage::open(&root, &GcsAuth::Default).expect("open local-backed store");
    DatasetSource::from_storage(storage, uri)
}

fn assert_metadata_open_progress(reported_progress: &[DatasetOpenProgress]) {
    assert!(reported_progress.iter().any(|progress| matches!(
        progress,
        DatasetOpenProgress::MetadataObjectListingAdvanced {
            objects_discovered,
        } if *objects_discovered >= 1
    )));
    assert!(reported_progress.iter().any(|progress| matches!(
        progress,
        DatasetOpenProgress::MetadataObjectsListed { total_objects } if *total_objects >= 2
    )));
    assert!(reported_progress.iter().any(|progress| matches!(
        progress,
        DatasetOpenProgress::MetadataObjectDownloaded {
            completed_objects,
            total_objects,
        } if completed_objects == total_objects
    )));
    assert!(reported_progress.iter().any(|progress| matches!(
        progress,
        DatasetOpenProgress::EpisodeMetadataRowsParsed { rows_parsed: 1 }
    )));
}

#[tokio::test(flavor = "multi_thread")]
async fn opens_an_object_store_dataset_and_reads_it_through_a_local_cache() {
    let dataset_dir = tempfile::tempdir().expect("tempdir");
    write_minimal_dataset(dataset_dir.path());

    let source = object_store_source(dataset_dir.path(), "gs://fake-bucket/datasets/tiny");
    let reported_open_progress = Arc::new(Mutex::new(Vec::new()));
    let progress_capture = Arc::clone(&reported_open_progress);
    let dataset = Dataset::open_source_with_progress(&source, move |progress| {
        progress_capture
            .lock()
            .expect("progress capture lock")
            .push(progress);
    })
    .await
    .expect("open object-store dataset");

    let reported_open_progress_events = {
        reported_open_progress
            .lock()
            .expect("progress capture lock")
            .clone()
    };
    assert_metadata_open_progress(&reported_open_progress_events);

    // Metadata parsed exactly like a local dataset.
    assert_eq!(dataset.info().total_episodes, 1);
    assert_eq!(dataset.episodes().len(), 1);
    assert_eq!(
        dataset.episode(0).expect("episode 0").tasks,
        ["pick the brick"]
    );

    // The stable identity is the object-store URI, NOT the temp cache.
    assert_eq!(
        dataset.root_identifier(),
        std::path::PathBuf::from("gs://fake-bucket/datasets/tiny")
    );
    assert_ne!(
        dataset.root(),
        dataset_dir.path(),
        "an object-store source reads from a temp materialization cache, not the source dir"
    );

    // Before any download, the pure-local resolvers refuse loudly instead of
    // secretly touching the network.
    let video_segment = dataset.episode(0).expect("episode 0").video_segments[CAMERA_KEY].clone();
    assert!(!video_segment.file.exists());
    assert!(matches!(
        dataset.local_segment_path(&video_segment),
        Err(pareto_lerobot::LerobotError::NotMaterialized { .. })
    ));
    assert!(matches!(
        dataset.local_episode_data_parquet_path(0),
        Err(pareto_lerobot::LerobotError::NotMaterialized { .. })
    ));

    // The awaited video seam performs a real object-store fetch into the cache.
    let cached_video_path = dataset
        .ensure_segment_local(&video_segment)
        .await
        .expect("materialize video asynchronously");
    assert_eq!(cached_video_path, video_segment.file);
    assert_eq!(
        std::fs::read(&cached_video_path).expect("read cached video"),
        VIDEO_BYTES
    );
    // Once materialized, the pure-local resolver agrees.
    assert_eq!(
        dataset
            .local_segment_path(&video_segment)
            .expect("local video path after ensure"),
        video_segment.file
    );

    // The data parquet is fetched when a reader resolves it.
    let columns = dataset
        .read_episode_vector_columns(0, &["action"])
        .await
        .expect("read action column");
    let action_rows = columns.column("action").expect("action rows");
    assert_eq!(action_rows.len(), FRAMES_PER_EPISODE as usize);
    assert_eq!(action_rows[0], vec![0.0_f32]);
    assert_eq!(action_rows[2], vec![2.0_f32]);
    assert!(
        dataset
            .local_episode_data_parquet_path(0)
            .expect("data parquet local after read")
            .exists()
    );
}

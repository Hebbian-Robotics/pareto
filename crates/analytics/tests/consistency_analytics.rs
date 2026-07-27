//! Behavior tests for [`pareto_analytics::dataset_consistency`] over
//! FABRICATED indexes paired with hand-written minimal `LeRobot` datasets, so
//! both the visual axis (controlled pooled vectors) and the trajectory axis
//! (controlled `action` parquet rows) can be asserted precisely without the
//! fixture dataset.

use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::types::Float32Type;
use arrow_array::{ArrayRef, FixedSizeListArray, Float32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use serde_json::json;
use pareto_analytics::{ConsistencyMetric, ConsistencyParams, dataset_consistency};
use pareto_index::{EPISODES_TABLE, FRAMES_TABLE, IndexManifest, OpenedIndex};
use pareto_lerobot::Dataset;

const MOCK_MODEL_ID: &str = "mock/deterministic-v1";
const DATASET_FPS: f64 = 10.0;

struct SyntheticWorld {
    _temp_dir: tempfile::TempDir,
    index: OpenedIndex,
    dataset: Dataset,
}

fn open_index_storage(index_dir: &Path) -> pareto_storage::Storage {
    let root = pareto_storage::parse_storage_root(index_dir.to_str().expect("utf-8 index dir"))
        .expect("parse index root");
    pareto_storage::Storage::open(&root, &pareto_storage::GcsAuth::Default)
        .expect("open index storage")
}

fn unit(components: &[f32]) -> Vec<f32> {
    let norm: f32 = components
        .iter()
        .map(|component| component * component)
        .sum::<f32>()
        .sqrt();
    components
        .iter()
        .map(|component| component / norm)
        .collect()
}

fn vector_field(dimension: i32) -> Field {
    Field::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dimension,
        ),
        true,
    )
}

fn frames_schema(dimension: i32) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("frame_id", DataType::Utf8, false),
        Field::new("episode_index", DataType::Int64, false),
        Field::new("camera", DataType::Utf8, false),
        Field::new("t_sec", DataType::Float32, false),
        Field::new("frame_index", DataType::Int64, false),
        Field::new("task", DataType::Utf8, false),
        vector_field(dimension),
    ]))
}

fn episodes_batch(dimension: i32, pooled_vectors: &[(u32, Vec<f32>)]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Utf8, false),
        Field::new("episode_index", DataType::Int64, false),
        Field::new("camera", DataType::Utf8, false),
        Field::new("frame_count", DataType::Int64, false),
        vector_field(dimension),
    ]));
    let keys: Vec<String> = pooled_vectors
        .iter()
        .map(|(episode_index, _)| format!("ep{episode_index:05}-all"))
        .collect();
    let episode_indices: Vec<i64> = pooled_vectors
        .iter()
        .map(|(episode_index, _)| i64::from(*episode_index))
        .collect();
    let cameras: Vec<String> = pooled_vectors.iter().map(|_| "*".to_owned()).collect();
    let frame_counts: Vec<i64> = pooled_vectors.iter().map(|_| 1).collect();
    let vectors: Vec<Option<Vec<Option<f32>>>> = pooled_vectors
        .iter()
        .map(|(_, vector)| Some(vector.iter().copied().map(Some).collect()))
        .collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(keys)),
            Arc::new(Int64Array::from(episode_indices)),
            Arc::new(StringArray::from(cameras)),
            Arc::new(Int64Array::from(frame_counts)),
            Arc::new(
                FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(vectors, dimension),
            ),
        ],
    )
    .expect("episodes batch")
}

/// A synthetic frames-table row: `(episode_index, camera, t_sec, vector)`, used
/// to drive the visual endpoint channel (which reads first/last SAMPLED frames).
type FrameRowSpec<'a> = (u32, &'a str, f32, Vec<f32>);

/// Builds a frames-table [`RecordBatch`] from explicit rows, matching the
/// frames schema (`frame_id`, `episode_index`, `camera`, `t_sec`, `frame_index`,
/// `task`, `vector`).
fn frames_batch(dimension: i32, frame_rows: &[FrameRowSpec]) -> RecordBatch {
    let frame_ids: Vec<String> = frame_rows
        .iter()
        .enumerate()
        .map(|(row, (episode_index, camera, _, _))| {
            format!("ep{episode_index:05}-{camera}-{row:05}")
        })
        .collect();
    let episode_indices: Vec<i64> = frame_rows
        .iter()
        .map(|(episode_index, _, _, _)| i64::from(*episode_index))
        .collect();
    let cameras: Vec<String> = frame_rows
        .iter()
        .map(|(_, camera, _, _)| (*camera).to_owned())
        .collect();
    let t_secs: Vec<f32> = frame_rows.iter().map(|(_, _, t_sec, _)| *t_sec).collect();
    let frame_indices: Vec<i64> = frame_rows.iter().map(|_| 0).collect();
    let tasks: Vec<String> = frame_rows
        .iter()
        .map(|_| "pick the brick".to_owned())
        .collect();
    let vectors: Vec<Option<Vec<Option<f32>>>> = frame_rows
        .iter()
        .map(|(_, _, _, vector)| Some(vector.iter().copied().map(Some).collect()))
        .collect();
    RecordBatch::try_new(
        frames_schema(dimension),
        vec![
            Arc::new(StringArray::from(frame_ids)),
            Arc::new(Int64Array::from(episode_indices)),
            Arc::new(StringArray::from(cameras)),
            Arc::new(Float32Array::from(t_secs)),
            Arc::new(Int64Array::from(frame_indices)),
            Arc::new(StringArray::from(tasks)),
            Arc::new(
                FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(vectors, dimension),
            ),
        ],
    )
    .expect("frames batch")
}

/// Fabricates a complete index (manifest + frames + episodes table) with exactly
/// the given all-cameras pooled vectors and frame rows (empty frames when none).
async fn fabricate_index(
    index_dir: &Path,
    dataset_root: &Path,
    dimension: usize,
    pooled_vectors: &[(u32, Vec<f32>)],
    frame_rows: &[FrameRowSpec<'_>],
) -> OpenedIndex {
    let manifest = IndexManifest {
        version: pareto_index::SUPPORTED_MANIFEST_VERSION,
        dataset_root: dataset_root.to_path_buf(),
        embedding_model_id: MOCK_MODEL_ID.to_owned(),
        embedding_dimension: dimension,
        sample_fps: 1.0,
        frame_max_dim: 512,
        preview_height: 360,
        cameras_indexed: vec!["observation.images.synthetic".to_owned()],
        total_episodes: u32::try_from(pooled_vectors.len()).expect("episode count"),
        total_frames_indexed: 0,
        created_at_unix_secs: 1,
        publication_state: pareto_index::IndexPublicationState::Complete,
    };
    std::fs::create_dir_all(index_dir).expect("index dir");
    std::fs::write(
        index_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).expect("manifest json"),
    )
    .expect("write manifest");

    // A complete current-format index must carry the per-episode metadata
    // table; build a minimal one covering each fabricated episode.
    let episode_meta = pareto_index::IndexEpisodeMeta {
        fps: 1.0,
        episodes: pooled_vectors
            .iter()
            .map(|(episode_index, _)| pareto_index::EpisodeMeta {
                episode_index: *episode_index,
                tasks: Vec::new(),
                length_frames: 1,
                cameras: Vec::new(),
                depth_cameras: Vec::new(),
                preview_renditions: std::collections::BTreeMap::new(),
                representative_preview_frames: Vec::new(),
            })
            .collect(),
    };
    let dimension_i32 = i32::try_from(dimension).expect("dimension");
    let connection = lancedb::connect(index_dir.to_str().expect("utf8 index dir"))
        .execute()
        .await
        .expect("connect");
    let episode_metadata_batch = pareto_index::episode_metadata_record_batch(&episode_meta)
        .expect("encode episode metadata");
    connection
        .create_table(
            pareto_index::EPISODE_METADATA_TABLE,
            vec![episode_metadata_batch],
        )
        .execute()
        .await
        .expect("create episode metadata table");
    if frame_rows.is_empty() {
        connection
            .create_empty_table(FRAMES_TABLE, frames_schema(dimension_i32))
            .execute()
            .await
            .expect("create frames table");
    } else {
        connection
            .create_table(FRAMES_TABLE, vec![frames_batch(dimension_i32, frame_rows)])
            .execute()
            .await
            .expect("create frames table with rows");
    }
    connection
        .create_table(
            EPISODES_TABLE,
            episodes_batch(dimension_i32, pooled_vectors),
        )
        .execute()
        .await
        .expect("create episodes table");

    OpenedIndex::open(open_index_storage(index_dir))
        .await
        .expect("open index")
}

/// Writes the smallest dataset `Dataset::open` accepts (one episode, NO
/// `action`/`observation.state` features): the trajectory axis skips it.
fn write_featureless_dataset(dataset_root: &Path, episode_count: u32) {
    let meta_dir = dataset_root.join("meta");
    let episodes_chunk_dir = meta_dir.join("episodes").join("chunk-000");
    std::fs::create_dir_all(&episodes_chunk_dir).expect("meta dirs");
    let frames_per_episode = 5_u64;
    std::fs::write(
        meta_dir.join("info.json"),
        json!({
            "codebase_version": "v3.0",
            "robot_type": "test-arm",
            "total_episodes": episode_count,
            "total_frames": u64::from(episode_count) * frames_per_episode,
            "fps": DATASET_FPS,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": {}
        })
        .to_string(),
    )
    .expect("write info.json");
    write_episodes_metadata(
        &episodes_chunk_dir,
        &(0..episode_count)
            .map(|episode_index| (episode_index, frames_per_episode))
            .collect::<Vec<_>>(),
    );
}

/// Writes a dataset that declares an `action` feature and stores each episode's
/// per-frame action vectors in one data parquet, plus the matching episode
/// metadata.
fn write_dataset_with_actions(dataset_root: &Path, episodes: &[(u32, Vec<Vec<f32>>)]) {
    let meta_dir = dataset_root.join("meta");
    let episodes_chunk_dir = meta_dir.join("episodes").join("chunk-000");
    let data_chunk_dir = dataset_root.join("data").join("chunk-000");
    std::fs::create_dir_all(&episodes_chunk_dir).expect("meta dirs");
    std::fs::create_dir_all(&data_chunk_dir).expect("data dirs");

    let action_dim = episodes
        .first()
        .and_then(|(_, frames)| frames.first())
        .map_or(0, Vec::len);
    let total_frames: u64 = episodes.iter().map(|(_, frames)| frames.len() as u64).sum();
    std::fs::write(
        meta_dir.join("info.json"),
        json!({
            "codebase_version": "v3.0",
            "robot_type": "test-arm",
            "total_episodes": episodes.len(),
            "total_frames": total_frames,
            "fps": DATASET_FPS,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": {
                "action": { "dtype": "float32", "shape": [action_dim], "names": null }
            }
        })
        .to_string(),
    )
    .expect("write info.json");

    // Episode metadata with cumulative row ranges.
    let mut lengths: Vec<(u32, u64)> = Vec::new();
    for (episode_index, frames) in episodes {
        lengths.push((*episode_index, frames.len() as u64));
    }
    write_episodes_metadata(&episodes_chunk_dir, &lengths);

    // Data parquet: every episode's frames concatenated in episode/frame order.
    let mut episode_index_column: Vec<i64> = Vec::new();
    let mut action_rows: Vec<Vec<f32>> = Vec::new();
    for (episode_index, frames) in episodes {
        for frame in frames {
            episode_index_column.push(i64::from(*episode_index));
            action_rows.push(frame.clone());
        }
    }
    let action_dim_i32 = i32::try_from(action_dim).expect("action dim");
    let action_values: Vec<Option<Vec<Option<f32>>>> = action_rows
        .iter()
        .map(|row| Some(row.iter().copied().map(Some).collect()))
        .collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("episode_index", DataType::Int64, false),
        Field::new(
            "action",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                action_dim_i32,
            ),
            true,
        ),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(episode_index_column)),
            Arc::new(
                FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                    action_values,
                    action_dim_i32,
                ),
            ),
        ],
    )
    .expect("data batch");
    let data_file =
        std::fs::File::create(data_chunk_dir.join("file-000.parquet")).expect("data parquet file");
    let mut writer = ArrowWriter::try_new(data_file, schema, None).expect("arrow writer");
    writer.write(&batch).expect("write data batch");
    writer.close().expect("close data parquet");
}

/// Writes `meta/episodes/chunk-000/file-000.parquet` from `(episode_index,
/// length)` pairs, with cumulative `dataset_from_index`/`dataset_to_index`.
fn write_episodes_metadata(episodes_chunk_dir: &Path, lengths: &[(u32, u64)]) {
    let mut episode_indices: Vec<i64> = Vec::new();
    let mut frame_lengths: Vec<i64> = Vec::new();
    let mut from_indices: Vec<i64> = Vec::new();
    let mut to_indices: Vec<i64> = Vec::new();
    let mut cursor = 0_i64;
    let mut tasks_builder = ListBuilder::new(StringBuilder::new());
    for (episode_index, length) in lengths {
        episode_indices.push(i64::from(*episode_index));
        let length = i64::try_from(*length).expect("length fits i64");
        frame_lengths.push(length);
        from_indices.push(cursor);
        to_indices.push(cursor + length);
        cursor += length;
        tasks_builder.values().append_value("pick the brick");
        tasks_builder.append(true);
    }
    let zero_column: Vec<i64> = vec![0; lengths.len()];
    let batch = RecordBatch::try_from_iter(vec![
        (
            "episode_index",
            Arc::new(Int64Array::from(episode_indices)) as ArrayRef,
        ),
        (
            "length",
            Arc::new(Int64Array::from(frame_lengths)) as ArrayRef,
        ),
        ("tasks", Arc::new(tasks_builder.finish()) as ArrayRef),
        (
            "dataset_from_index",
            Arc::new(Int64Array::from(from_indices)) as ArrayRef,
        ),
        (
            "dataset_to_index",
            Arc::new(Int64Array::from(to_indices)) as ArrayRef,
        ),
        (
            "data/chunk_index",
            Arc::new(Int64Array::from(zero_column.clone())) as ArrayRef,
        ),
        (
            "data/file_index",
            Arc::new(Int64Array::from(zero_column)) as ArrayRef,
        ),
    ])
    .expect("episodes batch");
    let parquet_file =
        std::fs::File::create(episodes_chunk_dir.join("file-000.parquet")).expect("parquet file");
    let mut writer = ArrowWriter::try_new(parquet_file, batch.schema(), None).expect("parquet");
    writer.write(&batch).expect("write episodes batch");
    writer.close().expect("close episodes parquet");
}

async fn build_world(
    pooled_vectors: &[(u32, Vec<f32>)],
    write_dataset: impl FnOnce(&Path),
) -> SyntheticWorld {
    build_world_with_frames(pooled_vectors, &[], write_dataset).await
}

/// Like [`build_world`] but also fabricates the frames table from `frame_rows`,
/// so the visual endpoint channel has first/last SAMPLED frames to read.
async fn build_world_with_frames(
    pooled_vectors: &[(u32, Vec<f32>)],
    frame_rows: &[FrameRowSpec<'_>],
    write_dataset: impl FnOnce(&Path),
) -> SyntheticWorld {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let dataset_root = temp_dir.path().join("dataset");
    std::fs::create_dir_all(&dataset_root).expect("dataset root");
    write_dataset(&dataset_root);
    let canonical_root = std::fs::canonicalize(&dataset_root).expect("canonicalize dataset root");
    let index_dir = temp_dir.path().join("index");
    let dimension = pooled_vectors[0].1.len();
    let index = fabricate_index(
        &index_dir,
        &canonical_root,
        dimension,
        pooled_vectors,
        frame_rows,
    )
    .await;
    let dataset = Dataset::open(&canonical_root).expect("open dataset");
    SyntheticWorld {
        _temp_dir: temp_dir,
        index,
        dataset,
    }
}

/// Builds a world of eight visually-identical episodes whose per-`cameras`
/// SAMPLED frames all point one way, except episode 3's FIRST frame, so the
/// visual endpoint channel must flag `visual_start` (and only that) on it —
/// pooling the first frame across however many cameras are given.
async fn build_visual_endpoint_world(cameras: &[&str]) -> SyntheticWorld {
    let pooled_vectors: Vec<(u32, Vec<f32>)> = (0..8)
        .map(|episode_index| (episode_index, unit(&[1.0, 0.0, 0.0])))
        .collect();
    let mut frame_rows: Vec<FrameRowSpec> = Vec::new();
    for episode_index in 0..8_u32 {
        let first_vector = if episode_index == 3 {
            unit(&[0.0, 1.0, 0.0])
        } else {
            unit(&[1.0, 0.0, 0.0])
        };
        for &camera in cameras {
            // A mid frame keeps the earliest/latest picks unambiguous (t=0 vs 1).
            frame_rows.push((episode_index, camera, 0.0, first_vector.clone()));
            frame_rows.push((episode_index, camera, 0.5, unit(&[1.0, 0.0, 0.0])));
            frame_rows.push((episode_index, camera, 1.0, unit(&[1.0, 0.0, 0.0])));
        }
    }
    build_world_with_frames(&pooled_vectors, &frame_rows, |root| {
        write_featureless_dataset(root, 8);
    })
    .await
}

#[tokio::test]
async fn visual_axis_scores_tight_cluster_high_and_ranks_off_centroid_first() {
    let pooled_vectors = vec![
        (0, unit(&[1.0, 0.0, 0.0])),
        (1, unit(&[1.0, 0.0, 0.0])),
        (2, unit(&[1.0, 0.0, 0.0])),
        // The injected outlier points in an orthogonal direction.
        (3, unit(&[0.0, 1.0, 0.0])),
    ];
    let world = build_world(&pooled_vectors, |root| write_featureless_dataset(root, 4)).await;

    let report = dataset_consistency(
        &world.index,
        Some(&world.dataset),
        &ConsistencyParams::default(),
    )
    .await
    .expect("consistency report");

    assert_eq!(report.episode_count, 4);
    assert!(
        !report.trajectory_available,
        "a featureless dataset has no trajectory axis"
    );
    // With no trajectory axis, the overall score is exactly the visual score.
    assert!((report.overall_consistency - report.visual_consistency).abs() < 1e-6);
    assert!((0.0..=1.0).contains(&report.visual_consistency));
    assert_eq!(
        report.least_consistent[0].episode_index, 3,
        "the off-centroid episode ranks most-inconsistent"
    );
    assert!(
        report.least_consistent[0].visual_deviation > report.least_consistent[1].visual_deviation,
        "the outlier's visual deviation exceeds the cluster's"
    );
    assert!(
        report.least_consistent[0].trajectory_flags.is_empty(),
        "no trajectory flags without a trajectory axis"
    );
}

#[tokio::test]
async fn trajectory_axis_flags_the_jerky_long_episode_from_real_parquet() {
    // Six visually identical episodes: any inconsistency must come from the
    // trajectory axis alone.
    let pooled_vectors: Vec<(u32, Vec<f32>)> = (0..6)
        .map(|episode_index| (episode_index, unit(&[1.0, 0.0, 0.0])))
        .collect();

    // Five calm episodes (5 frames, steady motion) plus one that is far longer
    // (20 frames) and jerky (alternating large jumps). Frame indices are tiny,
    // so the f32 casts are exact.
    #[allow(clippy::cast_precision_loss)]
    let calm_frames: Vec<Vec<f32>> = (0..5)
        .map(|frame| vec![0.1 * frame as f32, 0.0, 0.0, 0.0])
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let jerky_frames: Vec<Vec<f32>> = (0..20)
        .map(|frame| vec![(frame % 2) as f32 * 5.0, 0.0, 0.0, 0.0])
        .collect();
    let mut episodes: Vec<(u32, Vec<Vec<f32>>)> = (0..5)
        .map(|episode_index| (episode_index, calm_frames.clone()))
        .collect();
    episodes.push((5, jerky_frames));

    let world = build_world(&pooled_vectors, |root| {
        write_dataset_with_actions(root, &episodes);
    })
    .await;

    let report = dataset_consistency(
        &world.index,
        Some(&world.dataset),
        &ConsistencyParams::default(),
    )
    .await
    .expect("consistency report");

    assert!(report.trajectory_available, "the dataset declares `action`");
    assert!(
        report.visual_consistency > 0.999,
        "identical pooled vectors are visually consistent"
    );
    // Exactly one of six episodes is flagged, so the trajectory axis drops.
    assert!((report.trajectory_consistency - 5.0 / 6.0).abs() < 1e-6);
    assert!(report.overall_consistency < report.visual_consistency);

    let top_outlier = &report.least_consistent[0];
    assert_eq!(
        top_outlier.episode_index, 5,
        "the jerky/long episode ranks most-inconsistent: {:?}",
        report.least_consistent
    );
    assert!(
        top_outlier
            .trajectory_flags
            .contains(&ConsistencyMetric::Duration),
        "the long episode is a duration outlier: {top_outlier:?}"
    );
    assert!(
        top_outlier
            .trajectory_flags
            .contains(&ConsistencyMetric::Jerk),
        "the jerky episode is a jerk outlier: {top_outlier:?}"
    );
}

#[tokio::test]
async fn trajectory_axis_splits_a_shared_multi_episode_file_correctly() {
    // Eight episodes (>= MIN_EPISODES_FOR_IQR) whose action rows ALL live in one
    // shared data parquet — the v3 layout where the trajectory read must scan
    // that file exactly once and split its rows by episode_index. A regression
    // guard for the single-scan-per-file batch read: if rows were mis-split, the
    // calm episodes would pick up the outlier's motion and the flagged fraction
    // (and ranking) would drift.
    let pooled_vectors: Vec<(u32, Vec<f32>)> = (0..8)
        .map(|episode_index| (episode_index, unit(&[1.0, 0.0, 0.0])))
        .collect();

    // Seven calm episodes (steady 5-frame motion) plus one long, jerky outlier.
    // Frame indices are tiny, so the f32 casts are exact.
    #[allow(clippy::cast_precision_loss)]
    let calm_frames: Vec<Vec<f32>> = (0..5).map(|frame| vec![0.1 * frame as f32, 0.0]).collect();
    #[allow(clippy::cast_precision_loss)]
    let jerky_frames: Vec<Vec<f32>> = (0..30)
        .map(|frame| vec![(frame % 2) as f32 * 5.0, 0.0])
        .collect();
    let mut episodes: Vec<(u32, Vec<Vec<f32>>)> = (0..7)
        .map(|episode_index| (episode_index, calm_frames.clone()))
        .collect();
    episodes.push((7, jerky_frames));

    let world = build_world(&pooled_vectors, |root| {
        write_dataset_with_actions(root, &episodes);
    })
    .await;

    let report = dataset_consistency(
        &world.index,
        Some(&world.dataset),
        &ConsistencyParams::default(),
    )
    .await
    .expect("consistency report");

    assert!(
        report.trajectory_available,
        "8 measured episodes clears MIN_EPISODES_FOR_IQR"
    );
    // Exactly one of eight episodes is flagged, so rows were split per-episode.
    assert!(
        (report.trajectory_consistency - 7.0 / 8.0).abs() < 1e-6,
        "expected exactly one flagged episode, got trajectory_consistency {}",
        report.trajectory_consistency
    );
    // The single genuine outlier is the jerky/long episode; the calm episodes,
    // having received their own rows, raise no flags at all.
    assert_eq!(report.least_consistent.len(), 1, "only one genuine outlier");
    assert_eq!(report.least_consistent[0].episode_index, 7);
    assert!(
        report.least_consistent[0]
            .trajectory_flags
            .contains(&ConsistencyMetric::Duration)
            && report.least_consistent[0]
                .trajectory_flags
                .contains(&ConsistencyMetric::Jerk),
        "the outlier is flagged on duration and jerk: {:?}",
        report.least_consistent[0]
    );
}

#[tokio::test]
async fn visual_endpoint_axis_flags_an_off_start_view_from_a_single_camera() {
    let world = build_visual_endpoint_world(&["observation.images.only"]).await;
    let report = dataset_consistency(
        &world.index,
        Some(&world.dataset),
        &ConsistencyParams::default(),
    )
    .await
    .expect("consistency report");

    assert!(
        report.endpoint_available,
        "eight episodes carry first/last frames, clearing the fence"
    );
    let episode3 = report
        .least_consistent
        .iter()
        .find(|episode| episode.episode_index == 3)
        .expect("the off-start-view episode must surface");
    assert!(
        episode3
            .endpoint_flags
            .contains(&ConsistencyMetric::VisualStart),
        "single-camera pooling must flag visual_start: {:?}",
        episode3.endpoint_flags
    );
    assert!(
        !episode3
            .endpoint_flags
            .contains(&ConsistencyMetric::VisualEnd),
        "the last frames all agree, so visual_end must not flag"
    );
}

#[tokio::test]
async fn visual_endpoint_axis_pools_an_off_start_view_across_cameras() {
    // Both cameras' FIRST frame point the off direction, so the mean+renormalize
    // pooling across cameras still yields an off first vector for episode 3.
    let world =
        build_visual_endpoint_world(&["observation.images.left", "observation.images.right"]).await;
    let report = dataset_consistency(
        &world.index,
        Some(&world.dataset),
        &ConsistencyParams::default(),
    )
    .await
    .expect("consistency report");

    assert!(report.endpoint_available);
    let episode3 = report
        .least_consistent
        .iter()
        .find(|episode| episode.episode_index == 3)
        .expect("the off-start-view episode must surface");
    assert!(
        episode3
            .endpoint_flags
            .contains(&ConsistencyMetric::VisualStart),
        "multi-camera pooling must flag visual_start: {:?}",
        episode3.endpoint_flags
    );
    assert!(
        !episode3
            .endpoint_flags
            .contains(&ConsistencyMetric::VisualEnd)
    );
}

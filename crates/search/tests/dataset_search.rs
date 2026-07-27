//! Behavior tests for [`search_datasets`] over FABRICATED small indexes in
//! tempdirs: a hand-written `frames` `LanceDB` table (plus the episode-metadata
//! sidecar table search enriches from) gives exact control over each frame's
//! cosine to the query, so dataset ranking, the episode -> dataset blend,
//! matching-episode counts, evidence truncation, `min_score` dropping, and
//! `limit_datasets` truncation can be asserted precisely without a fixture
//! dataset or an embedding pipeline.
//!
//! Needs no fixture and no network (deterministic mock provider); runs fully in
//! tempdirs.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use arrow_array::types::Float32Type;
use arrow_array::{FixedSizeListArray, Float32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use pareto_embed::{EmbeddingProvider, MockEmbedder};
use pareto_index::{
    EPISODE_METADATA_TABLE, EpisodeMeta, FRAMES_TABLE, IndexEpisodeMeta, IndexManifest,
    OpenedIndex, episode_metadata_record_batch,
};
use pareto_search::{DatasetSearchOptions, SearchParams, SearchTarget, search_datasets};

const MOCK_MODEL_ID: &str = "mock/deterministic-v1";
const QUERY_TEXT: &str = "pink lego brick";
const DATASET_FPS: f64 = 30.0;
const FRAMES_PER_EPISODE: i64 = 5;
const EPISODE_TASK: &str = "pick the brick";

/// One fabricated index, kept with its temp directory so the borrowed
/// `SearchTarget`s stay valid for the whole search.
struct FabricatedDataset {
    dataset_id: String,
    _index_temp_dir: tempfile::TempDir,
    index: OpenedIndex,
}

impl FabricatedDataset {
    fn target(&self) -> SearchTarget<'_> {
        SearchTarget {
            dataset_id: self.dataset_id.clone(),
            index: &self.index,
        }
    }
}

/// Whether a fabricated index carries the episode-metadata sidecar table.
/// [`MetadataSidecar::Absent`] fabricates an index that cannot enrich any
/// episode, exercising the skip-with-warning path.
#[derive(Clone, Copy, PartialEq)]
enum MetadataSidecar {
    Written,
    Absent,
}

/// One frame to write into a fabricated index: which episode it belongs to, the
/// exact cosine it should have to the (normalized) query embedding, and the
/// denormalized task text (so the `task_contains` filter can be exercised).
struct FrameSpec {
    episode_index: u32,
    cosine_to_query: f32,
    task: &'static str,
}

/// Opens a local [`pareto_storage::Storage`] rooted at a fabricated index dir,
/// as the index crate now requires.
fn open_index_storage(index_dir: &std::path::Path) -> pareto_storage::Storage {
    let root = pareto_storage::parse_storage_root(index_dir.to_str().expect("utf-8 index dir"))
        .expect("parse index root");
    pareto_storage::Storage::open(&root, &pareto_storage::GcsAuth::Default)
        .expect("open index storage")
}

/// Builds a fabricated index whose single frame per episode has the requested
/// cosine to `query_unit`, with the episode-metadata sidecar written.
async fn fabricate_dataset(
    dataset_id: &str,
    model_id: &str,
    query_unit: &[f32],
    orthogonal_unit: &[f32],
    frames: &[FrameSpec],
) -> FabricatedDataset {
    fabricate_dataset_with_sidecar_choice(
        dataset_id,
        model_id,
        query_unit,
        orthogonal_unit,
        frames,
        MetadataSidecar::Written,
    )
    .await
}

async fn fabricate_dataset_with_sidecar_choice(
    dataset_id: &str,
    model_id: &str,
    query_unit: &[f32],
    orthogonal_unit: &[f32],
    frames: &[FrameSpec],
    metadata_sidecar: MetadataSidecar,
) -> FabricatedDataset {
    let mut episode_indices: Vec<u32> = frames.iter().map(|frame| frame.episode_index).collect();
    episode_indices.sort_unstable();
    episode_indices.dedup();

    let index_temp_dir = tempfile::tempdir().expect("index tempdir");
    let index_dir = index_temp_dir.path().join("index");
    std::fs::create_dir_all(&index_dir).expect("create index dir");
    write_manifest(&index_dir, model_id, query_unit.len(), &episode_indices);
    write_frames_table(&index_dir, query_unit, orthogonal_unit, frames).await;
    if metadata_sidecar == MetadataSidecar::Written {
        write_episode_metadata_sidecar(&index_dir, &episode_indices).await;
    }
    let index = OpenedIndex::open(open_index_storage(&index_dir))
        .await
        .expect("open fabricated index");

    FabricatedDataset {
        dataset_id: dataset_id.to_owned(),
        _index_temp_dir: index_temp_dir,
        index,
    }
}

fn write_manifest(index_dir: &Path, model_id: &str, dimension: usize, episode_indices: &[u32]) {
    let published_episode_count = u32::try_from(episode_indices.len()).expect("episode count");
    let manifest = IndexManifest {
        version: pareto_index::SUPPORTED_MANIFEST_VERSION,
        dataset_root: Path::new("/fabricated/dataset").to_path_buf(),
        embedding_model_id: model_id.to_owned(),
        embedding_dimension: dimension,
        sample_fps: 1.0,
        frame_max_dim: 512,
        preview_height: 360,
        cameras_indexed: vec!["observation.images.synthetic".to_owned()],
        total_episodes: published_episode_count,
        total_frames_indexed: u64::try_from(episode_indices.len()).expect("frame count"),
        created_at_unix_secs: 1_760_000_000,
        // A checkpoint with one not-yet-published episode, mimicking an
        // in-progress build.
        publication_state: pareto_index::IndexPublicationState::Checkpoint {
            target_total_episodes: published_episode_count + 1,
        },
    };
    std::fs::write(
        index_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).expect("manifest json"),
    )
    .expect("write manifest");
}

/// Writes the denormalized episode-metadata sidecar table search enriches
/// from: the dataset fps row plus one row per published episode.
async fn write_episode_metadata_sidecar(index_dir: &Path, episode_indices: &[u32]) {
    let episodes: Vec<EpisodeMeta> = episode_indices
        .iter()
        .map(|episode_index| EpisodeMeta {
            episode_index: *episode_index,
            tasks: vec![EPISODE_TASK.to_owned()],
            length_frames: u64::try_from(FRAMES_PER_EPISODE).expect("episode length"),
            cameras: vec!["observation.images.synthetic".to_owned()],
            depth_cameras: Vec::new(),
            preview_renditions: BTreeMap::new(),
            representative_preview_frames: Vec::new(),
        })
        .collect();
    let sidecar = IndexEpisodeMeta {
        fps: DATASET_FPS,
        episodes,
    };
    let batch = episode_metadata_record_batch(&sidecar).expect("episode metadata batch");
    let index_dir_text = index_dir.to_str().expect("utf8 index dir");
    let connection = lancedb::connect(index_dir_text)
        .execute()
        .await
        .expect("connect");
    connection
        .create_table(EPISODE_METADATA_TABLE, batch)
        .execute()
        .await
        .expect("create episode metadata table");
}

async fn write_frames_table(
    index_dir: &Path,
    query_unit: &[f32],
    orthogonal_unit: &[f32],
    frames: &[FrameSpec],
) {
    let dimension = i32::try_from(query_unit.len()).expect("dimension");
    let frame_ids: Vec<String> = frames
        .iter()
        .map(|frame| {
            format!(
                "ep{:05}-observation-images-synthetic-00000",
                frame.episode_index
            )
        })
        .collect();
    let episode_indices: Vec<i64> = frames
        .iter()
        .map(|frame| i64::from(frame.episode_index))
        .collect();
    let cameras: Vec<String> = frames
        .iter()
        .map(|_| "observation.images.synthetic".to_owned())
        .collect();
    let t_secs: Vec<f32> = frames.iter().map(|_| 0.0).collect();
    let frame_indices: Vec<i64> = frames.iter().map(|_| 0).collect();
    let tasks: Vec<String> = frames.iter().map(|frame| frame.task.to_owned()).collect();
    let vectors: Vec<Option<Vec<Option<f32>>>> = frames
        .iter()
        .map(|frame| {
            Some(
                frame_vector_with_cosine(query_unit, orthogonal_unit, frame.cosine_to_query)
                    .into_iter()
                    .map(Some)
                    .collect(),
            )
        })
        .collect();

    let batch = RecordBatch::try_new(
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
    .expect("frames batch");

    let index_dir_text = index_dir.to_str().expect("utf8 index dir");
    let connection = lancedb::connect(index_dir_text)
        .execute()
        .await
        .expect("connect");
    connection
        .create_table(FRAMES_TABLE, batch)
        .execute()
        .await
        .expect("create frames table");
}

fn frames_schema(dimension: i32) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("frame_id", DataType::Utf8, false),
        Field::new("episode_index", DataType::Int64, false),
        Field::new("camera", DataType::Utf8, false),
        Field::new("t_sec", DataType::Float32, false),
        Field::new("frame_index", DataType::Int64, false),
        Field::new("task", DataType::Utf8, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dimension,
            ),
            true,
        ),
    ]))
}

/// A unit vector whose dot product with `query_unit` is exactly `cosine`.
fn frame_vector_with_cosine(query_unit: &[f32], orthogonal_unit: &[f32], cosine: f32) -> Vec<f32> {
    let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
    query_unit
        .iter()
        .zip(orthogonal_unit)
        .map(|(query_component, orthogonal_component)| {
            cosine * query_component + sine * orthogonal_component
        })
        .collect()
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(left_component, right_component)| left_component * right_component)
        .sum()
}

fn l2_normalized(vector: &[f32]) -> Vec<f32> {
    let norm = dot(vector, vector).sqrt();
    vector.iter().map(|component| component / norm).collect()
}

/// The normalized query embedding, plus a unit vector orthogonal to it.
async fn query_and_orthogonal_units() -> (Vec<f32>, Vec<f32>) {
    let query_unit = l2_normalized(
        &MockEmbedder::new()
            .embed_text(QUERY_TEXT)
            .await
            .expect("embed query"),
    );
    let mut orthogonal_raw = vec![0.0_f32; query_unit.len()];
    orthogonal_raw[0] = 1.0;
    let projection = query_unit[0];
    for (orthogonal_component, query_component) in orthogonal_raw.iter_mut().zip(&query_unit) {
        *orthogonal_component -= projection * query_component;
    }
    (query_unit, l2_normalized(&orthogonal_raw))
}

fn assert_close(actual: f32, expected: f32, context: &str) {
    assert!(
        (actual - expected).abs() < 1e-3,
        "{context}: expected {expected}, got {actual}"
    );
}

fn frame(episode_index: u32, cosine_to_query: f32) -> FrameSpec {
    FrameSpec {
        episode_index,
        cosine_to_query,
        task: EPISODE_TASK,
    }
}

fn search_params() -> SearchParams<DatasetSearchOptions> {
    SearchParams {
        query: QUERY_TEXT.to_owned(),
        frames_per_episode: 3,
        candidate_frames: 100,
        camera: None,
        task_contains: None,
        task_exact: None,
        min_score: None,
        ranking: DatasetSearchOptions {
            limit_datasets: 20,
            episodes_per_dataset: 3,
        },
    }
}

#[tokio::test]
async fn datasets_are_ranked_by_their_best_episode_blend() {
    let (query_unit, orthogonal_unit) = query_and_orthogonal_units().await;
    // Each episode has a single frame, so its episode score equals that frame's
    // cosine (0.7 * c + 0.3 * c = c). The dataset score then blends the
    // episode scores: 0.7 * max + 0.3 * mean(top 3).
    let strong = fabricate_dataset(
        "strong",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[frame(0, 0.9), frame(1, 0.6), frame(2, 0.3)],
    )
    .await;
    let weak = fabricate_dataset(
        "weak",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[frame(0, 0.4), frame(1, 0.2)],
    )
    .await;

    let targets = [strong.target(), weak.target()];
    let results = search_datasets(&targets, &MockEmbedder::new(), &search_params())
        .await
        .expect("search datasets");

    assert_eq!(results.total_dataset_hits, 2);
    let ranked: Vec<&str> = results
        .datasets
        .iter()
        .map(|hit| hit.dataset.as_str())
        .collect();
    assert_eq!(
        ranked,
        ["strong", "weak"],
        "datasets must be ranked by their blended dataset score"
    );

    // strong: 0.7 * 0.9 + 0.3 * mean(0.9, 0.6, 0.3) = 0.63 + 0.18 = 0.81.
    assert_close(results.datasets[0].score, 0.81, "strong dataset score");
    // weak: 0.7 * 0.4 + 0.3 * mean(0.4, 0.2) = 0.28 + 0.09 = 0.37.
    assert_close(results.datasets[1].score, 0.37, "weak dataset score");

    // matching_episode_count reflects every episode with a frame hit.
    assert_eq!(results.datasets[0].matching_episode_count, 3);
    assert_eq!(results.datasets[1].matching_episode_count, 2);
}

#[tokio::test]
async fn evidence_episodes_are_the_best_and_truncated_to_episodes_per_dataset() {
    let (query_unit, orthogonal_unit) = query_and_orthogonal_units().await;
    let dataset = fabricate_dataset(
        "ds",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[frame(0, 0.9), frame(1, 0.6), frame(2, 0.3), frame(3, 0.1)],
    )
    .await;

    let mut params = search_params();
    params.ranking.episodes_per_dataset = 2;
    let results = search_datasets(&[dataset.target()], &MockEmbedder::new(), &params)
        .await
        .expect("search datasets");

    let hit = &results.datasets[0];
    // All four episodes matched, but only the best two are kept as evidence.
    assert_eq!(hit.matching_episode_count, 4);
    let evidence: Vec<u32> = hit.episodes.iter().map(|ep| ep.episode_index).collect();
    assert_eq!(
        evidence,
        [0, 1],
        "evidence must be the best `episodes_per_dataset` episodes, best first"
    );
    for episode in &hit.episodes {
        assert!(!episode.frames.is_empty(), "evidence episodes carry frames");
    }

    // The dataset score still blends the true top three even though only two
    // evidence episodes are returned:
    // 0.7 * 0.9 + 0.3 * mean(0.9, 0.6, 0.3) = 0.81.
    assert_close(hit.score, 0.81, "score uses top-3 not just evidence");
}

#[tokio::test]
async fn frames_per_episode_truncates_evidence_frames() {
    let (query_unit, orthogonal_unit) = query_and_orthogonal_units().await;
    let dataset = fabricate_dataset(
        "ds",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        // One episode (0) with three frames; another (1) with one.
        &[frame(0, 0.9), frame(0, 0.7), frame(0, 0.5), frame(1, 0.4)],
    )
    .await;

    let mut params = search_params();
    params.frames_per_episode = 2;
    let results = search_datasets(&[dataset.target()], &MockEmbedder::new(), &params)
        .await
        .expect("search datasets");

    let top_episode = &results.datasets[0].episodes[0];
    assert_eq!(top_episode.episode_index, 0);
    assert_eq!(
        top_episode.frames.len(),
        2,
        "each evidence episode keeps at most frames_per_episode frames"
    );
}

#[tokio::test]
async fn min_score_drops_weak_datasets() {
    let (query_unit, orthogonal_unit) = query_and_orthogonal_units().await;
    let strong = fabricate_dataset(
        "strong",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[frame(0, 0.9)],
    )
    .await;
    let weak = fabricate_dataset(
        "weak",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[frame(0, 0.2)],
    )
    .await;

    let mut params = search_params();
    params.min_score = Some(0.5);
    let targets = [strong.target(), weak.target()];
    let results = search_datasets(&targets, &MockEmbedder::new(), &params)
        .await
        .expect("search datasets");

    let ranked: Vec<&str> = results
        .datasets
        .iter()
        .map(|hit| hit.dataset.as_str())
        .collect();
    assert_eq!(ranked, ["strong"], "the below-threshold dataset is dropped");
    assert_eq!(
        results.total_dataset_hits, 2,
        "total counts every dataset with a match, before min_score"
    );
}

#[tokio::test]
async fn limit_datasets_truncates_to_the_best() {
    let (query_unit, orthogonal_unit) = query_and_orthogonal_units().await;
    let high = fabricate_dataset(
        "high",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[frame(0, 0.9)],
    )
    .await;
    let mid = fabricate_dataset(
        "mid",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[frame(0, 0.6)],
    )
    .await;
    let low = fabricate_dataset(
        "low",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[frame(0, 0.3)],
    )
    .await;

    let mut params = search_params();
    params.ranking.limit_datasets = 2;
    let targets = [mid.target(), low.target(), high.target()];
    let results = search_datasets(&targets, &MockEmbedder::new(), &params)
        .await
        .expect("search datasets");

    assert_eq!(
        results.total_dataset_hits, 3,
        "total counts all matching datasets regardless of the limit"
    );
    let ranked: Vec<&str> = results
        .datasets
        .iter()
        .map(|hit| hit.dataset.as_str())
        .collect();
    assert_eq!(
        ranked,
        ["high", "mid"],
        "the limit keeps the two best datasets"
    );
}

#[tokio::test]
async fn a_dataset_whose_episodes_do_not_match_is_dropped() {
    let (query_unit, orthogonal_unit) = query_and_orthogonal_units().await;
    let matching = fabricate_dataset(
        "matching",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[FrameSpec {
            episode_index: 0,
            cosine_to_query: 0.9,
            task: "pick the pink brick",
        }],
    )
    .await;
    let unrelated = fabricate_dataset(
        "unrelated",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[FrameSpec {
            episode_index: 0,
            cosine_to_query: 0.9,
            task: "fold the towel",
        }],
    )
    .await;

    // The task filter removes every frame of `unrelated`, so it has no matching
    // episode and must be dropped entirely.
    let mut params = search_params();
    params.task_contains = Some("brick".to_owned());
    let targets = [matching.target(), unrelated.target()];
    let results = search_datasets(&targets, &MockEmbedder::new(), &params)
        .await
        .expect("search datasets");

    assert_eq!(results.total_dataset_hits, 1);
    let ranked: Vec<&str> = results
        .datasets
        .iter()
        .map(|hit| hit.dataset.as_str())
        .collect();
    assert_eq!(
        ranked,
        ["matching"],
        "a dataset with no matching episode after filters is dropped"
    );
}

#[tokio::test]
async fn without_a_metadata_sidecar_every_episode_is_skipped() {
    // An index without the metadata sidecar cannot enrich any episode, so all
    // are skipped (forward-compat) and the dataset drops out with zero
    // matching episodes.
    let (query_unit, orthogonal_unit) = query_and_orthogonal_units().await;
    let dataset = fabricate_dataset_with_sidecar_choice(
        "ds",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[frame(0, 0.9), frame(1, 0.6)],
        MetadataSidecar::Absent,
    )
    .await;

    let results = search_datasets(&[dataset.target()], &MockEmbedder::new(), &search_params())
        .await
        .expect("search must not error when episodes are unenrichable");

    assert_eq!(
        results.total_dataset_hits, 0,
        "without a metadata sidecar, every episode is skipped"
    );
    assert!(results.datasets.is_empty());
}

#[tokio::test]
async fn empty_target_list_yields_empty_results() {
    let results = search_datasets(&[], &MockEmbedder::new(), &search_params())
        .await
        .expect("empty target list is not an error");
    assert_eq!(results.total_dataset_hits, 0);
    assert!(results.datasets.is_empty());
    assert_eq!(results.query, QUERY_TEXT);
}

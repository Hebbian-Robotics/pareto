//! Behavior tests for [`search_across`] over FABRICATED small indexes in
//! tempdirs: a hand-written `frames` `LanceDB` table (plus the episode-metadata
//! sidecar table search enriches from) gives exact control over each frame's
//! cosine to the query, so cross-dataset merging, global ranking, dataset
//! tagging, limit truncation, and model-marriage enforcement can be asserted
//! precisely without a fixture dataset or an embedding pipeline.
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
use pareto_search::{EpisodeSearchOptions, SearchError, SearchParams, SearchTarget, search_across};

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

/// One frame to write into a fabricated index: which episode it belongs to and
/// the exact cosine it should have to the (normalized) query embedding.
struct FrameSpec {
    episode_index: u32,
    cosine_to_query: f32,
}

/// Builds a fabricated dataset + index whose single frame per episode has the
/// requested cosine to `query_unit`.
/// Opens a local [`pareto_storage::Storage`] rooted at a fabricated index dir,
/// as the index crate now requires.
fn open_index_storage(index_dir: &Path) -> pareto_storage::Storage {
    let root = pareto_storage::parse_storage_root(index_dir.to_str().expect("utf-8 index dir"))
        .expect("parse index root");
    pareto_storage::Storage::open(&root, &pareto_storage::GcsAuth::Default)
        .expect("open index storage")
}

async fn fabricate_dataset(
    dataset_id: &str,
    model_id: &str,
    query_unit: &[f32],
    orthogonal_unit: &[f32],
    frames: &[FrameSpec],
) -> FabricatedDataset {
    let mut episode_indices: Vec<u32> = frames.iter().map(|frame| frame.episode_index).collect();
    episode_indices.sort_unstable();
    episode_indices.dedup();

    let index_temp_dir = tempfile::tempdir().expect("index tempdir");
    let index_dir = index_temp_dir.path().join("index");
    std::fs::create_dir_all(&index_dir).expect("create index dir");
    write_manifest(&index_dir, model_id, query_unit.len(), &episode_indices);
    write_frames_table(&index_dir, query_unit, orthogonal_unit, frames).await;
    write_episode_metadata_sidecar(&index_dir, &episode_indices).await;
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
    let tasks: Vec<String> = frames.iter().map(|_| EPISODE_TASK.to_owned()).collect();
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

/// A unit vector whose dot product with `query_unit` is exactly `cosine`:
/// `cosine * query_unit + sqrt(1 - cosine^2) * orthogonal_unit`, valid because
/// the two basis vectors are unit-length and orthogonal.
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

/// The normalized query embedding, plus a unit vector orthogonal to it (built
/// by removing the first-axis component's projection). Together they let a
/// frame be given any exact cosine to the query.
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

fn search_params() -> SearchParams<EpisodeSearchOptions> {
    SearchParams {
        query: QUERY_TEXT.to_owned(),
        frames_per_episode: 5,
        candidate_frames: 100,
        camera: None,
        task_contains: None,
        task_exact: None,
        min_score: None,
        ranking: EpisodeSearchOptions {
            limit_episodes: 20,
            episode_indices: None,
            episode_indices_by_dataset: None,
        },
    }
}

#[tokio::test]
async fn search_across_merges_and_ranks_episodes_from_every_dataset() {
    let (query_unit, orthogonal_unit) = query_and_orthogonal_units().await;
    let dataset_a = fabricate_dataset(
        "ds-a",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[
            FrameSpec {
                episode_index: 0,
                cosine_to_query: 0.9,
            },
            FrameSpec {
                episode_index: 1,
                cosine_to_query: 0.5,
            },
        ],
    )
    .await;
    let dataset_b = fabricate_dataset(
        "ds-b",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[
            FrameSpec {
                episode_index: 0,
                cosine_to_query: 0.7,
            },
            FrameSpec {
                episode_index: 1,
                cosine_to_query: 0.3,
            },
        ],
    )
    .await;

    let targets = [dataset_a.target(), dataset_b.target()];
    let results = search_across(&targets, &MockEmbedder::new(), &search_params())
        .await
        .expect("search across two datasets");

    // Both datasets' frames fall within this test's candidate budget (100 >> 4).
    assert_eq!(results.total_frame_hits, 4, "one frame per episode, summed");

    // Ranked GLOBALLY by score, interleaving the two datasets, each episode
    // tagged with the dataset it came from. Single-frame episodes score
    // exactly their frame cosine (0.7 * c + 0.3 * c = c).
    let ranked: Vec<(&str, u32)> = results
        .episodes
        .iter()
        .map(|episode| (episode.dataset.as_str(), episode.episode_index))
        .collect();
    assert_eq!(
        ranked,
        [("ds-a", 0), ("ds-b", 0), ("ds-a", 1), ("ds-b", 1)],
        "episodes must be ranked by score across BOTH datasets"
    );
    assert_close(results.episodes[0].score, 0.9, "ds-a episode 0");
    assert_close(results.episodes[1].score, 0.7, "ds-b episode 0");
    assert_close(results.episodes[2].score, 0.5, "ds-a episode 1");
    assert_close(results.episodes[3].score, 0.3, "ds-b episode 1");

    // Every evidence frame inherits its episode's dataset via that episode.
    for episode in &results.episodes {
        assert!(!episode.frames.is_empty());
        for frame in &episode.frames {
            assert_eq!(frame.episode_index, episode.episode_index);
        }
    }
}

#[tokio::test]
async fn limit_episodes_keeps_the_global_top_across_datasets() {
    let (query_unit, orthogonal_unit) = query_and_orthogonal_units().await;
    let dataset_a = fabricate_dataset(
        "ds-a",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[
            FrameSpec {
                episode_index: 0,
                cosine_to_query: 0.9,
            },
            FrameSpec {
                episode_index: 1,
                cosine_to_query: 0.5,
            },
        ],
    )
    .await;
    let dataset_b = fabricate_dataset(
        "ds-b",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[FrameSpec {
            episode_index: 0,
            cosine_to_query: 0.7,
        }],
    )
    .await;

    let targets = [dataset_a.target(), dataset_b.target()];
    let mut params = search_params();
    params.ranking.limit_episodes = 2;
    let results = search_across(&targets, &MockEmbedder::new(), &params)
        .await
        .expect("limited search across");

    // The frame count is unaffected by the episode limit.
    assert_eq!(results.total_frame_hits, 3);
    let ranked: Vec<(&str, u32)> = results
        .episodes
        .iter()
        .map(|episode| (episode.dataset.as_str(), episode.episode_index))
        .collect();
    assert_eq!(
        ranked,
        [("ds-a", 0), ("ds-b", 0)],
        "limit must keep the two globally-best episodes, not two per dataset"
    );
}

#[tokio::test]
async fn a_single_target_ranks_within_its_own_dataset() {
    let (query_unit, orthogonal_unit) = query_and_orthogonal_units().await;
    let dataset_a = fabricate_dataset(
        "ds-a",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[
            FrameSpec {
                episode_index: 0,
                cosine_to_query: 0.4,
            },
            FrameSpec {
                episode_index: 1,
                cosine_to_query: 0.8,
            },
        ],
    )
    .await;

    let targets = [dataset_a.target()];
    let results = search_across(&targets, &MockEmbedder::new(), &search_params())
        .await
        .expect("single-target search across");
    let ranked: Vec<(&str, u32)> = results
        .episodes
        .iter()
        .map(|episode| (episode.dataset.as_str(), episode.episode_index))
        .collect();
    assert_eq!(ranked, [("ds-a", 1), ("ds-a", 0)]);
}

#[tokio::test]
async fn a_target_with_a_different_embedding_model_is_refused() {
    let (query_unit, orthogonal_unit) = query_and_orthogonal_units().await;
    let compatible = fabricate_dataset(
        "ds-a",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[FrameSpec {
            episode_index: 0,
            cosine_to_query: 0.9,
        }],
    )
    .await;
    let mismatched = fabricate_dataset(
        "ds-other",
        "other/model-v2",
        &query_unit,
        &orthogonal_unit,
        &[FrameSpec {
            episode_index: 0,
            cosine_to_query: 0.9,
        }],
    )
    .await;

    let targets = [compatible.target(), mismatched.target()];
    let error = search_across(&targets, &MockEmbedder::new(), &search_params())
        .await
        .expect_err("a target on a different model must be refused");
    match error {
        SearchError::ModelMismatch {
            index_model,
            provider_model,
        } => {
            assert_eq!(index_model, "other/model-v2");
            assert_eq!(provider_model, MOCK_MODEL_ID);
        }
        other => panic!("expected ModelMismatch, got {other}"),
    }
}

#[tokio::test]
async fn empty_target_list_and_empty_allowlist_yield_empty_results() {
    let no_targets = search_across(&[], &MockEmbedder::new(), &search_params())
        .await
        .expect("empty target list is not an error");
    assert_eq!(no_targets.total_frame_hits, 0);
    assert!(no_targets.episodes.is_empty());

    let (query_unit, orthogonal_unit) = query_and_orthogonal_units().await;
    let dataset_a = fabricate_dataset(
        "ds-a",
        MOCK_MODEL_ID,
        &query_unit,
        &orthogonal_unit,
        &[FrameSpec {
            episode_index: 0,
            cosine_to_query: 0.9,
        }],
    )
    .await;
    let mut params = search_params();
    params.ranking.episode_indices = Some(Vec::new());
    let empty_allowlist = search_across(&[dataset_a.target()], &MockEmbedder::new(), &params)
        .await
        .expect("empty allowlist matches nothing");
    assert_eq!(empty_allowlist.total_frame_hits, 0);
    assert!(empty_allowlist.episodes.is_empty());
}

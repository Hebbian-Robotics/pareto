//! Behavior tests over FABRICATED indexes: a manifest plus hand-written
//! `frames`/`episodes` `LanceDB` tables give exact control over the pooled
//! vectors, so groupings, orderings, and typed errors can be asserted
//! precisely without a fixture dataset or an embedding pipeline.

use std::sync::Arc;

use arrow_array::types::Float32Type;
use arrow_array::{FixedSizeListArray, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use pareto_analytics::{
    AnalyticsError, CoverageProbes, CoverageRelativeThreshold, SimilarityThreshold,
    find_duplicate_episodes, probe_coverage, similar_episodes,
};
use pareto_embed::MockEmbedder;
use pareto_index::{EPISODES_TABLE, FRAMES_TABLE, IndexManifest, OpenedIndex};

const MOCK_MODEL_ID: &str = "mock/deterministic-v1";

struct SyntheticIndex {
    /// Kept alive so the index directory outlives the test.
    _temp_dir: tempfile::TempDir,
    index: OpenedIndex,
}

/// Opens a local [`pareto_storage::Storage`] rooted at a fabricated index dir,
/// as the index crate now requires.
fn open_index_storage(index_dir: &std::path::Path) -> pareto_storage::Storage {
    let root = pareto_storage::parse_storage_root(index_dir.to_str().expect("utf-8 index dir"))
        .expect("parse index root");
    pareto_storage::Storage::open(&root, &pareto_storage::GcsAuth::Default)
        .expect("open index storage")
}

/// Fabricates a complete index directory: manifest, an EMPTY frames table,
/// and an episodes table holding exactly the given all-cameras pooled unit
/// vectors (`ensure_episode_embeddings` sees rows and leaves them untouched).
async fn fabricate_index(
    model_id: &str,
    dimension: usize,
    pooled_vectors: &[(u32, Vec<f32>)],
) -> SyntheticIndex {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let index_dir = temp_dir.path().to_path_buf();

    let manifest = IndexManifest {
        version: pareto_index::SUPPORTED_MANIFEST_VERSION,
        dataset_root: index_dir.join("dataset-that-does-not-exist"),
        embedding_model_id: model_id.to_owned(),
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
    let index_dir_text = index_dir.to_str().expect("utf8 index dir");
    let connection = lancedb::connect(index_dir_text)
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
    let dimension_i32 = i32::try_from(dimension).expect("dimension");
    connection
        .create_empty_table(FRAMES_TABLE, frames_schema(dimension_i32))
        .execute()
        .await
        .expect("create frames table");
    connection
        .create_table(
            EPISODES_TABLE,
            episodes_batch(dimension_i32, pooled_vectors),
        )
        .execute()
        .await
        .expect("create episodes table");

    let index = OpenedIndex::open(open_index_storage(&index_dir))
        .await
        .expect("open index");
    SyntheticIndex {
        _temp_dir: temp_dir,
        index,
    }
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

fn episodes_schema(dimension: i32) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("key", DataType::Utf8, false),
        Field::new("episode_index", DataType::Int64, false),
        Field::new("camera", DataType::Utf8, false),
        Field::new("frame_count", DataType::Int64, false),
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

fn episodes_batch(dimension: i32, pooled_vectors: &[(u32, Vec<f32>)]) -> RecordBatch {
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
        episodes_schema(dimension),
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

fn threshold(value: f32) -> SimilarityThreshold {
    SimilarityThreshold::parse(value).expect("valid threshold")
}

#[tokio::test]
async fn similar_episodes_orders_neighbors_by_cosine_and_excludes_self() {
    let synthetic = fabricate_index(
        MOCK_MODEL_ID,
        4,
        &[
            (0, unit(&[1.0, 0.0, 0.0, 0.0])),
            (1, unit(&[1.0, 0.2, 0.0, 0.0])), // cos to ep0 ~ 0.981
            (2, unit(&[1.0, 1.0, 0.0, 0.0])), // cos to ep0 ~ 0.707
            (3, unit(&[0.0, 1.0, 0.0, 0.0])), // cos to ep0 = 0
        ],
    )
    .await;

    let neighbors = similar_episodes(&synthetic.index, 0, None, None, 10)
        .await
        .expect("similar episodes");
    let neighbor_episodes: Vec<u32> = neighbors
        .iter()
        .map(|neighbor| neighbor.episode_index)
        .collect();
    assert_eq!(neighbor_episodes, [1, 2, 3], "descending cosine order");
    assert!(
        neighbors.iter().all(|neighbor| neighbor.camera == "*"),
        "pooled-row search returns pooled rows"
    );
    let expected_scores = [0.980_58_f32, std::f32::consts::FRAC_1_SQRT_2, 0.0];
    for (neighbor, expected_score) in neighbors.iter().zip(expected_scores) {
        assert!(
            (neighbor.score - expected_score).abs() < 1e-3,
            "episode {} score {} != {expected_score}",
            neighbor.episode_index,
            neighbor.score
        );
    }

    // The limit truncates the SAME ordering.
    let top_two = similar_episodes(&synthetic.index, 0, None, None, 2)
        .await
        .expect("limited similar episodes");
    assert_eq!(top_two.len(), 2);
    assert_eq!(top_two[0], neighbors[0]);
    assert_eq!(top_two[1], neighbors[1]);
}

#[tokio::test]
async fn similar_episodes_rejects_bad_arguments_with_typed_errors() {
    let synthetic = fabricate_index(MOCK_MODEL_ID, 4, &[(0, unit(&[1.0, 0.0, 0.0, 0.0]))]).await;

    let missing_episode = similar_episodes(&synthetic.index, 42, None, None, 5)
        .await
        .expect_err("unknown episode must fail");
    assert!(
        matches!(
            missing_episode,
            AnalyticsError::EpisodeNotFound { episode_index: 42 }
        ),
        "unexpected error: {missing_episode}"
    );

    let zero_limit = similar_episodes(&synthetic.index, 0, None, None, 0)
        .await
        .expect_err("limit 0 must fail");
    assert!(matches!(zero_limit, AnalyticsError::InvalidArgument { .. }));

    // The episode exists but has no per-camera row in this fabricated index.
    let unknown_camera =
        similar_episodes(&synthetic.index, 0, Some("observation.images.up"), None, 5)
            .await
            .expect_err("unknown camera must fail");
    assert!(matches!(
        unknown_camera,
        AnalyticsError::InvalidArgument { .. }
    ));
}

#[tokio::test]
async fn cross_index_similarity_refuses_mismatched_embedding_models() {
    let left = fabricate_index(MOCK_MODEL_ID, 4, &[(0, unit(&[1.0, 0.0, 0.0, 0.0]))]).await;
    let right = fabricate_index("other/model-v2", 4, &[(0, unit(&[1.0, 0.0, 0.0, 0.0]))]).await;

    let similar_refusal = similar_episodes(&left.index, 0, None, Some(&right.index), 5)
        .await
        .expect_err("model mismatch must be refused");
    match similar_refusal {
        AnalyticsError::ModelMismatch {
            left_model,
            right_model,
        } => {
            assert_eq!(left_model, MOCK_MODEL_ID);
            assert_eq!(right_model, "other/model-v2");
        }
        other => panic!("expected ModelMismatch, got {other}"),
    }
}

#[tokio::test]
async fn find_duplicate_episodes_groups_identical_vectors_only() {
    let synthetic = fabricate_index(
        MOCK_MODEL_ID,
        4,
        &[
            (0, unit(&[1.0, 0.0, 0.0, 0.0])),
            (1, unit(&[1.0, 0.0, 0.0, 0.0])),
            (2, unit(&[1.0, 0.0, 0.0, 0.0])),
            (3, unit(&[0.0, 1.0, 0.0, 0.0])),
            (4, unit(&[0.0, 1.0, 0.0, 0.0])),
            (5, unit(&[0.0, 0.0, 1.0, 0.0])),
        ],
    )
    .await;

    let groups = find_duplicate_episodes(&synthetic.index, threshold(0.97))
        .await
        .expect("find duplicates");
    assert_eq!(groups.len(), 2);
    // Sorted by size descending.
    assert_eq!(
        groups[0].episode_indices.iter().collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(groups[1].episode_indices.iter().collect::<Vec<_>>(), [3, 4]);
    for group in &groups {
        assert!((group.mean_pairwise_similarity - 1.0).abs() < 1e-5);
    }
}

#[tokio::test]
async fn find_duplicate_episodes_returns_nothing_below_the_threshold() {
    // Pairwise cosine is exactly 0.9 — below a 0.97 threshold.
    let second = unit(&[0.9, (1.0_f32 - 0.81).sqrt(), 0.0, 0.0]);
    let synthetic = fabricate_index(
        MOCK_MODEL_ID,
        4,
        &[(0, unit(&[1.0, 0.0, 0.0, 0.0])), (1, second)],
    )
    .await;

    let strict_groups = find_duplicate_episodes(&synthetic.index, threshold(0.97))
        .await
        .expect("find duplicates");
    assert!(strict_groups.is_empty());

    // The same pair groups once the threshold drops below 0.9.
    let lenient_groups = find_duplicate_episodes(&synthetic.index, threshold(0.5))
        .await
        .expect("find duplicates");
    assert_eq!(lenient_groups.len(), 1);
    assert_eq!(
        lenient_groups[0].episode_indices.iter().collect::<Vec<_>>(),
        [0, 1]
    );
}

#[tokio::test]
async fn oversized_pairwise_scans_are_refused_with_a_typed_error() {
    let oversized: Vec<(u32, Vec<f32>)> = (0..20_001)
        .map(|episode_index| (episode_index, vec![1.0, 0.0]))
        .collect();
    let synthetic = fabricate_index(MOCK_MODEL_ID, 2, &oversized).await;

    let refusal = find_duplicate_episodes(&synthetic.index, threshold(0.97))
        .await
        .expect_err("oversized scan must be refused");
    assert!(
        matches!(
            refusal,
            AnalyticsError::TooManyEpisodes {
                count: 20_001,
                max: 20_000
            }
        ),
        "unexpected error: {refusal}"
    );
}

#[tokio::test]
async fn probe_coverage_rejects_a_model_mismatch() {
    let provider = MockEmbedder::new();
    let probes = CoverageProbes::try_from(vec!["a cat".to_owned()]).expect("valid probe");

    let mismatched = fabricate_index("other/model-v2", 1408, &[(0, vec![0.0; 1408])]).await;
    let relative_threshold =
        CoverageRelativeThreshold::try_from(0.6).expect("valid relative threshold");
    let mismatch = probe_coverage(&mismatched.index, &provider, &probes, relative_threshold)
        .await
        .expect_err("provider/index model mismatch must fail");
    match mismatch {
        AnalyticsError::ModelMismatch {
            left_model,
            right_model,
        } => {
            assert_eq!(left_model, "other/model-v2");
            assert_eq!(right_model, MOCK_MODEL_ID);
        }
        other => panic!("expected ModelMismatch, got {other}"),
    }
}

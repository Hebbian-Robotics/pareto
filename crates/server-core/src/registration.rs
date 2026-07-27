//! Dataset registration request parsing shared by HTTP admission and workers.

use std::collections::BTreeSet;

use pareto_index::{EpisodeSampleSpec, IndexConfig};
use pareto_lerobot::Dataset;
use pareto_media::PreviewRungHeights;

use crate::dto::RegisterDatasetRequest;
use crate::error::ApiError;

/// Upper bound of the accepted preview clip height (4K UHD).
const MAX_PREVIEW_HEIGHT: u32 = 2160;
/// Upper bound of the accepted h264 CRF (0 = lossless, 51 = worst quality).
const MAX_PREVIEW_CRF: u32 = 51;

/// Registration input after boundary parsing. The executor receives a
/// ready-to-run config rather than raw request primitives whose validity it
/// would have to remember.
#[derive(Debug)]
pub struct ParsedRegistration {
    pub overwrite_requested: bool,
    pub index_config: IndexConfig,
}

/// Parses a registration request into the indexing domain in one pass. Shared
/// by the register handler and the job executor.
///
/// # Errors
///
/// Returns [`ApiError`] when any requested indexing option is invalid for the
/// dataset or this platform.
pub fn parse_registration(
    dataset: &Dataset,
    request: RegisterDatasetRequest,
) -> Result<ParsedRegistration, ApiError> {
    validate_registration_primitives(dataset, &request)?;
    let episode_sample = if let Some(max_per_task) = request.max_episodes_per_task {
        Some(
            EpisodeSampleSpec::per_task(parse_platform_usize(
                "max_episodes_per_task",
                max_per_task,
            )?)
            .map_err(|error| {
                ApiError::bad_request("invalid_max_episodes_per_task", error.to_string())
            })?,
        )
    } else if let Some(max_episodes) = request.max_episodes {
        Some(
            EpisodeSampleSpec::new(
                parse_platform_usize("max_episodes", max_episodes)?,
                request
                    .sample
                    .map(crate::dto::sample_strategy_to_index)
                    .unwrap_or_default(),
            )
            .map_err(|error| ApiError::bad_request("invalid_max_episodes", error.to_string()))?,
        )
    } else {
        None
    };

    let mut index_config = IndexConfig::new();
    index_config.sample_fps = request.sample_fps.unwrap_or(index_config.sample_fps);
    index_config.frame_max_dim = request.frame_max_dim.unwrap_or(index_config.frame_max_dim);
    index_config.preview_heights = request
        .preview_heights
        .unwrap_or(index_config.preview_heights);
    index_config.preview_crf = request.preview_crf.unwrap_or(index_config.preview_crf);
    index_config.cameras = request.cameras;
    index_config.episodes = request.episodes;
    index_config.episode_sample = episode_sample;
    if let Some(embed_concurrency) = request.embed_concurrency {
        index_config.embed_concurrency =
            parse_platform_usize("embed_concurrency", embed_concurrency)?;
    }
    if let Some(media_concurrency) = request.media_concurrency {
        index_config.media_concurrency =
            parse_platform_usize("media_concurrency", media_concurrency)?;
    }
    // `begin_indexing` owns the user-facing overwrite gate. Once admitted, the
    // builder must also remove leftovers from an aborted prior attempt.
    index_config.overwrite = true;

    Ok(ParsedRegistration {
        overwrite_requested: request.overwrite.unwrap_or(false),
        index_config,
    })
}

fn validate_registration_primitives(
    dataset: &Dataset,
    request: &RegisterDatasetRequest,
) -> Result<(), ApiError> {
    if let Some(sample_fps) = request.sample_fps
        && (!sample_fps.is_finite() || sample_fps <= 0.0)
    {
        return Err(ApiError::bad_request(
            "invalid_sample_fps",
            format!("sample_fps must be positive, got {sample_fps}"),
        ));
    }
    if let Some(frame_max_dim) = request.frame_max_dim
        && frame_max_dim < 2
    {
        return Err(ApiError::bad_request(
            "invalid_frame_max_dim",
            format!("frame_max_dim must be at least 2, got {frame_max_dim}"),
        ));
    }
    if let Some(preview_heights) = &request.preview_heights {
        validate_preview_heights(preview_heights)?;
    }
    if let Some(preview_crf) = request.preview_crf
        && preview_crf > MAX_PREVIEW_CRF
    {
        return Err(ApiError::bad_request(
            "invalid_preview_crf",
            format!("preview_crf must be in 0..={MAX_PREVIEW_CRF} (h264), got {preview_crf}"),
        ));
    }
    if let Some(cameras) = &request.cameras {
        if cameras.is_empty() {
            return Err(ApiError::bad_request(
                "invalid_cameras",
                "cameras must be omitted or non-empty",
            ));
        }
        for camera in cameras {
            if !dataset.video_keys().contains(camera) {
                return Err(ApiError::bad_request(
                    "unknown_camera",
                    format!(
                        "camera {camera:?} is not a video key of the dataset (available: {:?})",
                        dataset.video_keys()
                    ),
                ));
            }
        }
    }
    if let Some(episodes) = &request.episodes {
        if episodes.is_empty() {
            return Err(ApiError::bad_request(
                "invalid_episodes",
                "episodes must be omitted or non-empty",
            ));
        }
        for &episode_index in episodes {
            if dataset.episode(episode_index).is_none() {
                return Err(ApiError::bad_request(
                    "unknown_episode",
                    format!("episode {episode_index} not found in the dataset"),
                ));
            }
        }
    }
    if let Some(max_episodes) = request.max_episodes
        && max_episodes < 1
    {
        return Err(ApiError::bad_request(
            "invalid_max_episodes",
            format!("max_episodes must be at least 1, got {max_episodes}"),
        ));
    }
    if let Some(max_episodes_per_task) = request.max_episodes_per_task
        && max_episodes_per_task < 1
    {
        return Err(ApiError::bad_request(
            "invalid_max_episodes_per_task",
            format!("max_episodes_per_task must be at least 1, got {max_episodes_per_task}"),
        ));
    }
    if let Some(embed_concurrency) = request.embed_concurrency
        && embed_concurrency < 1
    {
        return Err(ApiError::bad_request(
            "invalid_embed_concurrency",
            format!("embed_concurrency must be at least 1, got {embed_concurrency}"),
        ));
    }
    if let Some(media_concurrency) = request.media_concurrency
        && media_concurrency < 1
    {
        return Err(ApiError::bad_request(
            "invalid_media_concurrency",
            format!("media_concurrency must be at least 1, got {media_concurrency}"),
        ));
    }
    Ok(())
}

fn parse_platform_usize(parameter_name: &str, value: u32) -> Result<usize, ApiError> {
    usize::try_from(value).map_err(|_| {
        ApiError::bad_request(
            format!("invalid_{parameter_name}"),
            format!("{parameter_name} is too large for this server: {value}"),
        )
    })
}

/// Checks a requested ladder against the API's contract, which is STRICTER
/// than the encoder's: the shared rules (non-empty, even, `>= 2`) come from
/// [`PreviewRungHeights::parse`], and this adds the two an HTTP caller should
/// be told about rather than have silently accommodated — a height above
/// [`MAX_PREVIEW_HEIGHT`] (a resource bound, not a codec one) and a repeated
/// rung (harmless to collapse, but far more likely a typo than an intent).
fn validate_preview_heights(preview_heights: &[u32]) -> Result<(), ApiError> {
    PreviewRungHeights::parse(preview_heights.iter().copied()).map_err(|ladder_error| {
        ApiError::bad_request("invalid_preview_heights", ladder_error.to_string())
    })?;
    let mut seen_heights = BTreeSet::new();
    for &preview_height in preview_heights {
        if preview_height > MAX_PREVIEW_HEIGHT {
            return Err(ApiError::bad_request(
                "invalid_preview_heights",
                format!(
                    "every preview rung must be at most {MAX_PREVIEW_HEIGHT}, got {preview_height}"
                ),
            ));
        }
        if !seen_heights.insert(preview_height) {
            return Err(ApiError::bad_request(
                "invalid_preview_heights",
                format!("duplicate preview rung {preview_height}"),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path as FilePath;
    use std::sync::Arc;

    use arrow_array::builder::{ListBuilder, StringBuilder};
    use arrow_array::{ArrayRef, Int64Array, RecordBatch};
    use axum::http::StatusCode;
    use parquet::arrow::ArrowWriter;

    use super::*;
    use crate::dto::EpisodeSampleStrategyDto;

    fn write_camera_free_dataset_with_episodes(dataset_root: &FilePath, episode_indices: &[i64]) {
        const FRAMES_PER_EPISODE: i64 = 5;
        let meta_dir = dataset_root.join("meta");
        let episodes_chunk_dir = meta_dir.join("episodes").join("chunk-000");
        std::fs::create_dir_all(&episodes_chunk_dir).unwrap();
        let episode_count = i64::try_from(episode_indices.len()).unwrap();
        std::fs::write(
            meta_dir.join("info.json"),
            serde_json::json!({
                "codebase_version": "v3.0",
                "robot_type": "test-arm",
                "total_episodes": episode_count,
                "total_frames": episode_count * FRAMES_PER_EPISODE,
                "fps": 30.0,
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "features": {}
            })
            .to_string(),
        )
        .unwrap();

        let mut tasks_builder = ListBuilder::new(StringBuilder::new());
        for _ in episode_indices {
            tasks_builder.values().append_value("pick the brick");
            tasks_builder.append(true);
        }
        let int64_column = |values: Vec<i64>| Arc::new(Int64Array::from(values)) as ArrayRef;
        let dataset_from_indices: Vec<i64> = (0..episode_count)
            .map(|position| position * FRAMES_PER_EPISODE)
            .collect();
        let dataset_to_indices: Vec<i64> = (0..episode_count)
            .map(|position| (position + 1) * FRAMES_PER_EPISODE)
            .collect();
        let batch = RecordBatch::try_from_iter(vec![
            ("episode_index", int64_column(episode_indices.to_vec())),
            (
                "length",
                int64_column(vec![FRAMES_PER_EPISODE; episode_indices.len()]),
            ),
            ("tasks", Arc::new(tasks_builder.finish()) as ArrayRef),
            ("dataset_from_index", int64_column(dataset_from_indices)),
            ("dataset_to_index", int64_column(dataset_to_indices)),
            (
                "data/chunk_index",
                int64_column(vec![0; episode_indices.len()]),
            ),
            (
                "data/file_index",
                int64_column(vec![0; episode_indices.len()]),
            ),
        ])
        .unwrap();
        let parquet_file =
            std::fs::File::create(episodes_chunk_dir.join("file-000.parquet")).unwrap();
        let mut parquet_writer = ArrowWriter::try_new(parquet_file, batch.schema(), None).unwrap();
        parquet_writer.write(&batch).unwrap();
        parquet_writer.close().unwrap();
    }

    fn write_minimal_camera_free_dataset(dataset_root: &FilePath) {
        write_camera_free_dataset_with_episodes(dataset_root, &[0]);
    }

    fn register_request_with_preview_ladder(
        dataset_root: &FilePath,
        preview_heights: Option<Vec<u32>>,
        preview_crf: Option<u32>,
    ) -> RegisterDatasetRequest {
        RegisterDatasetRequest {
            path: dataset_root.to_string_lossy().into_owned(),
            name: None,
            sample_fps: None,
            frame_max_dim: None,
            preview_heights,
            preview_crf,
            cameras: None,
            episodes: None,
            max_episodes: None,
            sample: None,
            max_episodes_per_task: None,
            embed_concurrency: None,
            media_concurrency: None,
            overwrite: None,
        }
    }

    fn parse_registration_for_test(
        request: RegisterDatasetRequest,
    ) -> Result<ParsedRegistration, ApiError> {
        let dataset_root = FilePath::new(&request.path);
        if !dataset_root.exists() {
            write_minimal_camera_free_dataset(dataset_root);
        }
        let dataset = Dataset::open(dataset_root).expect("open minimal dataset");
        parse_registration(&dataset, request)
    }

    #[test]
    fn registration_parser_enforces_the_preview_ladder_bounds() {
        let workspace = tempfile::tempdir().unwrap();
        let dataset_root = workspace.path().join("tiny_set");
        write_minimal_camera_free_dataset(&dataset_root);
        let dataset = Dataset::open(&dataset_root).expect("open minimal dataset");

        for accepted_ladder in [
            None,
            Some(vec![2]),
            Some(vec![240]),
            Some(vec![360, 720, 1080]),
            Some(vec![2160]),
        ] {
            let request =
                register_request_with_preview_ladder(&dataset_root, accepted_ladder.clone(), None);
            assert!(
                parse_registration(&dataset, request).is_ok(),
                "preview_heights {accepted_ladder:?} must be accepted"
            );
        }
        // Odd/out-of-range rungs and duplicate rungs are rejected.
        for rejected_ladder in [
            vec![],
            vec![0],
            vec![1],
            vec![241],
            vec![2162],
            vec![360, 360],
        ] {
            let request = register_request_with_preview_ladder(
                &dataset_root,
                Some(rejected_ladder.clone()),
                None,
            );
            let refusal = parse_registration(&dataset, request)
                .expect_err(&format!("preview_heights {rejected_ladder:?} rejected"));
            assert_eq!(refusal.status, StatusCode::BAD_REQUEST);
            assert_eq!(refusal.body.code, "invalid_preview_heights");
        }
        // A CRF outside 0..=51 is rejected.
        let bad_crf = register_request_with_preview_ladder(&dataset_root, None, Some(52));
        let refusal = parse_registration(&dataset, bad_crf).expect_err("crf 52 rejected");
        assert_eq!(refusal.body.code, "invalid_preview_crf");
    }

    #[test]
    fn registration_parser_builds_the_preview_ladder_config() {
        let workspace = tempfile::tempdir().unwrap();
        let mut request = register_request_with_preview_ladder(
            &workspace.path().join("tiny_set"),
            Some(vec![240, 480]),
            Some(18),
        );
        request.sample_fps = Some(0.5);
        request.frame_max_dim = Some(256);

        let index_config = parse_registration_for_test(request.clone())
            .expect("valid registration")
            .index_config;
        assert_eq!(index_config.preview_heights, vec![240, 480]);
        assert_eq!(index_config.preview_crf, 18);
        assert!((index_config.sample_fps - 0.5).abs() < f64::EPSILON);
        assert_eq!(index_config.frame_max_dim, 256);
        assert!(index_config.overwrite);

        // Omitted options keep the library defaults.
        request.preview_heights = None;
        request.preview_crf = None;
        let defaulted_config = parse_registration_for_test(request)
            .expect("valid registration")
            .index_config;
        assert_eq!(defaulted_config.preview_heights, vec![480, 720, 1080]);
        assert_eq!(defaulted_config.preview_crf, 20);
    }

    #[test]
    fn registration_parser_builds_the_episode_sample_config() {
        let workspace = tempfile::tempdir().unwrap();
        let mut request =
            register_request_with_preview_ladder(&workspace.path().join("tiny_set"), None, None);

        // No cap requested -> no sampling (index everything).
        assert!(
            parse_registration_for_test(request.clone())
                .expect("valid registration")
                .index_config
                .episode_sample
                .is_none(),
            "an omitted max_episodes must leave sampling off"
        );

        // A cap plus an explicit strategy reaches the build config.
        request.max_episodes = Some(500);
        request.sample = Some(EpisodeSampleStrategyDto::First);
        let capped = parse_registration_for_test(request.clone())
            .expect("valid registration")
            .index_config
            .episode_sample
            .expect("a max_episodes cap must produce a sample spec");
        assert_eq!(capped.max_episodes(), Some(500));
        assert_eq!(
            capped.strategy(),
            Some(pareto_index::EpisodeSampleStrategy::First)
        );

        // A cap with no strategy defaults to stratified-by-task.
        request.sample = None;
        let defaulted = parse_registration_for_test(request.clone())
            .expect("valid registration")
            .index_config
            .episode_sample
            .expect("a max_episodes cap must produce a sample spec");
        assert_eq!(
            defaulted.strategy(),
            Some(pareto_index::EpisodeSampleStrategy::StratifiedByTask),
            "an omitted sample strategy defaults to stratified-by-task"
        );

        // A per-task cap takes precedence over max_episodes/sample.
        request.max_episodes = Some(500);
        request.sample = Some(EpisodeSampleStrategyDto::First);
        request.max_episodes_per_task = Some(5);
        let per_task = parse_registration_for_test(request)
            .expect("valid registration")
            .index_config
            .episode_sample
            .expect("a per-task cap must produce a sample spec");
        assert_eq!(per_task.max_per_task(), Some(5));
        assert_eq!(per_task.max_episodes(), None);
    }

    #[test]
    fn registration_parser_rejects_a_zero_max_episodes() {
        let workspace = tempfile::tempdir().unwrap();
        let dataset_root = workspace.path().join("tiny_set");
        write_minimal_camera_free_dataset(&dataset_root);
        let dataset = Dataset::open(&dataset_root).expect("open minimal dataset");

        let mut request = register_request_with_preview_ladder(&dataset_root, None, None);
        request.max_episodes = Some(0);
        let refusal =
            parse_registration(&dataset, request.clone()).expect_err("max_episodes 0 rejected");
        assert_eq!(refusal.status, StatusCode::BAD_REQUEST);
        assert_eq!(refusal.body.code, "invalid_max_episodes");

        // A positive cap is accepted.
        request.max_episodes = Some(1);
        assert!(parse_registration(&dataset, request).is_ok());
    }

    #[test]
    fn registration_parser_rejects_a_zero_embed_concurrency() {
        let workspace = tempfile::tempdir().unwrap();
        let dataset_root = workspace.path().join("tiny_set");
        write_minimal_camera_free_dataset(&dataset_root);
        let dataset = Dataset::open(&dataset_root).expect("open minimal dataset");

        let mut request = register_request_with_preview_ladder(&dataset_root, None, None);
        request.embed_concurrency = Some(0);
        let refusal = parse_registration(&dataset, request.clone())
            .expect_err("embed_concurrency 0 rejected");
        assert_eq!(refusal.status, StatusCode::BAD_REQUEST);
        assert_eq!(refusal.body.code, "invalid_embed_concurrency");

        // A positive concurrency is accepted.
        request.embed_concurrency = Some(1);
        assert!(parse_registration(&dataset, request).is_ok());
    }

    #[test]
    fn registration_parser_builds_the_embed_concurrency_config() {
        let workspace = tempfile::tempdir().unwrap();
        let mut request =
            register_request_with_preview_ladder(&workspace.path().join("tiny_set"), None, None);

        // Omitted -> the library default of 8 (no behavior change).
        assert_eq!(
            parse_registration_for_test(request.clone())
                .expect("valid registration")
                .index_config
                .embed_concurrency,
            8,
            "an omitted embed_concurrency keeps the library default"
        );

        // A requested concurrency reaches the build config.
        request.embed_concurrency = Some(32);
        assert_eq!(
            parse_registration_for_test(request)
                .expect("valid registration")
                .index_config
                .embed_concurrency,
            32
        );
    }
}

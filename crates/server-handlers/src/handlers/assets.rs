//! `GET /assets/{dataset_id}/{*path}` — thumbnails and preview clips.
//!
//! A plain axum handler (not part of the `OpenAPI` document): asset roots are
//! per-dataset and resolved at request time. The bytes are read from the
//! per-index [`pareto_storage::Storage`] at the key `assets/{path}` (a local
//! file in dev, a `gs://` object in a stateless deploy) and streamed back. A
//! path-component traversal guard keeps requests inside the `assets/` subtree.
//! Cacheability depends on the dataset's runtime state; see
//! [`cache_control_for_runtime_state`].

use std::path::{Component, Path as FilePath};

use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::Response;
use serde::Deserialize;
use pareto_storage::{ByteRangeSpec, ObjectRangeRead, RangeReadOutcome};

use crate::auth::{Authorized, ViewData};
use crate::error::ApiError;
use crate::state::{AppState, DatasetRuntime};

/// Key prefix (relative to the index storage) under which every asset lives.
const ASSETS_KEY_PREFIX: &str = "assets";

/// Asset URLs are POSITIONAL (`thumbs/{frame_id}.jpg`, not content hashes),
/// so a rebuild writes different bytes behind the same path. Long-lived
/// immutable caching is still safe for a completed index because every URL
/// the API hands out carries the index build timestamp as a `?v=`
/// cache-buster (see `crate::dto::asset_url`): a rebuild changes every URL.
const IMMUTABLE_CACHE_CONTROL: &str = "public,max-age=31536000,immutable";

/// While a build is (re)writing objects in place, partially written assets may
/// be served to progress watchers — fine to look at, but nothing may be
/// cached durably mid-build.
const NO_STORE_CACHE_CONTROL: &str = "no-store";

#[derive(Debug, Deserialize)]
pub(crate) struct AssetQueryParams {
    /// Index-build cache buster emitted by every API asset URL.
    #[serde(rename = "v")]
    asset_version: Option<String>,
}

/// Handles `GET /assets/{dataset_id}/{*path}`. The `?v=` cache-buster query
/// parameter appended by `crate::dto::asset_url` identifies the exact opened
/// index build whose storage can be reused without resolving `active.json`
/// again. Missing or malformed versions safely fall back to the active build.
pub(crate) async fn serve_asset(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((dataset_id, asset_path)): Path<(String, String)>,
    Query(query_params): Query<AssetQueryParams>,
) -> Result<Response, ApiError> {
    let dataset = authorization.scoped_dataset_id(&dataset_id)?;
    state.require_dataset(&dataset).await?;
    if !is_safe_relative_asset_path(&asset_path) {
        return Err(ApiError::bad_request(
            "invalid_asset_path",
            "asset path must be relative and free of parent-directory components",
        ));
    }
    let cache_control = cache_control_for_runtime_state(state.runtime_of(&dataset).as_ref());
    let content_type = content_type_for(&asset_path);

    // A `Range` header we cannot parse (or a multi-range request) is treated as
    // absent: RFC 9110 permits a server to ignore Range and return the whole
    // object with `200`.
    let requested_range = headers
        .get(header::RANGE)
        .and_then(|value| value.to_str().ok())
        .and_then(parse_single_byte_range);

    let asset_key = format!("{ASSETS_KEY_PREFIX}/{asset_path}");
    let requested_asset_version = query_params
        .asset_version
        .as_deref()
        .and_then(|version_text| version_text.parse::<u64>().ok());
    let asset_storage = match state
        .cached_index_storage_for_asset_version(&dataset, requested_asset_version)
        .await
    {
        Some(cached_storage) => cached_storage,
        None => state.active_index_storage(&dataset).await?,
    };
    let outcome = asset_storage
        .get_range(&asset_key, requested_range)
        .await
        .map_err(|read_error| {
            ApiError::internal(format!("reading asset {asset_path:?}: {read_error}"))
        })?;

    match outcome {
        RangeReadOutcome::NotFound => Err(asset_not_found(&asset_path)),
        RangeReadOutcome::Unsatisfiable { total_size } => Ok(range_not_satisfiable(total_size)),
        RangeReadOutcome::Read(read) => Ok(asset_response(
            content_type,
            cache_control,
            requested_range.is_some(),
            read,
        )),
    }
}

/// Streams an asset body as `200 OK` (whole object) or `206 Partial Content`
/// (a requested sub-range), always advertising `Accept-Ranges: bytes` so clients
/// know they may seek. The body streams chunk by chunk — the server never holds
/// the whole object in memory.
fn asset_response(
    content_type: &'static str,
    cache_control: &'static str,
    is_range: bool,
    read: ObjectRangeRead,
) -> Response {
    let content_length = if is_range {
        read.end - read.start + 1
    } else {
        read.total_size
    };
    let mut builder = Response::builder()
        .header(header::CONTENT_TYPE, content_type)
        .header(header::CACHE_CONTROL, cache_control)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CONTENT_LENGTH, content_length);
    builder = if is_range {
        builder.status(StatusCode::PARTIAL_CONTENT).header(
            header::CONTENT_RANGE,
            format!("bytes {}-{}/{}", read.start, read.end, read.total_size),
        )
    } else {
        builder.status(StatusCode::OK)
    };
    builder
        .body(Body::from_stream(read.stream))
        .expect("asset response is well-formed")
}

/// A `416 Range Not Satisfiable` carrying the object's total size, per RFC 9110.
fn range_not_satisfiable(total_size: u64) -> Response {
    Response::builder()
        .status(StatusCode::RANGE_NOT_SATISFIABLE)
        .header(header::CONTENT_RANGE, format!("bytes */{total_size}"))
        .body(Body::empty())
        .expect("416 response is well-formed")
}

/// Parses a single-range `Range` header value (`bytes=start-end`, `bytes=start-`,
/// or `bytes=-suffix`) into a [`ByteRangeSpec`]. Returns `None` for a syntax we
/// do not serve — an unknown unit, a multi-range list, or an unparseable bound —
/// so the caller falls back to a whole-object `200`.
fn parse_single_byte_range(header_value: &str) -> Option<ByteRangeSpec> {
    let ranges = header_value.trim().strip_prefix("bytes=")?;
    // Multi-range responses (multipart/byteranges) are not supported.
    if ranges.contains(',') {
        return None;
    }
    let (start_text, end_text) = ranges.split_once('-')?;
    let (start_text, end_text) = (start_text.trim(), end_text.trim());
    match (start_text.is_empty(), end_text.is_empty()) {
        (true, false) => Some(ByteRangeSpec::Suffix {
            length: end_text.parse().ok()?,
        }),
        (false, true) => Some(ByteRangeSpec::From {
            start: start_text.parse().ok()?,
        }),
        (false, false) => Some(ByteRangeSpec::Inclusive {
            start: start_text.parse().ok()?,
            end: end_text.parse().ok()?,
        }),
        (true, true) => None,
    }
}

/// Immutable caching only when the status derives purely from storage (a
/// complete index): a running build is rewriting assets in place, and the
/// leftovers of a failed build will be rewritten by the next attempt, so
/// both runtime states must not be cached durably.
fn cache_control_for_runtime_state(runtime_state: Option<&DatasetRuntime>) -> &'static str {
    match runtime_state {
        None => IMMUTABLE_CACHE_CONTROL,
        Some(DatasetRuntime::Indexing(_) | DatasetRuntime::Failed { .. }) => NO_STORE_CACHE_CONTROL,
    }
}

/// Traversal guard: the decoded path must be relative and every component must
/// be a normal name not containing `..`. Object stores have no symlinks, so
/// this single check fully confines a request to the `assets/` key subtree.
fn is_safe_relative_asset_path(asset_path: &str) -> bool {
    if asset_path.is_empty() {
        return false;
    }
    let path = FilePath::new(asset_path);
    if path.is_absolute() {
        return false;
    }
    path.components().all(|component| match component {
        Component::Normal(component_name) => !component_name.to_string_lossy().contains(".."),
        _ => false,
    })
}

fn asset_not_found(asset_rel_path: &str) -> ApiError {
    ApiError::not_found(
        "asset_not_found",
        format!("no such asset: {asset_rel_path:?}"),
    )
}

fn content_type_for(asset_path: &str) -> &'static str {
    match FilePath::new(asset_path)
        .extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("mp4") => "video/mp4",
        _ => "application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use secrecy::SecretString;
    use pareto_embed::MockEmbedder;
    use pareto_server_core::auth::WriteAccess;

    use super::*;

    fn public_dataset(dataset_id: &str) -> pareto_api_types::ScopedDatasetId {
        super::super::scoped_dataset_id(&pareto_api_types::DataScope::Public, dataset_id)
            .expect("valid test dataset id")
    }

    async fn state_with_fake_dataset(data_dir: &FilePath) -> AppState {
        state_with_fake_dataset_and_access(data_dir, WriteAccess::Open).await
    }

    async fn state_with_fake_dataset_and_access(
        data_dir: &FilePath,
        write_access: WriteAccess,
    ) -> AppState {
        let build_dir = "builds/test";
        std::fs::create_dir_all(data_dir.join("indexes/fake/builds/test/assets/thumbs")).unwrap();
        std::fs::write(
            data_dir.join("indexes/fake/builds/test/assets/thumbs/ok.jpg"),
            [0xFF, 0xD8, 0xFF, 0xE0],
        )
        .unwrap();
        let state = AppState::with_test_write_access(
            data_dir.to_str().expect("utf-8 data dir"),
            Arc::new(MockEmbedder::new()),
            write_access,
        )
        .await
        .expect("open app state");
        let registered_id = state
            .register_dataset_root(
                &pareto_api_types::DataScope::Public,
                FilePath::new("/nonexistent/fake"),
                None,
            )
            .await
            .expect("seed test catalog");
        assert_eq!(registered_id, "fake");
        state
            .index_storage(&public_dataset("fake"))
            .put_json(
                pareto_index::ACTIVE_POINTER_FILE_NAME,
                &pareto_index::ActiveBuildPointer {
                    build_dir: build_dir.to_owned(),
                },
            )
            .await
            .expect("publish test build");
        state
    }

    #[tokio::test]
    async fn cache_control_is_immutable_only_when_the_status_derives_from_disk() {
        let data_dir = tempfile::tempdir().unwrap();
        let state = state_with_fake_dataset(data_dir.path()).await;

        assert_eq!(
            cache_control_for_runtime_state(state.runtime_of(&public_dataset("fake")).as_ref()),
            IMMUTABLE_CACHE_CONTROL,
            "no runtime entry (complete on storage) caches forever"
        );

        let indexing_handle = state.ensure_indexing_handle(
            &public_dataset("fake"),
            crate::state::IngestExecutionIdentity::for_test_first_attempt("asset-job"),
        );
        assert_eq!(
            cache_control_for_runtime_state(state.runtime_of(&public_dataset("fake")).as_ref()),
            NO_STORE_CACHE_CONTROL,
            "assets must not be cached durably mid-build"
        );

        state.finish_indexing_failure(&public_dataset("fake"), &indexing_handle, "boom".to_owned());
        assert_eq!(
            cache_control_for_runtime_state(state.runtime_of(&public_dataset("fake")).as_ref()),
            NO_STORE_CACHE_CONTROL,
            "leftovers of a failed build will be rewritten by the next attempt"
        );

        state.finish_indexing_success(&public_dataset("fake"), &indexing_handle);
        assert_eq!(
            cache_control_for_runtime_state(state.runtime_of(&public_dataset("fake")).as_ref()),
            IMMUTABLE_CACHE_CONTROL
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn assets_are_served_no_store_while_the_dataset_is_indexing() {
        let data_dir = tempfile::tempdir().unwrap();
        let state = state_with_fake_dataset(data_dir.path()).await;
        let router = crate::build_router(state.clone());
        let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let asset_url = format!(
            "http://{}/assets/fake/thumbs/ok.jpg?v=1760000000",
            listener.local_addr().unwrap()
        );
        tokio::spawn(async move { axum::serve(listener, router).await });
        let client = reqwest::Client::new();

        // Complete on storage (no runtime entry): cache forever. The `?v=`
        // cache-buster may also select an already-opened matching build.
        let indexed_response = client.get(&asset_url).send().await.unwrap();
        assert_eq!(indexed_response.status(), 200);
        assert_eq!(
            indexed_response.headers()["cache-control"],
            IMMUTABLE_CACHE_CONTROL
        );

        // Mid-build: watchers may see partial assets, but nothing is cached.
        let _indexing_handle = state.ensure_indexing_handle(
            &public_dataset("fake"),
            crate::state::IngestExecutionIdentity::for_test_first_attempt("asset-job"),
        );
        let indexing_response = client.get(&asset_url).send().await.unwrap();
        assert_eq!(indexing_response.status(), 200);
        assert_eq!(
            indexing_response.headers()["cache-control"],
            NO_STORE_CACHE_CONTROL
        );
    }

    #[test]
    fn safe_path_guard_accepts_normal_asset_paths() {
        assert!(is_safe_relative_asset_path("thumbs/ep00000-cam-00000.jpg"));
        assert!(is_safe_relative_asset_path(
            "previews/ep00003-observation-images-side.mp4"
        ));
    }

    #[test]
    fn safe_path_guard_rejects_traversal_and_absolute_paths() {
        assert!(!is_safe_relative_asset_path("../manifest.json"));
        assert!(!is_safe_relative_asset_path("thumbs/../../manifest.json"));
        assert!(!is_safe_relative_asset_path("/etc/passwd"));
        assert!(!is_safe_relative_asset_path("./thumbs/x.jpg"));
        assert!(!is_safe_relative_asset_path(""));
        assert!(!is_safe_relative_asset_path("thumbs/..hidden../x.jpg"));
    }

    #[test]
    fn parses_the_three_single_range_forms_and_rejects_the_rest() {
        assert_eq!(
            parse_single_byte_range("bytes=2-5"),
            Some(ByteRangeSpec::Inclusive { start: 2, end: 5 })
        );
        assert_eq!(
            parse_single_byte_range("bytes=7-"),
            Some(ByteRangeSpec::From { start: 7 })
        );
        assert_eq!(
            parse_single_byte_range("bytes=-500"),
            Some(ByteRangeSpec::Suffix { length: 500 })
        );
        // Unsupported/invalid: unknown unit, multi-range, empty, non-numeric.
        assert_eq!(parse_single_byte_range("items=0-1"), None);
        assert_eq!(parse_single_byte_range("bytes=0-1,3-4"), None);
        assert_eq!(parse_single_byte_range("bytes=-"), None);
        assert_eq!(parse_single_byte_range("bytes=invalid-range"), None);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn serves_a_partial_range_with_206_and_content_range() {
        let data_dir = tempfile::tempdir().unwrap();
        let state = state_with_fake_dataset_and_access(
            data_dir.path(),
            WriteAccess::from_config(Some(SecretString::from("operator-secret"))),
        )
        .await;
        let router = crate::build_router(state);
        let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let asset_url = format!(
            "http://{}/assets/fake/thumbs/ok.jpg",
            listener.local_addr().unwrap()
        );
        tokio::spawn(async move { axum::serve(listener, router).await });
        let client = reqwest::Client::new();

        // The fixture asset is the 4 bytes [0xFF, 0xD8, 0xFF, 0xE0].
        let ranged = client
            .get(&asset_url)
            .header(reqwest::header::RANGE, "bytes=1-2")
            .send()
            .await
            .unwrap();
        assert_eq!(ranged.status(), 206);
        assert_eq!(ranged.headers()["accept-ranges"], "bytes");
        assert_eq!(ranged.headers()["content-range"], "bytes 1-2/4");
        assert_eq!(ranged.headers()["content-length"], "2");
        assert_eq!(ranged.bytes().await.unwrap().as_ref(), [0xD8, 0xFF]);

        // A whole-object GET still succeeds, now advertising range support.
        let full = client.get(&asset_url).send().await.unwrap();
        assert_eq!(full.status(), 200);
        assert_eq!(full.headers()["accept-ranges"], "bytes");
        assert_eq!(full.headers()["content-length"], "4");

        // An unsatisfiable range is a 416 with the total size.
        let bad = client
            .get(&asset_url)
            .header(reqwest::header::RANGE, "bytes=99-")
            .send()
            .await
            .unwrap();
        assert_eq!(bad.status(), 416);
        assert_eq!(bad.headers()["content-range"], "bytes */4");

        let empty_suffix = client
            .get(&asset_url)
            .header(reqwest::header::RANGE, "bytes=-0")
            .send()
            .await
            .unwrap();
        assert_eq!(empty_suffix.status(), 416);
        assert_eq!(empty_suffix.headers()["content-range"], "bytes */4");
    }

    #[test]
    fn content_types_cover_jpg_and_mp4() {
        assert_eq!(content_type_for("a/b.jpg"), "image/jpeg");
        assert_eq!(content_type_for("a/b.JPEG"), "image/jpeg");
        assert_eq!(content_type_for("a/b.mp4"), "video/mp4");
        assert_eq!(content_type_for("a/b.bin"), "application/octet-stream");
    }
}

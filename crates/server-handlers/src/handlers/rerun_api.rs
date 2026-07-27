//! `GET /api/episodes/{dataset_id}/{episode_index}/rerun.rrd` — serves the
//! deferred, precomputed Rerun recording sidecar.
//!
//! The recording is no longer built at request time (the Rust `rerun` SDK is
//! deliberately out of the workspace): the durable post-publication backfill
//! (enabled with `PARETO_RRD_EXPORT=1`) or `pareto backfill rrd` writes
//! `assets/rrd/ep{episode:05}.rrd` via the Python `rrd-export` tool, and this
//! handler returns those bytes. An index whose backfill has not landed answers a typed 404
//! (`rrd_not_precomputed`) rather than a 500.
//!
//! This is a READ operation (it returns a derived asset, mutates nothing), so
//! it is deliberately available to every principal with `ViewData`. The route is mounted as a
//! plain axum route (binary bodies do not fit the `routes!` macro cleanly) but
//! is still described in the `OpenAPI` document via
//! [`get_episode_rerun_recording`]'s `utoipa::path` annotation, which
//! [`crate::ApiDoc`] lists under `paths(...)`.

use axum::extract::{Path, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};

use crate::auth::{Authorized, ViewData};
use crate::error::ApiError;
use crate::state::AppState;

/// Serve the precomputed Rerun recording (`.rrd`) for one episode: every
/// camera's preview video plus the `observation.state` / `action` scalar
/// timeseries on a shared episode timeline, ready to open in the Rerun viewer.
/// The recording is generated after publication; datasets whose backfill has
/// not landed answer 404 `rrd_not_precomputed`.
///
/// A read endpoint — always available to principals with `ViewData`.
#[utoipa::path(
    get,
    path = "/api/episodes/{dataset_id}/{episode_index}/rerun.rrd",
    params(
        ("dataset_id" = String, Path, description = "Dataset id"),
        ("episode_index" = u32, Path, description = "Episode index within the dataset")
    ),
    responses(
        (status = 200, description = "Rerun recording (.rrd) for the episode",
         content_type = "application/octet-stream", body = Vec<u8>),
        (status = 404, description = "Unknown dataset id or episode index, or the RRD backfill \
                                      is not complete (rrd_not_precomputed)",
         body = crate::dto::ApiErrorBody),
        (status = 409, description = "Dataset not indexed yet", body = crate::dto::ApiErrorBody),
        (status = 500, description = "Reading the recording sidecar failed", body = crate::dto::ApiErrorBody)
    ),
    tag = "episodes"
)]
pub(crate) async fn get_episode_rerun_recording(
    authorization: Authorized<ViewData>,
    State(state): State<AppState>,
    Path((dataset_id, episode_index)): Path<(String, u32)>,
) -> Result<Response, ApiError> {
    let dataset = authorization.scoped_dataset_id(&dataset_id)?;
    state.require_dataset(&dataset).await?;
    // Opens the index (a not-yet-indexed dataset is a 409 here, matching the
    // other episode routes). The recording is served from the index sidecar
    // alone — no raw dataset files are touched, so a stateless index-only pod
    // serves it too.
    let opened = state.opened_dataset(&dataset).await?;
    if opened.index.has_episode_meta() && opened.index.episode_meta(episode_index).is_none() {
        return Err(ApiError::not_found(
            "episode_not_found",
            format!("episode {episode_index} does not exist in dataset {dataset_id:?}"),
        ));
    }

    let recording_bytes = opened
        .index
        .episode_rrd_bytes(episode_index)
        .await
        .map_err(ApiError::internal)?
        .ok_or_else(|| rrd_not_precomputed(&dataset_id, episode_index))?;

    let download_filename = format!("{}-ep{episode_index}.rrd", sanitize_filename(&dataset_id));
    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/octet-stream".to_owned()),
            (
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{download_filename}\""),
            ),
        ],
        recording_bytes,
    )
        .into_response())
}

/// The typed 404 for an RRD backfill that has not landed yet.
fn rrd_not_precomputed(dataset_id: &str, episode_index: u32) -> ApiError {
    ApiError::not_found(
        "rrd_not_precomputed",
        format!(
            "no precomputed Rerun recording for episode {episode_index} of dataset \
             {dataset_id:?}: enable the durable backfill with PARETO_RRD_EXPORT=1 or run \
             `pareto backfill rrd` against the dataset index"
        ),
    )
}

/// Keeps a dataset id safe to embed in the `Content-Disposition` filename:
/// anything but ASCII alphanumerics, `-`, or `_` becomes `_`.
fn sanitize_filename(dataset_id: &str) -> String {
    dataset_id
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '-' || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filename_sanitization_strips_unsafe_characters() {
        assert_eq!(sanitize_filename("robot_dataset"), "robot_dataset");
        assert_eq!(sanitize_filename("a/b c\"d"), "a_b_c_d");
    }

    #[test]
    fn a_missing_sidecar_is_a_typed_not_found_with_remediation() {
        let error = rrd_not_precomputed("ds", 3);
        assert_eq!(error.status, StatusCode::NOT_FOUND);
        assert_eq!(error.body.code, "rrd_not_precomputed");
        assert!(
            error.body.message.contains("backfill rrd"),
            "the message must tell the caller how to precompute the sidecar"
        );
    }
}

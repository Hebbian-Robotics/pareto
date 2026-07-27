//! HTTP route handlers, one module per API area. Each module exposes an
//! `api_routes()` builder returning an `OpenApiRouter` so its `utoipa::path`
//! metadata lands in the `OpenAPI` document.

pub(crate) mod admin;
pub(crate) mod analytics_api;
pub(crate) mod annotations;
pub(crate) mod assets;
pub(crate) mod backfills;
pub(crate) mod datasets;
pub(crate) mod episode_assets;
pub(crate) mod episodes;
pub(crate) mod events_api;
pub(crate) mod exports;
pub(crate) mod jobs_api;
pub(crate) mod progress;
pub(crate) mod rerun_api;
pub(crate) mod search_api;
pub(crate) mod task_filters;

use crate::error::ApiError;

pub(crate) fn scoped_dataset_id(
    scope: &pareto_api_types::DataScope,
    unvalidated_dataset_id: &str,
) -> Result<pareto_api_types::ScopedDatasetId, ApiError> {
    pareto_api_types::ScopedDatasetId::parse(scope.clone(), unvalidated_dataset_id.to_owned())
        .map_err(|parse_error| {
            ApiError::bad_request(
                "dataset_id_invalid",
                format!("invalid dataset id: {parse_error}"),
            )
        })
}

/// Rejects out-of-range numeric query parameters as 400 `invalid_parameter`
/// (naming the parameter) instead of letting 0 or absurd values surface as
/// opaque 500s from the search stack.
pub(crate) fn validate_query_param_range(
    parameter_name: &str,
    value: usize,
    maximum: usize,
) -> Result<(), ApiError> {
    if (1..=maximum).contains(&value) {
        return Ok(());
    }
    Err(ApiError::bad_request(
        "invalid_parameter",
        format!("{parameter_name} must be between 1 and {maximum}, got {value}"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_param_range_accepts_bounds_and_rejects_outside() {
        assert!(validate_query_param_range("candidate_frames", 1, 10_000).is_ok());
        assert!(validate_query_param_range("candidate_frames", 10_000, 10_000).is_ok());

        let zero = validate_query_param_range("candidate_frames", 0, 10_000).unwrap_err();
        assert_eq!(zero.status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(zero.body.code, "invalid_parameter");
        assert!(zero.body.message.contains("candidate_frames"));

        let huge = validate_query_param_range("limit_episodes", 1_001, 1_000).unwrap_err();
        assert_eq!(huge.body.code, "invalid_parameter");
        assert!(huge.body.message.contains("limit_episodes"));
    }
}

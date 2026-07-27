//! The single structured API error type every handler returns.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use pareto_analytics::AnalyticsError;
use pareto_embed::EmbedError;
use pareto_index::IndexError;
use pareto_search::SearchError;

use crate::dto::ApiErrorBody;

/// Structured HTTP error rendered as `{ "code": ..., "message": ... }` with
/// the appropriate status code.
#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub body: ApiErrorBody,
}

impl ApiError {
    pub fn new(status: StatusCode, code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status,
            body: ApiErrorBody {
                code: code.into(),
                message: message.into(),
            },
        }
    }

    pub fn bad_request(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, code, message)
    }

    pub fn unauthorized(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(StatusCode::UNAUTHORIZED, code, message)
    }

    pub fn not_found(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, code, message)
    }

    pub fn conflict(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, code, message)
    }

    pub fn bad_gateway(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_GATEWAY, code, message)
    }

    pub fn dataset_not_found(dataset_id: &str) -> Self {
        Self::not_found(
            "dataset_not_found",
            format!("no dataset registered with id {dataset_id:?}"),
        )
    }

    /// The raw `LeRobot` dataset files this operation needs are not hosted on
    /// this deployment (a stateless index-only pod). 501 Not Implemented, so it
    /// is not confused with a transient 409 or an internal 500 — the operation
    /// is simply unsupported here, though other deployments serve it.
    pub fn raw_dataset_unavailable(reason: &str) -> Self {
        Self::new(
            StatusCode::NOT_IMPLEMENTED,
            "raw_dataset_unavailable",
            format!(
                "this deployment hosts only the derived index, not the raw LeRobot dataset \
                 files this operation requires: {reason}"
            ),
        )
    }

    /// Unknown internal error: the detail goes to the log, the client gets a
    /// generic message.
    pub fn internal(detail: impl std::fmt::Display) -> Self {
        tracing::error!(detail = %detail, "internal server error");
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            "internal server error",
        )
    }

    pub fn from_join_error(join_error: tokio::task::JoinError) -> Self {
        Self::internal(format!("background task failed: {join_error}"))
    }

    /// Embedding provider failures surface as 502 with the provider's
    /// actionable message (auth remediation text included).
    pub fn from_embed_error(embed_error: &EmbedError) -> Self {
        Self::bad_gateway("embed_provider_error", embed_error.to_string())
    }

    pub fn from_search_error(search_error: SearchError) -> Self {
        match search_error {
            SearchError::EmptyQuery => Self::bad_request("empty_query", "search query is empty"),
            SearchError::InvalidParameter { .. } => {
                Self::bad_request("invalid_parameter", search_error.to_string())
            }
            SearchError::ModelMismatch { .. } => {
                // The Display text names both model ids.
                Self::conflict("model_mismatch", search_error.to_string())
            }
            SearchError::DimensionMismatch { .. } => {
                Self::conflict("dimension_mismatch", search_error.to_string())
            }
            SearchError::Embed(embed_error) => Self::from_embed_error(&embed_error),
            SearchError::Internal(error) => Self::internal(error),
        }
    }

    /// Maps failures of `OpenedIndex::open`. A directory without a manifest
    /// (never indexed, or an aborted build) is a 409, not a server fault.
    pub fn from_index_open_error(index_error: IndexError) -> Self {
        match index_error {
            IndexError::NotAnIndex { .. } => Self::conflict(
                "not_indexed",
                "dataset is not indexed yet; POST /api/datasets to index it",
            ),
            other => Self::internal(other),
        }
    }

    /// Maps `AnnotationStore` failures: malformed keys/values are 400s with
    /// the typed detail; storage and other failures are internal errors.
    pub fn from_annotation_error(index_error: IndexError) -> Self {
        match &index_error {
            IndexError::InvalidAnnotationKey { .. } => {
                Self::bad_request("invalid_annotation_key", index_error.to_string())
            }
            IndexError::InvalidAnnotationValue { .. } => {
                Self::bad_request("invalid_annotation_value", index_error.to_string())
            }
            _other => Self::internal(index_error),
        }
    }

    /// Maps `pareto-analytics` failures onto the documented status codes.
    /// `EpisodeEmbeddingsUnavailable` should never surface (every analytics
    /// entry point materializes episode embeddings lazily), so it is a 500.
    pub fn from_analytics_error(analytics_error: AnalyticsError) -> Self {
        match &analytics_error {
            AnalyticsError::ModelMismatch { .. } => {
                // The Display text names both model ids.
                Self::conflict("model_mismatch", analytics_error.to_string())
            }
            AnalyticsError::DimensionMismatch { .. } => {
                Self::bad_gateway("embedding_dimension_mismatch", analytics_error.to_string())
            }
            AnalyticsError::EpisodeNotFound { .. } => {
                Self::not_found("episode_not_found", analytics_error.to_string())
            }
            AnalyticsError::EpisodeSeriesUnavailable { .. } => {
                Self::not_found("series_unavailable", analytics_error.to_string())
            }
            AnalyticsError::TooManyEpisodes { .. } => Self::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "too_many_episodes",
                analytics_error.to_string(),
            ),
            AnalyticsError::InvalidArgument { .. } => {
                Self::bad_request("invalid_argument", analytics_error.to_string())
            }
            AnalyticsError::EpisodeEmbeddingsUnavailable => Self::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "episode_embeddings_unavailable",
                analytics_error.to_string(),
            ),
            AnalyticsError::Embed(embed_error) => Self::from_embed_error(embed_error),
            AnalyticsError::Internal(error) => Self::internal(error),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_error_mapping_uses_the_documented_status_codes() {
        let empty_query = ApiError::from_search_error(SearchError::EmptyQuery);
        assert_eq!(empty_query.status, StatusCode::BAD_REQUEST);
        assert_eq!(empty_query.body.code, "empty_query");

        let invalid_min_score = ApiError::from_search_error(SearchError::InvalidParameter {
            detail: "min_score must be a finite number, got NaN".to_owned(),
        });
        assert_eq!(invalid_min_score.status, StatusCode::BAD_REQUEST);
        assert_eq!(invalid_min_score.body.code, "invalid_parameter");
        assert!(invalid_min_score.body.message.contains("min_score"));

        let model_mismatch = ApiError::from_search_error(SearchError::ModelMismatch {
            index_model: "siglip/siglip2-so400m-patch16-384".to_owned(),
            provider_model: "mock/deterministic-v1".to_owned(),
        });
        assert_eq!(model_mismatch.status, StatusCode::CONFLICT);
        assert_eq!(model_mismatch.body.code, "model_mismatch");
        assert!(
            model_mismatch
                .body
                .message
                .contains("siglip/siglip2-so400m-patch16-384")
        );
        assert!(
            model_mismatch
                .body
                .message
                .contains("mock/deterministic-v1")
        );

        let embed_auth = ApiError::from_search_error(SearchError::Embed(EmbedError::Auth {
            message: "run `gcloud auth application-default login`".to_owned(),
        }));
        assert_eq!(embed_auth.status, StatusCode::BAD_GATEWAY);
        assert!(embed_auth.body.message.contains("gcloud auth"));
    }

    #[test]
    fn raw_dataset_unavailable_is_a_501_with_a_stable_code() {
        let error = ApiError::raw_dataset_unavailable("dataset root /data/ds is not present");
        assert_eq!(error.status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(error.body.code, "raw_dataset_unavailable");
        assert!(error.body.message.contains("/data/ds"));
    }

    #[test]
    fn not_an_index_maps_to_conflict() {
        let error = ApiError::from_index_open_error(IndexError::NotAnIndex {
            root: "/tmp/nope".to_owned(),
        });
        assert_eq!(error.status, StatusCode::CONFLICT);
        assert_eq!(error.body.code, "not_indexed");
    }

    #[test]
    fn internal_errors_hide_the_detail_from_the_client() {
        let error = ApiError::internal("secret database path leaked");
        assert_eq!(error.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(error.body.message, "internal server error");
    }

    #[test]
    fn annotation_error_mapping_uses_the_documented_status_codes() {
        let invalid_key = ApiError::from_annotation_error(IndexError::InvalidAnnotationKey {
            detail: "\"nokey\" must have the shape \"namespace/key\"".to_owned(),
        });
        assert_eq!(invalid_key.status, StatusCode::BAD_REQUEST);
        assert_eq!(invalid_key.body.code, "invalid_annotation_key");
        assert!(invalid_key.body.message.contains("namespace/key"));

        let invalid_value = ApiError::from_annotation_error(IndexError::InvalidAnnotationValue {
            detail: "arrays and objects are rejected".to_owned(),
        });
        assert_eq!(invalid_value.status, StatusCode::BAD_REQUEST);
        assert_eq!(invalid_value.body.code, "invalid_annotation_value");
    }

    #[test]
    fn analytics_error_mapping_uses_the_documented_status_codes() {
        let model_mismatch = ApiError::from_analytics_error(AnalyticsError::ModelMismatch {
            left_model: "siglip/siglip2-so400m-patch16-384".to_owned(),
            right_model: "mock/deterministic-v1".to_owned(),
        });
        assert_eq!(model_mismatch.status, StatusCode::CONFLICT);
        assert_eq!(model_mismatch.body.code, "model_mismatch");
        assert!(
            model_mismatch
                .body
                .message
                .contains("siglip/siglip2-so400m-patch16-384")
        );

        let dimension_mismatch =
            ApiError::from_analytics_error(AnalyticsError::DimensionMismatch {
                expected: 1_408,
                got: 768,
            });
        assert_eq!(dimension_mismatch.status, StatusCode::BAD_GATEWAY);
        assert_eq!(dimension_mismatch.body.code, "embedding_dimension_mismatch");
        assert!(
            model_mismatch
                .body
                .message
                .contains("mock/deterministic-v1")
        );

        let episode_not_found =
            ApiError::from_analytics_error(AnalyticsError::EpisodeNotFound { episode_index: 42 });
        assert_eq!(episode_not_found.status, StatusCode::NOT_FOUND);
        assert_eq!(episode_not_found.body.code, "episode_not_found");
        assert!(episode_not_found.body.message.contains("42"));

        let too_many = ApiError::from_analytics_error(AnalyticsError::TooManyEpisodes {
            count: 30_000,
            max: 20_000,
        });
        assert_eq!(too_many.status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(too_many.body.code, "too_many_episodes");

        let invalid_argument = ApiError::from_analytics_error(AnalyticsError::InvalidArgument {
            detail: "limit must be at least 1".to_owned(),
        });
        assert_eq!(invalid_argument.status, StatusCode::BAD_REQUEST);
        assert_eq!(invalid_argument.body.code, "invalid_argument");

        let unavailable =
            ApiError::from_analytics_error(AnalyticsError::EpisodeEmbeddingsUnavailable);
        assert_eq!(unavailable.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(unavailable.body.code, "episode_embeddings_unavailable");

        let embed_failure =
            ApiError::from_analytics_error(AnalyticsError::Embed(EmbedError::Auth {
                message: "run `gcloud auth application-default login`".to_owned(),
            }));
        assert_eq!(embed_failure.status, StatusCode::BAD_GATEWAY);
    }
}

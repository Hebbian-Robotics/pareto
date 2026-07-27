//! Client-side transport for the pareto HTTP protocol.
//!
//! This crate owns protocol-wide request decoration and response handling.
//! Endpoint-specific workflows remain in their callers so this boundary stays
//! small and reusable.

use std::pin::Pin;
use std::time::Duration;

use anyhow::Context;
use eventsource_stream::Eventsource as _;
use futures::{Stream, StreamExt as _};
use secrecy::{ExposeSecret, SecretString};
use serde::Serialize;
use pareto_http_client_utils::HttpServiceBaseUrl;

/// Header naming the principal responsible for a request.
const ACTOR_HEADER: &str = "X-Pareto-Actor";
/// Trusted legacy-operator organization selector.
const ORGANIZATION_ID_HEADER: &str = "X-Pareto-Organization-Id";

/// A configured pareto server and its protocol-wide request credentials.
#[derive(Debug, Clone)]
pub struct ParetoApiClient {
    base_url: HttpServiceBaseUrl,
    http_client: reqwest::Client,
    request_actor: String,
    admin_token: Option<SecretString>,
    organization_id: Option<pareto_api_types::OrganizationId>,
}

#[allow(clippy::missing_errors_doc)]
impl ParetoApiClient {
    /// Builds a protocol client and normalizes the server URL once.
    ///
    /// # Errors
    ///
    /// Returns an error when the underlying HTTP client cannot be built.
    pub fn new(
        base_url: &str,
        request_actor: impl Into<String>,
        admin_token: Option<SecretString>,
        organization_id: Option<pareto_api_types::OrganizationId>,
    ) -> anyhow::Result<Self> {
        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .context("building the HTTP client")?;
        let base_url =
            HttpServiceBaseUrl::parse(base_url).context("parsing the pareto server base URL")?;
        Ok(Self {
            base_url,
            http_client,
            request_actor: request_actor.into(),
            admin_token,
            organization_id,
        })
    }

    /// Starts a decorated GET request.
    fn get(&self, path_and_query: &str) -> reqwest::RequestBuilder {
        self.decorate_request(self.http_client.get(self.url(path_and_query)))
    }

    /// Starts a decorated POST request with a JSON body.
    fn post_json(&self, path: &str, body: &impl Serialize) -> reqwest::RequestBuilder {
        self.decorate_request(self.http_client.post(self.url(path)))
            .json(body)
    }

    /// Starts a decorated DELETE request.
    fn delete(&self, path: &str) -> reqwest::RequestBuilder {
        self.decorate_request(self.http_client.delete(self.url(path)))
    }

    fn url(&self, path_and_query: &str) -> url::Url {
        let (endpoint_path, query) = path_and_query
            .split_once('?')
            .map_or((path_and_query, None), |(path, query)| (path, Some(query)));
        let mut endpoint_url = self.base_url.endpoint_url(endpoint_path);
        endpoint_url.set_query(query);
        endpoint_url
    }

    fn decorate_request(
        &self,
        request_builder: reqwest::RequestBuilder,
    ) -> reqwest::RequestBuilder {
        let request_builder = request_builder.header(ACTOR_HEADER, &self.request_actor);
        let request_builder = match self.admin_token.as_ref() {
            Some(admin_token) => request_builder.bearer_auth(admin_token.expose_secret()),
            None => request_builder,
        };
        match self.organization_id.as_ref() {
            Some(organization_id) => {
                request_builder.header(ORGANIZATION_ID_HEADER, organization_id.as_str())
            }
            None => request_builder,
        }
    }
}

/// A structured error returned by a pareto server.
#[derive(Debug, thiserror::Error)]
#[error("server error {status}: [{code}] {message}")]
pub struct ServerApiError {
    pub status: u16,
    pub code: String,
    pub message: String,
}

/// Failures at the typed pareto HTTP boundary.
#[derive(Debug, thiserror::Error)]
pub enum ApiClientError {
    #[error("sending the request to the pareto server: {0}")]
    Transport(#[source] reqwest::Error),
    #[error(transparent)]
    StructuredServer(#[from] ServerApiError),
    #[error("server error {status}: {body}")]
    UnstructuredServer { status: u16, body: String },
    #[error("decoding the server response body: {0}")]
    Decode(#[source] reqwest::Error),
    #[error("reading the server response body: {0}")]
    ResponseBody(#[source] reqwest::Error),
    #[error("reading the SSE progress stream: {0}")]
    EventStream(String),
    #[error("decoding a progress SSE event: {0}")]
    ProgressEventDecode(#[source] serde_json::Error),
}

/// Which datasets a semantic search targets.
#[derive(Debug, Clone, Copy)]
pub enum SearchScope<'request> {
    All,
    Datasets(&'request [String]),
}

#[derive(Debug, Clone, Copy)]
pub struct SearchRequest<'request> {
    pub scope: SearchScope<'request>,
    pub query: &'request str,
    pub limit_episodes: usize,
    pub frames_per_episode: usize,
    /// `None` lets the server apply its configured retrieval budget.
    pub candidate_frames: Option<usize>,
    pub camera: Option<&'request str>,
    pub task_contains: Option<&'request str>,
    pub episode_indices: Option<&'request [u32]>,
    pub min_score: Option<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct DatasetSearchRequest<'request> {
    pub scope: SearchScope<'request>,
    pub query: &'request str,
    pub limit_datasets: usize,
    pub episodes_per_dataset: usize,
    pub frames_per_episode: usize,
    /// `None` lets the server apply its configured retrieval budget.
    pub candidate_frames: Option<usize>,
    pub camera: Option<&'request str>,
    pub task_contains: Option<&'request str>,
    pub min_score: Option<f32>,
}

/// One parsed progress event. Unknown event types and their JSON payload are
/// retained so newer servers remain observable to older clients.
#[derive(Debug, Clone, PartialEq)]
pub enum ProgressEvent {
    Progress(pareto_api_types::IndexProgressDto),
    Failed {
        error: String,
    },
    Status {
        status: String,
        error: Option<String>,
    },
    Unknown {
        event_type: String,
        payload: serde_json::Value,
    },
}

pub type ProgressEventStream =
    Pin<Box<dyn Stream<Item = Result<ProgressEvent, ApiClientError>> + Send>>;

#[allow(clippy::missing_errors_doc)]
impl ParetoApiClient {
    pub async fn access(&self) -> Result<pareto_api_types::AccessResponse, ApiClientError> {
        self.get_json("/api/access", &[]).await
    }

    pub async fn probe_reachability(&self, timeout: Duration) -> bool {
        self.get("/api/datasets")
            .timeout(timeout)
            .send()
            .await
            .is_ok()
    }

    pub async fn list_datasets(
        &self,
    ) -> Result<pareto_api_types::DatasetsResponse, ApiClientError> {
        self.get_json("/api/datasets", &[]).await
    }

    pub async fn submit_acquisition(
        &self,
        request: &pareto_api_types::CreateAcquisitionJobRequest,
    ) -> Result<pareto_api_types::CreateJobResponse, ApiClientError> {
        self.post_json_response("/api/jobs/acquisitions", request)
            .await
    }

    pub async fn submit_conversion(
        &self,
        request: &pareto_api_types::CreateConversionJobRequest,
    ) -> Result<pareto_api_types::CreateJobResponse, ApiClientError> {
        self.post_json_response("/api/jobs/conversions", request)
            .await
    }

    pub async fn search(
        &self,
        request: SearchRequest<'_>,
    ) -> Result<pareto_api_types::SearchResponse, ApiClientError> {
        self.get_json("/api/search", &search_query_params(request))
            .await
    }

    pub async fn search_datasets(
        &self,
        request: DatasetSearchRequest<'_>,
    ) -> Result<pareto_api_types::DatasetSearchResponse, ApiClientError> {
        self.get_json(
            "/api/search/datasets",
            &dataset_search_query_params(request),
        )
        .await
    }

    pub async fn register_dataset(
        &self,
        request: &pareto_api_types::RegisterDatasetRequest,
    ) -> Result<pareto_api_types::RegisterDatasetResponse, ApiClientError> {
        self.post_json_response("/api/datasets", request).await
    }

    pub async fn attach_dataset(
        &self,
        request: &pareto_api_types::AttachDatasetRequest,
    ) -> Result<pareto_api_types::AttachDatasetResponse, ApiClientError> {
        self.post_json_response("/api/datasets/attach", request)
            .await
    }

    pub async fn reindex_dataset(
        &self,
        dataset_id: &str,
        request: &pareto_api_types::ReindexDatasetRequest,
    ) -> Result<pareto_api_types::RegisterDatasetResponse, ApiClientError> {
        self.post_json_response(&format!("/api/datasets/{dataset_id}/reindex"), request)
            .await
    }

    pub async fn dataset_detail(
        &self,
        dataset_id: &str,
    ) -> Result<pareto_api_types::DatasetDetail, ApiClientError> {
        self.get_json(&format!("/api/datasets/{dataset_id}"), &[])
            .await
    }

    pub async fn progress_events(
        &self,
        dataset_id: &str,
    ) -> Result<ProgressEventStream, ApiClientError> {
        let response = into_checked_response(
            self.get(&format!("/api/datasets/{dataset_id}/progress"))
                .send()
                .await,
        )
        .await?;
        let stream = response
            .bytes_stream()
            .eventsource()
            .filter_map(|event_result| async move {
                match event_result {
                    Ok(event) => Some(parse_progress_event_data(&event.data)),
                    Err(error) => Some(Err(ApiClientError::EventStream(error.to_string()))),
                }
            });
        Ok(Box::pin(stream))
    }

    pub async fn create_export(
        &self,
        request: &pareto_api_types::CreateExportRequest,
    ) -> Result<pareto_api_types::CreateExportResponse, ApiClientError> {
        self.post_json_response("/api/exports", request).await
    }

    pub async fn export_status(
        &self,
        export_id: &str,
    ) -> Result<pareto_api_types::ExportStatusResponse, ApiClientError> {
        self.get_json(&format!("/api/exports/{export_id}"), &[])
            .await
    }

    pub async fn create_backfill(
        &self,
        request: &pareto_api_types::CreateBackfillRequest,
    ) -> Result<pareto_api_types::CreateBackfillResponse, ApiClientError> {
        self.post_json_response("/api/backfills", request).await
    }

    pub async fn job(
        &self,
        job_id: &str,
    ) -> Result<pareto_api_types::JobRecordDto, ApiClientError> {
        self.get_json(&format!("/api/jobs/{job_id}"), &[]).await
    }

    pub async fn download_episode_rerun(
        &self,
        dataset_id: &str,
        episode_index: u32,
    ) -> Result<Vec<u8>, ApiClientError> {
        let response = into_checked_response(
            self.get(&format!(
                "/api/episodes/{dataset_id}/{episode_index}/rerun.rrd"
            ))
            .send()
            .await,
        )
        .await?;
        Ok(response
            .bytes()
            .await
            .map_err(ApiClientError::ResponseBody)?
            .to_vec())
    }

    pub async fn create_annotation(
        &self,
        request: &pareto_api_types::CreateAnnotationRequest,
    ) -> Result<pareto_api_types::AnnotationDto, ApiClientError> {
        self.post_json_response("/api/annotations", request).await
    }

    pub async fn list_annotations(
        &self,
        dataset_id: &str,
        episode_index: Option<u32>,
        key_prefix: Option<&str>,
    ) -> Result<pareto_api_types::AnnotationsResponse, ApiClientError> {
        let mut query = vec![("dataset", dataset_id.to_owned())];
        if let Some(episode_index) = episode_index {
            query.push(("episode_index", episode_index.to_string()));
        }
        if let Some(key_prefix) = key_prefix {
            query.push(("key_prefix", key_prefix.to_owned()));
        }
        self.get_json("/api/annotations", &query).await
    }

    pub async fn remove_annotation(
        &self,
        dataset_id: &str,
        annotation_id: &str,
    ) -> Result<pareto_api_types::RemoveAnnotationResponse, ApiClientError> {
        let response = self
            .delete(&format!("/api/annotations/{dataset_id}/{annotation_id}"))
            .send()
            .await;
        decode_json_response(response).await
    }

    pub async fn similar_episodes(
        &self,
        dataset_id: &str,
        episode_index: u32,
        camera: Option<&str>,
        against: Option<&str>,
        limit: usize,
    ) -> Result<pareto_api_types::SimilarEpisodesResponse, ApiClientError> {
        let mut query = vec![
            ("dataset", dataset_id.to_owned()),
            ("episode_index", episode_index.to_string()),
            ("limit", limit.to_string()),
        ];
        if let Some(camera) = camera {
            query.push(("camera", camera.to_owned()));
        }
        if let Some(against) = against {
            query.push(("against", against.to_owned()));
        }
        self.get_json("/api/analytics/similar", &query).await
    }

    pub async fn duplicate_episodes(
        &self,
        dataset_id: &str,
        threshold: f64,
    ) -> Result<pareto_api_types::DuplicateGroupsResponse, ApiClientError> {
        self.get_json(
            "/api/analytics/dupes",
            &[
                ("dataset", dataset_id.to_owned()),
                ("threshold", threshold.to_string()),
            ],
        )
        .await
    }

    pub async fn coverage(
        &self,
        request: &pareto_api_types::CoverageRequest,
    ) -> Result<pareto_api_types::CoverageResponse, ApiClientError> {
        self.post_json_response("/api/analytics/coverage", request)
            .await
    }

    pub async fn consistency(
        &self,
        dataset_id: &str,
        outlier_limit: usize,
        iqr_k: f64,
    ) -> Result<pareto_api_types::ConsistencyReportDto, ApiClientError> {
        self.get_json(
            "/api/analytics/consistency",
            &[
                ("dataset", dataset_id.to_owned()),
                ("outlier_limit", outlier_limit.to_string()),
                ("iqr_k", iqr_k.to_string()),
            ],
        )
        .await
    }

    async fn get_json<Response: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        query: &[(&str, String)],
    ) -> Result<Response, ApiClientError> {
        decode_json_response(self.get(path).query(query).send().await).await
    }

    async fn post_json_response<Response: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        request: &impl Serialize,
    ) -> Result<Response, ApiClientError> {
        decode_json_response(self.post_json(path, request).send().await).await
    }
}

fn append_scope_query(query: &mut Vec<(&'static str, String)>, scope: SearchScope<'_>) {
    match scope {
        SearchScope::All | SearchScope::Datasets([]) => {}
        SearchScope::Datasets([dataset_id]) => query.push(("dataset", dataset_id.clone())),
        SearchScope::Datasets(dataset_ids) => {
            query.push(("datasets", dataset_ids.join(",")));
        }
    }
}

fn search_query_params(request: SearchRequest<'_>) -> Vec<(&'static str, String)> {
    let mut query = Vec::new();
    append_scope_query(&mut query, request.scope);
    query.extend([
        ("q", request.query.to_owned()),
        ("limit_episodes", request.limit_episodes.to_string()),
        ("frames_per_episode", request.frames_per_episode.to_string()),
    ]);
    if let Some(candidate_frames) = request.candidate_frames {
        query.push(("candidate_frames", candidate_frames.to_string()));
    }
    if let Some(camera) = request.camera {
        query.push(("camera", camera.to_owned()));
    }
    if let Some(task_contains) = request.task_contains {
        query.push(("task_contains", task_contains.to_owned()));
    }
    if let Some(episode_indices) = request.episode_indices {
        query.push((
            "episodes",
            episode_indices
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(","),
        ));
    }
    if let Some(min_score) = request.min_score {
        query.push(("min_score", min_score.to_string()));
    }
    query
}

fn dataset_search_query_params(request: DatasetSearchRequest<'_>) -> Vec<(&'static str, String)> {
    let mut query = Vec::new();
    append_scope_query(&mut query, request.scope);
    query.extend([
        ("q", request.query.to_owned()),
        ("limit_datasets", request.limit_datasets.to_string()),
        (
            "episodes_per_dataset",
            request.episodes_per_dataset.to_string(),
        ),
        ("frames_per_episode", request.frames_per_episode.to_string()),
    ]);
    if let Some(candidate_frames) = request.candidate_frames {
        query.push(("candidate_frames", candidate_frames.to_string()));
    }
    if let Some(camera) = request.camera {
        query.push(("camera", camera.to_owned()));
    }
    if let Some(task_contains) = request.task_contains {
        query.push(("task_contains", task_contains.to_owned()));
    }
    if let Some(min_score) = request.min_score {
        query.push(("min_score", min_score.to_string()));
    }
    query
}

fn parse_progress_event_data(event_data: &str) -> Result<ProgressEvent, ApiClientError> {
    let payload: serde_json::Value =
        serde_json::from_str(event_data).map_err(ApiClientError::ProgressEventDecode)?;
    let event_type = payload
        .get("type")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            ApiClientError::ProgressEventDecode(serde_json::Error::io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "progress event is missing a string type field",
            )))
        })?
        .to_owned();
    match event_type.as_str() {
        "failed" | "status" => {
            let control_payload =
                serde_json::from_value(payload).map_err(ApiClientError::ProgressEventDecode)?;
            Ok(match control_payload {
                pareto_api_types::ProgressControlPayload::Failed { error } => {
                    ProgressEvent::Failed { error }
                }
                pareto_api_types::ProgressControlPayload::Status { status, error } => {
                    ProgressEvent::Status { status, error }
                }
            })
        }
        "started" | "episode_started" | "frames_embedded" | "episode_finished" | "finished" => {
            serde_json::from_value(payload)
                .map(ProgressEvent::Progress)
                .map_err(ApiClientError::ProgressEventDecode)
        }
        _ => Ok(ProgressEvent::Unknown {
            event_type,
            payload,
        }),
    }
}

impl ApiClientError {
    #[must_use]
    pub const fn server_api_error(&self) -> Option<&ServerApiError> {
        match self {
            Self::StructuredServer(server_error) => Some(server_error),
            _ => None,
        }
    }
}

/// Accepts successful responses and converts protocol error bodies into typed
/// errors that callers can inspect by stable error code.
///
/// # Errors
///
/// Returns an error when sending fails or the server returns a non-success
/// status.
async fn into_checked_response(
    send_result: Result<reqwest::Response, reqwest::Error>,
) -> Result<reqwest::Response, ApiClientError> {
    let response = send_result.map_err(ApiClientError::Transport)?;
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }

    let response_body = response.text().await.unwrap_or_default();
    Err(server_error_from_response_body(status, &response_body))
}

fn server_error_from_response_body(
    status: reqwest::StatusCode,
    response_body: &str,
) -> ApiClientError {
    match serde_json::from_str::<pareto_api_types::ApiErrorBody>(response_body) {
        Ok(error_body) => {
            let api_error = ServerApiError {
                status: status.as_u16(),
                code: error_body.code,
                message: error_body.message,
            };
            api_error.into()
        }
        Err(_) => ApiClientError::UnstructuredServer {
            status: status.as_u16(),
            body: if response_body.is_empty() {
                "(empty body)".to_owned()
            } else {
                response_body.to_owned()
            },
        },
    }
}

/// Checks a response and decodes its JSON body into an owned protocol type.
///
/// # Errors
///
/// Returns an error when sending, response validation, or JSON decoding fails.
async fn decode_json_response<Payload: serde::de::DeserializeOwned>(
    send_result: Result<reqwest::Response, reqwest::Error>,
) -> Result<Payload, ApiClientError> {
    let response = into_checked_response(send_result).await?;
    response
        .json::<Payload>()
        .await
        .map_err(ApiClientError::Decode)
}

#[cfg(test)]
mod tests {
    use reqwest::header::AUTHORIZATION;

    use super::*;

    #[test]
    fn client_normalizes_url_and_decorates_every_request() {
        let client = ParetoApiClient::new(
            "http://localhost:4800/",
            "cli",
            Some(SecretString::from("s3cr3t".to_owned())),
            Some(
                pareto_api_types::OrganizationId::parse("org_01JABC")
                    .expect("valid organization id"),
            ),
        )
        .expect("client builds");

        let request = client.get("/api/datasets").build().expect("request builds");

        assert_eq!(request.url().as_str(), "http://localhost:4800/api/datasets");
        assert_eq!(request.headers()[ACTOR_HEADER], "cli");
        assert_eq!(request.headers()[AUTHORIZATION], "Bearer s3cr3t");
        assert_eq!(request.headers()[ORGANIZATION_ID_HEADER], "org_01JABC");
    }

    #[test]
    fn client_omits_authorization_without_an_admin_token() {
        let client = ParetoApiClient::new("http://localhost:4800", "cli", None, None)
            .expect("client builds");
        let request = client.get("/api/access").build().expect("request builds");

        assert!(request.headers().get(AUTHORIZATION).is_none());
        assert!(request.headers().get(ORGANIZATION_ID_HEADER).is_none());
    }

    #[test]
    fn structured_server_errors_preserve_the_protocol_code_and_message() {
        let error = server_error_from_response_body(
            reqwest::StatusCode::NOT_FOUND,
            r#"{"code":"episode_not_found","message":"episode 42 is absent"}"#,
        );
        let api_error = error
            .server_api_error()
            .expect("structured protocol error remains inspectable");

        assert_eq!(api_error.status, 404);
        assert_eq!(api_error.code, "episode_not_found");
        assert_eq!(api_error.message, "episode 42 is absent");
    }

    #[test]
    fn unauthorized_server_errors_remain_structured() {
        let error = server_error_from_response_body(
            reqwest::StatusCode::UNAUTHORIZED,
            r#"{"code":"admin_token_required","message":"token required"}"#,
        );

        assert!(error.server_api_error().is_some());
    }

    #[test]
    fn unknown_progress_events_preserve_their_payload() {
        let event =
            parse_progress_event_data(r#"{"type":"telemetry","processed":3,"remaining":7}"#)
                .expect("event parses");
        let ProgressEvent::Unknown {
            event_type,
            payload,
        } = event
        else {
            panic!("expected an unknown event");
        };
        assert_eq!(event_type, "telemetry");
        assert_eq!(payload["remaining"], 7);
    }

    #[test]
    fn malformed_known_progress_events_are_rejected() {
        let error = parse_progress_event_data(r#"{"type":"frames_embedded","frames_done":3}"#)
            .expect_err("known progress events require their complete typed payload");

        assert!(matches!(error, ApiClientError::ProgressEventDecode(_)));
    }
}

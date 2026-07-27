//! Minimal Google Batch v1 REST client.
//!
//! Three calls (create, get, list) do not justify a full GCP SDK stack; this
//! mirrors the storage crate's owned-small-surface bearer-token approach and
//! keeps the transport swappable behind [`GoogleBatchClient`].

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

use anyhow::Context as _;
use secrecy::{ExposeSecret as _, SecretString};
use serde::Deserialize;

use crate::batch_payload::{
    FLEET_JOB_LABEL_KEY, FLEET_JOB_LABEL_VALUE, WORKER_CLASS_LABEL_KEY, batch_job_for_scale_request,
};
use crate::{BatchJobState, BatchWorkerJobStatus, ElasticWorkerClass, FleetScaleRequest};

const BATCH_API_BASE_URL: &str = "https://batch.googleapis.com/v1";
const CLOUD_PLATFORM_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";

/// Where API bearer tokens come from. A non-blank `PARETO_GCP_ACCESS_TOKEN`
/// wins (the workspace-wide convention, e.g.
/// `gcloud auth print-access-token --impersonate-service-account=…`);
/// otherwise Application Default Credentials (metadata server,
/// `GOOGLE_APPLICATION_CREDENTIALS`, or gcloud ADC — including an
/// impersonated-service-account ADC).
pub enum GcpAccessTokenSource {
    StaticBearerToken(SecretString),
    ApplicationDefault(Arc<dyn gcp_auth::TokenProvider>),
}

impl std::fmt::Debug for GcpAccessTokenSource {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print the token.
        match self {
            Self::StaticBearerToken(_) => formatter.write_str("StaticBearerToken(<redacted>)"),
            Self::ApplicationDefault(_) => formatter.write_str("ApplicationDefault"),
        }
    }
}

/// Resolves the token source from the process environment.
///
/// # Errors
///
/// Fails when no bearer override is set and the Application Default
/// Credentials chain yields no provider.
pub async fn gcp_access_token_source_from_env() -> anyhow::Result<GcpAccessTokenSource> {
    if let Ok(token) = std::env::var(pareto_gcp_access_token_env_var())
        && !token.trim().is_empty()
    {
        return Ok(GcpAccessTokenSource::StaticBearerToken(SecretString::from(
            token.trim().to_owned(),
        )));
    }
    let provider = gcp_auth::provider()
        .await
        .context("resolving GCP credentials")?;
    Ok(GcpAccessTokenSource::ApplicationDefault(provider))
}

/// Same env var the storage crate uses; duplicated as a fn to avoid a
/// dependency for one constant.
fn pareto_gcp_access_token_env_var() -> &'static str {
    "PARETO_GCP_ACCESS_TOKEN"
}

impl GcpAccessTokenSource {
    async fn bearer_token(&self) -> anyhow::Result<SecretString> {
        match self {
            Self::StaticBearerToken(token) => Ok(token.clone()),
            Self::ApplicationDefault(provider) => provider
                .token(&[CLOUD_PLATFORM_SCOPE])
                .await
                .map(|token| SecretString::from(token.as_str().to_owned()))
                .context("resolving GCP credentials"),
        }
    }
}

pub struct GoogleBatchClient {
    http_client: reqwest::Client,
    project_id: String,
    token_source: GcpAccessTokenSource,
}

impl GoogleBatchClient {
    #[must_use]
    pub fn new(project_id: String, token_source: GcpAccessTokenSource) -> Self {
        Self {
            http_client: reqwest::Client::new(),
            project_id,
            token_source,
        }
    }

    /// Submits one fleet Batch job; returns its initial observed status.
    ///
    /// # Errors
    ///
    /// Fails with the API's message on a non-2xx response (e.g. an
    /// already-taken job id), on connection failures, and when no token is
    /// obtainable.
    pub async fn submit_worker_fleet_job(
        &self,
        request: &FleetScaleRequest,
    ) -> anyhow::Result<BatchWorkerJobStatus> {
        let url = format!(
            "{BATCH_API_BASE_URL}/projects/{}/locations/{}/jobs",
            self.project_id, request.region
        );
        let payload = batch_job_for_scale_request(request);
        let response = self
            .http_client
            .post(&url)
            .query(&[("job_id", request.job_name.as_str())])
            .bearer_auth(self.token_source.bearer_token().await?.expose_secret())
            .json(&payload)
            .send()
            .await
            .context("calling Google Batch")?;
        let job_resource: BatchJobResource = decode_api_response(response).await?;
        Ok(job_resource.into_worker_job_status())
    }

    /// Lists fleet-labelled Batch jobs in `region`, optionally narrowed to
    /// one class. Paginates to exhaustion.
    ///
    /// # Errors
    ///
    /// Same failure modes as [`Self::submit_worker_fleet_job`].
    pub async fn list_worker_fleet_jobs(
        &self,
        region: &str,
        worker_class: Option<ElasticWorkerClass>,
    ) -> anyhow::Result<Vec<BatchWorkerJobStatus>> {
        let url = format!(
            "{BATCH_API_BASE_URL}/projects/{}/locations/{region}/jobs",
            self.project_id
        );
        let mut filter = format!("labels.{FLEET_JOB_LABEL_KEY}=\"{FLEET_JOB_LABEL_VALUE}\"");
        if let Some(worker_class) = worker_class {
            let _ = write!(
                filter,
                " AND labels.{WORKER_CLASS_LABEL_KEY}=\"{}\"",
                worker_class.as_worker_class_argument()
            );
        }
        let mut statuses = Vec::new();
        let mut page_token: Option<String> = None;
        loop {
            let mut query = vec![("filter", filter.clone())];
            if let Some(token) = &page_token {
                query.push(("pageToken", token.clone()));
            }
            let response = self
                .http_client
                .get(&url)
                .query(&query)
                .bearer_auth(self.token_source.bearer_token().await?.expose_secret())
                .send()
                .await
                .context("calling Google Batch")?;
            let page: BatchJobListPage = decode_api_response(response).await?;
            statuses.extend(
                page.jobs
                    .into_iter()
                    .map(BatchJobResource::into_worker_job_status),
            );
            match page.next_page_token {
                Some(token) if !token.is_empty() => page_token = Some(token),
                _ => return Ok(statuses),
            }
        }
    }
}

async fn decode_api_response<T: serde::de::DeserializeOwned>(
    response: reqwest::Response,
) -> anyhow::Result<T> {
    let status = response.status();
    let body = response.text().await.context("calling Google Batch")?;
    if !status.is_success() {
        anyhow::bail!(
            "Google Batch API returned {}: {}",
            status.as_u16(),
            api_error_message(&body)
        );
    }
    serde_json::from_str(&body).context("decoding Batch API response")
}

/// Pulls `error.message` out of a Google API error body, falling back to the
/// raw body.
fn api_error_message(body: &str) -> String {
    #[derive(Deserialize)]
    struct GoogleApiErrorBody {
        error: GoogleApiError,
    }
    #[derive(Deserialize)]
    struct GoogleApiError {
        message: String,
    }
    serde_json::from_str::<GoogleApiErrorBody>(body)
        .map_or_else(|_| body.to_owned(), |error_body| error_body.error.message)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BatchJobListPage {
    #[serde(default)]
    jobs: Vec<BatchJobResource>,
    next_page_token: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BatchJobResource {
    /// Full resource name `projects/…/locations/…/jobs/{id}`.
    name: String,
    #[serde(default)]
    labels: BTreeMap<String, String>,
    status: Option<BatchJobResourceStatus>,
    #[serde(default)]
    create_time: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BatchJobResourceStatus {
    #[serde(default)]
    state: String,
    #[serde(default)]
    task_groups: BTreeMap<String, TaskGroupStatus>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TaskGroupStatus {
    /// Task counts by state; int64 values arrive as JSON strings.
    #[serde(default)]
    counts: BTreeMap<String, String>,
}

impl BatchJobResource {
    fn into_worker_job_status(self) -> BatchWorkerJobStatus {
        let job_id = self
            .name
            .rsplit('/')
            .next()
            .unwrap_or(self.name.as_str())
            .to_owned();
        let worker_class = self
            .labels
            .get(WORKER_CLASS_LABEL_KEY)
            .and_then(|label_value| ElasticWorkerClass::from_label_value(label_value));
        let (state, task_counts_by_state) = match self.status {
            Some(status) => (
                BatchJobState::from_api_value(&status.state),
                status
                    .task_groups
                    .into_values()
                    .flat_map(|group_status| group_status.counts)
                    .map(|(task_state, count)| {
                        let numeric_count = count.parse::<i64>().unwrap_or_default();
                        (task_state, numeric_count)
                    })
                    .collect(),
            ),
            None => (BatchJobState::Unknown(String::new()), BTreeMap::new()),
        };
        BatchWorkerJobStatus {
            job_id,
            worker_class,
            state,
            task_counts_by_state,
            create_time: self.create_time,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_pages_and_job_resources_decode_the_api_shapes() {
        let page: BatchJobListPage = serde_json::from_str(
            r#"{
                "jobs": [{
                    "name": "projects/p/locations/us-west1/jobs/pareto-cpu-1784151234",
                    "labels": {"pareto-fleet": "worker", "pareto-worker-class": "cpu"},
                    "status": {
                        "state": "RUNNING",
                        "taskGroups": {"group0": {"counts": {"RUNNING": "2", "SUCCEEDED": "1"}}}
                    },
                    "createTime": "2026-07-15T04:15:00Z"
                }],
                "nextPageToken": ""
            }"#,
        )
        .expect("page decodes");
        let status = page
            .jobs
            .into_iter()
            .next()
            .expect("one job")
            .into_worker_job_status();
        assert_eq!(status.job_id, "pareto-cpu-1784151234");
        assert_eq!(status.worker_class, Some(ElasticWorkerClass::Cpu));
        assert_eq!(status.state, BatchJobState::Running);
        assert_eq!(status.task_counts_by_state.get("RUNNING"), Some(&2));
        assert_eq!(status.task_counts_by_state.get("SUCCEEDED"), Some(&1));
    }

    #[test]
    fn api_error_messages_prefer_the_structured_error_body() {
        assert_eq!(
            api_error_message(r#"{"error": {"code": 409, "message": "job exists"}}"#),
            "job exists"
        );
        assert_eq!(api_error_message("plain failure"), "plain failure");
    }
}

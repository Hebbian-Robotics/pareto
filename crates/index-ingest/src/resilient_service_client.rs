//! Shared transport, concurrency, retry, and job-scoped circuit primitives for
//! optional ingest sidecars.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use backon::ExponentialBuilder;
use bytes::Bytes;
use serde::Serialize;
use serde::de::DeserializeOwned;
use pareto_http_client_utils::summarize_error_response_body;
use tokio::sync::{Semaphore, SemaphorePermit};

const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const RETRY_BASE_DELAY: Duration = Duration::from_millis(200);

/// HTTP access shared for the duration of one ingest job.
#[derive(Debug)]
pub(crate) struct ResilientServiceClient {
    http_client: reqwest::Client,
    request_semaphore: Semaphore,
    circuit_is_open: AtomicBool,
}

impl ResilientServiceClient {
    pub(crate) fn new(
        request_timeout: Duration,
        request_concurrency: usize,
    ) -> Result<Self, reqwest::Error> {
        let http_client = reqwest::Client::builder()
            .connect_timeout(HTTP_CONNECT_TIMEOUT)
            .timeout(request_timeout)
            .build()?;
        Ok(Self {
            http_client,
            request_semaphore: Semaphore::new(request_concurrency),
            circuit_is_open: AtomicBool::new(false),
        })
    }

    pub(crate) async fn get_json<Response>(
        &self,
        endpoint_url: &str,
        response_name: &'static str,
    ) -> Result<Response, ServiceHttpRequestError>
    where
        Response: DeserializeOwned,
    {
        let response = self.http_client.get(endpoint_url).send().await?;
        parse_json_response(response, response_name).await
    }

    pub(crate) async fn post_json_for_bytes<Request>(
        &self,
        endpoint_url: &str,
        request_body: &Request,
        accepted_content_type: &'static str,
    ) -> Result<ServiceResponseBytes, ServiceHttpRequestError>
    where
        Request: Serialize + ?Sized,
    {
        let response = self
            .http_client
            .post(endpoint_url)
            .header(reqwest::header::ACCEPT, accepted_content_type)
            .json(request_body)
            .send()
            .await?;
        parse_response_bytes(response).await
    }

    pub(crate) async fn acquire_request_permit(
        &self,
    ) -> Result<SemaphorePermit<'_>, ServiceAccessError> {
        self.request_semaphore
            .acquire()
            .await
            .map_err(|_| ServiceAccessError::RequestConcurrencyClosed)
    }

    pub(crate) fn ensure_circuit_is_closed(&self) -> Result<(), ServiceAccessError> {
        if self.circuit_is_open.load(Ordering::Acquire) {
            return Err(ServiceAccessError::CircuitOpen);
        }
        Ok(())
    }

    /// Opens the circuit and reports whether this call performed the transition.
    pub(crate) fn open_circuit(&self) -> bool {
        !self.circuit_is_open.swap(true, Ordering::AcqRel)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ServiceAccessError {
    RequestConcurrencyClosed,
    CircuitOpen,
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum ServiceHttpRequestError {
    #[error("HTTP transport error: {0}")]
    Transport(#[from] reqwest::Error),
    #[error("returned HTTP {status}: {message}")]
    Api { status: u16, message: String },
    #[error("could not parse {response_name} JSON: {source}")]
    InvalidJson {
        response_name: &'static str,
        source: serde_json::Error,
    },
    #[error("could not parse {response_name}: {detail}")]
    InvalidResponseBody {
        response_name: &'static str,
        detail: String,
    },
}

pub(crate) struct ServiceResponseBytes {
    pub(crate) content_type: Option<String>,
    pub(crate) body: Bytes,
}

pub(crate) fn service_retry_backoff(
    max_attempts: u32,
    max_retry_delay: Duration,
) -> ExponentialBuilder {
    ExponentialBuilder::default()
        .with_min_delay(RETRY_BASE_DELAY)
        .with_max_delay(max_retry_delay)
        .with_max_times((max_attempts.saturating_sub(1)) as usize)
}

pub(crate) fn service_error_is_retryable(error: &ServiceHttpRequestError) -> bool {
    match error {
        ServiceHttpRequestError::Transport(_) => true,
        ServiceHttpRequestError::Api { status, .. } => {
            matches!(status, 408 | 429 | 500 | 502 | 503 | 504)
        }
        ServiceHttpRequestError::InvalidJson { .. }
        | ServiceHttpRequestError::InvalidResponseBody { .. } => false,
    }
}

pub(crate) fn service_error_opens_circuit(error: &ServiceHttpRequestError) -> bool {
    match error {
        ServiceHttpRequestError::Transport(_) => true,
        ServiceHttpRequestError::Api { status, .. } => {
            matches!(status, 408 | 429 | 502 | 503 | 504)
        }
        ServiceHttpRequestError::InvalidJson { .. }
        | ServiceHttpRequestError::InvalidResponseBody { .. } => false,
    }
}

async fn parse_json_response<Response>(
    response: reqwest::Response,
    response_name: &'static str,
) -> Result<Response, ServiceHttpRequestError>
where
    Response: DeserializeOwned,
{
    let status = response.status().as_u16();
    let response_body = response.text().await?;
    if !(200..300).contains(&status) {
        return Err(ServiceHttpRequestError::Api {
            status,
            message: summarize_error_response_body(&response_body),
        });
    }
    serde_json::from_str(&response_body).map_err(|source| ServiceHttpRequestError::InvalidJson {
        response_name,
        source,
    })
}

async fn parse_response_bytes(
    response: reqwest::Response,
) -> Result<ServiceResponseBytes, ServiceHttpRequestError> {
    let status = response.status().as_u16();
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let response_body = response.bytes().await?;
    if !(200..300).contains(&status) {
        return Err(ServiceHttpRequestError::Api {
            status,
            message: summarize_error_response_body(&String::from_utf8_lossy(&response_body)),
        });
    }
    Ok(ServiceResponseBytes {
        content_type,
        body: response_body,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_and_circuit_status_sets_preserve_media_failure_policy() {
        let internal_server_error = ServiceHttpRequestError::Api {
            status: 500,
            message: String::new(),
        };
        assert!(service_error_is_retryable(&internal_server_error));
        assert!(!service_error_opens_circuit(&internal_server_error));

        let unavailable = ServiceHttpRequestError::Api {
            status: 503,
            message: String::new(),
        };
        assert!(service_error_is_retryable(&unavailable));
        assert!(service_error_opens_circuit(&unavailable));
    }
}

//! HTTP client for the optional persistent-worker GPU video-decode sidecar.
//!
//! The sidecar owns the CUDA contexts and returns JPEGs over a deliberately
//! small request/response contract. This module keeps that wire contract at the
//! boundary: callers receive ordinary [`pareto_media::FrameSample`] values and
//! therefore do not need to know whether frames came from ffmpeg or NVDEC.

use std::path::Path;
use std::time::Duration;

use backon::Retryable as _;
use serde::{Deserialize, Serialize};

use crate::clip_sampling_contract::{
    ClipSamplingContract, MAX_REGULAR_FRAMES_PER_CLIP, decode_and_validate_thumbnail_jpeg,
    validate_thumbnail_jpeg_bytes,
};
use crate::resilient_service_client::{
    ResilientServiceClient, ServiceAccessError, ServiceHttpRequestError, ServiceResponseBytes,
    service_error_is_retryable, service_error_opens_circuit, service_retry_backoff,
};
pub use pareto_index_core::GpuDecodeFailureKind;
pub use pareto_index_core::{DEFAULT_GPU_DECODE_CONCURRENCY, GpuDecodeConfig};

/// Large clips return hundreds of JPEGs in one response. The previous global
/// 15-second timeout explained POST-only transport failures while the small
/// GET /health request remained healthy.
const DECODE_REQUEST_TIMEOUT: Duration = Duration::from_mins(5);
const HEALTH_CHECK_TIMEOUT: Duration = Duration::from_secs(15);
/// Decode retries are sized to outlive a sidecar crash-restart, not just a
/// blip: the container is typically serving again within seconds, but its
/// process re-initializes NVDEC sessions on first use. The exponential
/// schedule below (200ms → 10s cap) spans roughly a minute end to end, so a
/// build rides out a restart instead of aborting all in-flight pairs.
const MAX_DECODE_ATTEMPTS: u32 = 10;
const DECODE_RETRY_MAX_DELAY: Duration = Duration::from_secs(10);
const BINARY_DECODED_CLIP_CONTENT_TYPE: &str = "application/vnd.pareto.decoded-clip";
// COORDINATE: services/gpu-decode/app/binary_wire.py owns the Python peer.
const BINARY_DECODED_CLIP_MAGIC: &[u8; 4] = b"SQD1";
const BINARY_DECODED_CLIP_HEADER_BYTES: usize = 8;

/// Persistent, concurrency-bounded HTTP client shared by all ingest pairs.
#[derive(Debug)]
pub(crate) struct GpuDecodeClient {
    service_client: ResilientServiceClient,
    decode_clip_endpoint_url: String,
    decode_retry_schedule: backon::ExponentialBuilder,
}

impl GpuDecodeClient {
    /// Builds the HTTP client and verifies that the sidecar is ready.
    ///
    /// A failed health handshake is returned to the caller and aborts the
    /// configured GPU-decode build.
    pub(crate) async fn new(config: &GpuDecodeConfig) -> Result<Self, GpuDecodeError> {
        Self::with_retry_schedule(
            config,
            service_retry_backoff(MAX_DECODE_ATTEMPTS, DECODE_RETRY_MAX_DELAY),
        )
        .await
    }

    /// [`Self::new`] with an explicit retry schedule; tests shrink it so
    /// exhausted-retry behavior does not sleep through the full production
    /// restart-riding budget.
    pub(crate) async fn with_retry_schedule(
        config: &GpuDecodeConfig,
        decode_retry_schedule: backon::ExponentialBuilder,
    ) -> Result<Self, GpuDecodeError> {
        let service_client =
            ResilientServiceClient::new(DECODE_REQUEST_TIMEOUT, config.request_concurrency())?;
        let health_endpoint_url = config.endpoint_url("health");
        fetch_health(&service_client, &health_endpoint_url).await?;

        Ok(Self {
            service_client,
            decode_clip_endpoint_url: config.endpoint_url("decode/clip"),
            decode_retry_schedule,
        })
    }

    /// Decodes one clip and returns regular samples followed by the literal
    /// endpoint frame, all labeled in EPISODE-relative seconds.
    ///
    /// The wire response deliberately uses source-absolute timestamps for the
    /// regular samples and an episode-relative timestamp for `last_frame`,
    /// matching the two stages of the existing CPU path. Every timestamp and
    /// the regular-frame count is checked against the originating request before
    /// any response is admitted into the index.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn decode_clip(
        &self,
        video_path: &Path,
        start_sec: f64,
        end_sec: f64,
        sample_fps: f64,
        max_dim: u32,
        dataset_fps: f64,
    ) -> Result<Vec<pareto_media::FrameSample>, GpuDecodeError> {
        let clip_sampling_contract =
            ClipSamplingContract::parse(start_sec, end_sec, sample_fps, max_dim, dataset_fps)
                .map_err(|contract_error| GpuDecodeError::InvalidRequest {
                    detail: contract_error.to_string(),
                })?;
        self.ensure_sidecar_circuit_is_closed()?;
        let video_path_text =
            video_path
                .to_str()
                .ok_or_else(|| GpuDecodeError::InvalidRequest {
                    detail: format!("video path is not valid UTF-8: {}", video_path.display()),
                })?;
        let request_body = DecodeClipRequest {
            video_path: video_path_text,
            start_sec,
            end_sec,
            max_dim,
            sampling_plan: clip_sampling_contract.sampling_plan(),
        };

        // One permit covers the complete logical request, including compact
        // retries, so a failing service cannot multiply the configured fan-out.
        let _request_permit = self
            .service_client
            .acquire_request_permit()
            .await
            .map_err(GpuDecodeError::from_service_access_error)?;
        // A request may have waited behind the call that opened the shared
        // circuit, so check again after acquiring its permit.
        self.ensure_sidecar_circuit_is_closed()?;
        let response = self.request_decode_with_retry(&request_body).await?;
        validate_and_translate_response(response, &clip_sampling_contract)
    }

    async fn request_decode_with_retry(
        &self,
        request_body: &DecodeClipRequest<'_>,
    ) -> Result<DecodeClipResponse, GpuDecodeError> {
        self.ensure_sidecar_circuit_is_closed()?;
        // backon owns the retry schedule. We own the classification (which
        // failures retry) and the circuit breaker that trips once an
        // availability failure exhausts its retries so the remaining clips
        // fail fast and the build aborts as a redeliverable job failure.
        let attempt_decode = || async {
            let response = self
                .service_client
                .post_json_for_bytes(
                    &self.decode_clip_endpoint_url,
                    request_body,
                    BINARY_DECODED_CLIP_CONTENT_TYPE,
                )
                .await?;
            parse_decode_clip_response(response)
        };
        let decode_result = attempt_decode
            .retry(self.decode_retry_schedule)
            .when(service_error_is_retryable)
            .notify(|error, delay| {
                tracing::warn!(error = %error, delay = ?delay, "retrying GPU decode sidecar request");
            })
            .await;
        if let Err(availability_error) = &decode_result
            && service_error_opens_circuit(availability_error)
        {
            self.open_sidecar_circuit(availability_error);
        }
        decode_result.map_err(GpuDecodeError::from_service_request_error)
    }

    fn ensure_sidecar_circuit_is_closed(&self) -> Result<(), GpuDecodeError> {
        self.service_client
            .ensure_circuit_is_closed()
            .map_err(GpuDecodeError::from_service_access_error)
    }

    fn open_sidecar_circuit(&self, availability_error: &ServiceHttpRequestError) {
        if self.service_client.open_circuit() {
            tracing::warn!(
                error = %availability_error,
                "GPU decode sidecar circuit opened; remaining clips will fail immediately"
            );
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum GpuDecodeError {
    #[error("invalid GPU decode request: {detail}")]
    InvalidRequest { detail: String },
    #[error("GPU decode health check failed: {detail}")]
    Health { detail: String },
    #[error("GPU decode HTTP transport error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("GPU decode sidecar returned HTTP {status}: {message}")]
    Api { status: u16, message: String },
    #[error("GPU decode sidecar returned an invalid response: {detail}")]
    InvalidResponse { detail: String },
    #[error("GPU decode request semaphore was closed")]
    RequestConcurrencyClosed,
    #[error("GPU decode sidecar circuit is open after an availability failure")]
    SidecarCircuitOpen,
}

impl GpuDecodeError {
    /// Classifies this failure for the job layer: availability trouble the
    /// sidecar recovers from on its own versus a deterministic rejection.
    pub(crate) fn failure_kind(&self) -> GpuDecodeFailureKind {
        match self {
            Self::Health { .. }
            | Self::Http(_)
            | Self::RequestConcurrencyClosed
            | Self::SidecarCircuitOpen => GpuDecodeFailureKind::SidecarUnavailable,
            Self::Api { status, .. } => {
                if matches!(status, 408 | 429) || *status >= 500 {
                    GpuDecodeFailureKind::SidecarUnavailable
                } else {
                    GpuDecodeFailureKind::RequestRejected
                }
            }
            Self::InvalidRequest { .. } | Self::InvalidResponse { .. } => {
                GpuDecodeFailureKind::RequestRejected
            }
        }
    }

    fn from_service_access_error(error: ServiceAccessError) -> Self {
        match error {
            ServiceAccessError::RequestConcurrencyClosed => Self::RequestConcurrencyClosed,
            ServiceAccessError::CircuitOpen => Self::SidecarCircuitOpen,
        }
    }

    fn from_service_request_error(error: ServiceHttpRequestError) -> Self {
        match error {
            ServiceHttpRequestError::Transport(source) => Self::Http(source),
            ServiceHttpRequestError::Api { status, message } => Self::Api { status, message },
            invalid_response_error @ (ServiceHttpRequestError::InvalidJson { .. }
            | ServiceHttpRequestError::InvalidResponseBody { .. }) => Self::InvalidResponse {
                detail: invalid_response_error.to_string(),
            },
        }
    }
}

#[derive(Debug, Serialize)]
struct DecodeClipRequest<'request> {
    video_path: &'request str,
    start_sec: f64,
    end_sec: f64,
    max_dim: u32,
    sampling_plan: &'request pareto_index_core::clip_sampling_contract::ClipSamplingPlan,
}

#[derive(Debug, Deserialize)]
struct DecodeClipResponse {
    frames: Vec<EncodedFrameResponse>,
    last_frame: EncodedFrameResponse,
}

#[derive(Debug, Deserialize)]
struct EncodedFrameResponse {
    t_sec: f64,
    jpeg: Vec<u8>,
}

#[derive(Debug, Deserialize)]
struct JsonDecodeClipResponse {
    frames: Vec<JsonEncodedFrameResponse>,
    last_frame: JsonEncodedFrameResponse,
}

#[derive(Debug, Deserialize)]
struct JsonEncodedFrameResponse {
    t_sec: f64,
    jpeg_b64: String,
}

#[derive(Debug, Deserialize)]
struct HealthResponse {
    status: String,
}

async fn fetch_health(
    service_client: &ResilientServiceClient,
    health_endpoint_url: &str,
) -> Result<(), GpuDecodeError> {
    let health: HealthResponse = tokio::time::timeout(
        HEALTH_CHECK_TIMEOUT,
        service_client.get_json(health_endpoint_url, "health response"),
    )
    .await
    .map_err(|_| GpuDecodeError::Health {
        detail: format!("{health_endpoint_url} timed out after {HEALTH_CHECK_TIMEOUT:?}"),
    })?
    .map_err(|health_error| GpuDecodeError::Health {
        detail: format!("{health_endpoint_url} {health_error}"),
    })?;
    if !health.status.trim().eq_ignore_ascii_case("ok") {
        return Err(GpuDecodeError::Health {
            detail: format!(
                "{health_endpoint_url} reported status {:?}, expected \"ok\"",
                health.status
            ),
        });
    }
    Ok(())
}

fn validate_and_translate_response(
    response: DecodeClipResponse,
    clip_sampling_contract: &ClipSamplingContract,
) -> Result<Vec<pareto_media::FrameSample>, GpuDecodeError> {
    if response.frames.len() != clip_sampling_contract.regular_source_timestamps().len() {
        return Err(GpuDecodeError::InvalidResponse {
            detail: format!(
                "returned {} regular frames, expected {}",
                response.frames.len(),
                clip_sampling_contract.regular_source_timestamps().len()
            ),
        });
    }

    let mut frame_samples = Vec::with_capacity(response.frames.len() + 1);
    for (frame_ordinal, (encoded_frame, expected_timestamp)) in response
        .frames
        .into_iter()
        .zip(
            clip_sampling_contract
                .regular_source_timestamps()
                .iter()
                .copied(),
        )
        .enumerate()
    {
        let frame_label = format!("regular frame {frame_ordinal}");
        ClipSamplingContract::validate_timestamp(
            encoded_frame.t_sec,
            expected_timestamp,
            &frame_label,
        )
        .map_err(|contract_error| GpuDecodeError::InvalidResponse {
            detail: contract_error.to_string(),
        })?;
        frame_samples.push(pareto_media::FrameSample {
            // Preserve the CPU path's exact arithmetic: source-absolute label
            // first, subtraction second. Computing ordinal/fps directly can
            // differ in the low bits for a large source offset.
            t_sec: clip_sampling_contract.rebase_regular_timestamp(encoded_frame.t_sec),
            jpeg: validate_binary_thumbnail(encoded_frame.jpeg, &frame_label)?,
        });
    }

    ClipSamplingContract::validate_timestamp(
        response.last_frame.t_sec,
        clip_sampling_contract.last_episode_timestamp(),
        "last_frame",
    )
    .map_err(|contract_error| GpuDecodeError::InvalidResponse {
        detail: contract_error.to_string(),
    })?;
    frame_samples.push(pareto_media::FrameSample {
        // `last_frame` is already episode-relative on the wire. It must remain
        // last even when its synthetic timestamp precedes a regular sample.
        t_sec: response.last_frame.t_sec,
        jpeg: validate_binary_thumbnail(response.last_frame.jpeg, "last_frame")?,
    });
    Ok(frame_samples)
}

fn parse_decode_clip_response(
    response: ServiceResponseBytes,
) -> Result<DecodeClipResponse, ServiceHttpRequestError> {
    if response
        .content_type
        .as_deref()
        .is_some_and(|content_type| {
            content_type
                .split(';')
                .next()
                .is_some_and(|media_type| media_type.trim() == BINARY_DECODED_CLIP_CONTENT_TYPE)
        })
    {
        return decode_binary_clip_response(&response.body).map_err(|detail| {
            ServiceHttpRequestError::InvalidResponseBody {
                response_name: "binary decode response",
                detail,
            }
        });
    }
    let json_response: JsonDecodeClipResponse =
        serde_json::from_slice(&response.body).map_err(|source| {
            ServiceHttpRequestError::InvalidJson {
                response_name: "decode response",
                source,
            }
        })?;
    let translate_frame = |frame: JsonEncodedFrameResponse, frame_label: &str| {
        decode_and_validate_thumbnail_jpeg(&frame.jpeg_b64, frame_label)
            .map(|jpeg| EncodedFrameResponse {
                t_sec: frame.t_sec,
                jpeg,
            })
            .map_err(
                |contract_error| ServiceHttpRequestError::InvalidResponseBody {
                    response_name: "decode response",
                    detail: contract_error.to_string(),
                },
            )
    };
    let frames = json_response
        .frames
        .into_iter()
        .enumerate()
        .map(|(frame_ordinal, frame)| {
            translate_frame(frame, &format!("regular frame {frame_ordinal}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let last_frame = translate_frame(json_response.last_frame, "last_frame")?;
    Ok(DecodeClipResponse { frames, last_frame })
}

fn decode_binary_clip_response(response_body: &[u8]) -> Result<DecodeClipResponse, String> {
    if response_body.len() < BINARY_DECODED_CLIP_HEADER_BYTES {
        return Err("binary decode response header is truncated".to_owned());
    }
    if &response_body[..BINARY_DECODED_CLIP_MAGIC.len()] != BINARY_DECODED_CLIP_MAGIC {
        return Err("binary decode response has an unknown magic or version".to_owned());
    }
    let regular_frame_count_u32 = read_binary_u32(response_body, 4)?;
    if regular_frame_count_u32 > MAX_REGULAR_FRAMES_PER_CLIP {
        return Err(format!(
            "binary decode response has {regular_frame_count_u32} regular frames; maximum is \
             {MAX_REGULAR_FRAMES_PER_CLIP}"
        ));
    }
    let regular_frame_count = usize::try_from(regular_frame_count_u32)
        .map_err(|_| "binary decode response frame count exceeds platform size".to_owned())?;
    let total_frame_count = regular_frame_count
        .checked_add(1)
        .ok_or_else(|| "binary decode response frame count overflows".to_owned())?;
    let mut cursor = BINARY_DECODED_CLIP_HEADER_BYTES;
    let mut decoded_frames = Vec::with_capacity(total_frame_count);
    for frame_ordinal in 0..total_frame_count {
        let timestamp_end = cursor + 8;
        let timestamp_bytes: [u8; 8] = response_body
            .get(cursor..timestamp_end)
            .ok_or_else(|| format!("binary decode frame {frame_ordinal} timestamp is truncated"))?
            .try_into()
            .expect("exact f64 slice length");
        cursor = timestamp_end;
        let jpeg_size = read_binary_u32(response_body, cursor)? as usize;
        cursor += 4;
        let jpeg_end = cursor
            .checked_add(jpeg_size)
            .ok_or_else(|| format!("binary decode frame {frame_ordinal} size overflows"))?;
        let jpeg = response_body
            .get(cursor..jpeg_end)
            .ok_or_else(|| format!("binary decode frame {frame_ordinal} JPEG is truncated"))?
            .to_vec();
        cursor = jpeg_end;
        decoded_frames.push(EncodedFrameResponse {
            t_sec: f64::from_le_bytes(timestamp_bytes),
            jpeg,
        });
    }
    if cursor != response_body.len() {
        return Err("binary decode response has trailing bytes".to_owned());
    }
    let last_frame = decoded_frames
        .pop()
        .expect("wire format always carries one last frame");
    Ok(DecodeClipResponse {
        frames: decoded_frames,
        last_frame,
    })
}

fn read_binary_u32(response_body: &[u8], cursor: usize) -> Result<u32, String> {
    let integer_end = cursor + 4;
    let integer_bytes: [u8; 4] = response_body
        .get(cursor..integer_end)
        .ok_or_else(|| "binary decode response is truncated".to_owned())?
        .try_into()
        .expect("exact u32 slice length");
    Ok(u32::from_le_bytes(integer_bytes))
}

fn validate_binary_thumbnail(jpeg: Vec<u8>, frame_label: &str) -> Result<Vec<u8>, GpuDecodeError> {
    validate_thumbnail_jpeg_bytes(&jpeg, frame_label).map_err(|contract_error| {
        GpuDecodeError::InvalidResponse {
            detail: contract_error.to_string(),
        }
    })?;
    Ok(jpeg)
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use base64::Engine as _;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

    use super::*;

    #[test]
    fn sidecar_failures_classify_availability_apart_from_deterministic_rejection() {
        let unavailable_cases = [
            GpuDecodeError::Health {
                detail: "handshake failed".to_owned(),
            },
            GpuDecodeError::SidecarCircuitOpen,
            GpuDecodeError::Api {
                status: 503,
                message: "restarting".to_owned(),
            },
            GpuDecodeError::Api {
                status: 500,
                message: "cuda context lost".to_owned(),
            },
        ];
        for unavailable_error in unavailable_cases {
            assert_eq!(
                unavailable_error.failure_kind(),
                GpuDecodeFailureKind::SidecarUnavailable,
                "{unavailable_error}"
            );
        }

        let rejected_cases = [
            GpuDecodeError::Api {
                status: 422,
                message: "timestamp beyond duration".to_owned(),
            },
            GpuDecodeError::InvalidResponse {
                detail: "frame count mismatch".to_owned(),
            },
            GpuDecodeError::InvalidRequest {
                detail: "non-utf8 path".to_owned(),
            },
        ];
        for rejected_error in rejected_cases {
            assert_eq!(
                rejected_error.failure_kind(),
                GpuDecodeFailureKind::RequestRejected,
                "{rejected_error}"
            );
        }
    }

    #[test]
    fn binary_decode_response_preserves_timestamps_and_jpeg_bytes() {
        let regular_jpeg = jpeg_with_marker(7);
        let last_jpeg = jpeg_with_marker(99);
        let mut response_body = BINARY_DECODED_CLIP_MAGIC.to_vec();
        response_body.extend_from_slice(&1_u32.to_le_bytes());
        response_body.extend_from_slice(&12.5_f64.to_le_bytes());
        response_body.extend_from_slice(
            &u32::try_from(regular_jpeg.len())
                .expect("test JPEG fits u32")
                .to_le_bytes(),
        );
        response_body.extend_from_slice(&regular_jpeg);
        response_body.extend_from_slice(&0.75_f64.to_le_bytes());
        response_body.extend_from_slice(
            &u32::try_from(last_jpeg.len())
                .expect("test JPEG fits u32")
                .to_le_bytes(),
        );
        response_body.extend_from_slice(&last_jpeg);

        let decoded_response =
            decode_binary_clip_response(&response_body).expect("valid binary response");

        assert_eq!(decoded_response.frames.len(), 1);
        assert_eq!(
            decoded_response.frames[0].t_sec.to_bits(),
            12.5_f64.to_bits()
        );
        assert_eq!(decoded_response.frames[0].jpeg, regular_jpeg);
        assert_eq!(
            decoded_response.last_frame.t_sec.to_bits(),
            0.75_f64.to_bits()
        );
        assert_eq!(decoded_response.last_frame.jpeg, last_jpeg);
    }

    fn json_response(status_code: u16, body: serde_json::Value) -> ResponseTemplate {
        ResponseTemplate::new(status_code).set_body_json(body)
    }

    fn healthy_response() -> ResponseTemplate {
        json_response(200, serde_json::json!({ "status": "ok" }))
    }

    /// Serves each scripted decode response exactly once, in order, then falls
    /// back to a 500 so an over-eager client fails loudly instead of hanging.
    /// Records each request's arrival [`Instant`]: wiremock applies a
    /// template's delay between this call and writing the response, so the
    /// concurrency test can prove two requests never overlapped by checking
    /// that the second arrived no earlier than the first's delayed response.
    struct ScriptedDecodeResponses {
        remaining_responses: Mutex<VecDeque<ResponseTemplate>>,
        request_arrival_instants: Arc<Mutex<Vec<Instant>>>,
    }

    impl Respond for ScriptedDecodeResponses {
        fn respond(&self, _request: &Request) -> ResponseTemplate {
            self.request_arrival_instants
                .lock()
                .expect("arrival-instant lock")
                .push(Instant::now());
            self.remaining_responses
                .lock()
                .expect("scripted-response lock")
                .pop_front()
                .unwrap_or_else(|| {
                    json_response(500, serde_json::json!({ "detail": "no canned response" }))
                })
        }
    }

    struct FakeDecodeServer {
        mock_server: MockServer,
        decode_request_arrival_instants: Arc<Mutex<Vec<Instant>>>,
    }

    impl FakeDecodeServer {
        async fn spawn(
            health_response: ResponseTemplate,
            decode_responses: Vec<ResponseTemplate>,
        ) -> Self {
            let mock_server = MockServer::start().await;
            Mock::given(method("GET"))
                .and(path("/health"))
                .respond_with(health_response)
                .mount(&mock_server)
                .await;
            let decode_request_arrival_instants = Arc::new(Mutex::new(Vec::new()));
            Mock::given(method("POST"))
                .and(path("/decode/clip"))
                .respond_with(ScriptedDecodeResponses {
                    remaining_responses: Mutex::new(VecDeque::from(decode_responses)),
                    request_arrival_instants: Arc::clone(&decode_request_arrival_instants),
                })
                .mount(&mock_server)
                .await;
            Self {
                mock_server,
                decode_request_arrival_instants,
            }
        }

        fn base_url(&self) -> String {
            self.mock_server.uri()
        }

        async fn requests_for_path(&self, requested_path: &str) -> Vec<Request> {
            self.mock_server
                .received_requests()
                .await
                .expect("wiremock request recording is enabled")
                .into_iter()
                .filter(|request| request.url.path() == requested_path)
                .collect()
        }
    }

    fn jpeg_with_marker(marker: u8) -> Vec<u8> {
        vec![0xff, 0xd8, 0xff, 0xe0, marker, 0xff, 0xd9]
    }

    fn encoded_jpeg_with_marker(marker: u8) -> String {
        base64::engine::general_purpose::STANDARD.encode(jpeg_with_marker(marker))
    }

    fn valid_response_for(
        start_sec: f64,
        end_sec: f64,
        sample_fps: f64,
        dataset_fps: f64,
    ) -> serde_json::Value {
        let sampling_contract =
            ClipSamplingContract::parse(start_sec, end_sec, sample_fps, 512, dataset_fps)
                .expect("valid timestamps");
        let frames: Vec<serde_json::Value> = sampling_contract
            .regular_source_timestamps()
            .iter()
            .copied()
            .enumerate()
            .map(|(frame_ordinal, t_sec)| {
                serde_json::json!({
                    "t_sec": t_sec,
                    "jpeg_b64": encoded_jpeg_with_marker(
                        u8::try_from(frame_ordinal).unwrap_or(u8::MAX)
                    ),
                })
            })
            .collect();
        serde_json::json!({
            "frames": frames,
            "last_frame": {
                "t_sec": sampling_contract.last_episode_timestamp(),
                "jpeg_b64": encoded_jpeg_with_marker(250),
            }
        })
    }

    fn test_config(base_url: &str, request_concurrency: usize) -> GpuDecodeConfig {
        GpuDecodeConfig::new(base_url, request_concurrency).expect("valid test config")
    }

    /// Client with the production wiring but a two-attempt, near-immediate
    /// retry schedule, so retry-exhaustion tests do not sleep through the
    /// roughly one-minute restart-riding production budget.
    const TEST_DECODE_ATTEMPTS: u32 = 2;

    async fn test_client(
        base_url: &str,
        request_concurrency: usize,
    ) -> Result<GpuDecodeClient, GpuDecodeError> {
        GpuDecodeClient::with_retry_schedule(
            &test_config(base_url, request_concurrency),
            service_retry_backoff(TEST_DECODE_ATTEMPTS, Duration::from_millis(10)),
        )
        .await
    }

    #[test]
    fn config_normalizes_urls_and_exposes_the_default_concurrency() {
        let config = GpuDecodeConfig::with_default_concurrency("  http://127.0.0.1:8000///  ")
            .expect("valid config");
        assert_eq!(config.base_url(), "http://127.0.0.1:8000");
        assert_eq!(config.request_concurrency(), DEFAULT_GPU_DECODE_CONCURRENCY);

        let blank_url_error = GpuDecodeConfig::new("   ", 1).expect_err("blank URL rejected");
        assert!(format!("{blank_url_error:#}").contains("must not be empty"));
        let scheme_error =
            GpuDecodeConfig::new("ftp://decoder.example", 1).expect_err("non-HTTP URL rejected");
        assert!(format!("{scheme_error:#}").contains("must use http or https"));
        let zero_concurrency_error =
            GpuDecodeConfig::new("http://decoder.example", 0).expect_err("zero slots rejected");
        assert!(
            zero_concurrency_error
                .to_string()
                .contains("concurrency must be at least 1")
        );
    }

    #[test]
    fn regular_timestamp_count_matches_ffmpeg_round_nearest_for_frame_aligned_windows() {
        let dataset_fps = 30.0;
        let sample_fps = 6.5;

        let twelve_samples =
            ClipSamplingContract::parse(0.0, 56.0 / dataset_fps, sample_fps, 512, dataset_fps)
                .expect("frame-aligned window with regular samples");
        assert_eq!(twelve_samples.regular_source_timestamps().len(), 12);
        assert_eq!(
            twelve_samples.regular_source_timestamps()[11].to_bits(),
            (11.0 / sample_fps).to_bits()
        );

        let thirteen_samples =
            ClipSamplingContract::parse(0.0, 58.0 / dataset_fps, sample_fps, 512, dataset_fps)
                .expect("frame-aligned window rounds upward");
        assert_eq!(thirteen_samples.regular_source_timestamps().len(), 13);

        let zero_sample_contract =
            ClipSamplingContract::parse(0.0, 2.0 / dataset_fps, sample_fps, 512, dataset_fps)
                .expect(
                    "a sub-half-interval window is a valid endpoint-only plan (CPU-path parity)",
                );
        assert!(zero_sample_contract.regular_source_timestamps().is_empty());

        let maximum_bounded_samples = ClipSamplingContract::parse(0.0, 4_096.0, 1.0, 512, 30.0)
            .expect("the maximum bounded request remains valid");
        assert_eq!(
            maximum_bounded_samples.regular_source_timestamps().len(),
            usize::try_from(crate::clip_sampling_contract::MAX_REGULAR_FRAMES_PER_CLIP)
                .expect("frame limit fits usize")
        );
        let oversized_request_error = ClipSamplingContract::parse(0.0, 4_097.0, 1.0, 512, 30.0)
            .expect_err("requests above the frame bound must fail before allocation");
        assert!(oversized_request_error.to_string().contains("maximum"));
    }

    #[test]
    fn python_json_timestamp_decimals_round_trip_to_the_cpu_float_bits() {
        // Python emits this shortest decimal for 1.0 / 6.5. serde_json's
        // default fast parser rounds it one ULP downward; the crate's
        // `float_roundtrip` feature is therefore part of the wire contract.
        let parsed_timestamp: f64 =
            serde_json::from_str("0.15384615384615385").expect("parse Python JSON float");
        assert_eq!(parsed_timestamp.to_bits(), (1.0_f64 / 6.5).to_bits());
    }

    #[tokio::test]
    async fn health_handshake_and_decode_translate_the_exact_wire_contract() {
        let start_sec: f64 = 10.0;
        let end_sec: f64 = 11.3;
        let sample_fps: f64 = 2.0;
        let dataset_fps: f64 = 1.0;
        let regular_source_timestamps = [
            start_sec,
            start_sec + 1.0 / sample_fps,
            start_sec + 2.0 / sample_fps,
        ];
        let last_episode_timestamp = ((end_sec - start_sec) - 1.0 / dataset_fps).max(0.0);
        let response_body = serde_json::json!({
            "frames": [
                { "t_sec": regular_source_timestamps[0], "jpeg_b64": encoded_jpeg_with_marker(1) },
                { "t_sec": regular_source_timestamps[1], "jpeg_b64": encoded_jpeg_with_marker(2) },
                { "t_sec": regular_source_timestamps[2], "jpeg_b64": encoded_jpeg_with_marker(3) },
            ],
            "last_frame": {
                "t_sec": last_episode_timestamp,
                "jpeg_b64": encoded_jpeg_with_marker(99),
            }
        });
        let server =
            FakeDecodeServer::spawn(healthy_response(), vec![json_response(200, response_body)])
                .await;
        let client = test_client(&server.base_url(), 4)
            .await
            .expect("health handshake");

        let samples = client
            .decode_clip(
                Path::new("/shared/cache/video.mp4"),
                start_sec,
                end_sec,
                sample_fps,
                512,
                dataset_fps,
            )
            .await
            .expect("decode response");

        let returned_timestamps: Vec<f64> = samples
            .iter()
            .map(|frame_sample| frame_sample.t_sec)
            .collect();
        let expected_timestamps = [
            regular_source_timestamps[0] - start_sec,
            regular_source_timestamps[1] - start_sec,
            regular_source_timestamps[2] - start_sec,
            last_episode_timestamp,
        ];
        assert_eq!(
            returned_timestamps
                .iter()
                .map(|timestamp| timestamp.to_bits())
                .collect::<Vec<_>>(),
            expected_timestamps
                .iter()
                .map(|timestamp| timestamp.to_bits())
                .collect::<Vec<_>>(),
            "regular frames are rebased and last_frame remains appended, not timestamp-sorted"
        );
        assert_eq!(samples[0].jpeg, jpeg_with_marker(1));
        assert_eq!(samples[3].jpeg, jpeg_with_marker(99));

        let health_requests = server.requests_for_path("/health").await;
        assert_eq!(health_requests.len(), 1);
        assert_eq!(health_requests[0].method, "GET");
        let decode_requests = server.requests_for_path("/decode/clip").await;
        assert_eq!(decode_requests.len(), 1);
        assert_eq!(decode_requests[0].method, "POST");
        let request_body: serde_json::Value =
            serde_json::from_slice(&decode_requests[0].body).expect("request JSON");
        assert_eq!(request_body["video_path"], "/shared/cache/video.mp4");
        assert_eq!(request_body["start_sec"], start_sec);
        assert_eq!(request_body["end_sec"], end_sec);
        assert_eq!(request_body["max_dim"], 512);
        assert_eq!(
            request_body["sampling_plan"]["regular_source_timestamps"],
            serde_json::json!(regular_source_timestamps)
        );
        assert_eq!(
            request_body["sampling_plan"]["regular_selection_timestamps"],
            serde_json::json!([
                start_sec + 0.5 / sample_fps,
                start_sec + 1.5 / sample_fps,
                start_sec + 2.5 / sample_fps,
            ])
        );
        assert_eq!(
            request_body["sampling_plan"]["last_episode_timestamp"],
            last_episode_timestamp
        );
    }

    #[tokio::test]
    async fn response_validation_rejects_count_timestamp_base64_and_non_jpeg_errors() {
        let last_frame = serde_json::json!({
            "t_sec": 0.5,
            "jpeg_b64": encoded_jpeg_with_marker(9),
        });
        let invalid_responses = [
            (
                "regular frames",
                serde_json::json!({ "frames": [], "last_frame": last_frame.clone() }),
            ),
            (
                "timestamp",
                serde_json::json!({
                    "frames": [{ "t_sec": 0.25, "jpeg_b64": encoded_jpeg_with_marker(1) }],
                    "last_frame": last_frame.clone(),
                }),
            ),
            (
                "base64",
                serde_json::json!({
                    "frames": [{ "t_sec": 0.0, "jpeg_b64": "%%%" }],
                    "last_frame": last_frame.clone(),
                }),
            ),
            (
                "JPEG signature",
                serde_json::json!({
                    "frames": [{
                        "t_sec": 0.0,
                        "jpeg_b64": base64::engine::general_purpose::STANDARD.encode([1, 2, 3]),
                    }],
                    "last_frame": last_frame,
                }),
            ),
        ];

        for (expected_error_fragment, invalid_response) in invalid_responses {
            let server = FakeDecodeServer::spawn(
                healthy_response(),
                vec![json_response(200, invalid_response)],
            )
            .await;
            let client = test_client(&server.base_url(), 1)
                .await
                .expect("health handshake");
            let error = client
                .decode_clip(Path::new("/video.mp4"), 0.0, 1.0, 1.0, 512, 2.0)
                .await
                .expect_err("invalid response must be rejected");
            assert!(
                matches!(
                    error,
                    GpuDecodeError::InvalidResponse { ref detail }
                        if detail.contains(expected_error_fragment)
                ),
                "expected {expected_error_fragment:?} in {error:?}"
            );
        }
    }

    #[tokio::test]
    async fn transient_service_failure_is_retried_before_success() {
        let transient_failure =
            json_response(503, serde_json::json!({ "detail": "worker restarting" }))
                .insert_header("Retry-After", "0");
        let server = FakeDecodeServer::spawn(
            healthy_response(),
            vec![
                transient_failure,
                json_response(200, valid_response_for(0.0, 1.0, 1.0, 2.0)),
            ],
        )
        .await;
        let client = test_client(&server.base_url(), 1)
            .await
            .expect("health handshake");

        let samples = client
            .decode_clip(Path::new("/video.mp4"), 0.0, 1.0, 1.0, 512, 2.0)
            .await
            .expect("retry succeeds");
        assert_eq!(samples.len(), 2);
        assert_eq!(server.requests_for_path("/decode/clip").await.len(), 2);
    }

    #[tokio::test]
    async fn exhausted_service_outage_opens_the_circuit_for_subsequent_clips() {
        let service_unavailable =
            json_response(503, serde_json::json!({ "detail": "workers unavailable" }))
                .insert_header("Retry-After", "0");
        let server = FakeDecodeServer::spawn(
            healthy_response(),
            vec![service_unavailable; TEST_DECODE_ATTEMPTS as usize],
        )
        .await;
        let client = test_client(&server.base_url(), 1)
            .await
            .expect("health handshake");

        let initial_outage_error = client
            .decode_clip(Path::new("/video-a.mp4"), 0.0, 1.0, 1.0, 512, 2.0)
            .await
            .expect_err("exhausted service outage must fail");
        assert!(matches!(
            initial_outage_error,
            GpuDecodeError::Api { status: 503, .. }
        ));
        let request_count_after_outage = server.requests_for_path("/decode/clip").await.len();
        assert_eq!(request_count_after_outage, TEST_DECODE_ATTEMPTS as usize);

        let circuit_open_error = client
            .decode_clip(Path::new("/video-b.mp4"), 0.0, 1.0, 1.0, 512, 2.0)
            .await
            .expect_err("subsequent clips must fail without another sidecar request");
        assert!(matches!(
            circuit_open_error,
            GpuDecodeError::SidecarCircuitOpen
        ));
        assert_eq!(
            server.requests_for_path("/decode/clip").await.len(),
            request_count_after_outage,
            "an open circuit must not contact the sidecar"
        );
    }

    #[tokio::test]
    async fn client_error_does_not_open_the_circuit_for_the_next_clip() {
        let server = FakeDecodeServer::spawn(
            healthy_response(),
            vec![
                json_response(400, serde_json::json!({ "detail": "bad path" })),
                json_response(200, valid_response_for(0.0, 1.0, 1.0, 2.0)),
            ],
        )
        .await;
        let client = test_client(&server.base_url(), 1)
            .await
            .expect("health handshake");

        let error = client
            .decode_clip(Path::new("/video.mp4"), 0.0, 1.0, 1.0, 512, 2.0)
            .await
            .expect_err("400 must be fatal");
        assert!(matches!(error, GpuDecodeError::Api { status: 400, .. }));

        let samples = client
            .decode_clip(Path::new("/video.mp4"), 0.0, 1.0, 1.0, 512, 2.0)
            .await
            .expect("a media-specific client error must not disable later clips");
        assert_eq!(samples.len(), 2);
        assert_eq!(server.requests_for_path("/decode/clip").await.len(), 2);
    }

    #[tokio::test]
    async fn invalid_response_does_not_open_the_circuit_for_the_next_clip() {
        let server = FakeDecodeServer::spawn(
            healthy_response(),
            vec![
                ResponseTemplate::new(200).set_body_raw("not valid JSON", "application/json"),
                json_response(200, valid_response_for(0.0, 1.0, 1.0, 2.0)),
            ],
        )
        .await;
        let client = test_client(&server.base_url(), 1)
            .await
            .expect("health handshake");

        let invalid_response_error = client
            .decode_clip(Path::new("/video-a.mp4"), 0.0, 1.0, 1.0, 512, 2.0)
            .await
            .expect_err("malformed JSON must be rejected");
        assert!(matches!(
            invalid_response_error,
            GpuDecodeError::InvalidResponse { .. }
        ));

        let samples = client
            .decode_clip(Path::new("/video-b.mp4"), 0.0, 1.0, 1.0, 512, 2.0)
            .await
            .expect("an invalid response must not disable later clips");
        assert_eq!(samples.len(), 2);
        assert_eq!(server.requests_for_path("/decode/clip").await.len(), 2);
    }

    #[tokio::test]
    async fn media_decode_failure_does_not_open_the_circuit_for_the_next_clip() {
        let media_decode_failure =
            json_response(500, serde_json::json!({ "detail": "corrupt video" }))
                .insert_header("Retry-After", "0");
        let server = FakeDecodeServer::spawn(
            healthy_response(),
            vec![
                media_decode_failure.clone(),
                media_decode_failure,
                json_response(200, valid_response_for(0.0, 1.0, 1.0, 2.0)),
            ],
        )
        .await;
        let client = test_client(&server.base_url(), 1)
            .await
            .expect("health handshake");

        let media_error = client
            .decode_clip(Path::new("/corrupt.mp4"), 0.0, 1.0, 1.0, 512, 2.0)
            .await
            .expect_err("media decode failure must be returned after one retry");
        assert!(matches!(
            media_error,
            GpuDecodeError::Api { status: 500, .. }
        ));

        let samples = client
            .decode_clip(Path::new("/healthy.mp4"), 0.0, 1.0, 1.0, 512, 2.0)
            .await
            .expect("one bad video must not disable later clips");
        assert_eq!(samples.len(), 2);
        assert_eq!(server.requests_for_path("/decode/clip").await.len(), 3);
    }

    #[tokio::test]
    async fn request_semaphore_bounds_logical_decode_concurrency() {
        // Overlap is probed through arrival times: wiremock cannot expose
        // response-write completion, but it guarantees each response is
        // delayed by at least `decode_response_delay` after its recorded
        // arrival. A serialized client therefore cannot land its second
        // request before the first arrival plus the delay, while a client
        // with a broken semaphore lands both `tokio::join!`ed requests within
        // microseconds of each other.
        let decode_response_delay = Duration::from_millis(50);
        let delayed_response = json_response(200, valid_response_for(0.0, 1.0, 1.0, 2.0))
            .set_delay(decode_response_delay);
        let server = FakeDecodeServer::spawn(
            healthy_response(),
            vec![delayed_response.clone(), delayed_response],
        )
        .await;
        let client = test_client(&server.base_url(), 1)
            .await
            .expect("health handshake");

        let first_decode = client.decode_clip(Path::new("/video-a.mp4"), 0.0, 1.0, 1.0, 512, 2.0);
        let second_decode = client.decode_clip(Path::new("/video-b.mp4"), 0.0, 1.0, 1.0, 512, 2.0);
        let (first_result, second_result) = tokio::join!(first_decode, second_decode);
        first_result.expect("first decode");
        second_result.expect("second decode");

        let decode_request_arrivals = server
            .decode_request_arrival_instants
            .lock()
            .expect("arrival-instant lock");
        assert_eq!(decode_request_arrivals.len(), 2);
        let arrival_gap = decode_request_arrivals[1] - decode_request_arrivals[0];
        assert!(
            arrival_gap >= decode_response_delay,
            "a concurrency-one client must not overlap sidecar requests: the second decode \
             arrived {arrival_gap:?} after the first, inside the first response's \
             {decode_response_delay:?} delay window"
        );
    }

    #[tokio::test]
    async fn unhealthy_status_fails_the_startup_handshake() {
        let server = FakeDecodeServer::spawn(
            json_response(200, serde_json::json!({ "status": "starting" })),
            Vec::new(),
        )
        .await;
        let error = test_client(&server.base_url(), 1)
            .await
            .expect_err("unhealthy service must be rejected");
        assert!(matches!(error, GpuDecodeError::Health { .. }));
        assert!(server.requests_for_path("/decode/clip").await.is_empty());
    }

    #[tokio::test]
    async fn invalid_clip_parameters_are_rejected_before_a_decode_request() {
        let server = FakeDecodeServer::spawn(healthy_response(), Vec::new()).await;
        let client = test_client(&server.base_url(), 1)
            .await
            .expect("health handshake");

        let error = client
            .decode_clip(Path::new("/video.mp4"), 1.0, 1.0, 0.0, 1, 0.0)
            .await
            .expect_err("invalid clip parameters must fail locally");
        assert!(matches!(error, GpuDecodeError::InvalidRequest { .. }));
        assert!(server.requests_for_path("/decode/clip").await.is_empty());
    }
}

//! HTTP client for proxy mode: every CLI verb that can run against a pareto
//! server goes through here, so the server wire contract lives in ONE place.
//!
//! Every request carries `X-Pareto-Actor: cli`, and — when a legacy CLI operator
//! credential is configured through `PARETO_ADMIN_TOKEN` — an
//! `Authorization: Bearer <token>` header (harmless on reads, required for
//! privileged capabilities in gated mode). Server
//! errors are the documented `{code, message}` body; both parts are surfaced
//! verbatim in the returned error so the process exits nonzero with the full
//! story, and a 401 carries an actionable operator-credential hint.

use std::time::Duration;

use anyhow::Context;
use futures::StreamExt as _;
use secrecy::SecretString;
use pareto_api_client::ParetoApiClient;
use pareto_index::BackfillOutcome;

use crate::contract::{
    AnnotationData, AnnotationRemovalData, AnnotationRemovalOutcome, ConsistencyReportData,
    DatasetHitData, DatasetSearchResultsData, DatasetSummaryData, DuplicateGroupData,
    EpisodeConsistencyData, EpisodeHitData, EpisodeNeighborData, EpisodeScoreData,
    ExportReportData, FrameHitData, ProbeCoverageEntryData, SearchResultsData,
};

const CLI_ACTOR: &str = "cli";
/// How long the capabilities probe waits for `GET /api/datasets`.
const REACHABILITY_PROBE_TIMEOUT: Duration = Duration::from_secs(1);
/// Poll interval for durable jobs.
const JOB_POLL_INTERVAL: Duration = Duration::from_millis(500);
/// Pause before re-opening a recycled or dropped progress stream.
const PROGRESS_RECONNECT_BACKOFF: Duration = Duration::from_secs(5);
/// Consecutive failures to OPEN the progress stream before giving up — an
/// unreachable server, not routine Cloud Run response recycling.
const MAX_PROGRESS_CONNECT_FAILURES: u32 = 10;

/// Why one progress-stream connection ended. Disconnects are the NORMAL case
/// for long builds because intermediaries recycle responses, so they live on
/// the success side; the caller re-checks the dataset status and reconnects.
enum ProgressStreamEnd {
    /// The server reported the build failed — a business verdict.
    BuildFailed { error: String },
    /// The stream ended (cleanly or mid-transfer) without a terminal event.
    Disconnected,
}

/// A pareto server base URL, normalized (no trailing slash) at construction.
#[derive(Debug, Clone)]
pub(crate) struct ServerClient {
    protocol_client: ParetoApiClient,
}

/// Outcome of a similar-episodes lookup; `EpisodeNotInIndex` is a success
/// variant so `triage` can tolerate rollout episodes the index never saw
/// while `similar` reports them as errors.
#[derive(Debug)]
pub(crate) enum SimilarLookup {
    Found(Vec<EpisodeNeighborData>),
    EpisodeNotInIndex,
}

/// Result of proxied indexing after the SSE progress stream terminated.
#[derive(Debug)]
pub(crate) struct ProxyIndexOutcome {
    pub(crate) dataset_id: String,
    pub(crate) episodes: u32,
    pub(crate) frames_indexed: u64,
}

/// Result of a proxied catalog attach (`POST /api/datasets/attach`): no build
/// runs, so it carries only the dataset id and its reported status.
#[derive(Debug)]
pub(crate) struct ProxyAttachOutcome {
    pub(crate) dataset_id: String,
    pub(crate) status: String,
}

/// Result of a proxied backfill after its durable job reaches a terminal state.
#[derive(Debug)]
pub(crate) struct ProxyBackfillOutcome {
    pub(crate) job_id: String,
    pub(crate) result: BackfillOutcome,
}

pub(crate) use pareto_api_client::{
    DatasetSearchRequest as ProxyDatasetSearchRequest, ProgressEvent as ServerProgressEvent,
    SearchRequest as ProxySearchRequest, SearchScope as ProxySearchScope,
};

impl ServerClient {
    /// Builds a client for `base_url`, attaching `admin_token` as a bearer on
    /// every request when it is `Some`.
    pub(crate) fn new(
        base_url: &str,
        admin_token: Option<SecretString>,
        organization_id: Option<pareto_api_types::OrganizationId>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            protocol_client: ParetoApiClient::new(
                base_url,
                CLI_ACTOR,
                admin_token,
                organization_id,
            )?,
        })
    }

    /// `GET /api/access`: whether the server gates writes behind an admin
    /// token (proxy-mode source of `writes_require_admin`).
    pub(crate) async fn writes_require_admin(&self) -> anyhow::Result<bool> {
        let access = self.protocol_client.access().await?;
        Ok(access.writes_require_admin)
    }

    /// Queue one exact-file acquisition and return its durable job id.
    pub(crate) async fn submit_acquisition(
        &self,
        request: &pareto_api_types::CreateAcquisitionJobRequest,
    ) -> anyhow::Result<String> {
        Ok(self
            .protocol_client
            .submit_acquisition(request)
            .await?
            .job_id)
    }

    /// Queue one typed conversion and return its durable job id.
    pub(crate) async fn submit_conversion(
        &self,
        request: &pareto_api_types::CreateConversionJobRequest,
    ) -> anyhow::Result<String> {
        Ok(self
            .protocol_client
            .submit_conversion(request)
            .await?
            .job_id)
    }

    /// `GET /api/datasets` with a 1-second budget; `true` on any HTTP answer.
    pub(crate) async fn probe_reachability(&self) -> bool {
        self.protocol_client
            .probe_reachability(REACHABILITY_PROBE_TIMEOUT)
            .await
    }

    pub(crate) async fn list_datasets(&self) -> anyhow::Result<Vec<DatasetSummaryData>> {
        let response = self.protocol_client.list_datasets().await?;
        Ok(response
            .datasets
            .into_iter()
            .map(DatasetSummaryData::from)
            .collect())
    }

    pub(crate) async fn search(
        &self,
        request: ProxySearchRequest<'_>,
    ) -> anyhow::Result<SearchResultsData> {
        Ok(self.protocol_client.search(request).await?.into())
    }

    pub(crate) async fn search_datasets(
        &self,
        request: ProxyDatasetSearchRequest<'_>,
    ) -> anyhow::Result<DatasetSearchResultsData> {
        Ok(self.protocol_client.search_datasets(request).await?.into())
    }

    /// Registers the dataset for indexing (`POST /api/datasets`), then
    /// streams the SSE progress into `on_event` until a terminal event.
    pub(crate) async fn register_and_index(
        &self,
        request: pareto_api_types::RegisterDatasetRequest,
        on_event: impl FnMut(&ServerProgressEvent),
    ) -> anyhow::Result<ProxyIndexOutcome> {
        // The request body IS the shared API type, serialized directly — no
        // hand-built JSON mirror to drift from the server contract.
        let registered = self.protocol_client.register_dataset(&request).await?;
        self.follow_index_build(registered.id, on_event).await
    }

    /// Attaches an already-built index to the server catalog
    /// (`POST /api/datasets/attach`) without starting a build. Returns the
    /// dataset id and its reported status.
    pub(crate) async fn attach(
        &self,
        request: pareto_api_types::AttachDatasetRequest,
    ) -> anyhow::Result<ProxyAttachOutcome> {
        let attached = self.protocol_client.attach_dataset(&request).await?;
        Ok(ProxyAttachOutcome {
            dataset_id: attached.id,
            status: attached.status.as_str().to_owned(),
        })
    }

    /// Re-runs the index build for an already-registered dataset by id
    /// (`POST /api/datasets/{id}/reindex`), then streams the SSE progress into
    /// `on_event` until a terminal event.
    pub(crate) async fn reindex(
        &self,
        dataset_id: &str,
        request: pareto_api_types::ReindexDatasetRequest,
        on_event: impl FnMut(&ServerProgressEvent),
    ) -> anyhow::Result<ProxyIndexOutcome> {
        let _accepted = self
            .protocol_client
            .reindex_dataset(dataset_id, &request)
            .await?;
        // The reindex response echoes the same id supplied in the path.
        self.follow_index_build(dataset_id.to_owned(), on_event)
            .await
    }

    /// Shared tail of [`Self::register_and_index`] and [`Self::reindex`]:
    /// follow the per-dataset SSE progress until the DATASET reaches a
    /// terminal status, then read the totals off the dataset detail (the
    /// terminal event carries none).
    ///
    /// One SSE connection is a lease, not the whole build: intermediaries can
    /// recycle long responses, so a stream ending
    /// or dropping mid-build means "reconnect and keep following", never
    /// "done". Only the dataset's own status decides the outcome.
    async fn follow_index_build(
        &self,
        dataset_id: String,
        mut on_event: impl FnMut(&ServerProgressEvent),
    ) -> anyhow::Result<ProxyIndexOutcome> {
        let mut consecutive_connect_failures: u32 = 0;
        loop {
            match self.stream_progress(&dataset_id, &mut on_event).await {
                Ok(ProgressStreamEnd::BuildFailed { error }) => {
                    anyhow::bail!("server indexing failed: {error}");
                }
                Ok(ProgressStreamEnd::Disconnected) => {
                    consecutive_connect_failures = 0;
                }
                // Could not even open the stream: a server outage looks like
                // this, so this path is bounded (unlike recycling, which is
                // routine and reconnects forever).
                Err(connect_error) => {
                    consecutive_connect_failures += 1;
                    if consecutive_connect_failures >= MAX_PROGRESS_CONNECT_FAILURES {
                        return Err(connect_error.context(format!(
                            "cannot reach the progress stream for dataset {dataset_id:?} after \
                             {MAX_PROGRESS_CONNECT_FAILURES} consecutive attempts"
                        )));
                    }
                    tokio::time::sleep(PROGRESS_RECONNECT_BACKOFF).await;
                    continue;
                }
            }

            let detail = self.protocol_client.dataset_detail(&dataset_id).await?;
            match detail.status {
                pareto_api_types::DatasetStatus::Failed => anyhow::bail!(
                    "server indexing of dataset {dataset_id:?} failed: {}",
                    detail.error.unwrap_or_else(|| "unknown error".to_owned())
                ),
                pareto_api_types::DatasetStatus::Indexed => {
                    return Ok(ProxyIndexOutcome {
                        dataset_id,
                        episodes: detail.total_episodes.unwrap_or(0),
                        frames_indexed: detail.total_frames_indexed.unwrap_or(0),
                    });
                }
                // Still building (or queued): the stream ended because the
                // connection recycled, not because the work finished.
                still_in_flight => {
                    eprintln!(
                        "progress stream recycled while dataset {dataset_id} is \
                         {}; reconnecting",
                        still_in_flight.as_str()
                    );
                    tokio::time::sleep(PROGRESS_RECONNECT_BACKOFF).await;
                }
            }
        }
    }

    /// Consumes one `GET /api/datasets/{id}/progress` (SSE) connection.
    ///
    /// # Errors
    ///
    /// Errors only when the stream cannot be OPENED. Once open, every ending
    /// is a success-side [`ProgressStreamEnd`]: a server-reported build
    /// failure, or a disconnect (clean end, mid-stream transport error) that
    /// the caller answers by re-checking the dataset and reconnecting.
    async fn stream_progress(
        &self,
        dataset_id: &str,
        on_event: &mut impl FnMut(&ServerProgressEvent),
    ) -> anyhow::Result<ProgressStreamEnd> {
        let mut progress_stream = self.protocol_client.progress_events(dataset_id).await?;

        while let Some(progress_event_result) = progress_stream.next().await {
            let event = match progress_event_result {
                Ok(event) => event,
                Err(mid_stream_error) => {
                    eprintln!("progress stream dropped mid-build: {mid_stream_error}");
                    return Ok(ProgressStreamEnd::Disconnected);
                }
            };
            on_event(&event);
            match event {
                ServerProgressEvent::Failed { error } => {
                    return Ok(ProgressStreamEnd::BuildFailed { error });
                }
                ServerProgressEvent::Status { status, error } if status == "failed" => {
                    return Ok(ProgressStreamEnd::BuildFailed {
                        error: error.unwrap_or_else(|| "unknown error".to_owned()),
                    });
                }
                _ => {}
            }
        }
        Ok(ProgressStreamEnd::Disconnected)
    }

    /// `POST /api/exports`, then polls `GET /api/exports/{id}` until the job
    /// finishes.
    pub(crate) async fn export(
        &self,
        dataset_id: &str,
        episode_indices: &[u32],
        dest_path: &str,
        height: u32,
    ) -> anyhow::Result<ExportReportData> {
        let create_body = pareto_api_types::CreateExportRequest {
            dataset: dataset_id.to_owned(),
            episode_indices: episode_indices.to_vec(),
            dest_path: dest_path.to_owned(),
            height: Some(height),
        };
        let created = self.protocol_client.create_export(&create_body).await?;
        let export_id = created.export_id;

        loop {
            let status = self.protocol_client.export_status(&export_id).await?;
            match status.status {
                pareto_api_types::ExportJobStatus::Done => {
                    let report = status.report.with_context(|| {
                        format!("export {export_id} reported done without a report")
                    })?;
                    return Ok(ExportReportData {
                        episodes_written: report.episodes_written,
                        frames_written: report.frames_written,
                        dest_path: report.dest_path,
                        export_id: Some(export_id),
                    });
                }
                pareto_api_types::ExportJobStatus::Failed => {
                    anyhow::bail!(
                        "export {export_id} failed: {}",
                        status.error.unwrap_or_else(|| "unknown error".to_owned())
                    );
                }
                _ => tokio::time::sleep(JOB_POLL_INTERVAL).await,
            }
        }
    }

    /// `POST /api/backfills`, then polls the returned durable job until its
    /// typed completion record is available.
    pub(crate) async fn backfill(
        &self,
        request: pareto_api_types::CreateBackfillRequest,
    ) -> anyhow::Result<ProxyBackfillOutcome> {
        let created = self.protocol_client.create_backfill(&request).await?;
        let job_id = created.job_id;

        loop {
            let job = self.protocol_client.job(&job_id).await?;
            match job.status {
                pareto_api_types::JobStatusDto::Queued
                | pareto_api_types::JobStatusDto::Running => {
                    tokio::time::sleep(JOB_POLL_INTERVAL).await;
                }
                pareto_api_types::JobStatusDto::Succeeded => {
                    let progress = job.progress.with_context(|| {
                        format!("backfill job {job_id} succeeded without a completion record")
                    })?;
                    let completion: pareto_api_types::BackfillCompletionResponse =
                        serde_json::from_value(progress).with_context(|| {
                            format!("decoding completion record for backfill job {job_id}")
                        })?;
                    return match completion {
                        pareto_api_types::BackfillCompletionResponse::Completed { result } => {
                            let result = serde_json::from_value(result).with_context(|| {
                                format!("decoding result for backfill job {job_id}")
                            })?;
                            Ok(ProxyBackfillOutcome { job_id, result })
                        }
                        pareto_api_types::BackfillCompletionResponse::Superseded {
                            operation,
                            target,
                        } => {
                            anyhow::bail!(
                                "backfill job {job_id} was superseded before it ran: its captured \
                                 index target {target} is no longer active for operation {operation}"
                            );
                        }
                    };
                }
                pareto_api_types::JobStatusDto::Failed => {
                    anyhow::bail!(
                        "backfill job {job_id} failed: {}",
                        job.error.unwrap_or_else(|| "unknown error".to_owned())
                    );
                }
                pareto_api_types::JobStatusDto::Cancelled => {
                    anyhow::bail!("backfill job {job_id} was cancelled");
                }
            }
        }
    }

    /// `GET /api/episodes/{dataset}/{episode}/rerun.rrd`: downloads the binary
    /// Rerun recording for one episode.
    pub(crate) async fn download_episode_rerun(
        &self,
        dataset_id: &str,
        episode_index: u32,
    ) -> anyhow::Result<Vec<u8>> {
        Ok(self
            .protocol_client
            .download_episode_rerun(dataset_id, episode_index)
            .await?)
    }

    pub(crate) async fn annotate(
        &self,
        dataset_id: &str,
        episode_index: u32,
        key: &str,
        value: &serde_json::Value,
        note: Option<&str>,
    ) -> anyhow::Result<AnnotationData> {
        let body = pareto_api_types::CreateAnnotationRequest {
            dataset: dataset_id.to_owned(),
            episode_index,
            key: key.to_owned(),
            value: value.clone(),
            note: note.map(str::to_owned),
        };
        Ok(self.protocol_client.create_annotation(&body).await?.into())
    }

    pub(crate) async fn list_annotations(
        &self,
        dataset_id: &str,
        episode_index: Option<u32>,
        key_prefix: Option<&str>,
    ) -> anyhow::Result<Vec<AnnotationData>> {
        Ok(self
            .protocol_client
            .list_annotations(dataset_id, episode_index, key_prefix)
            .await?
            .annotations
            .into_iter()
            .map(AnnotationData::from)
            .collect())
    }

    pub(crate) async fn remove_annotation(
        &self,
        dataset_id: &str,
        annotation_id: &str,
    ) -> anyhow::Result<AnnotationRemovalData> {
        let response = self
            .protocol_client
            .remove_annotation(dataset_id, annotation_id)
            .await?;
        Ok(AnnotationRemovalData {
            id: annotation_id.to_owned(),
            outcome: if response.removed {
                AnnotationRemovalOutcome::Removed
            } else {
                AnnotationRemovalOutcome::NotFound
            },
        })
    }

    pub(crate) async fn similar_episodes(
        &self,
        dataset_id: &str,
        episode_index: u32,
        camera: Option<&str>,
        against: Option<&str>,
        limit: usize,
    ) -> anyhow::Result<SimilarLookup> {
        match self
            .protocol_client
            .similar_episodes(dataset_id, episode_index, camera, against, limit)
            .await
        {
            Ok(response) => Ok(SimilarLookup::Found(
                response
                    .neighbors
                    .into_iter()
                    .map(EpisodeNeighborData::from)
                    .collect(),
            )),
            Err(request_error) => match request_error.server_api_error() {
                Some(api_error) if api_error.code == "episode_not_found" => {
                    Ok(SimilarLookup::EpisodeNotInIndex)
                }
                _ => Err(request_error.into()),
            },
        }
    }

    pub(crate) async fn duplicate_episodes(
        &self,
        dataset_id: &str,
        threshold: f64,
    ) -> anyhow::Result<Vec<DuplicateGroupData>> {
        Ok(self
            .protocol_client
            .duplicate_episodes(dataset_id, threshold)
            .await?
            .groups
            .into_iter()
            .map(DuplicateGroupData::from)
            .collect())
    }

    pub(crate) async fn probe_coverage(
        &self,
        dataset_id: &str,
        probes: &pareto_analytics::CoverageProbes,
        relative_threshold: f64,
    ) -> anyhow::Result<Vec<ProbeCoverageEntryData>> {
        // The wire field is f32; the server parsed the same JSON number into f32
        // before, so this is behavior-equivalent.
        #[allow(clippy::cast_possible_truncation)]
        let relative_threshold = relative_threshold as f32;
        let body = pareto_api_types::CoverageRequest {
            dataset: dataset_id.to_owned(),
            probes: probes.iter().map(str::to_owned).collect(),
            relative_threshold: Some(relative_threshold),
        };
        Ok(self
            .protocol_client
            .coverage(&body)
            .await?
            .probes
            .into_iter()
            .map(ProbeCoverageEntryData::from)
            .collect())
    }

    pub(crate) async fn consistency(
        &self,
        dataset_id: &str,
        outlier_limit: usize,
        iqr_k: f64,
    ) -> anyhow::Result<ConsistencyReportData> {
        let response = self
            .protocol_client
            .consistency(dataset_id, outlier_limit, iqr_k)
            .await?;
        consistency_response_into_data(response, dataset_id, outlier_limit, iqr_k)
    }
}

impl From<pareto_api_types::DatasetSummary> for DatasetSummaryData {
    fn from(response: pareto_api_types::DatasetSummary) -> Self {
        Self {
            id: response.id,
            status: response.status.as_str().to_owned(),
            total_episodes: response.total_episodes,
            total_frames_indexed: response.total_frames_indexed,
        }
    }
}

impl From<pareto_api_types::SearchResponse> for SearchResultsData {
    fn from(response: pareto_api_types::SearchResponse) -> Self {
        Self {
            query: response.query,
            total_frame_hits: response.total_frame_hits as u64,
            episodes: response
                .episodes
                .into_iter()
                .map(EpisodeHitData::from)
                .collect(),
        }
    }
}

impl From<pareto_api_types::EpisodeHitDto> for EpisodeHitData {
    fn from(response: pareto_api_types::EpisodeHitDto) -> Self {
        Self {
            dataset: response.dataset,
            episode_index: response.episode_index,
            score: response.score,
            tasks: response.tasks,
            length_frames: response.length_frames,
            duration_secs: response.duration_secs,
            cameras: response.cameras,
            frames: response
                .frames
                .into_iter()
                .map(FrameHitData::from)
                .collect(),
            preview_paths: None,
            preview_urls: Some(response.preview_urls),
        }
    }
}

impl From<pareto_api_types::FrameHitDto> for FrameHitData {
    fn from(response: pareto_api_types::FrameHitDto) -> Self {
        Self {
            frame_id: response.frame_id,
            episode_index: response.episode_index,
            camera: response.camera,
            t_sec: response.t_sec,
            frame_index: response.frame_index,
            score: response.score,
            thumb_path: String::new(),
            thumb_url: Some(response.thumb_url),
        }
    }
}

impl From<pareto_api_types::DatasetSearchResponse> for DatasetSearchResultsData {
    fn from(response: pareto_api_types::DatasetSearchResponse) -> Self {
        Self {
            query: response.query,
            total_dataset_hits: response.total_dataset_hits as u64,
            datasets: response
                .datasets
                .into_iter()
                .map(|dataset| DatasetHitData {
                    dataset: dataset.dataset,
                    score: dataset.score,
                    matching_episode_count: dataset.matching_episode_count as u64,
                    episodes: dataset
                        .episodes
                        .into_iter()
                        .map(EpisodeHitData::from)
                        .collect(),
                })
                .collect(),
        }
    }
}

impl From<pareto_api_types::AnnotationDto> for AnnotationData {
    fn from(response: pareto_api_types::AnnotationDto) -> Self {
        Self {
            id: response.id,
            created_unix_secs: response.created_unix_secs,
            actor: response.actor,
            key: response.key,
            value: response.value,
            episode_index: response.episode_index,
            note: response.note,
        }
    }
}

impl From<pareto_api_types::EpisodeNeighborDto> for EpisodeNeighborData {
    fn from(response: pareto_api_types::EpisodeNeighborDto) -> Self {
        Self {
            episode_index: response.episode_index,
            camera: response.camera,
            score: response.score,
        }
    }
}

impl From<pareto_api_types::DuplicateGroupDto> for DuplicateGroupData {
    fn from(response: pareto_api_types::DuplicateGroupDto) -> Self {
        Self {
            episode_indices: response.episode_indices,
            mean_pairwise_similarity: response.mean_pairwise_similarity,
        }
    }
}

impl From<pareto_api_types::ProbeCoverageDto> for ProbeCoverageEntryData {
    fn from(response: pareto_api_types::ProbeCoverageDto) -> Self {
        let into_scores = |scores: Vec<pareto_api_types::EpisodeScoreDto>| {
            scores
                .into_iter()
                .map(|score| EpisodeScoreData {
                    episode_index: score.episode_index,
                    score: score.score,
                })
                .collect()
        };
        Self {
            probe: response.probe,
            episodes_covered: response.episodes_covered,
            coverage_ratio: response.coverage_ratio,
            mean_top_score: response.mean_top_score,
            top_episodes: into_scores(response.top_episodes),
            thinnest_episodes: into_scores(response.thinnest_episodes),
        }
    }
}

fn consistency_response_into_data(
    response: pareto_api_types::ConsistencyReportDto,
    dataset_id: &str,
    outlier_limit: usize,
    iqr_k: f64,
) -> anyhow::Result<ConsistencyReportData> {
    Ok(ConsistencyReportData {
        dataset: dataset_id.to_owned(),
        outlier_limit,
        iqr_k,
        episode_count: response.episode_count,
        visual_consistency: response.visual_consistency,
        trajectory_consistency: response.trajectory_consistency,
        endpoint_consistency: response.endpoint_consistency,
        overall_consistency: response.overall_consistency,
        trajectory_available: response.trajectory_available,
        endpoint_available: response.endpoint_available,
        least_consistent: response
            .least_consistent
            .into_iter()
            .map(episode_consistency_into_data)
            .collect::<anyhow::Result<Vec<_>>>()?,
    })
}

fn episode_consistency_into_data(
    response: pareto_api_types::EpisodeConsistencyDto,
) -> anyhow::Result<EpisodeConsistencyData> {
    let parse_metric = |metric: String| {
        serde_json::from_value(serde_json::Value::String(metric))
            .context("decoding consistency metric returned by server")
    };
    Ok(EpisodeConsistencyData {
        episode_index: response.episode_index,
        visual_deviation: response.visual_deviation,
        trajectory_flags: response
            .trajectory_flags
            .into_iter()
            .map(parse_metric)
            .collect::<anyhow::Result<Vec<_>>>()?,
        endpoint_flags: response
            .endpoint_flags
            .into_iter()
            .map(parse_metric)
            .collect::<anyhow::Result<Vec<_>>>()?,
        combined_outlier_score: response.combined_outlier_score,
        preview_urls: Some(response.preview_urls),
    })
}
impl ServerClient {
    /// Every episode index of the dataset — used by `triage` to enumerate
    /// rollout episodes from the detail DTO's real (possibly non-contiguous)
    /// `episode_indices`.
    pub(crate) async fn dataset_episode_indices(
        &self,
        dataset_id: &str,
    ) -> anyhow::Result<Vec<u32>> {
        let detail = self.protocol_client.dataset_detail(dataset_id).await?;
        episode_indices_from_detail(&detail).with_context(|| {
            format!(
                "server reports neither episode indices nor an episode count for dataset \
                 {dataset_id:?}; pass --episodes to select rollout episodes explicitly"
            )
        })
    }
}

/// Pure resolution core of [`ServerClient::dataset_episode_indices`]: the
/// explicit index list when present. The canonical protocol never fabricates
/// episode identities from a count because dataset indices may be sparse.
fn episode_indices_from_detail(detail: &pareto_api_types::DatasetDetail) -> Option<Vec<u32>> {
    detail.episode_indices.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proxy_triage_episode_resolution_requires_real_non_contiguous_indices() {
        let with_indices: pareto_api_types::DatasetDetail = serde_json::from_str(
            "{\"id\":\"sparse\",\"status\":\"indexed\",\"tags\":[],\"total_episodes\":3,\"episode_indices\":[0,2,5]}",
        )
        .expect("detail with indices parses");
        assert_eq!(
            episode_indices_from_detail(&with_indices),
            Some(vec![0, 2, 5]),
            "real indices must win over 0..episode_count"
        );

        let missing_indices: pareto_api_types::DatasetDetail = serde_json::from_str(
            "{\"id\":\"sparse\",\"status\":\"indexed\",\"tags\":[],\"total_episodes\":3,\"episode_indices\":null}",
        )
        .expect("detail without indices parses");
        assert_eq!(episode_indices_from_detail(&missing_indices), None);
    }
}

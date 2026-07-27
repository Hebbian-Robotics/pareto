#![recursion_limit = "256"]

//! axum HTTP server for pareto: dataset catalog, indexing with SSE
//! progress, episode-ranked search, exports, episode annotations, analytics,
//! a global activity event stream, asset serving, and an `OpenAPI` 3.1
//! document (`/openapi.json`, interactive docs at `/scalar`).
//!
//! # Surface
//!
//! | Route | Purpose |
//! |---|---|
//! | `GET/POST /api/datasets` | list / register-and-index datasets |
//! | `POST /api/datasets/attach` | attach an already-built index (catalog only) |
//! | `GET /api/datasets/{id}` | dataset detail incl. live progress |
//! | `POST /api/datasets/{id}/reindex` | re-run the build for a registered dataset |
//! | `GET /api/datasets/{id}/progress` | SSE stream of indexing progress |
//! | `GET /api/search` | episode-ranked semantic search |
//! | `GET /api/episodes/{dataset_id}/{episode_index}` | episode detail |
//! | `GET /api/episodes/{dataset_id}/{episode_index}/series` | downsampled state/action series |
//! | `GET /api/episodes/{dataset_id}/{episode_index}/consistency` | per-episode anomaly localization |
//! | `POST /api/exports`, `GET /api/exports/{id}` | subset export jobs |
//! | `POST /api/backfills` | durable index-artifact backfills |
//! | `POST /api/jobs/acquisitions`, `POST /api/jobs/conversions` | durable dataset pipeline jobs |
//! | `GET /api/jobs`, `GET /api/jobs/{id}` | inspect durable job records |
//! | `GET /api/events` | SSE stream of the global event bus (no replay) |
//! | `POST/GET /api/annotations` | add / list episode annotations |
//! | `DELETE /api/annotations/{dataset_id}/{annotation_id}` | remove one annotation |
//! | `GET /api/analytics/similar` | nearest episodes by pooled-vector cosine |
//! | `GET /api/analytics/dupes` | near-duplicate episode groups |
//! | `POST /api/analytics/coverage` | text-probe coverage (costs provider calls) |
//! | `GET /api/access` | effective capabilities and `writes_require_admin` for the request principal |
//! | `GET /assets/{dataset_id}/{*path}` | thumbnails / preview clips |
//! | `GET /openapi.json`, `GET /scalar` | the contract |
//!
//! # Access
//!
//! Without a legacy CLI operator token the server is fully open (historical
//! behavior). With [`ADMIN_TOKEN_ENV_VAR`] set, anonymous requests retain
//! `ViewData`; curation, exports, dataset operations, and job operations require
//! the corresponding capability. The configured token constructs an operator
//! service principal with every capability.
//! See [`auth`] and [`WriteAccess`].
//!
//! Consumers embed the server via [`serve`] (binds `0.0.0.0:{port}`, runs
//! until ctrl-c) or compose [`build_router`] over an [`AppState`] for tests.
//! [`openapi_json`] renders the full spec without starting a server. All
//! index artifacts live on one [`pareto_storage::Storage`] rooted at a
//! data-root URI (`indexes/{id}` for public data and
//! `organizations/{organization_id}/indexes/{id}` for organization data) — a
//! local directory in dev or a `gs://` prefix in a stateless deploy. The
//! dataset catalog and every job record live in Postgres. Raw datasets stay
//! path-based (ffmpeg/lerobot read local files).
//!
//! Durable mutations are attributed to the authorized principal. The sanitized
//! `X-Pareto-Actor` header remains an untrusted telemetry label and is used for
//! durable attribution only by anonymous actions in historical open mode.
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use axum::BoxError;
use axum::error_handling::HandleErrorLayer;
use axum::http::HeaderValue;
use axum::response::IntoResponse;
use axum::{Json, Router};
use secrecy::SecretString;
use pareto_embed::EmbeddingProvider;
use tower::ServiceBuilder;
use tower_http::compression::CompressionLayer;
use tower_http::compression::predicate::{NotForContentType, Predicate, SizeAbove};
use tower_http::cors::{AllowHeaders, AllowOrigin, Any, CorsLayer};
use utoipa::OpenApi;
use utoipa_axum::router::OpenApiRouter;
use utoipa_scalar::{Scalar, Servable};

// dto/error/events were extracted into the pareto-http-dto crate; re-export them
// under their original paths so every `crate::dto::…` / `crate::error::…` /
// `crate::events::…` reference across state, worker, and handlers resolves
// unchanged.
pub use pareto_http_dto::{dto, error, events};
mod auth;
mod handlers;
pub use pareto_server_core::{
    GCP_ACCESS_TOKEN_ENV_VAR, WorkerConfig, WorkerExecutionConfig, WorkerLifecycleBounds, backfill,
    catalog, dataset_pipeline, episode_clusters, gcs_auth_from_env, open_registered_dataset,
    registration, run_worker, state, worker,
};

pub use pareto_server_core::auth::{AdminToken, WriteAccess};
pub use state::AppState;

/// Default TCP port of the pareto server.
pub const DEFAULT_PORT: u16 = 4800;

/// Whole-server admission ceiling. This bounds handler futures, not streaming
/// response bodies: SSE and range responses release their permit once their
/// response has been constructed.
const MAX_IN_FLIGHT_HTTP_REQUESTS: usize = 256;
/// Search and analytics share the expensive embedding/Lance/CPU budget.
const MAX_IN_FLIGHT_EXPENSIVE_REQUESTS: usize = 16;
/// Broad safety net for handlers outside the expensive route group.
const HTTP_REQUEST_TIMEOUT: Duration = Duration::from_mins(5);
/// Interactive search and analytics should complete well before this bound.
const EXPENSIVE_REQUEST_TIMEOUT: Duration = Duration::from_mins(2);
/// Compression framing costs more than it saves on tiny API responses.
const MINIMUM_COMPRESSIBLE_RESPONSE_BYTES: u64 = 1_024;
/// Environment variable holding the legacy CLI operator credential. When set
/// to a non-blank value the server runs in gated mode; unset or blank preserves
/// historical open mode. Parsed by [`WriteAccess::from_config`].
pub const ADMIN_TOKEN_ENV_VAR: &str = "PARETO_ADMIN_TOKEN";

/// Environment variable holding the Postgres URL of the durable control plane
/// (dataset catalog + job records; job delivery is Temporal's). Production
/// server and worker startup require a non-blank value, either here or in the
/// conventional `DATABASE_URL` fallback.
pub const DATABASE_URL_ENV_VAR: &str = "PARETO_DATABASE_URL";

/// Environment variable enabling best-effort index-cache warmup during server
/// startup. `1` or `true` opens every registered, fully indexed dataset in a
/// background task so its first search does not pay the cold Lance/GCS open
/// cost. Unset or any other value leaves the cache lazy.
pub const WARMUP_ON_BOOT_ENV_VAR: &str = "PARETO_WARMUP_ON_BOOT";

/// Upper bound on warming a single dataset's index cache at boot. A dataset that
/// cannot warm within this window is skipped so one slow/large index can never
/// block the warmup loop or wedge the instance. Warmup is best-effort.
const WARM_PER_DATASET_TIMEOUT: Duration = Duration::from_secs(45);

/// Resolves the control-plane database URL: [`DATABASE_URL_ENV_VAR`] first,
/// the conventional `DATABASE_URL` second, blank values treated as unset.
#[must_use]
pub fn database_url_from_env() -> Option<String> {
    [DATABASE_URL_ENV_VAR, "DATABASE_URL"]
        .iter()
        .find_map(|env_var| {
            std::env::var(env_var)
                .ok()
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
        })
}

fn warmup_on_boot_enabled() -> bool {
    std::env::var(WARMUP_ON_BOOT_ENV_VAR)
        .is_ok_and(|value| value == "1" || value.eq_ignore_ascii_case("true"))
}

/// The resolved control-plane backends handed to [`state::AppState`].
struct ResolvedControlPlane {
    catalog: std::sync::Arc<dyn pareto_jobs::Catalog>,
    job_control_plane: std::sync::Arc<dyn pareto_jobs::JobControlPlane>,
    /// Human-readable description for the startup log line.
    description: String,
}

/// Opens the one production control plane: a Postgres-backed catalog plus the
/// Temporal job control plane. Accepted jobs are always started on Temporal
/// for a separate `pareto worker` process to execute — the API never executes
/// jobs in-process.
async fn connect_control_plane(
    database_url: &pareto_jobs_postgres::ControlPlaneDatabaseUrl,
) -> anyhow::Result<ResolvedControlPlane> {
    let pool = pareto_jobs_postgres::connect_and_migrate(database_url)
        .await
        .context("connecting to the control-plane database")?;
    let temporal_client = pareto_temporal::connect_client()
        .await
        .context("connecting to Temporal")?;
    Ok(ResolvedControlPlane {
        catalog: std::sync::Arc::new(pareto_jobs_postgres::PgCatalog::new(pool)),
        // Serve stamps every submission with its image's build epoch: workers
        // built before it refuse the delivery (the app-level min-build fence).
        job_control_plane: std::sync::Arc::new(pareto_temporal::TemporalJobControlPlane::new(
            temporal_client,
            pareto_temporal::build_epoch_from_env(),
        )),
        description: "Postgres catalog + Temporal job control plane (run `pareto worker`)"
            .to_owned(),
    })
}

/// Configuration for [`serve`].
pub struct ServerConfig {
    /// TCP port bound on `0.0.0.0`. Default [`DEFAULT_PORT`] (4800).
    pub port: u16,
    /// Data-root URI holding public and organization index prefixes: a local
    /// path, `file://`, or `gs://bucket/prefix`. Parsed once via
    /// [`pareto_storage::parse_storage_root`] when [`AppState`] opens the base
    /// storage.
    pub data_root: String,
    /// Embedding provider used for indexing and for query embedding
    /// (typically [`pareto_embed::provider_from_env`]).
    pub provider: Arc<dyn EmbeddingProvider>,
    /// Required Postgres URL for the catalog and durable job records.
    pub database_url: pareto_jobs_postgres::ControlPlaneDatabaseUrl,
    /// Legacy CLI operator credential (typically read from
    /// [`ADMIN_TOKEN_ENV_VAR`]). A non-blank value switches the server to gated
    /// mode; `None` or blank preserves historical open mode.
    pub admin_token: Option<SecretString>,
}

impl ServerConfig {
    /// Creates a config with the default port and open write access (no legacy
    /// CLI operator credential). `data_root` is a data-root URI (local path, `file://`, or
    /// `gs://bucket/prefix`), and `database_url` names the required Postgres
    /// control plane. Accepted jobs are always queued for a `pareto worker`.
    #[must_use]
    pub fn new(
        data_root: impl Into<String>,
        provider: Arc<dyn EmbeddingProvider>,
        database_url: pareto_jobs_postgres::ControlPlaneDatabaseUrl,
    ) -> Self {
        Self {
            port: DEFAULT_PORT,
            data_root: data_root.into(),
            provider,
            database_url,
            admin_token: None,
        }
    }
}

/// Top-level `OpenAPI` document metadata; paths and schemas are collected
/// from the `routes!` registrations in [`build_router`]. The event envelope
/// schemas are registered explicitly because the SSE routes carry no JSON
/// body for utoipa to walk.
#[derive(OpenApi)]
#[openapi(
    info(
        title = "pareto",
        description = "Semantic search and debugging over LeRobot robot-episode datasets: \
                       register and index datasets, search episodes by natural language with \
                       frame-level evidence, inspect and annotate episodes, run episode-level \
                       analytics, export selections as new LeRobot datasets, and follow every \
                       operation live on the global event stream."
    ),
    paths(handlers::rerun_api::get_episode_rerun_recording),
    components(schemas(
        events::EventEnvelope,
        events::EventBody,
        events::AnalyticsVerb,
        handlers::episodes::EpisodeOrdering,
        dto::EpisodeSelectionManifestDto,
        dto::EpisodeSelectionManifestSchema
    ))
)]
struct ApiDoc;

/// Builds the documented `/api` router and the `OpenAPI` document it
/// describes. Only `routes!` registrations enter the document; the asset
/// route is mounted as a plain (undocumented) route.
fn api_router_with_doc() -> (Router<AppState>, utoipa::openapi::OpenApi) {
    let expensive_routes = handlers::search_api::api_routes()
        .merge(handlers::analytics_api::api_routes())
        .route_layer(
            ServiceBuilder::new()
                .layer(HandleErrorLayer::new(handle_admission_error))
                .concurrency_limit(MAX_IN_FLIGHT_EXPENSIVE_REQUESTS)
                .timeout(EXPENSIVE_REQUEST_TIMEOUT),
        );
    OpenApiRouter::with_openapi(ApiDoc::openapi())
        .merge(handlers::datasets::api_routes())
        .merge(handlers::progress::api_routes())
        .merge(handlers::episodes::api_routes())
        .merge(handlers::exports::api_routes())
        .merge(handlers::backfills::api_routes())
        .merge(handlers::jobs_api::api_routes())
        .merge(handlers::events_api::api_routes())
        .merge(handlers::annotations::api_routes())
        .merge(handlers::admin::api_routes())
        .merge(expensive_routes)
        .split_for_parts()
}

/// Renders the full `OpenAPI` 3.1 document as pretty-printed JSON without
/// starting a server.
#[must_use]
pub fn openapi_json() -> String {
    let (_api_router, openapi_document) = api_router_with_doc();
    serde_json::to_string_pretty(&openapi_document).expect("OpenAPI document serializes to JSON")
}

/// Environment variable containing comma-separated, exact origins that may
/// access the server cross-origin. See [`build_router`].
const CORS_ALLOW_ORIGINS_ENV_VAR: &str = "PARETO_CORS_ALLOW_ORIGINS";

/// Assembles the complete application router (API + `/openapi.json` +
/// `/scalar` + `/assets`) over `state`.
///
/// # CORS
///
/// The API is unauthenticated and writes to the filesystem, so cross-origin
/// access is restricted: an `Origin` header is allowed when its host is
/// loopback (`localhost`, `127.0.0.0/8`, or `[::1]`, any scheme and port), or
/// when its exact value appears in the comma-separated
/// `PARETO_CORS_ALLOW_ORIGINS` environment variable. Whitespace around
/// configured entries is ignored. Same-origin requests (which carry no
/// `Origin` header) are unaffected.
///
/// This policy is unchanged by gated mode: allowed origins may send any
/// request header (`Authorization` included).
pub fn build_router(state: AppState) -> Router {
    let (api_router, openapi_document) = api_router_with_doc();
    let openapi_json_document = openapi_document.clone();
    api_router
        .route(
            "/openapi.json",
            axum::routing::get(move || {
                let document = openapi_json_document.clone();
                async move { Json(document) }
            }),
        )
        .merge(Scalar::with_url("/scalar", openapi_document))
        .route(
            "/assets/{dataset_id}/{*asset_path}",
            axum::routing::get(handlers::assets::serve_asset),
        )
        // A binary (.rrd) read response, mounted as a plain route and authorized
        // by `ViewData`; documented in the OpenAPI doc via `ApiDoc::paths`.
        .route(
            "/api/episodes/{dataset_id}/{episode_index}/rerun.rrd",
            axum::routing::get(handlers::rerun_api::get_episode_rerun_recording),
        )
        .layer(lossless_response_compression_layer())
        .layer(cors_layer())
        .with_state(state)
}

fn lossless_response_compression_layer() -> CompressionLayer<impl Predicate> {
    let compressible_response = SizeAbove::new(MINIMUM_COMPRESSIBLE_RESPONSE_BYTES)
        .and(NotForContentType::GRPC)
        .and(NotForContentType::IMAGES)
        .and(NotForContentType::SSE)
        .and(NotForContentType::const_new("video/"))
        .and(NotForContentType::const_new("application/octet-stream"));
    CompressionLayer::new()
        .br(true)
        .gzip(true)
        .compress_when(compressible_response)
}

fn http_admission_service(
    router: Router,
    max_in_flight_requests: usize,
    request_timeout: Duration,
) -> impl tower::Service<
    axum::extract::Request,
    Response = axum::response::Response,
    Error = std::convert::Infallible,
    Future: Send + 'static,
> + Clone
+ Send
+ 'static {
    ServiceBuilder::new()
        .layer(HandleErrorLayer::new(handle_admission_error))
        .load_shed()
        .concurrency_limit(max_in_flight_requests)
        .timeout(request_timeout)
        .service(router)
}

/// Converts Tower's typed overload/timeout failures into the same structured
/// JSON error envelope handlers use. The error layer also contains any future
/// fallible admission middleware, so unknown errors stay safely generic.
async fn handle_admission_error(error: BoxError) -> axum::response::Response {
    if error.is::<tower::load_shed::error::Overloaded>() {
        return error::ApiError::new(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "server_overloaded",
            "server is at its concurrent request limit; retry shortly",
        )
        .into_response();
    }
    if error.is::<tower::timeout::error::Elapsed>() {
        return error::ApiError::new(
            axum::http::StatusCode::GATEWAY_TIMEOUT,
            "request_timeout",
            "request exceeded the server processing deadline",
        )
        .into_response();
    }
    error::ApiError::internal(format!("request admission middleware failed: {error}"))
        .into_response()
}

/// The CORS policy documented on [`build_router`]: loopback and explicitly
/// configured origins.
fn cors_layer() -> CorsLayer {
    let configured_allowed_origins = std::env::var(CORS_ALLOW_ORIGINS_ENV_VAR)
        .map_or_else(|_| Vec::new(), |value| parse_cors_allowed_origins(&value));
    CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(move |origin, _request_parts| {
            origin_is_allowed(origin, &configured_allowed_origins)
        }))
        .allow_methods(Any)
        .allow_headers(AllowHeaders::mirror_request())
}

/// Parses the comma-separated exact-origin allowlist, discarding blank and
/// invalid HTTP header values. Invalid values cannot match an `Origin` header
/// and are reported so a deployment typo is visible in logs.
fn parse_cors_allowed_origins(configured_origins: &str) -> Vec<HeaderValue> {
    configured_origins
        .split(',')
        .filter_map(|configured_origin| {
            let configured_origin = configured_origin.trim();
            if configured_origin.is_empty() {
                return None;
            }

            match configured_origin.parse::<HeaderValue>() {
                Ok(origin_header_value) => Some(origin_header_value),
                Err(parse_error) => {
                    tracing::warn!(
                        environment_variable = CORS_ALLOW_ORIGINS_ENV_VAR,
                        configured_origin,
                        error = %parse_error,
                        "ignoring invalid CORS allowlist origin"
                    );
                    None
                }
            }
        })
        .collect()
}

/// Whether an `Origin` header value is allowed by the development loopback
/// rule or exactly matches a configured allowlist entry.
fn origin_is_allowed(origin: &HeaderValue, configured_allowed_origins: &[HeaderValue]) -> bool {
    origin_is_loopback(origin) || configured_allowed_origins.contains(origin)
}

/// Whether an `Origin` header value points at a loopback host: `localhost`
/// (case-insensitive), any `127.0.0.0/8` address, or `[::1]`, with any
/// scheme and port. Anything unparseable is rejected.
fn origin_is_loopback(origin: &HeaderValue) -> bool {
    let Ok(origin_text) = origin.to_str() else {
        return false;
    };
    let Ok(origin_uri) = origin_text.parse::<axum::http::Uri>() else {
        return false;
    };
    if !matches!(origin_uri.scheme_str(), Some("http" | "https")) {
        return false;
    }
    let Some(host) = origin_uri.host() else {
        return false;
    };
    // `http::Uri::host` preserves IPv6 brackets, while `IpAddr::from_str`
    // expects the address itself.
    let normalized_host = host
        .strip_prefix('[')
        .and_then(|host_without_opening_bracket| host_without_opening_bracket.strip_suffix(']'))
        .unwrap_or(host);
    normalized_host.eq_ignore_ascii_case("localhost")
        || normalized_host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip_address| ip_address.is_loopback())
}

/// Runs the server on `0.0.0.0:{config.port}` until ctrl-c.
///
/// # Errors
///
/// Returns a contextual error when storage initialization, socket binding, or
/// the HTTP serving loop fails. Callers only report these failures; none are
/// recoverable branches, so the channel is intentionally opaque.
pub async fn serve(config: ServerConfig) -> anyhow::Result<()> {
    let ServerConfig {
        port,
        data_root,
        provider,
        database_url,
        admin_token,
    } = config;
    let write_access = WriteAccess::from_config(admin_token);

    // Pre-fetch the static ffmpeg build so the first indexing or export
    // request does not stall on a download. Non-fatal: listing and search
    // work without ffmpeg, and media calls retry the setup on demand.
    match tokio::task::spawn_blocking(pareto_media::ensure_ffmpeg).await {
        Ok(Ok(())) => {}
        Ok(Err(media_error)) => {
            tracing::warn!(error = %media_error, "ffmpeg setup failed; indexing/export will retry on demand");
        }
        Err(join_error) => {
            tracing::warn!(error = %join_error, "ffmpeg setup task failed");
        }
    }

    let control_plane = connect_control_plane(&database_url).await?;
    tracing::info!(control_plane = %control_plane.description, "control plane resolved");
    let state = AppState::with_control_plane(
        &data_root,
        provider,
        write_access,
        control_plane.catalog,
        control_plane.job_control_plane,
    )
    .await
    .context("opening the server data root")?;
    if warmup_on_boot_enabled() {
        tokio::spawn(warm_index_cache(state.clone()));
    }
    let router = build_router(state);

    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::UNSPECIFIED, port))
        .await
        .with_context(|| format!("binding HTTP server to 0.0.0.0:{port}"))?;
    tracing::info!(port, "pareto server listening on 0.0.0.0");
    let protected_application =
        http_admission_service(router, MAX_IN_FLIGHT_HTTP_REQUESTS, HTTP_REQUEST_TIMEOUT);
    axum::serve(listener, tower::make::Shared::new(protected_application))
        .with_graceful_shutdown(shutdown_on_ctrl_c())
        .await
        .context("running the HTTP server")
}

/// Opens each registered, complete index AND forces its ANN vector index
/// resident (via [`preload_vector_index`]) so subsequent requests reuse the
/// cached Lance handles and never pay the first-query index load. This runs
/// detached from server startup: a catalog or index failure is reported but
/// never prevents the listener from serving.
///
/// # Scaling tradeoffs (revisit before the dataset count grows large)
///
/// This warms EVERY complete dataset into EVERY instance's cache, at each
/// instance's boot — including autoscaled-up instances. Two costs grow with the
/// number (and size) of datasets and must be bounded before they bite:
///
/// - **Memory:** every complete index's IVF/PQ structure (and, for un-indexed
///   small datasets, their whole vector column) is held resident per instance.
///   Aggregate RAM ~= sum over datasets of index size, replicated per instance.
///   At a large dataset count this needs a cap (warm only the largest / hottest
///   N, warm lazily on first access, or evict under pressure) rather than
///   warming all.
/// - **Boot / scale-up latency:** a freshly scaled-up instance is not fully
///   fast until it has read every index from GCS; the more datasets, the longer
///   the warm tail during which some first queries still race the load. At
///   scale, prefer prioritized/bounded warmup + higher `minScale` so scale-up
///   is rare, over warming everything on every new instance.
///
/// The per-query index-load cost is already deferred to boot here; the work
/// above is about keeping that boot cost bounded as the corpus grows.
async fn warm_index_cache(state: AppState) {
    let dataset_records = match state.all_dataset_records().await {
        Ok(dataset_records) => dataset_records,
        Err(catalog_error) => {
            tracing::warn!(
                error = %catalog_error.body.message,
                "index cache warmup could not list registered datasets"
            );
            return;
        }
    };
    tracing::info!(
        registered_dataset_count = dataset_records.len(),
        "index cache warmup started"
    );

    let mut indexed_dataset_count = 0_usize;
    let mut warmed_dataset_count = 0_usize;
    let mut failed_dataset_count = 0_usize;
    for dataset_record in dataset_records {
        let Some(dataset) = warmup_scoped_dataset(&dataset_record) else {
            failed_dataset_count += 1;
            continue;
        };
        let manifest = match state.derive_dataset_status(&dataset).await {
            state::DerivedDatasetStatus::Indexed { manifest }
            | state::DerivedDatasetStatus::Indexing {
                servable_manifest: Some(manifest),
                ..
            } => manifest,
            state::DerivedDatasetStatus::Unindexed
            | state::DerivedDatasetStatus::Indexing {
                servable_manifest: None,
                ..
            }
            | state::DerivedDatasetStatus::Failed { .. } => continue,
        };
        // Partial indexes are deliberately not cached because their builders
        // keep appending; opened_dataset applies the same cache invariant.
        if !manifest.is_complete() {
            continue;
        }

        indexed_dataset_count += 1;
        match state.opened_dataset(&dataset).await {
            Ok(opened) => {
                // A large build with NO ANN vector index would make the warmup
                // probe (and every search) a brute-force scan of the entire
                // vector column — O(frames) — pinning a runtime worker and
                // allocating gigabytes at boot, which starves the whole instance
                // until it is killed. Never warm those here: their first search
                // still works (brute force), just not paid on the shared runtime
                // at boot. Small tables are unindexed by design and cheap to warm.
                let frames_indexed =
                    usize::try_from(manifest.total_frames_indexed).unwrap_or(usize::MAX);
                let ann_index_present = pareto_index::has_vector_index(&opened.index)
                    .await
                    .unwrap_or(false);
                if !ann_index_present && frames_indexed >= pareto_index::MIN_ROWS_FOR_VECTOR_INDEX {
                    tracing::warn!(
                        dataset_id = %dataset_record.id,
                        frames_indexed,
                        "skipping index-cache warmup for a large build with no ANN vector \
                         index (a brute-force warm would starve the instance); build the \
                         vector index for this dataset"
                    );
                    continue;
                }
                // Opening the table alone leaves the ANN vector index to load
                // lazily on the first REAL search, so preload it here — but bound
                // it so one slow dataset can never block the loop or wedge the
                // instance. Warmup is best-effort, so a timeout just skips it.
                match tokio::time::timeout(WARM_PER_DATASET_TIMEOUT, preload_vector_index(&opened))
                    .await
                {
                    Ok(()) => {
                        warmed_dataset_count += 1;
                        tracing::debug!(
                            dataset_id = %dataset_record.id,
                            "warmed dataset index cache"
                        );
                    }
                    Err(_elapsed) => {
                        failed_dataset_count += 1;
                        tracing::warn!(
                            dataset_id = %dataset_record.id,
                            timeout_secs = WARM_PER_DATASET_TIMEOUT.as_secs(),
                            "index-cache warmup timed out; skipping this dataset"
                        );
                    }
                }
            }
            Err(open_error) => {
                failed_dataset_count += 1;
                tracing::warn!(
                    dataset_id = %dataset_record.id,
                    error = %open_error.body.message,
                    "could not warm dataset index cache"
                );
            }
        }
    }

    tracing::info!(
        indexed_dataset_count,
        warmed_dataset_count,
        failed_dataset_count,
        "index cache warmup finished"
    );
}

fn warmup_scoped_dataset(
    dataset_record: &pareto_jobs::DatasetRecord,
) -> Option<pareto_api_types::ScopedDatasetId> {
    pareto_api_types::ScopedDatasetId::parse(
        dataset_record.scope.clone(),
        dataset_record.id.clone(),
    )
    .map_err(|dataset_id_error| {
        tracing::warn!(
            dataset_id = dataset_record.id,
            error = %dataset_id_error,
            "index cache warmup skipped an invalid catalog dataset id"
        );
    })
    .ok()
}

/// Forces a warmed dataset's ANN vector index resident by issuing one
/// throwaway nearest-neighbour query. [`AppState::opened_dataset`] only OPENS
/// the table; the `IVF_PQ` index otherwise loads lazily on the FIRST real search,
/// so the first user query to every fresh instance would pay a multi-second
/// index load. A zero probe vector is fine — the index files load regardless of
/// the query values, and the single-row result is discarded. Best-effort: a
/// warmup failure is logged, never fatal.
async fn preload_vector_index(opened: &state::OpenedDataset) {
    if let Err(warm_error) = pareto_index::warm_vector_index(&opened.index).await {
        tracing::debug!(error = %warm_error, "vector-index warmup query failed");
    }
}

/// Resolves when ctrl-c is received; if the signal listener cannot be
/// installed the server simply runs until killed.
async fn shutdown_on_ctrl_c() {
    if let Err(signal_error) = tokio::signal::ctrl_c().await {
        tracing::error!(error = %signal_error, "cannot listen for ctrl-c; running until killed");
        std::future::pending::<()>().await;
    }
    tracing::info!("ctrl-c received; shutting down");
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{Body, to_bytes};
    use axum::http::{Request, StatusCode};
    use axum::routing::get;
    use pareto_server_core::auth::{
        AuthenticatedUserPrincipal, AuthenticationOutcome, BearerAuthenticator, Principal, Role,
        UserSubject,
    };
    use tower::ServiceExt;

    struct VerifiedUserAuthenticator;

    impl BearerAuthenticator for VerifiedUserAuthenticator {
        fn authenticate_bearer(&self, presented_bearer: Option<&str>) -> AuthenticationOutcome {
            if presented_bearer == Some("verified-user-token") {
                AuthenticationOutcome::Authenticated(Principal::User(AuthenticatedUserPrincipal {
                    subject: UserSubject::parse("user_01").expect("valid subject"),
                    organization_id: pareto_api_types::OrganizationId::parse("org_verified")
                        .expect("valid organization id"),
                    role: Role::Viewer,
                }))
            } else {
                AuthenticationOutcome::InvalidCredential
            }
        }
    }

    async fn response_error_body(response: axum::response::Response) -> serde_json::Value {
        let response_bytes = to_bytes(response.into_body(), 1024)
            .await
            .expect("read error response body");
        serde_json::from_slice(&response_bytes).expect("structured JSON error")
    }

    async fn response_json(response: axum::response::Response) -> serde_json::Value {
        let response_bytes = to_bytes(response.into_body(), 64 * 1024)
            .await
            .expect("read JSON response body");
        serde_json::from_slice(&response_bytes).expect("JSON response")
    }

    #[tokio::test]
    async fn tower_timeout_returns_a_structured_gateway_timeout() {
        let router = Router::new().route(
            "/",
            get(|| async {
                std::future::pending::<()>().await;
                "unreachable"
            }),
        );
        let protected_application = http_admission_service(router, 16, Duration::from_millis(1));

        let response = protected_application
            .oneshot(Request::get("/").body(Body::empty()).unwrap())
            .await
            .expect("infallible router response");
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(
            response_error_body(response).await["code"],
            "request_timeout"
        );
    }

    #[tokio::test]
    async fn tower_load_shed_returns_a_structured_service_unavailable() {
        let first_request_started = Arc::new(tokio::sync::Notify::new());
        let release_first_request = Arc::new(tokio::sync::Notify::new());
        let handler_started = Arc::clone(&first_request_started);
        let handler_release = Arc::clone(&release_first_request);
        let router = Router::new().route(
            "/",
            get(move || {
                let handler_started = Arc::clone(&handler_started);
                let handler_release = Arc::clone(&handler_release);
                async move {
                    handler_started.notify_one();
                    handler_release.notified().await;
                    "ok"
                }
            }),
        );
        let protected_application = http_admission_service(router, 1, Duration::from_mins(1));

        let first_application = protected_application.clone();
        let first_request = tokio::spawn(async move {
            first_application
                .oneshot(Request::get("/").body(Body::empty()).unwrap())
                .await
        });
        first_request_started.notified().await;

        let overloaded_response_result = tokio::time::timeout(
            Duration::from_secs(1),
            protected_application.oneshot(Request::get("/").body(Body::empty()).unwrap()),
        )
        .await;
        release_first_request.notify_one();
        let overloaded_response = overloaded_response_result
            .expect("saturated request must be shed without waiting")
            .expect("infallible router response");
        assert_eq!(
            overloaded_response.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            response_error_body(overloaded_response).await["code"],
            "server_overloaded"
        );

        first_request
            .await
            .expect("first request task")
            .expect("first router response");
    }

    async fn gated_test_router() -> (tempfile::TempDir, Router) {
        let workspace = tempfile::tempdir().expect("temporary data root");
        let state = AppState::with_test_write_access(
            workspace.path().to_string_lossy(),
            Arc::new(pareto_embed::MockEmbedder::new()),
            WriteAccess::from_config(Some(SecretString::from("operator-secret"))),
        )
        .await
        .expect("test state");
        (workspace, build_router(state))
    }

    #[tokio::test]
    async fn gated_router_reports_anonymous_and_operator_capabilities() {
        let (_workspace, router) = gated_test_router().await;
        let access_response = router
            .clone()
            .oneshot(
                Request::get("/api/access")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("access response");
        assert_eq!(access_response.status(), StatusCode::OK);
        assert_eq!(
            response_json(access_response).await,
            serde_json::json!({
                "scope": {"kind": "public"},
                "capabilities": ["view_data"],
                "writes_require_admin": true
            })
        );

        let operator_access_response = router
            .clone()
            .oneshot(
                Request::get("/api/access")
                    .header(axum::http::header::AUTHORIZATION, "Bearer operator-secret")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("operator access response");
        assert_eq!(operator_access_response.status(), StatusCode::OK);
        assert_eq!(
            response_json(operator_access_response).await,
            serde_json::json!({
                "scope": {"kind": "public"},
                "capabilities": [
                    "view_data",
                    "curate_data",
                    "export_data",
                    "manage_datasets",
                    "manage_jobs"
                ],
                "writes_require_admin": true
            })
        );
    }

    #[tokio::test]
    async fn organization_selector_is_trusted_only_for_the_legacy_operator() {
        let (_workspace, router) = gated_test_router().await;
        let spoofed_anonymous_response = router
            .clone()
            .oneshot(
                Request::get("/api/access")
                    .header("X-Pareto-Organization-Id", "org_private")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("anonymous response");
        assert_eq!(spoofed_anonymous_response.status(), StatusCode::FORBIDDEN);

        let selected_operator_response = router
            .oneshot(
                Request::get("/api/access")
                    .header(axum::http::header::AUTHORIZATION, "Bearer operator-secret")
                    .header("X-Pareto-Organization-Id", "org_private")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("operator response");
        assert_eq!(selected_operator_response.status(), StatusCode::OK);
        assert_eq!(
            response_json(selected_operator_response).await["scope"],
            serde_json::json!({
                "kind": "organization",
                "organization_id": "org_private"
            })
        );
    }

    #[tokio::test]
    async fn dataset_routes_isolate_identical_ids_by_operator_selected_scope() {
        let workspace = tempfile::tempdir().expect("temporary data root");
        let state = AppState::with_test_write_access(
            workspace.path().to_string_lossy(),
            Arc::new(pareto_embed::MockEmbedder::new()),
            WriteAccess::from_config(Some(SecretString::from("operator-secret"))),
        )
        .await
        .expect("test state");
        let organization_scope = pareto_api_types::DataScope::Organization {
            organization_id: pareto_api_types::OrganizationId::parse("org_private")
                .expect("valid organization"),
        };
        let public_dataset_id = state
            .register_dataset_root(
                &pareto_api_types::DataScope::Public,
                std::path::Path::new("/datasets/public/folding"),
                Some("folding"),
            )
            .await
            .expect("register public dataset");
        let organization_dataset_id = state
            .register_dataset_root(
                &organization_scope,
                std::path::Path::new("/datasets/organization/folding"),
                Some("folding"),
            )
            .await
            .expect("register organization dataset");
        assert_eq!(public_dataset_id, organization_dataset_id);
        state
            .replace_dataset_tags(
                &pareto_api_types::ScopedDatasetId::parse(
                    pareto_api_types::DataScope::Public,
                    &public_dataset_id,
                )
                .expect("valid public dataset"),
                [pareto_jobs::DatasetTag::parse("public-only").expect("valid tag")]
                    .into_iter()
                    .collect(),
            )
            .await
            .expect("tag public dataset");
        state
            .replace_dataset_tags(
                &pareto_api_types::ScopedDatasetId::parse(
                    organization_scope,
                    &organization_dataset_id,
                )
                .expect("valid organization dataset"),
                [pareto_jobs::DatasetTag::parse("organization-only").expect("valid tag")]
                    .into_iter()
                    .collect(),
            )
            .await
            .expect("tag organization dataset");
        let router = build_router(state);

        let public_response = router
            .clone()
            .oneshot(
                Request::get("/api/datasets")
                    .header(axum::http::header::AUTHORIZATION, "Bearer operator-secret")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("public response");
        assert_eq!(public_response.status(), StatusCode::OK);
        let public_datasets = response_json(public_response).await;
        assert_eq!(public_datasets["datasets"][0]["id"], "folding");
        assert_eq!(
            public_datasets["datasets"][0]["tags"],
            serde_json::json!(["public-only"])
        );
        assert_eq!(
            public_datasets["datasets"].as_array().map(Vec::len),
            Some(1)
        );

        let organization_response = router
            .oneshot(
                Request::get("/api/datasets")
                    .header(axum::http::header::AUTHORIZATION, "Bearer operator-secret")
                    .header("X-Pareto-Organization-Id", "org_private")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("organization response");
        assert_eq!(organization_response.status(), StatusCode::OK);
        let organization_datasets = response_json(organization_response).await;
        assert_eq!(organization_datasets["datasets"][0]["id"], "folding");
        assert_eq!(
            organization_datasets["datasets"][0]["tags"],
            serde_json::json!(["organization-only"])
        );
        assert_eq!(
            organization_datasets["datasets"].as_array().map(Vec::len),
            Some(1)
        );
    }

    #[tokio::test]
    async fn authenticated_users_are_confined_to_their_verified_organization() {
        let workspace = tempfile::tempdir().expect("temporary data root");
        let state = AppState::with_control_plane_and_authenticator(
            workspace.path().to_string_lossy(),
            Arc::new(pareto_embed::MockEmbedder::new()),
            WriteAccess::from_config(Some(SecretString::from("operator-secret"))),
            Arc::new(VerifiedUserAuthenticator),
            Arc::new(pareto_jobs::InMemoryCatalog::new()),
            pareto_jobs::InMemoryJobControlPlane::new(),
        )
        .await
        .expect("test state");
        let router = build_router(state);

        let user_access_response = router
            .clone()
            .oneshot(
                Request::get("/api/access")
                    .header(
                        axum::http::header::AUTHORIZATION,
                        "Bearer verified-user-token",
                    )
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("user response");
        assert_eq!(user_access_response.status(), StatusCode::OK);
        assert_eq!(
            response_json(user_access_response).await,
            serde_json::json!({
                "scope": {
                    "kind": "organization",
                    "organization_id": "org_verified"
                },
                "capabilities": ["view_data"],
                "writes_require_admin": true
            })
        );

        let selector_response = router
            .oneshot(
                Request::get("/api/access")
                    .header(
                        axum::http::header::AUTHORIZATION,
                        "Bearer verified-user-token",
                    )
                    .header("X-Pareto-Organization-Id", "org_other")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("selector response");
        assert_eq!(selector_response.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn gated_router_keeps_anonymous_json_asset_range_and_sse_reads_open() {
        let (_workspace, router) = gated_test_router().await;
        let datasets_response = router
            .clone()
            .oneshot(
                Request::get("/api/datasets")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("dataset listing response");
        assert_eq!(datasets_response.status(), StatusCode::OK);
        assert_eq!(
            response_json(datasets_response).await["datasets"],
            serde_json::json!([])
        );

        let events_response = router
            .clone()
            .oneshot(
                Request::get("/api/events")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("events response");
        assert_eq!(events_response.status(), StatusCode::OK);

        let range_asset_response = router
            .clone()
            .oneshot(
                Request::get("/assets/missing/thumbs/frame.jpg")
                    .header(axum::http::header::RANGE, "bytes=0-9")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("asset response");
        assert_eq!(
            range_asset_response.status(),
            StatusCode::NOT_FOUND,
            "anonymous range requests pass authorization before dataset lookup"
        );

        let progress_response = router
            .clone()
            .oneshot(
                Request::get("/api/datasets/missing/progress")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("progress response");
        assert_eq!(
            progress_response.status(),
            StatusCode::NOT_FOUND,
            "anonymous SSE reads pass authorization before dataset lookup"
        );
    }

    #[tokio::test]
    async fn gated_router_denies_non_read_capabilities_and_accepts_the_operator() {
        let (_workspace, router) = gated_test_router().await;
        let curation_response = router
            .clone()
            .oneshot(
                Request::post("/api/annotations")
                    .header(axum::http::header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"dataset":"missing","episode_index":0,"key":"quality/review","value":true}"#,
                    ))
                    .expect("request"),
            )
            .await
            .expect("curation response");
        assert_eq!(curation_response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            response_error_body(curation_response).await["code"],
            "credential_required"
        );

        let invalid_read_credential_response = router
            .clone()
            .oneshot(
                Request::get("/api/datasets")
                    .header(axum::http::header::AUTHORIZATION, "Bearer wrong")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("invalid credential response");
        assert_eq!(
            invalid_read_credential_response.status(),
            StatusCode::UNAUTHORIZED
        );

        let operator_response = router
            .clone()
            .oneshot(
                Request::delete("/api/datasets/missing")
                    .header(axum::http::header::AUTHORIZATION, "Bearer operator-secret")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("operator response");
        assert_eq!(
            operator_response.status(),
            StatusCode::NOT_FOUND,
            "a valid operator reaches endpoint business logic"
        );

        let removed_admin_route_response = router
            .oneshot(
                Request::post("/api/admin/verify")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("removed route response");
        assert_eq!(removed_admin_route_response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn open_router_reports_every_capability_for_anonymous_requests() {
        let workspace = tempfile::tempdir().expect("temporary data root");
        let state = AppState::with_test_defaults(
            workspace.path().to_string_lossy(),
            Arc::new(pareto_embed::MockEmbedder::new()),
        )
        .await
        .expect("test state");
        let response = build_router(state)
            .oneshot(
                Request::get("/api/access")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("access response");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response_json(response).await,
            serde_json::json!({
                "scope": {"kind": "public"},
                "capabilities": [
                    "view_data",
                    "curate_data",
                    "export_data",
                    "manage_datasets",
                    "manage_jobs"
                ],
                "writes_require_admin": false
            })
        );
    }

    #[test]
    fn openapi_document_contains_every_api_path() {
        let document: serde_json::Value =
            serde_json::from_str(&openapi_json()).expect("openapi_json parses");
        let paths = document["paths"].as_object().expect("paths object");
        for expected_path in [
            "/api/datasets",
            "/api/datasets/attach",
            "/api/datasets/{id}",
            "/api/datasets/{id}/reindex",
            "/api/datasets/{id}/progress",
            "/api/search",
            "/api/search/datasets",
            "/api/episodes/clusters",
            "/api/episodes/{dataset_id}/{episode_index}",
            "/api/episodes/{dataset_id}/{episode_index}/series",
            "/api/episodes/{dataset_id}/{episode_index}/consistency",
            "/api/exports",
            "/api/exports/{id}",
            "/api/backfills",
            "/api/jobs/acquisitions",
            "/api/jobs/conversions",
            "/api/jobs",
            "/api/jobs/{id}",
            "/api/events",
            "/api/annotations",
            "/api/annotations/{dataset_id}/{annotation_id}",
            "/api/analytics/similar",
            "/api/analytics/dupes",
            "/api/analytics/coverage",
            "/api/analytics/consistency",
            "/api/access",
        ] {
            assert!(
                paths.contains_key(expected_path),
                "OpenAPI document is missing {expected_path}; has: {:?}",
                paths.keys().collect::<Vec<_>>()
            );
        }
        assert!(
            !paths.contains_key("/api/admin/verify"),
            "browser admin verification must not remain in the API"
        );
        assert!(
            document["components"]["schemas"]
                .get("EpisodeSelectionManifestDto")
                .is_some(),
            "the UI selection handoff must remain a generated-client component"
        );
    }

    #[test]
    fn checked_in_openapi_json_matches_generator() {
        let checked_in_contract_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../openapi.json");
        let checked_in_contract = std::fs::read_to_string(checked_in_contract_path)
            .expect("read the checked-in openapi.json at the repository root");
        assert!(
            checked_in_contract.trim_end() == openapi_json(),
            "the checked-in openapi.json has drifted from the generator output; \
             re-run `pareto openapi > openapi.json` at the repository root \
             (and `pnpm codegen` in ui/ to refresh the generated client)"
        );
    }

    #[test]
    fn loopback_origins_are_recognized_with_any_scheme_and_port() {
        for allowed_origin in [
            "http://localhost",
            "http://localhost:5173",
            "https://LOCALHOST:443",
            "http://127.0.0.1:4800",
            "http://127.0.0.53",
            "http://[::1]:3000",
            "https://[::1]",
        ] {
            assert!(
                origin_is_loopback(&HeaderValue::from_str(allowed_origin).unwrap()),
                "{allowed_origin} should be treated as loopback"
            );
        }
    }

    #[test]
    fn non_loopback_origins_are_rejected() {
        for rejected_origin in [
            "https://evil.example",
            "http://evil.example:4800",
            "http://192.168.1.10:4800",
            "http://[2001:db8::1]:80",
            "http://localhost.evil.example",
            "null",
            "file://localhost",
            "not a url",
        ] {
            assert!(
                !origin_is_loopback(&HeaderValue::from_str(rejected_origin).unwrap()),
                "{rejected_origin} should NOT be treated as loopback"
            );
        }
    }

    #[test]
    fn configured_cors_origins_are_trimmed_and_allowed_by_exact_value() {
        let configured_allowed_origins = parse_cors_allowed_origins(
            " https://pareto.example.org, https://pareto.example.com:8443 ",
        );

        for allowed_origin in [
            "https://pareto.example.org",
            "https://pareto.example.com:8443",
        ] {
            assert!(
                origin_is_allowed(
                    &HeaderValue::from_str(allowed_origin).unwrap(),
                    &configured_allowed_origins,
                ),
                "{allowed_origin} should match the configured CORS allowlist"
            );
        }

        for rejected_origin in [
            "http://pareto.example.org",
            "https://pareto.example.org/",
            "https://preview.pareto.example.org",
            "https://pareto.example.com",
        ] {
            assert!(
                !origin_is_allowed(
                    &HeaderValue::from_str(rejected_origin).unwrap(),
                    &configured_allowed_origins,
                ),
                "{rejected_origin} should NOT match the configured CORS allowlist"
            );
        }
    }

    #[test]
    fn blank_and_invalid_configured_cors_origins_are_ignored() {
        let configured_allowed_origins = parse_cors_allowed_origins(
            "https://pareto.example.com, ,https://invalid.example.com\nmalicious-header",
        );

        assert_eq!(
            configured_allowed_origins,
            vec![HeaderValue::from_static("https://pareto.example.com")]
        );
    }

    #[test]
    fn server_config_defaults_to_port_4800() {
        let config = ServerConfig::new(
            "/tmp/pareto-data",
            std::sync::Arc::new(pareto_embed::MockEmbedder::new()),
            pareto_jobs_postgres::ControlPlaneDatabaseUrl::parse("postgres://localhost/pareto")
                .expect("valid database URL"),
        );
        assert_eq!(config.port, 4800);
    }

    #[test]
    fn control_plane_database_url_must_not_be_blank() {
        assert!(
            pareto_jobs_postgres::ControlPlaneDatabaseUrl::parse("postgres://db/pareto").is_ok()
        );
        assert!(pareto_jobs_postgres::ControlPlaneDatabaseUrl::parse(" \t").is_err());
    }
}

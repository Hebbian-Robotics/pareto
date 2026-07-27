//! Compatibility facade for pareto server foundations and HTTP handlers.

pub use pareto_http_dto::{dto, error, events};
pub use pareto_jobs_postgres::ControlPlaneDatabaseUrl;
pub use pareto_server_core::{AdminToken, AppState, WorkerExecutionConfig, WriteAccess};
pub use pareto_server_handlers::{
    ADMIN_TOKEN_ENV_VAR, DATABASE_URL_ENV_VAR, DEFAULT_PORT, GCP_ACCESS_TOKEN_ENV_VAR,
    ServerConfig, WARMUP_ON_BOOT_ENV_VAR, WorkerConfig, WorkerLifecycleBounds, build_router,
    database_url_from_env, gcs_auth_from_env, openapi_json, run_worker, serve,
};

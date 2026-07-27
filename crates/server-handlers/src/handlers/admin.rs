//! Effective request access, including the public write-gating policy.

use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;

use crate::dto::{AccessResponse, ApiErrorBody, Capability};
use crate::error::ApiError;
use crate::state::AppState;

pub(crate) fn api_routes() -> OpenApiRouter<AppState> {
    OpenApiRouter::new().routes(routes!(get_access))
}

/// Effective capabilities of the request's principal.
#[utoipa::path(
    get,
    path = "/api/access",
    params(
        ("Authorization" = Option<String>, Header,
         description = "Optional bearer credential"),
        ("X-Pareto-Organization-Id" = Option<String>, Header,
         description = "Optional organization selector for the legacy CLI operator")
    ),
    responses(
        (status = 200, description = "Effective request capabilities", body = AccessResponse),
        (status = 401, description = "Invalid supplied credential", body = ApiErrorBody)
    ),
    tag = "access"
)]
#[allow(clippy::unused_async)]
pub(crate) async fn get_access(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<AccessResponse>, ApiError> {
    let authorization_context =
        crate::auth::authorize_headers(&state, &headers, Capability::ViewData)?;
    Ok(Json(AccessResponse {
        scope: authorization_context.scope,
        capabilities: state
            .write_access()
            .effective_capabilities(&authorization_context.principal)
            .to_vec(),
        writes_require_admin: state.write_access().writes_require_admin(),
    }))
}

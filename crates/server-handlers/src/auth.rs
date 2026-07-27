//! HTTP extraction and error mapping for capability authorization.

use std::marker::PhantomData;

use axum::extract::FromRequestParts;
use axum::http::request::Parts;
use headers::authorization::Bearer;
use headers::{Authorization, HeaderMapExt as _};
use pareto_api_types::{DataScope, OrganizationId};
use pareto_server_core::auth::{
    AuthenticationOutcome, AuthorizationOutcome, Principal, WriteAccess, resolve_data_scope,
};

use crate::dto::Capability;
use crate::error::ApiError;
use crate::events::RequestActor;
use crate::state::AppState;

pub(crate) const ORGANIZATION_ID_HEADER_NAME: &str = "x-pareto-organization-id";

pub(crate) trait RequiredCapability: Send + Sync {
    const CAPABILITY: Capability;
}

macro_rules! capability_marker {
    ($marker:ident, $capability:ident) => {
        #[derive(Debug)]
        pub(crate) struct $marker;

        impl RequiredCapability for $marker {
            const CAPABILITY: Capability = Capability::$capability;
        }
    };
}

capability_marker!(ViewData, ViewData);
capability_marker!(CurateData, CurateData);
capability_marker!(ExportData, ExportData);
capability_marker!(ManageDatasets, ManageDatasets);
capability_marker!(ManageJobs, ManageJobs);

/// Extractor carrying the principal that satisfied a required capability.
pub(crate) struct Authorized<Required: RequiredCapability> {
    principal: Principal,
    scope: DataScope,
    required_capability: PhantomData<Required>,
}

impl<Required: RequiredCapability> Authorized<Required> {
    fn new(authorization_context: AuthorizationContext) -> Self {
        Self {
            principal: authorization_context.principal,
            scope: authorization_context.scope,
            required_capability: PhantomData,
        }
    }

    pub(crate) fn scope(&self) -> &DataScope {
        &self.scope
    }

    /// Parses a route, query, or body dataset id into the tenant-qualified
    /// identity established by this authorization context.
    pub(crate) fn scoped_dataset_id(
        &self,
        unvalidated_dataset_id: &str,
    ) -> Result<pareto_api_types::ScopedDatasetId, ApiError> {
        crate::handlers::scoped_dataset_id(&self.scope, unvalidated_dataset_id)
    }

    /// Derives durable attribution from the authenticated principal. Only
    /// historical open-mode anonymous actions may fall back to the sanitized,
    /// explicitly untrusted telemetry label.
    pub(crate) fn audit_actor(
        &self,
        write_access: &WriteAccess,
        telemetry_actor: &RequestActor,
    ) -> String {
        let anonymous_open_mode_label =
            matches!(write_access, WriteAccess::Open).then(|| telemetry_actor.clone().into_inner());
        self.principal
            .durable_audit_actor(anonymous_open_mode_label.as_deref())
    }

    #[cfg(test)]
    pub(crate) fn for_test() -> Self {
        Self::new(AuthorizationContext {
            principal: Principal::Anonymous,
            scope: DataScope::Public,
        })
    }
}

pub(crate) struct AuthorizationContext {
    pub(crate) principal: Principal,
    pub(crate) scope: DataScope,
}

impl<Required> FromRequestParts<AppState> for Authorized<Required>
where
    Required: RequiredCapability,
{
    type Rejection = ApiError;

    async fn from_request_parts(
        parts: &mut Parts,
        state: &AppState,
    ) -> Result<Self, Self::Rejection> {
        authorize_headers(state, &parts.headers, Required::CAPABILITY).map(Self::new)
    }
}

pub(crate) fn authorize_headers(
    state: &AppState,
    headers: &axum::http::HeaderMap,
    required_capability: Capability,
) -> Result<AuthorizationContext, ApiError> {
    let presented_bearer = headers
        .typed_get::<Authorization<Bearer>>()
        .map(|authorization| authorization.token().to_owned());
    let principal = match state.authenticate_bearer(presented_bearer.as_deref()) {
        AuthenticationOutcome::Authenticated(principal) => principal,
        AuthenticationOutcome::MissingCredential => {
            return Err(authorization_rejection(
                AuthorizationOutcome::MissingCredential,
            ));
        }
        AuthenticationOutcome::InvalidCredential => {
            return Err(authorization_rejection(
                AuthorizationOutcome::InvalidCredential,
            ));
        }
    };
    let authorization_outcome = state
        .write_access()
        .authorize_principal(principal.clone(), required_capability);
    let principal = match authorization_outcome {
        AuthorizationOutcome::InsufficientCapability
            if matches!(principal, Principal::Anonymous)
                && presented_bearer
                    .as_deref()
                    .is_none_or(|bearer| bearer.trim().is_empty()) =>
        {
            return Err(authorization_rejection(
                AuthorizationOutcome::MissingCredential,
            ));
        }
        other_outcome => map_authorization_outcome(other_outcome)?,
    };

    let selected_organization_id = headers
        .get(ORGANIZATION_ID_HEADER_NAME)
        .map(|header_value| {
            let header_text = header_value.to_str().map_err(|_| {
                ApiError::bad_request(
                    "organization_id_invalid",
                    "X-Pareto-Organization-Id must be valid ASCII text",
                )
            })?;
            OrganizationId::parse(header_text).map_err(|parse_error| {
                ApiError::bad_request(
                    "organization_id_invalid",
                    format!("invalid X-Pareto-Organization-Id: {parse_error}"),
                )
            })
        })
        .transpose()?;
    let scope = resolve_data_scope(&principal, selected_organization_id).map_err(|_| {
        ApiError::new(
            axum::http::StatusCode::FORBIDDEN,
            "organization_selector_forbidden",
            "X-Pareto-Organization-Id may only be used by the legacy CLI operator",
        )
    })?;
    Ok(AuthorizationContext { principal, scope })
}

fn authorization_rejection(authorization_outcome: AuthorizationOutcome) -> ApiError {
    map_authorization_outcome(authorization_outcome)
        .expect_err("only rejected authorization outcomes reach this helper")
}

pub(crate) fn map_authorization_outcome(
    authorization_outcome: AuthorizationOutcome,
) -> Result<Principal, ApiError> {
    match authorization_outcome {
        AuthorizationOutcome::Authorized(principal) => Ok(principal),
        AuthorizationOutcome::MissingCredential => Err(ApiError::unauthorized(
            "credential_required",
            "this endpoint requires an operator credential; send the legacy CLI token as \
             `Authorization: Bearer <token>`",
        )),
        AuthorizationOutcome::InvalidCredential => Err(ApiError::unauthorized(
            "credential_invalid",
            "the supplied bearer credential is invalid",
        )),
        AuthorizationOutcome::InsufficientCapability => Err(ApiError::new(
            axum::http::StatusCode::FORBIDDEN,
            "insufficient_capability",
            "the current principal does not have the capability required by this endpoint",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transport_maps_credential_failures_to_401_and_capability_failures_to_403() {
        for credential_outcome in [
            AuthorizationOutcome::MissingCredential,
            AuthorizationOutcome::InvalidCredential,
        ] {
            let error = map_authorization_outcome(credential_outcome)
                .expect_err("credential failure must reject");
            assert_eq!(error.status, axum::http::StatusCode::UNAUTHORIZED);
        }

        let capability_error =
            map_authorization_outcome(AuthorizationOutcome::InsufficientCapability)
                .expect_err("capability failure must reject");
        assert_eq!(capability_error.status, axum::http::StatusCode::FORBIDDEN);
    }
}

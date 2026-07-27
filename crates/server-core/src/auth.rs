//! Transport-neutral principals, roles, capabilities, and authorization.

use secrecy::{ExposeSecret, SecretString};
use pareto_api_types::{Capability, DataScope, OrganizationId};
use subtle::ConstantTimeEq;

const ALL_CAPABILITIES: [Capability; 5] = [
    Capability::ViewData,
    Capability::CurateData,
    Capability::ExportData,
    Capability::ManageDatasets,
    Capability::ManageJobs,
];
const VIEWER_CAPABILITIES: [Capability; 1] = [Capability::ViewData];
const CURATOR_CAPABILITIES: [Capability; 2] = [Capability::ViewData, Capability::CurateData];

/// A validated authenticated-user subject.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserSubject(String);

/// A validated service credential identifier safe to include in audit logs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceCredentialId(String);

macro_rules! bounded_principal_identifier {
    ($principal_identifier:ident, $label:literal) => {
        impl $principal_identifier {
            /// Parses a bounded principal identifier at an authentication
            /// adapter boundary.
            ///
            /// # Errors
            ///
            /// Returns [`PrincipalIdentifierParseError`] when the value is
            /// empty, too long, or contains control characters.
            pub fn parse(
                unvalidated_value: impl Into<String>,
            ) -> Result<Self, PrincipalIdentifierParseError> {
                let unvalidated_value = unvalidated_value.into();
                let normalized_value = unvalidated_value.trim();
                if normalized_value.is_empty() {
                    return Err(PrincipalIdentifierParseError::Empty { label: $label });
                }
                if normalized_value.chars().count() > 320 {
                    return Err(PrincipalIdentifierParseError::TooLong { label: $label });
                }
                if normalized_value.chars().any(char::is_control) {
                    return Err(PrincipalIdentifierParseError::ControlCharacter { label: $label });
                }
                Ok(Self(normalized_value.to_owned()))
            }

            #[must_use]
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }
    };
}

bounded_principal_identifier!(UserSubject, "user subject");
bounded_principal_identifier!(ServiceCredentialId, "service credential id");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrincipalIdentifierParseError {
    Empty { label: &'static str },
    TooLong { label: &'static str },
    ControlCharacter { label: &'static str },
}

impl std::fmt::Display for PrincipalIdentifierParseError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty { label } => write!(formatter, "{label} must not be empty"),
            Self::TooLong { label } => write!(formatter, "{label} is too long"),
            Self::ControlCharacter { label } => {
                write!(formatter, "{label} must not contain control characters")
            }
        }
    }
}

impl std::error::Error for PrincipalIdentifierParseError {}

/// A user's durable identity and assigned application role.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthenticatedUserPrincipal {
    pub subject: UserSubject,
    pub organization_id: OrganizationId,
    pub role: Role,
}

/// Service identities accepted by the application.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServicePrincipal {
    LegacyCliOperator { credential_id: ServiceCredentialId },
}

/// Exhaustive principal representation. HTTP headers never become a user
/// principal without a future identity-provider adapter constructing one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Principal {
    Anonymous,
    User(AuthenticatedUserPrincipal),
    Service(ServicePrincipal),
}

/// Authentication adapter boundary. A future `WorkOS` JWT/JWKS implementation
/// can construct a verified [`Principal::User`] here without changing HTTP
/// handlers or capability policy.
pub trait BearerAuthenticator: Send + Sync {
    fn authenticate_bearer(&self, presented_bearer: Option<&str>) -> AuthenticationOutcome;
}

/// Result of validating request credentials, before capability authorization
/// or tenant-scope resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthenticationOutcome {
    Authenticated(Principal),
    MissingCredential,
    InvalidCredential,
}

impl Principal {
    #[must_use]
    pub const fn role(&self) -> Option<Role> {
        match self {
            Self::Anonymous => None,
            Self::User(user_principal) => Some(user_principal.role),
            Self::Service(ServicePrincipal::LegacyCliOperator { .. }) => Some(Role::Operator),
        }
    }

    /// Durable attribution independent of the untrusted request label.
    #[must_use]
    pub fn durable_audit_actor(&self, anonymous_open_mode_label: Option<&str>) -> String {
        match self {
            Self::Anonymous => anonymous_open_mode_label.unwrap_or("anonymous").to_owned(),
            Self::User(user_principal) => {
                format!("user:{}", user_principal.subject.as_str())
            }
            Self::Service(ServicePrincipal::LegacyCliOperator { credential_id }) => {
                format!("service:{}", credential_id.as_str())
            }
        }
    }
}

/// Application roles. Capability lists below are the only role policy table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Viewer,
    Curator,
    Operator,
}

impl Role {
    #[must_use]
    pub const fn capabilities(self) -> &'static [Capability] {
        match self {
            Self::Viewer => &VIEWER_CAPABILITIES,
            Self::Curator => &CURATOR_CAPABILITIES,
            Self::Operator => &ALL_CAPABILITIES,
        }
    }
}

/// The shared legacy CLI secret. [`SecretString`] owns redaction and
/// zeroization; matching a presented token remains constant-time.
#[derive(Clone, Debug)]
pub struct AdminToken(SecretString);

impl AdminToken {
    /// Whether `presented` equals this token, compared in constant time so the
    /// comparison cannot be used as a timing oracle for the secret.
    fn matches(&self, presented: &str) -> bool {
        bool::from(
            self.0
                .expose_secret()
                .as_bytes()
                .ct_eq(presented.as_bytes()),
        )
    }
}

/// Deployment policy retained under its compatibility name because
/// `GET /api/access` still reports `writes_require_admin`.
#[derive(Debug, Clone)]
pub enum WriteAccess {
    Open,
    Gated(AdminToken),
}

impl WriteAccess {
    /// Parses the configured legacy CLI operator token at the boundary: the value is
    /// trimmed, and an absent or blank token stays [`WriteAccess::Open`]; any
    /// other value switches to [`WriteAccess::Gated`]. Setting a token is what
    /// flips the server into gated (public-deploy) mode.
    #[must_use]
    pub fn from_config(configured_token: Option<SecretString>) -> Self {
        match configured_token
            .as_ref()
            .map(SecretString::expose_secret)
            .map(str::trim)
        {
            Some(token) if !token.is_empty() => {
                Self::Gated(AdminToken(SecretString::from(token.to_owned())))
            }
            _ => Self::Open,
        }
    }

    /// Whether writes require the legacy CLI operator token (i.e. the server is gated). This
    /// is the single fact that `GET /api/access` and the CLI startup banner
    /// report.
    #[must_use]
    pub fn writes_require_admin(&self) -> bool {
        matches!(self, Self::Gated(_))
    }

    /// Authorizes a request for one capability and returns the principal as
    /// proof on success. Open anonymous deployments retain every historical
    /// capability; gated anonymous deployments retain read access.
    #[must_use]
    pub fn authorize_bearer(
        &self,
        presented_bearer: Option<&str>,
        required_capability: Capability,
    ) -> AuthorizationOutcome {
        let principal = match self.authenticate_bearer(presented_bearer) {
            AuthenticationOutcome::Authenticated(principal) => principal,
            AuthenticationOutcome::MissingCredential => {
                return AuthorizationOutcome::MissingCredential;
            }
            AuthenticationOutcome::InvalidCredential => {
                return AuthorizationOutcome::InvalidCredential;
            }
        };

        let effective_capabilities = self.effective_capabilities(&principal);
        if effective_capabilities.contains(&required_capability) {
            AuthorizationOutcome::Authorized(principal)
        } else if presented_bearer.is_none_or(|bearer| bearer.trim().is_empty()) {
            AuthorizationOutcome::MissingCredential
        } else {
            AuthorizationOutcome::InsufficientCapability
        }
    }

    #[must_use]
    pub fn effective_capabilities(&self, principal: &Principal) -> &'static [Capability] {
        match (self, principal) {
            (Self::Open, Principal::Anonymous) => &ALL_CAPABILITIES,
            (Self::Gated(_), Principal::Anonymous) => &VIEWER_CAPABILITIES,
            (_, Principal::User(user_principal)) => user_principal.role.capabilities(),
            (_, Principal::Service(ServicePrincipal::LegacyCliOperator { .. })) => {
                Role::Operator.capabilities()
            }
        }
    }

    /// Authorizes an already-constructed principal. Future identity adapters
    /// use this path after validating their own credentials.
    #[must_use]
    pub fn authorize_principal(
        &self,
        principal: Principal,
        required_capability: Capability,
    ) -> AuthorizationOutcome {
        if self
            .effective_capabilities(&principal)
            .contains(&required_capability)
        {
            AuthorizationOutcome::Authorized(principal)
        } else {
            AuthorizationOutcome::InsufficientCapability
        }
    }

    /// Resolves effective anonymous or legacy-token capabilities for the
    /// public access endpoint. Invalid credentials remain explicit.
    ///
    /// # Errors
    ///
    /// Returns the explicit rejected [`AuthorizationOutcome`] when the
    /// presented credential cannot establish a principal with `ViewData`.
    pub fn access_for_bearer(
        &self,
        presented_bearer: Option<&str>,
    ) -> Result<(Principal, &'static [Capability]), AuthorizationOutcome> {
        match self.authorize_bearer(presented_bearer, Capability::ViewData) {
            AuthorizationOutcome::Authorized(principal) => {
                let capabilities = self.effective_capabilities(&principal);
                Ok((principal, capabilities))
            }
            rejected_outcome => Err(rejected_outcome),
        }
    }
}

impl BearerAuthenticator for WriteAccess {
    fn authenticate_bearer(&self, presented_bearer: Option<&str>) -> AuthenticationOutcome {
        let normalized_presented_bearer = presented_bearer.map(str::trim);
        match (self, normalized_presented_bearer) {
            (Self::Open, _) | (Self::Gated(_), None | Some("")) => {
                AuthenticationOutcome::Authenticated(Principal::Anonymous)
            }
            (Self::Gated(admin_token), Some(presented)) if admin_token.matches(presented) => {
                AuthenticationOutcome::Authenticated(Principal::Service(
                    ServicePrincipal::LegacyCliOperator {
                        credential_id: ServiceCredentialId::parse("legacy-cli-operator")
                            .expect("static service credential id is valid"),
                    },
                ))
            }
            (Self::Gated(_), Some(_)) => AuthenticationOutcome::InvalidCredential,
        }
    }
}

/// Resolves the request's data scope after authentication. Organization
/// selectors are a trusted legacy-operator escape hatch only; verified users
/// are always confined to the organization claim in their principal.
///
/// # Errors
///
/// Returns [`ScopeSelectionError::SelectorNotAllowed`] when an anonymous or
/// authenticated-user principal supplies the legacy operator selector.
pub fn resolve_data_scope(
    principal: &Principal,
    selected_organization_id: Option<OrganizationId>,
) -> Result<DataScope, ScopeSelectionError> {
    match (principal, selected_organization_id) {
        (Principal::Anonymous, None) => Ok(DataScope::Public),
        (Principal::Anonymous | Principal::User(_), Some(_)) => {
            Err(ScopeSelectionError::SelectorNotAllowed)
        }
        (Principal::User(user_principal), None) => Ok(DataScope::Organization {
            organization_id: user_principal.organization_id.clone(),
        }),
        (Principal::Service(ServicePrincipal::LegacyCliOperator { .. }), None) => {
            Ok(DataScope::Public)
        }
        (Principal::Service(ServicePrincipal::LegacyCliOperator { .. }), Some(organization_id)) => {
            Ok(DataScope::Organization { organization_id })
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopeSelectionError {
    SelectorNotAllowed,
}

/// Explicit authorization result consumed by transport adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthorizationOutcome {
    Authorized(Principal),
    MissingCredential,
    InvalidCredential,
    InsufficientCapability,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn configured_token(raw_token: &str) -> Option<SecretString> {
        Some(SecretString::from(raw_token.to_owned()))
    }

    #[test]
    fn from_config_treats_absent_and_blank_tokens_as_open_and_trims() {
        assert!(!WriteAccess::from_config(None).writes_require_admin());
        assert!(!WriteAccess::from_config(configured_token("")).writes_require_admin());
        assert!(!WriteAccess::from_config(configured_token("   ")).writes_require_admin());
        assert!(WriteAccess::from_config(configured_token("  secret  ")).writes_require_admin());
    }

    #[test]
    fn open_mode_authorizes_every_request_regardless_of_header() {
        for capability in ALL_CAPABILITIES {
            assert_eq!(
                WriteAccess::Open.authorize_bearer(None, capability),
                AuthorizationOutcome::Authorized(Principal::Anonymous)
            );
        }
    }

    #[test]
    fn gated_anonymous_can_view_but_requires_a_credential_for_other_capabilities() {
        let gated = WriteAccess::from_config(configured_token("  secret  "));
        assert_eq!(
            gated.authorize_bearer(None, Capability::ViewData),
            AuthorizationOutcome::Authorized(Principal::Anonymous)
        );
        assert_eq!(
            gated.authorize_bearer(None, Capability::CurateData),
            AuthorizationOutcome::MissingCredential
        );
        assert_eq!(
            gated.authorize_bearer(Some("   "), Capability::CurateData),
            AuthorizationOutcome::MissingCredential
        );
    }

    #[test]
    fn invalid_legacy_credentials_are_explicit() {
        let gated = WriteAccess::from_config(configured_token("secret"));
        assert_eq!(
            gated.authorize_bearer(Some("nope"), Capability::ViewData),
            AuthorizationOutcome::InvalidCredential
        );
    }

    #[test]
    fn legacy_cli_operator_receives_every_operator_capability() {
        let gated = WriteAccess::from_config(configured_token("secret"));
        for capability in Role::Operator.capabilities() {
            assert!(matches!(
                gated.authorize_bearer(Some(" secret "), *capability),
                AuthorizationOutcome::Authorized(Principal::Service(
                    ServicePrincipal::LegacyCliOperator { .. }
                ))
            ));
        }
    }

    #[test]
    fn data_scope_resolution_confines_each_principal_kind() {
        let selected_organization_id =
            OrganizationId::parse("org_selected").expect("valid organization id");
        let user_organization_id =
            OrganizationId::parse("org_verified").expect("valid organization id");
        let authenticated_user = Principal::User(AuthenticatedUserPrincipal {
            subject: UserSubject::parse("user_01").expect("valid subject"),
            organization_id: user_organization_id.clone(),
            role: Role::Viewer,
        });
        let legacy_operator = Principal::Service(ServicePrincipal::LegacyCliOperator {
            credential_id: ServiceCredentialId::parse("legacy-cli-operator")
                .expect("valid credential id"),
        });

        assert_eq!(
            resolve_data_scope(&Principal::Anonymous, None),
            Ok(DataScope::Public)
        );
        assert_eq!(
            resolve_data_scope(
                &Principal::Anonymous,
                Some(selected_organization_id.clone())
            ),
            Err(ScopeSelectionError::SelectorNotAllowed)
        );
        assert_eq!(
            resolve_data_scope(&authenticated_user, None),
            Ok(DataScope::Organization {
                organization_id: user_organization_id,
            })
        );
        assert_eq!(
            resolve_data_scope(&authenticated_user, Some(selected_organization_id.clone())),
            Err(ScopeSelectionError::SelectorNotAllowed)
        );
        assert_eq!(
            resolve_data_scope(&legacy_operator, None),
            Ok(DataScope::Public)
        );
        assert_eq!(
            resolve_data_scope(&legacy_operator, Some(selected_organization_id.clone())),
            Ok(DataScope::Organization {
                organization_id: selected_organization_id,
            })
        );
    }

    #[test]
    fn every_role_capability_mapping_is_explicit() {
        assert_eq!(Role::Viewer.capabilities(), [Capability::ViewData]);
        assert_eq!(
            Role::Curator.capabilities(),
            [Capability::ViewData, Capability::CurateData]
        );
        assert_eq!(Role::Operator.capabilities(), ALL_CAPABILITIES);
    }

    #[test]
    fn every_principal_role_capability_and_deployment_policy_combination_is_explicit() {
        for write_access in [
            WriteAccess::Open,
            WriteAccess::Gated(AdminToken(SecretString::from("secret"))),
        ] {
            let principal_capability_cases = [
                (
                    Principal::Anonymous,
                    if matches!(write_access, WriteAccess::Open) {
                        &ALL_CAPABILITIES[..]
                    } else {
                        &VIEWER_CAPABILITIES[..]
                    },
                ),
                (
                    Principal::User(AuthenticatedUserPrincipal {
                        subject: UserSubject::parse("viewer-user").unwrap(),
                        organization_id: OrganizationId::parse("pilot-org").unwrap(),
                        role: Role::Viewer,
                    }),
                    &VIEWER_CAPABILITIES,
                ),
                (
                    Principal::User(AuthenticatedUserPrincipal {
                        subject: UserSubject::parse("curator-user").unwrap(),
                        organization_id: OrganizationId::parse("pilot-org").unwrap(),
                        role: Role::Curator,
                    }),
                    &CURATOR_CAPABILITIES,
                ),
                (
                    Principal::User(AuthenticatedUserPrincipal {
                        subject: UserSubject::parse("operator-user").unwrap(),
                        organization_id: OrganizationId::parse("pilot-org").unwrap(),
                        role: Role::Operator,
                    }),
                    &ALL_CAPABILITIES,
                ),
                (
                    Principal::Service(ServicePrincipal::LegacyCliOperator {
                        credential_id: ServiceCredentialId::parse("legacy-cli-operator").unwrap(),
                    }),
                    &ALL_CAPABILITIES,
                ),
            ];

            for (principal, expected_capabilities) in principal_capability_cases {
                for capability in ALL_CAPABILITIES {
                    let outcome = write_access.authorize_principal(principal.clone(), capability);
                    assert_eq!(
                        matches!(outcome, AuthorizationOutcome::Authorized(_)),
                        expected_capabilities.contains(&capability),
                        "policy {write_access:?}, principal {principal:?}, capability {capability:?}"
                    );
                }
            }
        }
    }
}

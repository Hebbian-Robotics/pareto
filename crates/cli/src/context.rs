//! Per-invocation execution context: which mode (direct vs server proxy) the
//! verbs run in, resolved ONCE at startup.

use secrecy::SecretString;

use crate::server_client::ServerClient;

/// Environment variable naming the pareto server URL; the `--server` flag
/// wins over it.
pub(crate) const SERVER_URL_ENV_VAR: &str = "PARETO_SERVER_URL";
/// Environment fallback for the trusted legacy-operator scope selector.
pub(crate) const ORGANIZATION_ID_ENV_VAR: &str = "PARETO_ORGANIZATION_ID";

/// Resolved global state every command receives.
#[derive(Debug)]
pub(crate) struct CliContext {
    /// `Some` puts every proxy-capable verb into server mode.
    pub(crate) server_url: Option<String>,
    /// Legacy CLI operator credential (from `PARETO_ADMIN_TOKEN`) attached as
    /// a bearer on every proxied request; `None` when unset or blank.
    pub(crate) admin_token: Option<SecretString>,
    /// Organization selected for every proxied request.
    pub(crate) organization_id: Option<pareto_api_types::OrganizationId>,
    pub(crate) verbose: bool,
}

impl CliContext {
    /// The proxy client when a server URL is configured, carrying the resolved
    /// operator credential so gated servers accept privileged operations.
    pub(crate) fn server_client(&self) -> anyhow::Result<Option<ServerClient>> {
        self.server_url
            .as_deref()
            .map(|server_url| {
                ServerClient::new(
                    server_url,
                    self.admin_token.clone(),
                    self.organization_id.clone(),
                )
            })
            .transpose()
    }
}

/// Resolves and validates the organization selector. The flag wins over the
/// environment fallback; blank values count as unset.
pub(crate) fn resolve_organization_id(
    flag_value: Option<&str>,
    env_value: Option<&str>,
) -> anyhow::Result<Option<pareto_api_types::OrganizationId>> {
    let selected_value = flag_value
        .filter(|value| !value.trim().is_empty())
        .or_else(|| env_value.filter(|value| !value.trim().is_empty()));
    selected_value
        .map(pareto_api_types::OrganizationId::parse)
        .transpose()
        .map_err(anyhow::Error::from)
}

/// Rejects organization selection when no server can enforce the tenant
/// boundary.
pub(crate) fn validate_organization_server_mode(
    organization_id: Option<&pareto_api_types::OrganizationId>,
    server_url: Option<&str>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        organization_id.is_none() || server_url.is_some(),
        "--organization/PARETO_ORGANIZATION_ID requires server mode \
         (--server or PARETO_SERVER_URL); direct commands cannot select an organization"
    );
    Ok(())
}

/// Resolves the legacy CLI operator credential: blank values (after trim)
/// count as unset, matching the server's [`pareto_server::WriteAccess::from_config`]
/// parsing so the two sides agree on what "gated" means.
pub(crate) fn resolve_admin_token(env_value: Option<&str>) -> Option<SecretString> {
    env_value.and_then(|raw_token| {
        let trimmed_token = raw_token.trim();
        (!trimmed_token.is_empty()).then(|| SecretString::from(trimmed_token.to_owned()))
    })
}

/// Resolves the server URL: the `--server` flag wins over
/// [`SERVER_URL_ENV_VAR`]; blank values count as unset; trailing slashes are
/// trimmed so URL joining is uniform.
pub(crate) fn resolve_server_url(
    flag_value: Option<&str>,
    env_value: Option<&str>,
) -> Option<String> {
    let normalize = |raw_url: &str| {
        let trimmed_url = raw_url.trim().trim_end_matches('/');
        (!trimmed_url.is_empty()).then(|| trimmed_url.to_owned())
    };
    flag_value
        .and_then(normalize)
        .or_else(|| env_value.and_then(normalize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use secrecy::ExposeSecret;

    #[test]
    fn the_server_flag_wins_over_the_environment_variable() {
        assert_eq!(
            resolve_server_url(Some("http://flag:1"), Some("http://env:2")),
            Some("http://flag:1".to_owned())
        );
    }

    #[test]
    fn the_environment_variable_applies_when_no_flag_is_given() {
        assert_eq!(
            resolve_server_url(None, Some("http://env:2")),
            Some("http://env:2".to_owned())
        );
        assert_eq!(resolve_server_url(None, None), None);
    }

    #[test]
    fn blank_values_count_as_unset() {
        assert_eq!(resolve_server_url(Some("  "), None), None);
        assert_eq!(
            resolve_server_url(Some(""), Some("http://env:2")),
            Some("http://env:2".to_owned())
        );
    }

    #[test]
    fn trailing_slashes_are_trimmed() {
        assert_eq!(
            resolve_server_url(Some("http://host:4800/"), None),
            Some("http://host:4800".to_owned())
        );
    }

    #[test]
    fn admin_token_is_resolved_and_blank_values_count_as_unset() {
        assert!(resolve_admin_token(None).is_none());
        assert!(resolve_admin_token(Some("")).is_none());
        assert!(resolve_admin_token(Some("   ")).is_none());
        let admin_token = resolve_admin_token(Some("  s3cr3t  ")).expect("non-blank token");
        assert_eq!(admin_token.expose_secret(), "s3cr3t");
    }

    #[test]
    fn organization_flag_wins_over_the_environment_and_blank_values_fall_back() {
        assert_eq!(
            resolve_organization_id(Some("org_flag"), Some("org_environment"))
                .expect("valid organization selection")
                .expect("selected organization")
                .as_str(),
            "org_flag"
        );
        assert_eq!(
            resolve_organization_id(Some("  "), Some("org_environment"))
                .expect("valid organization selection")
                .expect("selected organization")
                .as_str(),
            "org_environment"
        );
        assert!(
            resolve_organization_id(None, Some("not/a/workos/id")).is_err(),
            "invalid environment selectors fail at startup"
        );
        assert_eq!(
            resolve_organization_id(None, Some("  ")).expect("blank selector is unset"),
            None
        );
    }

    #[test]
    fn direct_mode_rejects_an_organization_selector() {
        let organization_id =
            pareto_api_types::OrganizationId::parse("org_private").expect("valid organization id");
        let direct_mode_error = validate_organization_server_mode(Some(&organization_id), None)
            .expect_err("direct mode must reject organization selection");
        assert!(
            direct_mode_error
                .to_string()
                .contains("direct commands cannot select an organization")
        );
        validate_organization_server_mode(Some(&organization_id), Some("http://server:4800"))
            .expect("server mode accepts organization selection");
    }
}

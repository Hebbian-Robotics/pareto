//! GCS authentication modes and the bearer-token credential provider.

use std::sync::Arc;

use object_store::CredentialProvider;
use object_store::gcp::GcpCredential;

/// Environment variable holding a GCP OAuth access token.
pub const GCP_ACCESS_TOKEN_ENV_VAR: &str = "PARETO_GCP_ACCESS_TOKEN";

/// How to authenticate to GCS. Ignored entirely for a local root.
///
/// The two modes are mutually exclusive, so they are one enum rather than a
/// bag of optional fields.
#[derive(Clone)]
pub enum GcsAuth {
    /// Use `object_store`'s default credential chain: Workload Identity, the
    /// GCE/GKE metadata server, or `GOOGLE_APPLICATION_CREDENTIALS`. This is
    /// the production path (e.g. a GKE pod with a bound service account).
    Default,
    /// A static `OAuth2` bearer token, wired straight into the GCS client. Used
    /// on developer VMs and CI where the default chain lacks the
    /// `cloud-platform` scope; obtain one via
    /// `gcloud auth application-default print-access-token`.
    BearerToken(String),
}

impl std::fmt::Debug for GcsAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print the token — Debug output routinely lands in logs.
        match self {
            Self::Default => f.write_str("Default"),
            Self::BearerToken(_) => f.write_str("BearerToken(<redacted>)"),
        }
    }
}

/// Resolves GCS authentication from the process environment.
///
/// A non-blank access token selects explicit bearer authentication; otherwise
/// the platform default credential chain remains authoritative.
#[must_use]
pub fn gcs_auth_from_env() -> GcsAuth {
    match std::env::var(GCP_ACCESS_TOKEN_ENV_VAR) {
        Ok(token) if !token.trim().is_empty() => GcsAuth::BearerToken(token.trim().to_owned()),
        _ => GcsAuth::Default,
    }
}

/// An `object_store` credential provider that always returns one static GCS
/// bearer token.
///
/// `object_store`'s GCS builder accepts any
/// `Arc<dyn CredentialProvider<Credential = GcpCredential>>` via
/// `with_credentials`; this is the minimal such provider. We own these few
/// lines rather than reaching for a helper — the logic is trivial and it keeps
/// the token out of any derived `Debug`.
pub(crate) struct BearerTokenCredentialProvider {
    credential: Arc<GcpCredential>,
}

impl BearerTokenCredentialProvider {
    pub(crate) fn new(token: String) -> Self {
        Self {
            credential: Arc::new(GcpCredential { bearer: token }),
        }
    }
}

impl std::fmt::Debug for BearerTokenCredentialProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BearerTokenCredentialProvider")
            .field("credential", &"<redacted>")
            .finish()
    }
}

#[async_trait::async_trait]
impl CredentialProvider for BearerTokenCredentialProvider {
    type Credential = GcpCredential;

    async fn get_credential(&self) -> object_store::Result<Arc<GcpCredential>> {
        Ok(Arc::clone(&self.credential))
    }
}

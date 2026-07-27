//! Small HTTP-client boundary helpers shared across pareto services.

/// A normalized HTTP(S) service base URL without user information, a query,
/// or a fragment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpServiceBaseUrl(url::Url);

impl HttpServiceBaseUrl {
    /// Parses and normalizes a service base URL once at its configuration
    /// boundary. Surrounding whitespace and trailing slashes are removed.
    ///
    /// # Errors
    ///
    /// Fails for a blank or malformed URL, a scheme other than HTTP(S), or a
    /// URL containing user information, a query, or a fragment. The error is
    /// opaque: its message carries the offending URL and the reason.
    pub fn parse(unvalidated_base_url: impl Into<String>) -> anyhow::Result<Self> {
        let unvalidated_base_url = unvalidated_base_url.into();
        let normalized_base_url = unvalidated_base_url.trim();
        if normalized_base_url.is_empty() {
            anyhow::bail!("HTTP service base URL must not be empty");
        }

        let mut parsed_base_url = url::Url::parse(normalized_base_url).map_err(|parse_error| {
            anyhow::anyhow!("invalid HTTP service base URL {normalized_base_url:?}: {parse_error}")
        })?;
        if !matches!(parsed_base_url.scheme(), "http" | "https") {
            anyhow::bail!(
                "HTTP service base URL must use http or https, got {:?}",
                parsed_base_url.scheme()
            );
        }
        if parsed_base_url.query().is_some() || parsed_base_url.fragment().is_some() {
            anyhow::bail!(
                "invalid HTTP service base URL {normalized_base_url:?}: query strings and \
                 fragments are not allowed"
            );
        }
        if !parsed_base_url.username().is_empty() || parsed_base_url.password().is_some() {
            anyhow::bail!(
                "invalid HTTP service base URL {normalized_base_url:?}: user information is not \
                 allowed"
            );
        }

        let normalized_path = parsed_base_url.path().trim_end_matches('/').to_owned();
        parsed_base_url.set_path(&normalized_path);

        Ok(Self(parsed_base_url))
    }

    /// The normalized URL without a trailing slash.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    /// The parsed base URL for consumers that need to retain the URL type.
    #[must_use]
    pub const fn as_url(&self) -> &url::Url {
        &self.0
    }

    /// Appends one service-relative endpoint path with exactly one separator.
    #[must_use]
    pub fn endpoint_url(&self, endpoint_path: &str) -> url::Url {
        let mut endpoint_url = self.0.clone();
        let base_path = endpoint_url.path().trim_end_matches('/');
        let endpoint_path = endpoint_path.trim_start_matches('/');
        endpoint_url.set_path(&format!("{base_path}/{endpoint_path}"));
        endpoint_url
    }
}

/// Maximum response-body characters included in an error message.
const ERROR_RESPONSE_BODY_CHARACTER_LIMIT: usize = 300;

/// Produces a bounded, human-readable HTTP error response body.
#[must_use]
pub fn summarize_error_response_body(response_body: &str) -> String {
    let trimmed_response_body = response_body.trim();
    if trimmed_response_body.is_empty() {
        return "empty response body".to_owned();
    }
    let mut response_characters = trimmed_response_body.chars();
    let mut summary = response_characters
        .by_ref()
        .take(ERROR_RESPONSE_BODY_CHARACTER_LIMIT)
        .collect::<String>();
    if response_characters.next().is_some() {
        summary.push('…');
    }
    summary
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn service_base_url_normalizes_once_and_builds_endpoints() {
        let base_url = HttpServiceBaseUrl::parse(" https://service.example/api/// ")
            .expect("valid service base URL");
        assert_eq!(base_url.as_str(), "https://service.example/api");
        assert_eq!(
            base_url.endpoint_url("/health").as_str(),
            "https://service.example/api/health"
        );

        let unsupported_scheme_error = HttpServiceBaseUrl::parse("gs://bucket/service")
            .expect_err("non-HTTP scheme must be rejected");
        assert!(
            unsupported_scheme_error
                .to_string()
                .contains("must use http or https")
        );
        assert!(HttpServiceBaseUrl::parse("   ").is_err());
        assert!(HttpServiceBaseUrl::parse("https://service.example?debug=1").is_err());
        assert!(HttpServiceBaseUrl::parse("https://user:secret@service.example").is_err());
    }

    #[test]
    fn summary_handles_empty_long_and_unicode_bodies() {
        assert_eq!(summarize_error_response_body(" \n"), "empty response body");

        let response_body = "🦀".repeat(ERROR_RESPONSE_BODY_CHARACTER_LIMIT + 1);
        let summary = summarize_error_response_body(&response_body);
        assert_eq!(
            summary.chars().count(),
            ERROR_RESPONSE_BODY_CHARACTER_LIMIT + 1
        );
        assert!(summary.ends_with('…'));
    }
}

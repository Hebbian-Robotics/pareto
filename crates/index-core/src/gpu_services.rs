//! Shared resolution of the optional GPU decode sidecar ingest configuration
//! from its environment variables.
//!
//! Both the CLI direct-index path and the durable worker path resolve the
//! sidecar here so a single place owns the env-var names and the concurrency
//! parsing.

use anyhow::Context as _;

use crate::config::{DEFAULT_GPU_DECODE_CONCURRENCY, GpuDecodeConfig, IndexConfig};

/// Locates the persistent GPU video-decode sidecar, which index builds
/// REQUIRE. Unset or blank resolves to `None`, which `build_index` rejects at
/// startup — there is no CPU decode fallback.
pub const GPU_DECODE_URL_ENV_VAR: &str = "PARETO_GPU_DECODE_URL";

/// Caps concurrent clip requests sent to the GPU decode sidecar. This is read
/// only when [`GPU_DECODE_URL_ENV_VAR`] enables the sidecar.
pub const GPU_DECODE_CONCURRENCY_ENV_VAR: &str = "PARETO_GPU_DECODE_CONCURRENCY";

/// Parses the decode concurrency knob: a blank value counts as unset (`None`),
/// a positive integer is accepted, and a non-integer or zero is a hard error
/// naming the offending env var.
fn resolve_service_concurrency(
    concurrency_value: Option<&str>,
    env_var_name: &'static str,
) -> anyhow::Result<Option<usize>> {
    let Some(trimmed_value) = concurrency_value
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return Ok(None);
    };
    let parsed = trimmed_value
        .parse::<usize>()
        .ok()
        .filter(|&parsed| parsed != 0)
        .ok_or_else(|| {
            anyhow::anyhow!("{env_var_name} must be a positive integer, got {trimmed_value:?}")
        })?;
    Ok(Some(parsed))
}

/// Resolves the GPU decode sidecar settings. Concurrency is deliberately
/// ignored while the URL is unset so an unrelated stale value cannot smuggle
/// in a sidecar config; an unset URL resolves to `None`, which index builds
/// reject at startup (the sidecar is required).
///
/// This is a PURE resolver: pass the two raw values (typically read from the
/// environment by [`gpu_service_configs_from_env`]). Blank values count as
/// unset.
///
/// # Errors
///
/// Returns an error for a non-integer or zero concurrency, or an invalid
/// decode URL.
pub fn resolve_gpu_service_configs(
    decode_url: Option<&str>,
    decode_concurrency: Option<&str>,
) -> anyhow::Result<Option<GpuDecodeConfig>> {
    let Some(trimmed_decode_url) = decode_url.map(str::trim).filter(|value| !value.is_empty())
    else {
        return Ok(None);
    };
    let request_concurrency =
        resolve_service_concurrency(decode_concurrency, GPU_DECODE_CONCURRENCY_ENV_VAR)?
            .unwrap_or(DEFAULT_GPU_DECODE_CONCURRENCY);
    let config = GpuDecodeConfig::new(trimmed_decode_url, request_concurrency)
        .context("parsing GPU decode sidecar configuration")?;
    Ok(Some(config))
}

/// Reads the two GPU decode sidecar environment variables (missing or blank
/// treated as unset) and delegates to [`resolve_gpu_service_configs`].
///
/// # Errors
///
/// Returns an error for a non-integer or zero concurrency, or an invalid
/// decode URL.
pub fn gpu_service_configs_from_env() -> anyhow::Result<Option<GpuDecodeConfig>> {
    let decode_url = std::env::var(GPU_DECODE_URL_ENV_VAR).ok();
    let decode_concurrency = std::env::var(GPU_DECODE_CONCURRENCY_ENV_VAR).ok();
    resolve_gpu_service_configs(decode_url.as_deref(), decode_concurrency.as_deref())
}

impl IndexConfig {
    /// Applies the resolved GPU decode sidecar configuration, but only when the
    /// field is still `None`, so a value already set on the config (e.g. by a
    /// future request) is never clobbered by an env-derived default.
    pub fn apply_gpu_service_configs(&mut self, gpu_decode: Option<GpuDecodeConfig>) {
        if self.gpu_decode.is_none() {
            self.gpu_decode = gpu_decode;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_url_leaves_gpu_decode_inert() {
        let gpu_decode = resolve_gpu_service_configs(None, Some("stale-decode-value"))
            .expect("stale concurrency settings are ignored while the URL is unset");
        assert!(gpu_decode.is_none());
    }

    #[test]
    fn blank_url_disables_gpu_decode() {
        let gpu_decode = resolve_gpu_service_configs(Some("  "), Some("0"))
            .expect("a blank URL disables the complete path");
        assert!(gpu_decode.is_none());
    }

    #[test]
    fn explicit_decode_url_resolves() {
        let gpu_decode = resolve_gpu_service_configs(Some(" http://decoder:8000 "), Some(" 48 "))
            .expect("explicit decode config resolves")
            .expect("decode enabled");
        assert_eq!(gpu_decode.base_url(), "http://decoder:8000");
        assert_eq!(gpu_decode.request_concurrency(), 48);
    }

    #[test]
    fn decode_uses_default_concurrency() {
        let gpu_decode = resolve_gpu_service_configs(Some("http://127.0.0.1:9000/"), None)
            .expect("default decode config resolves")
            .expect("decode enabled");
        assert_eq!(gpu_decode.base_url(), "http://127.0.0.1:9000");
        assert_eq!(
            gpu_decode.request_concurrency(),
            DEFAULT_GPU_DECODE_CONCURRENCY
        );
    }

    #[test]
    fn invalid_concurrency_is_rejected_with_the_env_var_name() {
        let decode_error = resolve_gpu_service_configs(Some("http://decoder:8000"), Some("lots"))
            .expect_err("a non-integer decode concurrency must be a hard error");
        assert!(
            decode_error
                .to_string()
                .contains(GPU_DECODE_CONCURRENCY_ENV_VAR)
        );
        assert!(decode_error.to_string().contains("lots"));
    }

    #[test]
    fn zero_concurrency_is_rejected() {
        let decode_error = resolve_gpu_service_configs(Some("http://decoder:8000"), Some("0"))
            .expect_err("a zero decode concurrency must be a hard error");
        assert!(decode_error.to_string().contains("positive integer"));
    }

    #[test]
    fn invalid_url_is_rejected() {
        let decode_error = resolve_gpu_service_configs(Some("not a URL"), None)
            .expect_err("an invalid decode URL must be a hard error");
        // `:#` renders the full anyhow context chain, matching what operators
        // see in worker failure messages.
        assert!(
            format!("{decode_error:#}").contains("parsing GPU decode sidecar configuration"),
            "error must name the sidecar config: {decode_error:#}"
        );
    }

    #[test]
    fn apply_gpu_service_configs_fills_only_unset_field() {
        let mut config = IndexConfig::new();
        let preset_decode = GpuDecodeConfig::new("http://preset:1234", 3).expect("valid decode");
        config.gpu_decode = Some(preset_decode.clone());

        config.apply_gpu_service_configs(Some(
            GpuDecodeConfig::new("http://other:9999", 7).expect("valid decode"),
        ));

        assert_eq!(
            config.gpu_decode.expect("preset kept"),
            preset_decode,
            "an already-set field must not be clobbered"
        );
    }

    #[test]
    fn apply_gpu_service_configs_with_none_leaves_default_none() {
        let mut config = IndexConfig::new();
        config.apply_gpu_service_configs(None);
        assert!(config.gpu_decode.is_none());
    }
}

//! Tests for [`pareto_embed::provider_from_env`] selection logic.
//!
//! These tests mutate process environment variables, so they serialize on a
//! shared lock and restore the previous values on drop. `provider_from_env` is
//! async (the SigLIP branch performs a `/health` handshake), but the tests stay
//! synchronous and drive it through a `block_on` so the environment guard is
//! never held across an `.await` point.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use pareto_embed::{EmbedError, EmbeddingProvider, provider_from_env};

static ENVIRONMENT_LOCK: Mutex<()> = Mutex::new(());

const ALL_PROVIDER_ENV_VARS: [&str; 4] = [
    "PARETO_EMBED_PROVIDER",
    "PARETO_SIGLIP_URL",
    "PARETO_SIGLIP_MAX_BATCH",
    "PARETO_SIGLIP_TIMEOUT_SECS",
];

/// Sets the given vars (None clears), holding a global lock; restores the
/// previous environment on drop. Vars not listed are cleared for isolation.
struct ScopedEnvironment {
    saved_values: Vec<(&'static str, Option<String>)>,
    _lock_guard: MutexGuard<'static, ()>,
}

impl ScopedEnvironment {
    fn with_vars(variable_overrides: &[(&'static str, Option<&str>)]) -> Self {
        let lock_guard = ENVIRONMENT_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let saved_values = ALL_PROVIDER_ENV_VARS
            .iter()
            .map(|variable_name| (*variable_name, std::env::var(variable_name).ok()))
            .collect();
        for variable_name in ALL_PROVIDER_ENV_VARS {
            // FIXME: Audit that the environment access only happens in single-threaded code.
            unsafe { std::env::remove_var(variable_name) };
        }
        for (variable_name, variable_value) in variable_overrides {
            match variable_value {
                // FIXME: Audit that the environment access only happens in single-threaded code.
                Some(value) => unsafe { std::env::set_var(variable_name, value) },
                // FIXME: Audit that the environment access only happens in single-threaded code.
                None => unsafe { std::env::remove_var(variable_name) },
            }
        }
        Self {
            saved_values,
            _lock_guard: lock_guard,
        }
    }
}

impl Drop for ScopedEnvironment {
    fn drop(&mut self) {
        for (variable_name, saved_value) in &self.saved_values {
            match saved_value {
                // FIXME: Audit that the environment access only happens in single-threaded code.
                Some(value) => unsafe { std::env::set_var(variable_name, value) },
                // FIXME: Audit that the environment access only happens in single-threaded code.
                None => unsafe { std::env::remove_var(variable_name) },
            }
        }
    }
}

/// Runs the async `provider_from_env` to completion on a dedicated
/// current-thread runtime. Kept synchronous (no `.await` in the test bodies) so
/// the [`ScopedEnvironment`] guard is not held across an await point.
fn resolve_provider_from_env() -> Result<Arc<dyn EmbeddingProvider>, EmbedError> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current-thread runtime")
        .block_on(provider_from_env())
}

#[test]
fn explicit_mock_selection_builds_the_mock_provider() {
    let _environment = ScopedEnvironment::with_vars(&[("PARETO_EMBED_PROVIDER", Some("mock"))]);
    let provider = resolve_provider_from_env().expect("mock provider builds");
    assert_eq!(provider.model_id(), "mock/deterministic-v1");
    assert_eq!(provider.dimension(), 1408);
}

#[test]
fn explicit_siglip_selection_without_a_url_is_a_config_error() {
    let _environment = ScopedEnvironment::with_vars(&[("PARETO_EMBED_PROVIDER", Some("siglip"))]);
    let error = resolve_provider_from_env()
        .err()
        .expect("siglip without a URL must fail");
    assert!(
        matches!(error, EmbedError::Config { ref message } if message.contains("PARETO_SIGLIP_URL")),
        "unexpected error: {error:?}"
    );
}

#[test]
fn default_selection_falls_back_to_mock_without_a_siglip_url() {
    let _environment = ScopedEnvironment::with_vars(&[]);
    let provider = resolve_provider_from_env().expect("mock provider builds");
    assert_eq!(provider.model_id(), "mock/deterministic-v1");
}

#[test]
fn unknown_provider_value_is_a_config_error() {
    let _environment =
        ScopedEnvironment::with_vars(&[("PARETO_EMBED_PROVIDER", Some("some-future-provider"))]);
    let error = resolve_provider_from_env()
        .err()
        .expect("an unknown provider must fail");
    assert!(
        matches!(error, EmbedError::Config { ref message } if message.contains("some-future-provider")),
        "unexpected error: {error:?}"
    );
}

#[test]
fn the_retired_vertex_provider_is_a_config_error() {
    // `vertex` was removed; it must now be rejected like any other unknown
    // value, even if a URL that would otherwise select siglip is present.
    let _environment = ScopedEnvironment::with_vars(&[
        ("PARETO_EMBED_PROVIDER", Some("vertex")),
        ("PARETO_SIGLIP_URL", Some("http://127.0.0.1:1")),
    ]);
    let error = resolve_provider_from_env()
        .err()
        .expect("the retired vertex provider must fail");
    assert!(
        matches!(error, EmbedError::Config { ref message } if message.contains("vertex")),
        "unexpected error: {error:?}"
    );
}

#[test]
fn non_numeric_siglip_batch_is_a_config_error() {
    let _environment = ScopedEnvironment::with_vars(&[
        ("PARETO_EMBED_PROVIDER", Some("siglip")),
        ("PARETO_SIGLIP_URL", Some("http://127.0.0.1:1")),
        ("PARETO_SIGLIP_MAX_BATCH", Some("lots")),
    ]);
    let error = resolve_provider_from_env()
        .err()
        .expect("non-numeric batch must fail");
    assert!(
        matches!(error, EmbedError::Config { ref message } if message.contains("PARETO_SIGLIP_MAX_BATCH")),
        "unexpected error: {error:?}"
    );
}

#[test]
fn empty_env_values_are_treated_as_unset() {
    let _environment = ScopedEnvironment::with_vars(&[
        ("PARETO_EMBED_PROVIDER", Some("  ")),
        ("PARETO_SIGLIP_URL", Some("")),
    ]);
    let provider = resolve_provider_from_env().expect("mock provider builds");
    assert_eq!(provider.model_id(), "mock/deterministic-v1");
}

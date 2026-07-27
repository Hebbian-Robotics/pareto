//! `pareto serve`: run the HTTP API server (and optional web UI).

use anyhow::Context;
use secrecy::SecretString;
use pareto_server::{ADMIN_TOKEN_ENV_VAR, ServerConfig, WriteAccess};

use crate::args::ServeArgs;
use crate::commands::{announce_embedding_provider, required_control_plane_database_url};

pub(crate) async fn run(args: ServeArgs) -> anyhow::Result<()> {
    let database_url = required_control_plane_database_url(args.database_url)?;
    let provider = pareto_embed::provider_from_env()
        .await
        .context("selecting embedding provider")?;
    announce_embedding_provider(provider.as_ref());
    eprintln!(
        "serving http://localhost:{} (data root {})",
        args.port, args.data_dir
    );

    // Read the legacy CLI operator token once and report the resulting mode; the server
    // re-parses the same value through WriteAccess::from_config, so the banner
    // and the enforcement never drift.
    let admin_token = std::env::var(ADMIN_TOKEN_ENV_VAR)
        .ok()
        .map(SecretString::from);
    if WriteAccess::from_config(admin_token.clone()).writes_require_admin() {
        eprintln!("access: GATED (legacy CLI operator credential configured)");
    } else {
        eprintln!("access: OPEN (no legacy CLI operator credential)");
    }

    let config = ServerConfig {
        port: args.port,
        data_root: args.data_dir,
        provider,
        database_url,
        admin_token,
    };
    pareto_server::serve(config)
        .await
        .context("HTTP server failed")?;
    Ok(())
}

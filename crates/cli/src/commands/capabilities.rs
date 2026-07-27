//! `pareto capabilities`: describe this CLI's machine interface so agents can
//! discover the contract version, verbs, provider, and server reachability
//! before doing anything else.

use clap::CommandFactory;
use secrecy::SecretString;

use crate::args::{CapabilitiesArgs, ParetoCli};
use crate::commands::print_envelope;
use crate::context::CliContext;
use crate::contract::{CapabilitiesData, EnvelopeKind, INDEX_FORMAT_VERSION, SCHEMA_VERSION};
use crate::human::format_capabilities;
use crate::server_client::ServerClient;

pub(crate) async fn run(args: CapabilitiesArgs, context: &CliContext) -> anyhow::Result<()> {
    // Reachability is only probed when a server is configured; direct-mode
    // invocations must not touch the network.
    let client = context.server_client()?;
    let server_reachable = match &client {
        Some(client) => Some(client.probe_reachability().await),
        None => None,
    };
    let writes_require_admin =
        resolve_writes_require_admin(client.as_ref(), server_reachable).await?;

    let data = CapabilitiesData {
        cli_version: env!("CARGO_PKG_VERSION").to_owned(),
        json_contract: SCHEMA_VERSION,
        index_format_version: INDEX_FORMAT_VERSION,
        verbs: subcommand_names(),
        // The selection rule lives in `pareto-embed` beside the constructor it
        // predicts, so reporting it here cannot drift from doing it there.
        embedding_provider_default: pareto_embed::provider_selection_from_env_values(
            std::env::var(pareto_embed::PROVIDER_ENV_VAR)
                .ok()
                .as_deref(),
            std::env::var(pareto_embed::SIGLIP_URL_ENV_VAR)
                .ok()
                .as_deref(),
        )
        .as_str()
        .to_owned(),
        server_url: context.server_url.clone(),
        server_reachable,
        writes_require_admin,
    };

    if args.json {
        print_envelope(EnvelopeKind::Capabilities, &data)?;
    } else {
        print!("{}", format_capabilities(&data));
    }
    Ok(())
}

/// Whether writes require the legacy CLI operator credential: in proxy mode this is the server's
/// own `GET /api/access` answer (the authority). Direct mode and an unreachable
/// configured server derive the answer from the local `PARETO_ADMIN_TOKEN`.
async fn resolve_writes_require_admin(
    client: Option<&ServerClient>,
    server_reachable: Option<bool>,
) -> anyhow::Result<bool> {
    if let Some(client) = client
        && server_reachable == Some(true)
    {
        return client.writes_require_admin().await;
    }
    Ok(writes_require_admin_from_env())
}

/// The local `PARETO_ADMIN_TOKEN`-derived gate, parsed through the same
/// [`pareto_server::WriteAccess`] boundary the server uses (single source of
/// truth for what a "set token" means).
fn writes_require_admin_from_env() -> bool {
    let configured_token = std::env::var(pareto_server::ADMIN_TOKEN_ENV_VAR).ok();
    pareto_server::WriteAccess::from_config(configured_token.map(SecretString::from))
        .writes_require_admin()
}

/// Every subcommand name, straight from the clap definition so the list can
/// never drift from the real CLI surface.
fn subcommand_names() -> Vec<String> {
    ParetoCli::command()
        .get_subcommands()
        .map(|subcommand| subcommand.get_name().to_owned())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verbs_cover_every_documented_subcommand() {
        let verbs = subcommand_names();
        for expected_verb in [
            "acquire",
            "index",
            "backfill",
            "fleet",
            "search",
            "export",
            "serve",
            "openapi",
            "capabilities",
            "datasets",
            "annotate",
            "annotations",
            "annotation-rm",
            "similar",
            "dupes",
            "coverage",
            "consistency",
            "triage",
        ] {
            assert!(
                verbs.iter().any(|verb| verb == expected_verb),
                "verb list {verbs:?} is missing {expected_verb:?}"
            );
        }
    }
}

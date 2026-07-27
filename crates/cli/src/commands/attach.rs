//! `pareto attach`: register an already-built index into the server catalog
//! WITHOUT starting a build. The dataset catalog is server state, so this verb
//! exists only in proxy mode.

use anyhow::Context;

use crate::args::AttachArgs;
use crate::commands::print_envelope;
use crate::context::CliContext;
use crate::contract::{AttachData, EnvelopeKind};

/// Direct mode cannot serve this verb: there is no local registry to attach to.
#[derive(Debug, thiserror::Error)]
#[error("attach registers into the server catalog; pass --server or set PARETO_SERVER_URL")]
pub(crate) struct AttachRequiresServer;

pub(crate) async fn run(args: AttachArgs, context: &CliContext) -> anyhow::Result<()> {
    let Some(client) = context.server_client()? else {
        return Err(AttachRequiresServer.into());
    };
    let dataset_path = args
        .dataset_path
        .to_str()
        .context("dataset path must be valid UTF-8 to send to the server")?;
    let outcome = client
        .attach(pareto_api_types::AttachDatasetRequest {
            path: dataset_path.to_owned(),
        })
        .await?;

    eprintln!(
        "attached dataset {} ({})",
        outcome.dataset_id, outcome.status
    );
    if args.json {
        print_envelope(
            EnvelopeKind::DatasetAttached,
            &AttachData {
                dataset_id: outcome.dataset_id,
                status: outcome.status,
            },
        )?;
    }
    Ok(())
}

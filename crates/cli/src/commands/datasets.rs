//! `pareto datasets`: list the datasets registered on the server. The dataset
//! registry is server state, so this verb exists only in proxy mode.

use crate::args::DatasetsArgs;
use crate::commands::print_envelope;
use crate::context::CliContext;
use crate::contract::{DatasetsData, EnvelopeKind};
use crate::human::format_datasets_table;

/// Direct mode cannot serve this verb: there is no local registry.
#[derive(Debug, thiserror::Error)]
#[error("dataset registry lives in the server; pass --server or set PARETO_SERVER_URL")]
pub(crate) struct DatasetRegistryRequiresServer;

pub(crate) async fn run(args: DatasetsArgs, context: &CliContext) -> anyhow::Result<()> {
    let Some(client) = context.server_client()? else {
        return Err(DatasetRegistryRequiresServer.into());
    };
    let datasets = client.list_datasets().await?;

    if args.json {
        print_envelope(EnvelopeKind::Datasets, &DatasetsData { datasets })?;
    } else {
        print!("{}", format_datasets_table(&datasets));
    }
    Ok(())
}

//! The `pareto` binary: semantic search, annotations, and analytics over
//! robot-episode datasets.
//!
//! Subcommands: `index`, `backfill`, `search`, `export`, `serve`, `openapi`,
//! `capabilities`, `datasets`, `annotate`/`annotations`/`annotation-rm`, and
//! the analytics verbs `similar`, `dupes`, `coverage`, and `triage`.
//!
//! # Modes
//!
//! Without `--server` (or `PARETO_SERVER_URL`), verbs run directly against
//! datasets and index directories on disk. With a server configured, the same
//! verbs proxy through the pareto HTTP API and dataset arguments are server
//! dataset ids. Both modes emit identical `--json` envelopes
//! (`{"schema_version": 2, "kind": ..., "data": ...}`) — exactly one JSON
//! object on stdout; progress and logs go to stderr.
//!
//! Exit codes: `0` on success, `1` on any command error (the full context
//! chain is printed to stderr), `2` for command-line usage errors (clap's
//! convention).

mod args;
mod commands;
mod context;
mod contract;
mod episodes_spec;
mod human;
mod server_client;
mod table;

use std::process::ExitCode;

use clap::Parser;

use crate::args::{ParetoCli, ParetoCommand};
use crate::context::{
    CliContext, ORGANIZATION_ID_ENV_VAR, SERVER_URL_ENV_VAR, resolve_admin_token,
    resolve_organization_id, resolve_server_url, validate_organization_server_mode,
};

#[tokio::main]
async fn main() -> ExitCode {
    let cli = ParetoCli::parse();
    init_tracing(cli.verbose);
    let server_url = resolve_server_url(
        cli.server.as_deref(),
        std::env::var(SERVER_URL_ENV_VAR).ok().as_deref(),
    );
    let organization_id = match resolve_organization_id(
        cli.organization.as_deref(),
        std::env::var(ORGANIZATION_ID_ENV_VAR).ok().as_deref(),
    ) {
        Ok(organization_id) => organization_id,
        Err(parse_error) => {
            eprintln!("error: invalid organization selector: {parse_error}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(mode_error) =
        validate_organization_server_mode(organization_id.as_ref(), server_url.as_deref())
    {
        eprintln!("error: {mode_error}");
        return ExitCode::FAILURE;
    }
    let context = CliContext {
        server_url,
        admin_token: resolve_admin_token(
            std::env::var(pareto_server::ADMIN_TOKEN_ENV_VAR)
                .ok()
                .as_deref(),
        ),
        organization_id,
        verbose: cli.verbose,
    };
    let run_outcome = match cli.command {
        ParetoCommand::Acquire(acquire_args) => {
            commands::acquire::run(acquire_args, &context).await
        }
        ParetoCommand::Convert(convert_args) => {
            commands::convert::run(convert_args, &context).await
        }
        ParetoCommand::Index(index_args) => {
            Box::pin(commands::index::run(index_args, &context)).await
        }
        ParetoCommand::Finalize(finalize_args) => {
            commands::finalize::run(finalize_args, &context).await
        }
        ParetoCommand::Gc(gc_args) => commands::gc::run(gc_args, &context).await,
        ParetoCommand::Backfill(backfill_args) => {
            commands::backfill::run(backfill_args, &context).await
        }
        ParetoCommand::Search(search_args) => commands::search::run(search_args, &context).await,
        ParetoCommand::Export(export_args) => commands::export::run(export_args, &context).await,
        ParetoCommand::Rerun(rerun_args) => commands::rerun::run(rerun_args, &context).await,
        ParetoCommand::Serve(serve_args) => commands::serve::run(serve_args).await,
        ParetoCommand::Worker(worker_args) => commands::worker::run(worker_args).await,
        ParetoCommand::Fleet(fleet_args) => commands::fleet::run(fleet_args).await,
        ParetoCommand::Openapi => commands::openapi::run(),
        ParetoCommand::Capabilities(capabilities_args) => {
            commands::capabilities::run(capabilities_args, &context).await
        }
        ParetoCommand::Datasets(datasets_args) => {
            commands::datasets::run(datasets_args, &context).await
        }
        ParetoCommand::Attach(attach_args) => commands::attach::run(attach_args, &context).await,
        ParetoCommand::Reindex(reindex_args) => {
            commands::reindex::run(reindex_args, &context).await
        }
        ParetoCommand::Annotate(annotate_args) => {
            commands::annotations::run_add(annotate_args, &context).await
        }
        ParetoCommand::Annotations(annotations_args) => {
            commands::annotations::run_list(annotations_args, &context).await
        }
        ParetoCommand::AnnotationRm(annotation_rm_args) => {
            commands::annotations::run_remove(annotation_rm_args, &context).await
        }
        ParetoCommand::Similar(similar_args) => {
            commands::similar::run(similar_args, &context).await
        }
        ParetoCommand::Dupes(dupes_args) => commands::dupes::run(dupes_args, &context).await,
        ParetoCommand::Coverage(coverage_args) => {
            commands::coverage::run(coverage_args, &context).await
        }
        ParetoCommand::Consistency(consistency_args) => {
            commands::consistency::run(consistency_args, &context).await
        }
        ParetoCommand::Triage(triage_args) => commands::triage::run(triage_args, &context).await,
    };
    match run_outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(command_error) => {
            eprintln!("error: {command_error:#}");
            ExitCode::FAILURE
        }
    }
}

/// Initializes the tracing subscriber writing to stderr. `--verbose` forces
/// the `debug` level; otherwise `RUST_LOG` applies, defaulting to `warn`.
fn init_tracing(verbose: bool) {
    let env_filter = if verbose {
        tracing_subscriber::EnvFilter::new("debug")
    } else {
        tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"))
    };
    tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_writer(std::io::stderr)
        .init();
}

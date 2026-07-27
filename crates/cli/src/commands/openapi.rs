//! `pareto openapi`: print the HTTP API contract to stdout.

pub(crate) fn run() -> anyhow::Result<()> {
    println!("{}", pareto_server::openapi_json());
    Ok(())
}

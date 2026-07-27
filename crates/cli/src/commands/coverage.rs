//! `pareto coverage`: how well text probes are covered by a dataset.

use std::path::Path;

use anyhow::Context;
use pareto_analytics::{CoverageProbes, CoverageRelativeThreshold, probe_coverage};

use crate::args::CoverageArgs;
use crate::commands::{announce_embedding_provider, open_index, print_envelope};
use crate::context::CliContext;
use crate::contract::{EnvelopeKind, ProbeCoverageData, ProbeCoverageEntryData};
use crate::human::format_coverage_table;

pub(crate) async fn run(args: CoverageArgs, context: &CliContext) -> anyhow::Result<()> {
    let probes = resolve_probes(&args).await?;

    let probe_reports = if let Some(client) = context.server_client()? {
        client
            .probe_coverage(&args.dataset, &probes, args.relative_threshold)
            .await?
    } else {
        let provider = pareto_embed::provider_from_env()
            .await
            .context("selecting embedding provider")?;
        announce_embedding_provider(provider.as_ref());
        let index = open_index(Path::new(&args.dataset), args.index_dir.as_deref()).await?;
        // The CLI flag is f64 so the JSON payload echoes it exactly; the
        // analytics boundary works in f32 (vector-space precision).
        #[allow(clippy::cast_possible_truncation)]
        let relative_threshold = args.relative_threshold as f32;
        let relative_threshold = CoverageRelativeThreshold::try_from(relative_threshold)
            .map_err(anyhow::Error::from)
            .context("validating coverage threshold")?;
        probe_coverage(&index, provider.as_ref(), &probes, relative_threshold)
            .await?
            .into_iter()
            .map(ProbeCoverageEntryData::from)
            .collect()
    };

    let data = ProbeCoverageData {
        dataset: args.dataset.clone(),
        relative_threshold: args.relative_threshold,
        probes: probe_reports,
    };
    if args.json {
        print_envelope(EnvelopeKind::ProbeCoverage, &data)?;
    } else {
        print!("{}", format_coverage_table(&data));
    }
    Ok(())
}

/// The probe list from whichever source clap admitted (the arg group
/// guarantees exactly one).
async fn resolve_probes(args: &CoverageArgs) -> anyhow::Result<CoverageProbes> {
    if let Some(probes_csv) = args.probes.as_deref() {
        let probes = parse_probes_csv(probes_csv);
        return CoverageProbes::try_from(probes)
            .map_err(anyhow::Error::from)
            .with_context(|| format!("validating --probes {probes_csv:?}"));
    }
    let probes_file = args
        .probes_file
        .clone()
        .expect("clap's probe_source group guarantees --probes or --probes-file");
    let display_path = probes_file.display().to_string();
    let file_text = tokio::fs::read_to_string(&probes_file)
        .await
        .with_context(|| format!("reading probes file {display_path}"))?;
    let probes = parse_probes_file_text(&file_text);
    CoverageProbes::try_from(probes)
        .map_err(anyhow::Error::from)
        .with_context(|| format!("validating probes file {display_path}"))
}

/// `--probes "a,b,c"`: comma-separated, trimmed, empty items dropped.
/// Probe texts that themselves contain commas must come via `--probes-file`.
fn parse_probes_csv(probes_csv: &str) -> Vec<String> {
    probes_csv
        .split(',')
        .map(str::trim)
        .filter(|probe| !probe.is_empty())
        .map(str::to_owned)
        .collect()
}

/// `--probes-file`: one probe per line, trimmed, blank lines dropped.
fn parse_probes_file_text(file_text: &str) -> Vec<String> {
    file_text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_probes_are_trimmed_and_empty_items_dropped() {
        assert_eq!(
            parse_probes_csv(" a red block , gripper open ,,"),
            vec!["a red block".to_owned(), "gripper open".to_owned()]
        );
        assert!(parse_probes_csv(" , ").is_empty());
    }

    #[test]
    fn probes_file_reads_one_probe_per_line_skipping_blanks() {
        let file_text = "a red block\n\n  a hand entering the frame  \n\t\nlast probe";
        assert_eq!(
            parse_probes_file_text(file_text),
            vec![
                "a red block".to_owned(),
                "a hand entering the frame".to_owned(),
                "last probe".to_owned(),
            ]
        );
    }

    #[test]
    fn probes_file_preserves_commas_inside_a_probe() {
        assert_eq!(
            parse_probes_file_text("pick, then place\n"),
            vec!["pick, then place".to_owned()]
        );
    }
}

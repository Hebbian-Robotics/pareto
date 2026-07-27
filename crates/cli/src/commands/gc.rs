//! `pareto gc`: operator-run garbage collection of dead build directories
//! under a dataset's index root.
//!
//! Dry-run by default: the command prints one decision per `builds/` child
//! (keep, with the reason, or delete) and touches nothing until `--apply`.
//! The keep rules live in `pareto_index::plan_index_gc`; this file only
//! renders them.

use std::time::{Duration, SystemTime};

use anyhow::Context;

use pareto_index::{GcDirectory, run_index_gc};

use crate::args::GcArgs;
use crate::commands::{open_index_storage, resolve_index_dir};
use crate::context::CliContext;

pub(crate) async fn run(args: GcArgs, _context: &CliContext) -> anyhow::Result<()> {
    let index_location = resolve_index_dir(&args.dataset_path, args.index_dir.as_deref());
    let index_root = open_index_storage(&index_location)?;
    let min_age = Duration::from_secs(u64::from(args.min_age_days) * 24 * 60 * 60);

    eprintln!(
        "{} {} (age floor: {} day{})",
        if args.apply {
            "garbage-collecting"
        } else {
            "planning gc for"
        },
        index_root.describe(),
        args.min_age_days,
        if args.min_age_days == 1 { "" } else { "s" },
    );
    let outcome = run_index_gc(&index_root, min_age, args.apply)
        .await
        .context("garbage-collecting the index root")?;

    if args.json {
        let envelope = serde_json::json!({
            "active_build_dir": outcome.active_build_dir,
            "min_age_days": args.min_age_days,
            "applied": outcome.applied,
            "directories": outcome
                .directories
                .iter()
                .map(|directory| {
                    serde_json::json!({
                        "dir_name": directory.dir_name,
                        "decision": if directory.decision.is_delete() { "delete" } else { "keep" },
                        "reason": directory.decision.describe(),
                        "age": directory.newest_write.map(describe_age),
                        "sealed": directory.sealed,
                        "deleted_objects": directory.deleted_objects,
                    })
                })
                .collect::<Vec<_>>(),
        });
        println!("{}", serde_json::to_string_pretty(&envelope)?);
        return Ok(());
    }

    print_human_outcome(&outcome);
    Ok(())
}

fn print_human_outcome(outcome: &pareto_index::IndexGcOutcome) {
    if outcome.active_build_dir.is_none() {
        eprintln!("WARNING: no active build pointer — only the age floor protects in-flight work");
    }
    for directory in &outcome.directories {
        println!("{}", describe_directory(directory));
    }

    let condemned_unsealed = outcome
        .directories
        .iter()
        .filter(|directory| directory.decision.is_delete() && !directory.sealed)
        .count();
    if condemned_unsealed > 0 && !outcome.applied {
        eprintln!(
            "WARNING: {condemned_unsealed} condemned director{} unsealed (no manifest.json). \
             An unsealed directory may be a RESUMED in-flight build the age probe cannot see \
             (a resume refreshes nothing probe-visible). Confirm no resubmitted ingest or \
             conversion job for this dataset is running before --apply.",
            if condemned_unsealed == 1 {
                "y is"
            } else {
                "ies are"
            },
        );
    }

    let condemned = outcome
        .directories
        .iter()
        .filter(|directory| directory.decision.is_delete())
        .count();
    if outcome.applied {
        let deleted_objects: u64 = outcome
            .directories
            .iter()
            .filter_map(|directory| directory.deleted_objects)
            .sum();
        println!(
            "Deleted {condemned} build director{} ({deleted_objects} objects).",
            if condemned == 1 { "y" } else { "ies" },
        );
    } else {
        println!(
            "Dry run: nothing deleted. Re-run with --apply to delete {condemned} build \
             director{}.",
            if condemned == 1 { "y" } else { "ies" },
        );
    }
}

fn describe_directory(directory: &GcDirectory) -> String {
    let age = directory
        .newest_write
        .map_or_else(String::new, |newest_write| {
            format!(", newest write {} ago", describe_age(newest_write))
        });
    let deleted = directory
        .deleted_objects
        .map_or_else(String::new, |deleted_objects| {
            format!(" — deleted {deleted_objects} objects")
        });
    format!(
        "{}  builds/{}  ({}{age}){deleted}",
        if directory.decision.is_delete() {
            if directory.deleted_objects.is_some() {
                "DELETED"
            } else {
                "DELETE "
            }
        } else {
            "KEEP   "
        },
        directory.dir_name,
        directory.decision.describe(),
    )
}

fn describe_age(timestamp: SystemTime) -> String {
    let age = SystemTime::now()
        .duration_since(timestamp)
        .unwrap_or(Duration::ZERO);
    let days = age.as_secs() / 86_400;
    let hours = (age.as_secs() % 86_400) / 3_600;
    if days > 0 {
        format!("{days}d {hours}h")
    } else {
        let minutes = (age.as_secs() % 3_600) / 60;
        format!("{hours}h {minutes}m")
    }
}

//! `pareto backfill`: materialize one derived artifact through the shared
//! backfill executor, either synchronously in direct mode or as a durable
//! server job in proxy mode.

use anyhow::Context;
use futures::future::try_join_all;
use pareto_api_types::{BackfillRequest, CreateBackfillRequest, EpisodeIndexRange};
use pareto_index::{
    BackfillSpec, CANONICAL_ELABORATIONS, ElaborationConcurrency, ElaborationKind,
    PreviewBackfillSettings, RRD_EXPORT_CMD_ENV_VAR, backfill_request_for_elaboration,
    backfill_spec_from_request, dataset_wide_backfill_spec,
};
use pareto_lerobot::Dataset;

use crate::args::{BackfillAllArgs, BackfillArgs, BackfillOperationArgs, BackfillTargetArgs};
use crate::commands::{open_dataset, open_index_storage, print_envelope, resolve_index_dir};
use crate::context::CliContext;
use crate::contract::{BackfillBatchData, BackfillBatchElaboration, BackfillData, EnvelopeKind};

struct SelectedBackfill {
    target: BackfillTargetArgs,
    request: BackfillRequest,
    specification: BackfillSpec,
}

pub(crate) async fn run(args: BackfillArgs, context: &CliContext) -> anyhow::Result<()> {
    if let BackfillOperationArgs::All(all_args) = args.operation {
        return run_all(all_args, context).await;
    }
    let selected_backfill = select_backfill(args.operation)?;
    let dataset = selected_backfill
        .target
        .dataset_path
        .to_str()
        .context("the dataset argument must be valid UTF-8")?
        .to_owned();
    let json = selected_backfill.target.json;

    let data = if let Some(client) = context.server_client()? {
        anyhow::ensure!(
            selected_backfill.target.index_dir.is_none(),
            "--index-dir is available only in direct mode; the server owns the registered \
             dataset's index root"
        );
        let proxy_outcome = client
            .backfill(CreateBackfillRequest {
                dataset: dataset.clone(),
                operation: selected_backfill.request,
                run_label: selected_backfill.target.run_label,
            })
            .await?;
        BackfillData {
            dataset,
            job_id: Some(proxy_outcome.job_id),
            result: proxy_outcome.result,
        }
    } else {
        anyhow::ensure!(
            selected_backfill.target.run_label.is_none(),
            "--run-label only affects durable job identity and requires --server; direct \
             execution has no job to relabel"
        );
        let index_location = resolve_index_dir(
            &selected_backfill.target.dataset_path,
            selected_backfill.target.index_dir.as_deref(),
        );
        let index_root_storage = open_index_storage(&index_location)?;
        let active_build_snapshot = pareto_index::read_active_snapshot(&index_root_storage)
            .await
            .with_context(|| {
                format!(
                    "reading the active index build at {}",
                    index_location.display()
                )
            })?;
        let opened_dataset = if selected_backfill.specification.requires_dataset() {
            Some(open_dataset(selected_backfill.target.dataset_path).await?)
        } else {
            None
        };
        let result = pareto_index::execute_backfill(
            &index_root_storage,
            &active_build_snapshot,
            opened_dataset.as_ref(),
            &selected_backfill.specification,
        )
        .await
        .context("executing the backfill")?;
        let active_build_after_execution = pareto_index::read_active_snapshot(&index_root_storage)
            .await
            .context("verifying the backfill's active index target")?;
        anyhow::ensure!(
            active_build_snapshot.represents_same_active_build(&active_build_after_execution),
            "the active index build changed while the backfill was running; the completed work \
             targeted the prior build, so run the command again"
        );
        BackfillData {
            dataset,
            job_id: None,
            result,
        }
    };

    eprintln!(
        "backfill completed for {}: {}",
        data.dataset,
        describe_backfill_outcome(&data.result)
    );
    if json {
        print_envelope(EnvelopeKind::Backfill, &data)?;
    }
    Ok(())
}

fn select_backfill(operation: BackfillOperationArgs) -> anyhow::Result<SelectedBackfill> {
    let selected_backfill = match operation {
        // `run` intercepts the batch operation before this single-artifact
        // selector is reached.
        BackfillOperationArgs::All(_) => {
            unreachable!("the `all` operation is handled by run before select_backfill")
        }
        BackfillOperationArgs::Previews(preview_args) => selected_backfill(
            preview_args.target,
            BackfillRequest::Previews {
                preview_heights: Some(preview_args.preview_heights),
                preview_crf: Some(preview_args.preview_crf),
                episode_index: preview_args.episode_index,
                episode_range: preview_args.episode_range.map(
                    |(start_episode_index, end_episode_index)| EpisodeIndexRange {
                        start_episode_index,
                        end_episode_index,
                    },
                ),
            },
        )?,
        BackfillOperationArgs::Rrd(target) => selected_backfill(target, BackfillRequest::Rrd)?,
        BackfillOperationArgs::EpisodeOrdering(target) => {
            selected_backfill(target, BackfillRequest::EpisodeOrdering)?
        }
    };
    Ok(selected_backfill)
}

fn selected_backfill(
    target: BackfillTargetArgs,
    request: BackfillRequest,
) -> anyhow::Result<SelectedBackfill> {
    let specification =
        backfill_spec_from_request(request.clone(), std::env::var(RRD_EXPORT_CMD_ENV_VAR).ok())
            .context("validating backfill settings")?;
    Ok(SelectedBackfill {
        target,
        request,
        specification,
    })
}

/// Runs the whole canonical elaboration set in one command, consuming the same
/// registry the durable worker uses. Direct mode executes each elaboration
/// inline (staged by priority, parallelizing the parallel-safe stages); proxy
/// mode submits each elaboration to the server's durable backfill endpoint in
/// priority order. Every elaboration is idempotent, so ones already satisfied
/// complete as no-ops — nothing is silently skipped.
async fn run_all(args: BackfillAllArgs, context: &CliContext) -> anyhow::Result<()> {
    let preview_settings = PreviewBackfillSettings::new(args.preview_heights, args.preview_crf)
        .context("validating preview backfill settings")?;
    let dataset = args
        .target
        .dataset_path
        .to_str()
        .context("the dataset argument must be valid UTF-8")?
        .to_owned();
    let json = args.target.json;

    let elaborations = if let Some(client) = context.server_client()? {
        anyhow::ensure!(
            args.target.index_dir.is_none(),
            "--index-dir is available only in direct mode; the server owns the registered \
             dataset's index root"
        );
        run_all_via_server(
            &client,
            &dataset,
            &preview_settings,
            args.target.run_label.as_deref(),
        )
        .await?
    } else {
        anyhow::ensure!(
            args.target.run_label.is_none(),
            "--run-label only affects durable job identity and requires --server; direct \
             execution has no job to relabel"
        );
        run_all_directly(&args.target, &preview_settings).await?
    };

    eprintln!("backfill all completed for {dataset}:");
    for elaboration in &elaborations {
        eprintln!(
            "  {}: {}",
            elaboration.elaboration,
            describe_backfill_outcome(&elaboration.result)
        );
    }
    if json {
        print_envelope(
            EnvelopeKind::BackfillBatch,
            &BackfillBatchData {
                dataset,
                elaborations,
            },
        )?;
    }
    Ok(())
}

/// Proxy path: submit each canonical elaboration to the durable endpoint in
/// priority order and collect its terminal outcome.
async fn run_all_via_server(
    client: &crate::server_client::ServerClient,
    dataset: &str,
    preview_settings: &PreviewBackfillSettings,
    run_label: Option<&str>,
) -> anyhow::Result<Vec<BackfillBatchElaboration>> {
    let mut elaborations = Vec::with_capacity(CANONICAL_ELABORATIONS.len());
    for elaboration in CANONICAL_ELABORATIONS {
        let request = backfill_request_for_elaboration(elaboration.kind, preview_settings);
        let outcome = client
            .backfill(CreateBackfillRequest {
                dataset: dataset.to_owned(),
                operation: request,
                run_label: run_label.map(str::to_owned),
            })
            .await
            .with_context(|| format!("submitting the {} elaboration", elaboration.kind.as_str()))?;
        elaborations.push(BackfillBatchElaboration {
            elaboration: elaboration.kind.as_str().to_owned(),
            job_id: Some(outcome.job_id),
            result: outcome.result,
        });
    }
    Ok(elaborations)
}

/// Direct path: execute the canonical set inline against the active build,
/// walking the registry in priority order and running each maximal run of
/// parallel-safe elaborations concurrently while serialized elaborations
/// according to the canonical registry's target-concurrency classification.
async fn run_all_directly(
    target: &BackfillTargetArgs,
    preview_settings: &PreviewBackfillSettings,
) -> anyhow::Result<Vec<BackfillBatchElaboration>> {
    let index_location = resolve_index_dir(&target.dataset_path, target.index_dir.as_deref());
    let index_root_storage = open_index_storage(&index_location)?;
    let active_build_snapshot = pareto_index::read_active_snapshot(&index_root_storage)
        .await
        .with_context(|| {
            format!(
                "reading the active index build at {}",
                index_location.display()
            )
        })?;

    let rrd_command_override = std::env::var(RRD_EXPORT_CMD_ENV_VAR).ok();
    let planned: Vec<(ElaborationKind, ElaborationConcurrency, BackfillSpec)> =
        CANONICAL_ELABORATIONS
            .iter()
            .map(|elaboration| {
                (
                    elaboration.kind,
                    elaboration.concurrency,
                    dataset_wide_backfill_spec(
                        elaboration.kind,
                        preview_settings,
                        rrd_command_override.clone(),
                    ),
                )
            })
            .collect();

    // Open the raw dataset once if any elaboration needs it.
    let opened_dataset = if planned.iter().any(|(_, _, spec)| spec.requires_dataset()) {
        Some(open_dataset(target.dataset_path.clone()).await?)
    } else {
        None
    };

    let mut results: Vec<BackfillBatchElaboration> = Vec::with_capacity(planned.len());
    let mut cursor = 0;
    while cursor < planned.len() {
        if planned[cursor].1 == ElaborationConcurrency::Serialized {
            let (kind, _, spec) = &planned[cursor];
            let outcome = execute_one_elaboration(
                &index_root_storage,
                &active_build_snapshot,
                opened_dataset.as_ref(),
                *kind,
                spec,
            )
            .await?;
            results.push(outcome);
            cursor += 1;
            continue;
        }
        // Gather the maximal run of adjacent parallel-safe elaborations and run
        // them concurrently; their write targets are disjoint.
        let stage_start = cursor;
        while cursor < planned.len() && planned[cursor].1 == ElaborationConcurrency::Parallel {
            cursor += 1;
        }
        let stage = &planned[stage_start..cursor];
        let stage_outcomes = try_join_all(stage.iter().map(|(kind, _, spec)| {
            execute_one_elaboration(
                &index_root_storage,
                &active_build_snapshot,
                opened_dataset.as_ref(),
                *kind,
                spec,
            )
        }))
        .await?;
        results.extend(stage_outcomes);
    }

    // The active build must not have rotated under the batch; otherwise the
    // completed work targeted the prior build.
    let active_build_after_execution = pareto_index::read_active_snapshot(&index_root_storage)
        .await
        .context("verifying the backfill's active index target")?;
    anyhow::ensure!(
        active_build_snapshot.represents_same_active_build(&active_build_after_execution),
        "the active index build changed while the backfill was running; the completed work \
         targeted the prior build, so run the command again"
    );

    Ok(results)
}

/// Executes one elaboration against the pinned active build and wraps its typed
/// outcome for the batch report.
async fn execute_one_elaboration(
    index_root_storage: &pareto_storage::Storage,
    active_build_snapshot: &pareto_index::ActiveBuildSnapshot,
    dataset: Option<&Dataset>,
    kind: ElaborationKind,
    spec: &BackfillSpec,
) -> anyhow::Result<BackfillBatchElaboration> {
    let result =
        pareto_index::execute_backfill(index_root_storage, active_build_snapshot, dataset, spec)
            .await
            .with_context(|| format!("executing the {} elaboration", kind.as_str()))?;
    Ok(BackfillBatchElaboration {
        elaboration: kind.as_str().to_owned(),
        job_id: None,
        result,
    })
}

fn describe_backfill_outcome(outcome: &pareto_index::BackfillOutcome) -> String {
    match outcome {
        pareto_index::BackfillOutcome::Previews(preview_outcome) => format!(
            "recorded {} renditions across {} of {} episodes ({} new objects)",
            preview_outcome.renditions_recorded,
            preview_outcome.episodes_updated,
            preview_outcome.episodes,
            preview_outcome.renditions_created
        ),
        pareto_index::BackfillOutcome::Rrd(rrd_outcome) => format!(
            "wrote {} of {} Rerun recordings",
            rrd_outcome.recordings_written, rrd_outcome.episodes
        ),
        pareto_index::BackfillOutcome::EpisodeOrdering(ordering_outcome) => format!(
            "recomputed the episode ordering over {} episodes",
            ordering_outcome.episodes_ranked
        ),
    }
}

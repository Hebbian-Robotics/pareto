//! `pareto worker`: consume queued ingest, export, and backfill jobs forever.

use anyhow::Context;
use pareto_jobs::WorkerClass;
use pareto_server::{WorkerConfig, WorkerExecutionConfig, WorkerLifecycleBounds};

use crate::args::{WorkerArgs, WorkerClassArg};
use crate::commands::{announce_embedding_provider, required_control_plane_database_url};

pub(crate) async fn run(args: WorkerArgs) -> anyhow::Result<()> {
    preflight_required_environment(worker_class_for_argument(args.class))?;
    let execution = resolve_worker_execution(&args)?;
    let database_url = required_control_plane_database_url(args.database_url.clone())?;
    let provider = if args.class == WorkerClassArg::GpuEmbedding {
        let provider = pareto_embed::provider_from_env()
            .await
            .context("selecting embedding provider")?;
        announce_embedding_provider(provider.as_ref());
        provider
    } else {
        std::sync::Arc::new(pareto_embed::MockEmbedder::new())
    };

    let worker_name = args.worker_name.unwrap_or_else(default_worker_name);
    eprintln!(
        "worker {worker_name} consuming jobs (data root {})",
        args.data_dir
    );

    pareto_server::run_worker(WorkerConfig {
        data_root: args.data_dir,
        provider,
        database_url,
        worker_name,
        execution,
        activity_slots: args.activity_slots,
        lifecycle_bounds: WorkerLifecycleBounds {
            max_jobs: args.max_jobs,
            idle_timeout: args.idle_timeout,
        },
        metrics_bind_address: args.metrics_addr,
    })
    .await
    .context("worker failed")?;
    Ok(())
}

/// Environment variables a worker class MUST have set (non-blank) before it
/// may poll its queue. Names come from the executor crates' exported
/// constants so they cannot drift; the SETS are asserted literally by a guard
/// test below. Each entry preempts a specific runtime failure that would
/// otherwise surface mid-job:
///
/// - `PARETO_SIGLIP_URL` unset silently selects the mock embedding provider,
///   which would publish garbage embeddings (`pareto_embed`'s provider
///   default).
/// - `PARETO_GPU_DECODE_URL` unset fails every index build terminally at step
///   time — the GPU decode sidecar is mandatory, there is no CPU fallback.
/// - `PARETO_CLUSTER_URL` unset fails episode ordering terminally: finalize
///   after hours of embed (gpu-embedding) and ordering backfills, which route
///   to the cpu queue.
///
/// The gpu-media sidecar endpoint is the `--gpu-endpoint` argument (the fleet
/// co-schedules the sidecar on localhost), so that class requires no env vars.
pub(crate) const fn required_environment_variable_names(
    worker_class: WorkerClass,
) -> &'static [&'static str] {
    match worker_class {
        WorkerClass::GpuEmbedding => &[
            pareto_embed::SIGLIP_URL_ENV_VAR,
            pareto_index::GPU_DECODE_URL_ENV_VAR,
            pareto_index::PARETO_CLUSTER_URL_ENV_VAR,
        ],
        WorkerClass::GpuMedia => &[],
        WorkerClass::Cpu => &[pareto_index::PARETO_CLUSTER_URL_ENV_VAR],
    }
}

/// Names from `required` the environment leaves unset or blank-after-trim
/// (matching the executors' own read semantics), in table order so the
/// refusal message is deterministic.
pub(crate) fn missing_environment_variable_names(
    required: &'static [&'static str],
    environment_value: impl Fn(&str) -> Option<String>,
) -> Vec<&'static str> {
    required
        .iter()
        .copied()
        .filter(|name| environment_value(name).is_none_or(|value| value.trim().is_empty()))
        .collect()
}

/// Refuses to poll a queue whose jobs are guaranteed to fail on this
/// process's configuration: a misconfigured worker crashing at startup is
/// recoverable, the same worker failing a job terminally hours in is not.
fn preflight_required_environment(worker_class: WorkerClass) -> anyhow::Result<()> {
    let missing_names = missing_environment_variable_names(
        required_environment_variable_names(worker_class),
        |name| std::env::var(name).ok(),
    );
    anyhow::ensure!(
        missing_names.is_empty(),
        "refusing to start a {} worker: required configuration missing: {} — set them and restart",
        worker_class.as_str(),
        missing_names.join(", ")
    );
    if worker_class == WorkerClass::GpuEmbedding {
        // Run the SAME parser the ingest steps use so a malformed (not just
        // missing) sidecar value is also caught before any job is claimed.
        let gpu_decode_config = pareto_index::gpu_service_configs_from_env()
            .context("invalid GPU decode sidecar configuration")?;
        anyhow::ensure!(
            gpu_decode_config.is_some(),
            "refusing to start a {} worker: {} did not resolve to a GPU decode sidecar",
            worker_class.as_str(),
            pareto_index::GPU_DECODE_URL_ENV_VAR
        );
    }
    Ok(())
}

fn worker_class_for_argument(class_argument: WorkerClassArg) -> WorkerClass {
    match class_argument {
        WorkerClassArg::GpuEmbedding => WorkerClass::GpuEmbedding,
        WorkerClassArg::GpuMedia => WorkerClass::GpuMedia,
        WorkerClassArg::Cpu => WorkerClass::Cpu,
    }
}

fn resolve_worker_execution(args: &WorkerArgs) -> anyhow::Result<WorkerExecutionConfig> {
    match args.class {
        WorkerClassArg::GpuEmbedding => Ok(WorkerExecutionConfig::GpuEmbedding),
        WorkerClassArg::GpuMedia => {
            anyhow::ensure!(
                !args.gpu_endpoint.trim().is_empty(),
                "--gpu-endpoint must not be blank"
            );
            anyhow::ensure!(
                args.max_materialization_files > 0,
                "--max-materialization-files must be positive"
            );
            anyhow::ensure!(
                args.max_publish_files > 0,
                "--max-publish-files must be positive"
            );
            Ok(WorkerExecutionConfig::GpuMedia {
                work_dir: args.conversion_work_dir.clone(),
                converter_command: args.converter_command.clone(),
                gpu_endpoint: args.gpu_endpoint.trim().to_owned(),
                gpu_scratch_dir: args.gpu_scratch_dir.clone(),
                max_materialization_files: args.max_materialization_files,
                max_publish_files: args.max_publish_files,
            })
        }
        WorkerClassArg::Cpu => {
            anyhow::ensure!(
                !args.hugging_face_command.trim().is_empty(),
                "--hugging-face-command must not be blank"
            );
            Ok(WorkerExecutionConfig::Cpu {
                scratch_dir: args.acquisition_scratch_dir.clone(),
                hugging_face_command: args.hugging_face_command.trim().to_owned(),
            })
        }
    }
}

/// Generates a replica-safe log identity. Container runtimes commonly run
/// every replica as PID 1, while `HOSTNAME` is the container/pod identity. The
/// startup timestamp also distinguishes a restarted process in the same pod
/// from the crashed worker it replaced.
fn default_worker_name() -> String {
    let process_id = std::process::id();
    let started_at_unix_nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let hostname = std::env::var("HOSTNAME")
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty());
    match hostname {
        Some(hostname) => {
            format!("pareto-worker-{hostname}-{process_id}-{started_at_unix_nanos}")
        }
        None => format!("pareto-worker-local-{process_id}-{started_at_unix_nanos}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pins the per-class sets to LITERAL names: renaming an executor
    /// constant's value or editing a set must trip this test, because fleet
    /// env files and the fleet submit-time check are keyed on these names.
    #[test]
    fn required_environment_variable_names_are_pinned_per_class() {
        assert_eq!(
            required_environment_variable_names(WorkerClass::GpuEmbedding),
            [
                "PARETO_SIGLIP_URL",
                "PARETO_GPU_DECODE_URL",
                "PARETO_CLUSTER_URL"
            ]
        );
        assert_eq!(
            required_environment_variable_names(WorkerClass::GpuMedia),
            [] as [&str; 0]
        );
        assert_eq!(
            required_environment_variable_names(WorkerClass::Cpu),
            ["PARETO_CLUSTER_URL"]
        );
    }

    #[test]
    fn unset_and_blank_variables_are_missing_in_table_order() {
        let environment_value = |name: &str| match name {
            "PARETO_SIGLIP_URL" => Some("   ".to_owned()),
            "PARETO_CLUSTER_URL" => Some("http://127.0.0.1:8010".to_owned()),
            _ => None,
        };
        assert_eq!(
            missing_environment_variable_names(
                required_environment_variable_names(WorkerClass::GpuEmbedding),
                environment_value,
            ),
            ["PARETO_SIGLIP_URL", "PARETO_GPU_DECODE_URL"]
        );
        assert!(
            missing_environment_variable_names(
                required_environment_variable_names(WorkerClass::Cpu),
                environment_value,
            )
            .is_empty()
        );
        assert!(
            missing_environment_variable_names(
                required_environment_variable_names(WorkerClass::GpuMedia),
                |_| None,
            )
            .is_empty()
        );
    }
}

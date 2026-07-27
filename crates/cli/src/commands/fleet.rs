//! `pareto fleet`: observe and manually scale the elastic Batch worker
//! fleet. Temporal stays the durable control plane; this verb only adds
//! temporary Spot capacity (`scale`, `rotate`) and reads both sides' state
//! (`status`). `rotate` = `scale` + a bounded wait for RUNNING + a report of
//! older still-live fleets, codifying the image-tag cutover choreography; it
//! never cancels anything (prod terminations are operator-named actions).

use std::fmt::Write as _;
use std::time::{Duration, Instant, SystemTime};

use pareto_fleet::{
    BatchJobName, BatchWorkerJobStatus, ElasticWorkerClass, FleetScaleRequest, GoogleBatchClient,
    RotationWaitStep, batch_job_for_scale_request, gcp_access_token_source_from_env,
    rotation_wait_step, stale_fleet_jobs_for_rotation,
};
use pareto_jobs::WorkerClass;
use pareto_temporal::{QueueTaskKind, TaskQueueBacklog, describe_task_queue_backlog};

use crate::args::{
    ElasticWorkerClassArg, FleetArgs, FleetOperationArgs, FleetScaleArgs, FleetStatusArgs,
    GpuFamilyArg,
};
use crate::commands::print_envelope;
use crate::commands::worker::{missing_environment_variable_names, required_environment_variable_names};
use crate::contract::{
    EnvelopeKind, FleetBatchJobData, FleetClassStatusData, FleetRotateData, FleetScaleData,
    FleetStatusData,
};
use crate::table::{compact_table, compact_table_lines};

// COORDINATE: secret names are deployment facts shared with infra/ and the
// generated Batch payloads.
const DATABASE_URL_SECRET_NAME: &str = "pareto-database-url";
const TEMPORAL_API_KEY_SECRET_NAME: &str = "pareto-temporal-api-key";
const HUGGING_FACE_TOKEN_SECRET_NAME: &str = "pareto-huggingface-token";

/// `fleet rotate` waits at most this long for the new fleet's Batch job to
/// reach RUNNING (Spot VM provisioning normally takes ~10 minutes).
const ROTATION_RUNNING_WAIT_TIMEOUT: Duration = Duration::from_mins(20);
/// How often the rotation wait re-lists the class's Batch jobs.
const ROTATION_POLL_INTERVAL: Duration = Duration::from_secs(30);

pub(crate) async fn run(args: FleetArgs) -> anyhow::Result<()> {
    match args.operation {
        FleetOperationArgs::Status(status_args) => run_status(status_args).await,
        FleetOperationArgs::Scale(scale_args) => run_scale(*scale_args).await,
        FleetOperationArgs::Rotate(rotate_args) => run_rotate(*rotate_args).await,
    }
}

fn elastic_worker_class(class_argument: ElasticWorkerClassArg) -> ElasticWorkerClass {
    match class_argument {
        ElasticWorkerClassArg::GpuMedia => ElasticWorkerClass::GpuMedia,
        ElasticWorkerClassArg::Cpu => ElasticWorkerClass::Cpu,
    }
}

fn temporal_worker_class(elastic_class: ElasticWorkerClass) -> WorkerClass {
    match elastic_class {
        ElasticWorkerClass::GpuMedia => WorkerClass::GpuMedia,
        ElasticWorkerClass::Cpu => WorkerClass::Cpu,
    }
}

async fn run_status(args: FleetStatusArgs) -> anyhow::Result<()> {
    let temporal_client = pareto_temporal::connect_client().await?;
    let batch_client = GoogleBatchClient::new(
        args.project.clone(),
        gcp_access_token_source_from_env().await?,
    );
    let all_fleet_jobs = batch_client
        .list_worker_fleet_jobs(&args.region, None)
        .await?;

    let mut classes = Vec::new();
    for elastic_class in [ElasticWorkerClass::GpuMedia, ElasticWorkerClass::Cpu] {
        let worker_class = temporal_worker_class(elastic_class);
        let activity_backlog = describe_task_queue_backlog(
            &temporal_client,
            worker_class,
            QueueTaskKind::ActivityTasks,
        )
        .await?;
        let workflow_backlog = describe_task_queue_backlog(
            &temporal_client,
            worker_class,
            QueueTaskKind::WorkflowTasks,
        )
        .await?;
        let batch_jobs = all_fleet_jobs
            .iter()
            .filter(|job| job.worker_class == Some(elastic_class) && job.state.is_live())
            .map(batch_job_data)
            .collect();
        classes.push(class_status_data(
            elastic_class,
            &activity_backlog,
            &workflow_backlog,
            batch_jobs,
        ));
    }

    let status = FleetStatusData { classes };
    if args.json {
        print_envelope(EnvelopeKind::FleetStatus, &status)?;
    } else {
        print!("{}", format_fleet_status_table(&status));
    }
    Ok(())
}

fn class_status_data(
    elastic_class: ElasticWorkerClass,
    activity_backlog: &TaskQueueBacklog,
    workflow_backlog: &TaskQueueBacklog,
    batch_jobs: Vec<FleetBatchJobData>,
) -> FleetClassStatusData {
    FleetClassStatusData {
        class: elastic_class.as_worker_class_argument().to_owned(),
        activity_backlog: activity_backlog.approximate_backlog_count,
        activity_backlog_age_seconds: activity_backlog.approximate_backlog_age.as_secs(),
        tasks_add_rate: activity_backlog.tasks_add_rate,
        tasks_dispatch_rate: activity_backlog.tasks_dispatch_rate,
        live_pollers: activity_backlog.live_poller_count,
        pending_workflow_steps: workflow_backlog.approximate_backlog_count,
        batch_jobs,
    }
}

fn batch_job_data(job: &BatchWorkerJobStatus) -> FleetBatchJobData {
    FleetBatchJobData {
        job_id: job.job_id.clone(),
        state: job.state.to_string(),
        task_counts: job.task_counts_by_state.clone(),
        create_time: job.create_time.clone(),
    }
}

fn format_fleet_status_table(status: &FleetStatusData) -> String {
    let mut table = compact_table(
        &[
            "class", "backlog", "oldest", "add/s", "disp/s", "pollers", "wf-steps",
        ],
        &[1, 2, 3, 4, 5, 6],
    );
    for class_status in &status.classes {
        table.add_row(vec![
            class_status.class.clone(),
            class_status.activity_backlog.to_string(),
            format!("{}s", class_status.activity_backlog_age_seconds),
            format!("{:.2}", class_status.tasks_add_rate),
            format!("{:.2}", class_status.tasks_dispatch_rate),
            class_status.live_pollers.to_string(),
            class_status.pending_workflow_steps.to_string(),
        ]);
    }
    let mut rendered = String::new();
    // comfy-table cannot interleave non-table lines, so the per-class
    // Batch-job detail lines are spliced between the rendered row lines.
    let mut table_lines = compact_table_lines(&table).into_iter();
    let header_line = table_lines
        .next()
        .expect("a table with a header renders at least one line");
    let _ = writeln!(rendered, "{header_line}");
    for (row_line, class_status) in table_lines.zip(&status.classes) {
        let _ = writeln!(rendered, "{row_line}");
        if class_status.batch_jobs.is_empty() {
            let _ = writeln!(rendered, "    (no live Batch jobs)");
        }
        for batch_job in &class_status.batch_jobs {
            let task_counts = batch_job
                .task_counts
                .iter()
                .map(|(state, count)| format!("{state} {count}"))
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(
                rendered,
                "    {} [{}] {}",
                batch_job.job_id,
                batch_job.state,
                if task_counts.is_empty() {
                    "no task counts yet".to_owned()
                } else {
                    task_counts
                },
            );
        }
    }
    rendered
}

/// Builds the Batch submission from the argument surface `scale` and
/// `rotate` share; fails fast on combinations the payload cannot express.
fn fleet_scale_request_from_arguments(args: &FleetScaleArgs) -> anyhow::Result<FleetScaleRequest> {
    let elastic_class = elastic_worker_class(args.class);
    let gpu_decode_image = match (elastic_class, args.gpu_decode_image.clone()) {
        (ElasticWorkerClass::GpuMedia, None) => anyhow::bail!(
            "the gpu-media class runs a gpu-decode sidecar per VM; pass --gpu-decode-image or set GPU_DECODE_IMAGE"
        ),
        (_, gpu_decode_image) => gpu_decode_image,
    };
    let job_name = match &args.name {
        Some(name) => BatchJobName::parse(name)?,
        None => BatchJobName::generated_for_class(elastic_class, SystemTime::now()),
    };

    let worker_environment = fleet_worker_environment(args, elastic_class)?;

    let gpu_family = match args.gpu_family {
        GpuFamilyArg::L4 => pareto_fleet::GpuFamily::L4,
        GpuFamilyArg::G4 => pareto_fleet::GpuFamily::G4,
    };

    Ok(FleetScaleRequest {
        worker_class: elastic_class,
        task_count: args.count,
        job_name,
        // --standard-provisioning and --flex-start-provisioning are mutually
        // exclusive (clap `conflicts_with`); Spot is the default.
        provisioning_model: if args.standard_provisioning {
            pareto_fleet::ProvisioningModel::Standard
        } else if args.flex_start_provisioning {
            pareto_fleet::ProvisioningModel::FlexStart
        } else {
            pareto_fleet::ProvisioningModel::Spot
        },
        region: args.region.clone(),
        worker_image: args.image.clone(),
        gpu_decode_image,
        gpu_family,
        // G4 must boot the pre-baked GRID image; L4 uses Batch's default image.
        boot_image: match gpu_family {
            pareto_fleet::GpuFamily::G4 => Some(args.g4_boot_image.clone().unwrap_or_else(|| {
                format!(
                    "projects/{}/global/images/family/pareto-g4-media",
                    args.project
                )
            })),
            pareto_fleet::GpuFamily::L4 => None,
        },
        machine_type_override: args.machine_type.clone(),
        service_account_email: args.service_account.clone().unwrap_or_else(|| {
            format!(
                "pareto-batch-worker@{}.iam.gserviceaccount.com",
                args.project
            )
        }),
        data_root: args
            .data_dir
            .clone()
            .unwrap_or_else(|| format!("gs://pareto-store-{}/prod", args.project)),
        max_jobs: args.max_jobs,
        retention: if args.warm {
            pareto_fleet::FleetWorkerRetention::Warm
        } else {
            pareto_fleet::FleetWorkerRetention::IdleExit {
                idle_timeout: args.idle_timeout,
            }
        },
        plain_environment: worker_environment.plain,
        secret_environment: worker_environment.secret,
    })
}

async fn run_scale(args: FleetScaleArgs) -> anyhow::Result<()> {
    let elastic_class = elastic_worker_class(args.class);
    let scale_request = fleet_scale_request_from_arguments(&args)?;

    if args.output.dry_run {
        let rendered_job =
            serde_json::to_string_pretty(&batch_job_for_scale_request(&scale_request))?;
        println!("{rendered_job}");
        return Ok(());
    }

    let batch_client = GoogleBatchClient::new(
        args.project.clone(),
        gcp_access_token_source_from_env().await?,
    );
    let submitted = batch_client.submit_worker_fleet_job(&scale_request).await?;
    if args.output.json {
        print_envelope(
            EnvelopeKind::FleetScale,
            &FleetScaleData {
                job_id: submitted.job_id.clone(),
                class: elastic_class.as_worker_class_argument().to_owned(),
                task_count: args.count.get(),
                region: args.region.clone(),
                state: submitted.state.to_string(),
            },
        )?;
    } else {
        println!(
            "submitted Batch job {} ({} × {} worker task(s), {}); watch with `pareto fleet status` or\n  https://console.cloud.google.com/batch/jobsDetail/regions/{}/jobs/{}?project={}",
            submitted.job_id,
            args.count,
            elastic_class.as_worker_class_argument(),
            args.region,
            args.region,
            submitted.job_id,
            args.project,
        );
    }
    Ok(())
}

/// `fleet rotate`: submit a fresh fleet exactly like `scale`, wait (bounded)
/// until its Batch job is RUNNING, then report older live fleets of the class
/// so the operator holds resubmits until those have idle-exited. Cancels
/// nothing.
async fn run_rotate(args: FleetScaleArgs) -> anyhow::Result<()> {
    let elastic_class = elastic_worker_class(args.class);
    let scale_request = fleet_scale_request_from_arguments(&args)?;

    if args.output.dry_run {
        let rendered_job =
            serde_json::to_string_pretty(&batch_job_for_scale_request(&scale_request))?;
        println!("{rendered_job}");
        return Ok(());
    }

    let batch_client = GoogleBatchClient::new(
        args.project.clone(),
        gcp_access_token_source_from_env().await?,
    );
    let submitted = batch_client.submit_worker_fleet_job(&scale_request).await?;
    eprintln!(
        "submitted Batch job {} ({} × {} worker task(s), {}); waiting up to {} for RUNNING",
        submitted.job_id,
        args.count,
        elastic_class.as_worker_class_argument(),
        args.region,
        humantime::format_duration(ROTATION_RUNNING_WAIT_TIMEOUT),
    );

    let (running_new_fleet, observed_class_jobs) = wait_until_new_fleet_runs(
        &batch_client,
        &args.region,
        elastic_class,
        &submitted.job_id,
    )
    .await?;
    let stale_fleet_jobs = stale_fleet_jobs_for_rotation(
        &observed_class_jobs,
        elastic_class,
        &running_new_fleet.job_id,
    );

    if args.output.json {
        print_envelope(
            EnvelopeKind::FleetRotate,
            &FleetRotateData {
                class: elastic_class.as_worker_class_argument().to_owned(),
                task_count: args.count.get(),
                region: args.region.clone(),
                new_job: batch_job_data(&running_new_fleet),
                stale_jobs: stale_fleet_jobs
                    .iter()
                    .copied()
                    .map(batch_job_data)
                    .collect(),
            },
        )?;
        return Ok(());
    }

    println!(
        "rotated {}: Batch job {} is RUNNING ({} worker task(s), {})",
        elastic_class.as_worker_class_argument(),
        running_new_fleet.job_id,
        args.count,
        args.region,
    );
    if stale_fleet_jobs.is_empty() {
        println!(
            "no other live {} fleets; every poller of the class queue comes from the new fleet",
            elastic_class.as_worker_class_argument(),
        );
        return Ok(());
    }
    println!(
        "{} older {} fleet(s) still alive — their workers may still poll the queue on the OLD image:",
        stale_fleet_jobs.len(),
        elastic_class.as_worker_class_argument(),
    );
    for stale_fleet_job in &stale_fleet_jobs {
        println!(
            "  {} [{}] created {}",
            stale_fleet_job.job_id, stale_fleet_job.state, stale_fleet_job.create_time,
        );
    }
    println!(
        "they idle-exit on their own once the queue stays dry; rotate cancels nothing.\n\
         hold resubmits until `pareto fleet status` shows them gone — stale-image workers that grab work fail it terminally.",
    );
    Ok(())
}

/// Thin effectful wait loop: re-lists the class's fleet Batch jobs until
/// [`rotation_wait_step`] (the pure decision) says the new job is RUNNING.
/// Returns the running job plus the same-poll snapshot of every fleet job of
/// the class, so the stale-fleet report reflects one consistent observation.
async fn wait_until_new_fleet_runs(
    batch_client: &GoogleBatchClient,
    region: &str,
    elastic_class: ElasticWorkerClass,
    new_job_id: &str,
) -> anyhow::Result<(BatchWorkerJobStatus, Vec<BatchWorkerJobStatus>)> {
    let wait_started_at = Instant::now();
    loop {
        let observed_class_jobs = batch_client
            .list_worker_fleet_jobs(region, Some(elastic_class))
            .await?;
        let observed_new_fleet = observed_class_jobs
            .iter()
            .find(|fleet_job| fleet_job.job_id == new_job_id);
        let elapsed_seconds = wait_started_at.elapsed().as_secs();
        match rotation_wait_step(observed_new_fleet.map(|fleet_job| &fleet_job.state)) {
            RotationWaitStep::NewFleetIsRunning => {
                eprintln!("[{elapsed_seconds}s] {new_job_id} is RUNNING");
                let running_new_fleet = observed_new_fleet
                    .expect("NewFleetIsRunning implies the job was observed")
                    .clone();
                return Ok((running_new_fleet, observed_class_jobs));
            }
            RotationWaitStep::NewFleetTerminated { observed_state } => anyhow::bail!(
                "rotation failed: Batch job {new_job_id} reached {observed_state} before it was observed RUNNING; \
                 inspect it in the Batch console, then rotate again (nothing was cancelled)"
            ),
            RotationWaitStep::KeepWaiting => {
                let observed_state = observed_new_fleet.map_or_else(
                    || "not listed yet".to_owned(),
                    |fleet_job| fleet_job.state.to_string(),
                );
                if wait_started_at.elapsed() >= ROTATION_RUNNING_WAIT_TIMEOUT {
                    anyhow::bail!(
                        "rotation timed out: {new_job_id} was {observed_state}, not RUNNING, after {}; \
                         the job was NOT cancelled — watch `pareto fleet status` and hold resubmits until the new fleet runs",
                        humantime::format_duration(ROTATION_RUNNING_WAIT_TIMEOUT),
                    );
                }
                eprintln!(
                    "[{elapsed_seconds}s] {new_job_id} is {observed_state}; polling again in {}",
                    humantime::format_duration(ROTATION_POLL_INTERVAL),
                );
                tokio::time::sleep(ROTATION_POLL_INTERVAL).await;
            }
        }
    }
}

/// Environment variable assignments, name → value (or name → Secret Manager
/// version resource for the secret set).
type EnvironmentAssignments = Vec<(String, String)>;

#[derive(Debug)]
struct FleetWorkerEnvironment {
    plain: EnvironmentAssignments,
    secret: EnvironmentAssignments,
}

fn fleet_worker_environment(
    args: &FleetScaleArgs,
    elastic_class: ElasticWorkerClass,
) -> anyhow::Result<FleetWorkerEnvironment> {
    let secret_version = |secret_name: &str| {
        format!(
            "projects/{}/secrets/{secret_name}/versions/latest",
            args.project
        )
    };
    let temporal_address = args
        .temporal_address
        .clone()
        .ok_or_else(|| anyhow::anyhow!("pass --temporal-address or set TEMPORAL_ADDRESS"))?;
    let temporal_namespace = args
        .temporal_namespace
        .clone()
        .ok_or_else(|| anyhow::anyhow!("pass --temporal-namespace or set TEMPORAL_NAMESPACE"))?;
    let mut plain_environment = vec![
        ("TEMPORAL_ADDRESS".to_owned(), temporal_address),
        ("TEMPORAL_NAMESPACE".to_owned(), temporal_namespace),
    ];
    let mut secret_environment = vec![
        (
            "PARETO_DATABASE_URL".to_owned(),
            secret_version(DATABASE_URL_SECRET_NAME),
        ),
        (
            "TEMPORAL_API_KEY".to_owned(),
            secret_version(TEMPORAL_API_KEY_SECRET_NAME),
        ),
    ];
    if elastic_class == ElasticWorkerClass::Cpu {
        if let Some(cluster_url) = &args.cluster_url {
            plain_environment.push(("PARETO_CLUSTER_URL".to_owned(), cluster_url.clone()));
        }
        secret_environment.push((
            "HF_TOKEN".to_owned(),
            secret_version(HUGGING_FACE_TOKEN_SECRET_NAME),
        ));
    }
    // Same table AND same non-blank semantics as the worker startup
    // preflight: a submission whose required variable is unassigned or blank
    // (e.g. an empty PARETO_CLUSTER_URL exported in the submitter's shell)
    // would only buy a fleet of workers that refuse to start, so fail here at
    // submit time instead. Secret assignments carry a Secret Manager version
    // resource, never a blank, so for those this reduces to a name check.
    let missing_required_names = missing_environment_variable_names(
        required_environment_variable_names(temporal_worker_class(elastic_class)),
        |required_name| {
            plain_environment
                .iter()
                .chain(&secret_environment)
                .find(|(assigned_name, _)| assigned_name == required_name)
                .map(|(_, assigned_value)| assigned_value.clone())
        },
    );
    anyhow::ensure!(
        missing_required_names.is_empty(),
        "{} workers require {}: pass --cluster-url or set PARETO_CLUSTER_URL to a non-blank value",
        elastic_class.as_worker_class_argument(),
        missing_required_names.join(", ")
    );
    Ok(FleetWorkerEnvironment {
        plain: plain_environment,
        secret: secret_environment,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::FleetScaleOutputArgs;

    fn scale_arguments(class: ElasticWorkerClassArg, cluster_url: Option<&str>) -> FleetScaleArgs {
        FleetScaleArgs {
            class,
            count: std::num::NonZeroU32::MIN,
            project: "example-project".to_owned(),
            region: "us-west1".to_owned(),
            image: "example.dev/pareto:tag".to_owned(),
            gpu_decode_image: None,
            gpu_family: GpuFamilyArg::L4,
            g4_boot_image: None,
            service_account: None,
            data_dir: None,
            temporal_address: Some("temporal.example:7233".to_owned()),
            temporal_namespace: Some("default".to_owned()),
            cluster_url: cluster_url.map(str::to_owned),
            machine_type: None,
            standard_provisioning: false,
            flex_start_provisioning: false,
            max_jobs: None,
            idle_timeout: Duration::from_mins(30),
            warm: false,
            name: None,
            output: FleetScaleOutputArgs {
                dry_run: true,
                json: false,
            },
        }
    }

    #[test]
    fn cpu_fleet_without_cluster_url_fails_at_submit_time() {
        let submit_error = fleet_worker_environment(
            &scale_arguments(ElasticWorkerClassArg::Cpu, None),
            ElasticWorkerClass::Cpu,
        )
        .expect_err("a cpu fleet without the clustering endpoint must not submit");
        assert!(
            submit_error.to_string().contains("PARETO_CLUSTER_URL"),
            "the error must name the missing variable: {submit_error}"
        );
    }

    /// A blank value reaches submission when an empty `PARETO_CLUSTER_URL`
    /// export is picked up by the clap `env` attr (or via an explicit
    /// whitespace `--cluster-url`); the workers it would buy all fail the
    /// startup preflight, so submission must fail the same way.
    #[test]
    fn cpu_fleet_with_blank_cluster_url_fails_at_submit_time() {
        for blank_cluster_url in ["", "   "] {
            let submit_error = fleet_worker_environment(
                &scale_arguments(ElasticWorkerClassArg::Cpu, Some(blank_cluster_url)),
                ElasticWorkerClass::Cpu,
            )
            .expect_err("a cpu fleet with a blank clustering endpoint must not submit");
            assert!(
                submit_error.to_string().contains("PARETO_CLUSTER_URL"),
                "the error must name the blank variable: {submit_error}"
            );
        }
    }

    #[test]
    fn cpu_fleet_with_cluster_url_covers_every_required_variable() {
        let environment = fleet_worker_environment(
            &scale_arguments(
                ElasticWorkerClassArg::Cpu,
                Some("http://cluster.internal:8010"),
            ),
            ElasticWorkerClass::Cpu,
        )
        .expect("a cpu fleet with --cluster-url composes");
        for required_name in required_environment_variable_names(WorkerClass::Cpu) {
            assert!(
                environment
                    .plain
                    .iter()
                    .chain(&environment.secret)
                    .any(|(assigned_name, _)| assigned_name == required_name),
                "fleet workers would fail the startup preflight without {required_name}"
            );
        }
    }

    #[test]
    fn gpu_media_fleet_composes_without_endpoint_variables() {
        fleet_worker_environment(
            &scale_arguments(ElasticWorkerClassArg::GpuMedia, None),
            ElasticWorkerClass::GpuMedia,
        )
        .expect("gpu-media requires no endpoint environment variables");
    }
}

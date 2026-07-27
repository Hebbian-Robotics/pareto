//! Typed rendering of the Google Batch v1 `Job` resource for fleet workers.
//!
//! One [`batch_job_for_scale_request`] call produces the full REST payload.
//! The per-class constants below are the single Rust-side source of the
//! machine/disk/runnable shape; `deploy/fleet/*.batch.json` holds the same
//! shape as directly `gcloud batch jobs submit --config`-able fallbacks —
//! COORDINATE any change between the two (asserted by `--dry-run` review).
//!
//! Batch's JSON mapping renders proto int64 fields as STRINGS (`taskCount`,
//! `sizeGb`, accelerator `count`, …); the structs below follow that.

use serde::Serialize;
use std::collections::BTreeMap;

use crate::{ElasticWorkerClass, FleetScaleRequest, FleetWorkerRetention, GpuFamily};

/// Label present on every fleet-submitted Batch job; `fleet status` lists by
/// it.
pub const FLEET_JOB_LABEL_KEY: &str = "pareto-fleet";
/// Value of [`FLEET_JOB_LABEL_KEY`] for worker-capacity jobs.
pub const FLEET_JOB_LABEL_VALUE: &str = "worker";
/// Label carrying the worker class for per-class listing.
pub const WORKER_CLASS_LABEL_KEY: &str = "pareto-worker-class";

// COORDINATE: machine/disk/resource values below are owned jointly with
// deploy/fleet/{gpu-media,cpu}.batch.json and infra/ (quota assumptions).

/// g2-standard-12, not -8: conversion also does CPU-side muxing/merging next
/// to the L4, and preview backfills decode on CPU when the source codec has
/// no NVDEC support.
pub const DEFAULT_GPU_MEDIA_MACHINE_TYPE: &str = "g2-standard-12";
/// G4 (RTX PRO 6000 Blackwell) default for gpu-media: the smallest shape that
/// carries one GPU, matching the 1-GPU-per-worker (taskCountPerNode=1) model.
pub const DEFAULT_GPU_MEDIA_G4_MACHINE_TYPE: &str = "g4-standard-24";
pub const DEFAULT_CPU_MACHINE_TYPE: &str = "n2-standard-8";
const GPU_MEDIA_ACCELERATOR_TYPE: &str = "nvidia-l4";
const GPU_MEDIA_G4_ACCELERATOR_TYPE: &str = "nvidia-rtx-pro-6000";
const GPU_MEDIA_SCRATCH_DISK_GB: u32 = 1000;
const CPU_SCRATCH_DISK_GB: u32 = 500;
const BOOT_DISK_GB: u32 = 100;
/// G4 boot disk must be at least as large as the baked base image's source
/// disk (250 GB, see the G4 image-bake recipe) and must be hyperdisk-balanced.
const GPU_MEDIA_G4_BOOT_DISK_GB: u32 = 250;
/// G4 rejects `pd-*` disks; both its boot and scratch disks use hyperdisk.
const GPU_MEDIA_G4_DISK_TYPE: &str = "hyperdisk-balanced";
const DEFAULT_DISK_TYPE: &str = "pd-balanced";
/// Leaves headroom under the machine's 12 vCPU / 48 GiB for the Batch agent
/// and the container runtime.
const GPU_MEDIA_TASK_MILLI_CPU: u64 = 11_000;
const GPU_MEDIA_TASK_MEMORY_MIB: u64 = 40_960;
/// Leaves headroom under n2-standard-8's 8 vCPU / 32 GiB.
const CPU_TASK_MILLI_CPU: u64 = 7_000;
const CPU_TASK_MEMORY_MIB: u64 = 28_672;

/// Host directory (on the attached scratch disk) shared with the containers.
const SCRATCH_MOUNT_PATH: &str = "/mnt/disks/scratch";
const SCRATCH_DEVICE_NAME: &str = "scratch";

/// Batch's documented task exit code for Spot VM reclamation; for idle-exit
/// workers this is the ONLY code Batch retries. Everything else is Temporal's
/// to handle (business errors are non-retryable application failures;
/// transient errors ride the delivery retry policy).
const SPOT_RECLAIM_EXIT_CODE: i32 = 50001;
const SPOT_RECLAIM_MAX_RETRIES: i32 = 3;
/// Caps runaway Spot cost if an idle-exit worker wedges without exiting.
const IDLE_EXIT_MAX_RUN_DURATION_SECONDS: u64 = 86_400;

/// Warm workers additionally retry Batch's other VM-level failure codes
/// (agent unresponsive, VM rebooted, VM recreated) so one standing worker
/// self-heals across infrastructure events, not just Spot reclaims.
const WARM_RETRIED_EXIT_CODES: [i32; 4] = [50001, 50002, 50003, 50006];
/// Batch's API maximum. A brutal preemption week can exhaust it — the job
/// then fails visibly in `fleet status` and the operator re-warms.
const WARM_MAX_RETRIES: i32 = 10;
/// A warm task recycles weekly (run-duration timeout is NOT retried); the
/// operator re-warms, which doubles as image/VM hygiene.
const WARM_MAX_RUN_DURATION_SECONDS: u64 = 604_800;

/// Sidecar port contract: the worker's default `--gpu-endpoint` is
/// `http://127.0.0.1:8010`, so both containers use host networking and the
/// gpu-decode sidecar serves 8010 on the VM.
const GPU_DECODE_TRANSCODE_ROOT: &str = "/var/tmp/pareto-gpu-conversion";

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchJob {
    pub task_groups: Vec<TaskGroup>,
    pub allocation_policy: AllocationPolicy,
    pub labels: BTreeMap<String, String>,
    pub logs_policy: LogsPolicy,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskGroup {
    pub task_spec: TaskSpec,
    /// int64 → JSON string.
    pub task_count: String,
    pub parallelism: String,
    /// Always 1: host networking gives each VM a single :8010 sidecar, and
    /// the worker classes own exclusive local scratch.
    pub task_count_per_node: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskSpec {
    pub runnables: Vec<Runnable>,
    pub compute_resource: ComputeResource,
    pub volumes: Vec<TaskVolume>,
    pub max_retry_count: i32,
    pub lifecycle_policies: Vec<LifecyclePolicy>,
    pub max_run_duration: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ComputeResource {
    pub cpu_milli: String,
    pub memory_mib: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskVolume {
    pub device_name: String,
    pub mount_path: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LifecyclePolicy {
    pub action: String,
    pub action_condition: LifecycleActionCondition,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LifecycleActionCondition {
    pub exit_codes: Vec<i32>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Runnable {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container: Option<RunnableContainer>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub script: Option<RunnableScript>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub background: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub environment: Option<Environment>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RunnableContainer {
    pub image_uri: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub commands: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub volumes: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub options: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RunnableScript {
    pub text: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Environment {
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub variables: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub secret_variables: BTreeMap<String, String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AllocationPolicy {
    pub instances: Vec<InstancePolicyOrTemplate>,
    pub location: LocationPolicy,
    pub service_account: ServiceAccount,
    pub labels: BTreeMap<String, String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InstancePolicyOrTemplate {
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub install_gpu_drivers: bool,
    pub policy: InstancePolicy,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InstancePolicy {
    pub machine_type: String,
    pub provisioning_model: String,
    /// Set only alongside `FLEX_START` (`NO_RESERVATION`, required by Batch);
    /// the other provisioning models leave the field unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reservation: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub accelerators: Vec<Accelerator>,
    pub boot_disk: DiskSpec,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub disks: Vec<AttachedDisk>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Accelerator {
    #[serde(rename = "type")]
    pub accelerator_type: String,
    pub count: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DiskSpec {
    #[serde(rename = "type")]
    pub disk_type: String,
    pub size_gb: String,
    /// Source image for the disk (Batch `image`). Set for a G4 boot disk
    /// (the pre-baked GRID-driver base image); omitted otherwise so Batch uses
    /// its default image + `installGpuDrivers`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AttachedDisk {
    pub device_name: String,
    pub new_disk: DiskSpec,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LocationPolicy {
    pub allowed_locations: Vec<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ServiceAccount {
    pub email: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LogsPolicy {
    pub destination: String,
}

/// Renders the complete Batch job payload for one scale request.
#[must_use]
pub fn batch_job_for_scale_request(request: &FleetScaleRequest) -> BatchJob {
    let job_labels = fleet_job_labels(request.worker_class);
    BatchJob {
        task_groups: vec![TaskGroup {
            task_spec: TaskSpec {
                runnables: runnables_for_class(request),
                compute_resource: compute_resource_for_class(request.worker_class),
                volumes: vec![TaskVolume {
                    device_name: SCRATCH_DEVICE_NAME.to_owned(),
                    mount_path: SCRATCH_MOUNT_PATH.to_owned(),
                }],
                max_retry_count: match request.retention {
                    FleetWorkerRetention::IdleExit { .. } => SPOT_RECLAIM_MAX_RETRIES,
                    FleetWorkerRetention::Warm => WARM_MAX_RETRIES,
                },
                lifecycle_policies: vec![LifecyclePolicy {
                    action: "RETRY_TASK".to_owned(),
                    action_condition: LifecycleActionCondition {
                        exit_codes: match request.retention {
                            FleetWorkerRetention::IdleExit { .. } => {
                                vec![SPOT_RECLAIM_EXIT_CODE]
                            }
                            FleetWorkerRetention::Warm => WARM_RETRIED_EXIT_CODES.to_vec(),
                        },
                    },
                }],
                max_run_duration: match request.retention {
                    FleetWorkerRetention::IdleExit { .. } => {
                        format!("{IDLE_EXIT_MAX_RUN_DURATION_SECONDS}s")
                    }
                    FleetWorkerRetention::Warm => format!("{WARM_MAX_RUN_DURATION_SECONDS}s"),
                },
            },
            task_count: request.task_count.to_string(),
            parallelism: request.task_count.to_string(),
            task_count_per_node: "1".to_owned(),
        }],
        allocation_policy: AllocationPolicy {
            instances: vec![InstancePolicyOrTemplate {
                // L4 gpu-media lets Batch install the driver on its default
                // image. G4/Blackwell can't (Batch has no Blackwell driver), so
                // it boots the pre-baked GRID image with drivers already in it.
                install_gpu_drivers: request.worker_class == ElasticWorkerClass::GpuMedia
                    && !is_g4_gpu_media(request),
                policy: instance_policy_for_class(request),
            }],
            location: LocationPolicy {
                allowed_locations: vec![format!("regions/{}", request.region)],
            },
            service_account: ServiceAccount {
                email: request.service_account_email.clone(),
            },
            labels: job_labels.clone(),
        },
        labels: job_labels,
        logs_policy: LogsPolicy {
            destination: "CLOUD_LOGGING".to_owned(),
        },
    }
}

fn fleet_job_labels(worker_class: ElasticWorkerClass) -> BTreeMap<String, String> {
    BTreeMap::from([
        (
            FLEET_JOB_LABEL_KEY.to_owned(),
            FLEET_JOB_LABEL_VALUE.to_owned(),
        ),
        (
            WORKER_CLASS_LABEL_KEY.to_owned(),
            worker_class.as_worker_class_argument().to_owned(),
        ),
    ])
}

fn compute_resource_for_class(worker_class: ElasticWorkerClass) -> ComputeResource {
    let (milli_cpu, memory_mib) = match worker_class {
        ElasticWorkerClass::GpuMedia => (GPU_MEDIA_TASK_MILLI_CPU, GPU_MEDIA_TASK_MEMORY_MIB),
        ElasticWorkerClass::Cpu => (CPU_TASK_MILLI_CPU, CPU_TASK_MEMORY_MIB),
    };
    ComputeResource {
        cpu_milli: milli_cpu.to_string(),
        memory_mib: memory_mib.to_string(),
    }
}

/// L4 count implied by a G2 machine type (G2 shapes have fixed GPU counts;
/// Batch rejects an accelerator spec that contradicts the shape). Unknown
/// shapes fall back to 1.
fn l4_count_for_g2_machine_type(machine_type: &str) -> u32 {
    match machine_type {
        "g2-standard-24" => 2,
        "g2-standard-48" => 4,
        "g2-standard-96" => 8,
        _ => 1,
    }
}

/// RTX PRO 6000 count implied by a G4 machine type. G4 shapes carry a single
/// GPU through g4-standard-48 and scale up above that; unknown shapes (incl.
/// the g4-standard-24 default) fall back to 1.
fn rtx_pro_6000_count_for_g4_machine_type(machine_type: &str) -> u32 {
    match machine_type {
        "g4-standard-96" => 2,
        "g4-standard-192" => 4,
        "g4-standard-384" => 8,
        _ => 1,
    }
}

/// Whether a gpu-media request targets G4/Blackwell (vs the L4 default). Only
/// meaningful for the gpu-media class.
fn is_g4_gpu_media(request: &FleetScaleRequest) -> bool {
    request.worker_class == ElasticWorkerClass::GpuMedia && request.gpu_family == GpuFamily::G4
}

fn instance_policy_for_class(request: &FleetScaleRequest) -> InstancePolicy {
    let g4 = is_g4_gpu_media(request);
    let default_machine_type = match request.worker_class {
        ElasticWorkerClass::GpuMedia if g4 => DEFAULT_GPU_MEDIA_G4_MACHINE_TYPE,
        ElasticWorkerClass::GpuMedia => DEFAULT_GPU_MEDIA_MACHINE_TYPE,
        ElasticWorkerClass::Cpu => DEFAULT_CPU_MACHINE_TYPE,
    };
    let machine_type = request
        .machine_type_override
        .clone()
        .unwrap_or_else(|| default_machine_type.to_owned());
    let scratch_disk_gb = match request.worker_class {
        ElasticWorkerClass::GpuMedia => GPU_MEDIA_SCRATCH_DISK_GB,
        ElasticWorkerClass::Cpu => CPU_SCRATCH_DISK_GB,
    };
    // G4 rejects pd-* disks and its boot disk must fit the baked base image.
    let disk_type = if g4 {
        GPU_MEDIA_G4_DISK_TYPE
    } else {
        DEFAULT_DISK_TYPE
    };
    let boot_disk_gb = if g4 {
        GPU_MEDIA_G4_BOOT_DISK_GB
    } else {
        BOOT_DISK_GB
    };
    InstancePolicy {
        provisioning_model: request.provisioning_model.as_api_value().to_owned(),
        reservation: request
            .provisioning_model
            .required_reservation_api_value()
            .map(str::to_owned),
        accelerators: match request.worker_class {
            ElasticWorkerClass::GpuMedia if g4 => vec![Accelerator {
                accelerator_type: GPU_MEDIA_G4_ACCELERATOR_TYPE.to_owned(),
                count: rtx_pro_6000_count_for_g4_machine_type(&machine_type).to_string(),
            }],
            ElasticWorkerClass::GpuMedia => vec![Accelerator {
                accelerator_type: GPU_MEDIA_ACCELERATOR_TYPE.to_owned(),
                count: l4_count_for_g2_machine_type(&machine_type).to_string(),
            }],
            ElasticWorkerClass::Cpu => Vec::new(),
        },
        boot_disk: DiskSpec {
            disk_type: disk_type.to_owned(),
            size_gb: boot_disk_gb.to_string(),
            // G4 can't use Batch's driver auto-install, so it boots the
            // pre-baked GRID-driver image; L4 boots Batch's default image.
            image: if g4 { request.boot_image.clone() } else { None },
        },
        disks: vec![AttachedDisk {
            device_name: SCRATCH_DEVICE_NAME.to_owned(),
            new_disk: DiskSpec {
                disk_type: disk_type.to_owned(),
                size_gb: scratch_disk_gb.to_string(),
                image: None,
            },
        }],
        machine_type,
    }
}

/// The worker containers run uid 10001 (shared with the gpu-decode sidecar
/// for scratch file exchange), so the root-executed prepare script must open
/// the scratch subdirectories the same way the VM compose deploy does.
fn prepare_scratch_runnable(scratch_subdirectories: &[&str]) -> Runnable {
    let scratch_paths = scratch_subdirectories
        .iter()
        .map(|subdirectory| format!("{SCRATCH_MOUNT_PATH}/{subdirectory}"))
        .collect::<Vec<_>>()
        .join(" ");
    Runnable {
        container: None,
        script: Some(RunnableScript {
            text: format!("mkdir -p {scratch_paths} && chmod 1777 {scratch_paths}"),
        }),
        background: false,
        environment: None,
    }
}

fn worker_environment(request: &FleetScaleRequest) -> Environment {
    Environment {
        variables: request.plain_environment.iter().cloned().collect(),
        secret_variables: request.secret_environment.iter().cloned().collect(),
    }
}

fn worker_commands(request: &FleetScaleRequest) -> Vec<String> {
    let mut commands = vec![
        "worker".to_owned(),
        "--class".to_owned(),
        request.worker_class.as_worker_class_argument().to_owned(),
        "--data-dir".to_owned(),
        request.data_root.clone(),
    ];
    // A warm worker polls until the platform stops it; only burst capacity
    // idle-exits.
    if let FleetWorkerRetention::IdleExit { idle_timeout } = request.retention {
        commands.push("--idle-timeout".to_owned());
        commands.push(format!("{}s", idle_timeout.as_secs()));
    }
    if let Some(max_jobs) = request.max_jobs {
        commands.push("--max-jobs".to_owned());
        commands.push(max_jobs.to_string());
    }
    commands
}

fn runnables_for_class(request: &FleetScaleRequest) -> Vec<Runnable> {
    match request.worker_class {
        ElasticWorkerClass::GpuMedia => {
            let gpu_decode_image = request.gpu_decode_image.clone().unwrap_or_default();
            vec![
                prepare_scratch_runnable(&["pareto-gpu-conversion", "pareto-conversion"]),
                // The sidecar boots in parallel (background); the worker's
                // conversion preflight polls /health until transcode_ready,
                // so no wait script is needed here.
                Runnable {
                    container: Some(RunnableContainer {
                        image_uri: gpu_decode_image,
                        commands: Vec::new(),
                        volumes: vec![format!(
                            "{SCRATCH_MOUNT_PATH}/pareto-gpu-conversion:{GPU_DECODE_TRANSCODE_ROOT}"
                        )],
                        options: Some("--network=host --shm-size=1g".to_owned()),
                    }),
                    script: None,
                    background: true,
                    environment: Some(Environment {
                        variables: BTreeMap::from([
                            (
                                "GPU_DECODE_TRANSCODE_ROOT".to_owned(),
                                GPU_DECODE_TRANSCODE_ROOT.to_owned(),
                            ),
                            (
                                "NVIDIA_DRIVER_CAPABILITIES".to_owned(),
                                "compute,utility,video".to_owned(),
                            ),
                        ]),
                        secret_variables: BTreeMap::new(),
                    }),
                },
                Runnable {
                    container: Some(RunnableContainer {
                        image_uri: request.worker_image.clone(),
                        commands: worker_commands(request),
                        volumes: vec![
                            format!(
                                "{SCRATCH_MOUNT_PATH}/pareto-gpu-conversion:/var/tmp/pareto-gpu-conversion"
                            ),
                            format!(
                                "{SCRATCH_MOUNT_PATH}/pareto-conversion:/var/tmp/pareto-conversion"
                            ),
                        ],
                        options: Some("--network=host".to_owned()),
                    }),
                    script: None,
                    background: false,
                    environment: Some(worker_environment(request)),
                },
            ]
        }
        ElasticWorkerClass::Cpu => vec![
            prepare_scratch_runnable(&["pareto-acquisition"]),
            Runnable {
                container: Some(RunnableContainer {
                    image_uri: request.worker_image.clone(),
                    commands: worker_commands(request),
                    volumes: vec![format!(
                        "{SCRATCH_MOUNT_PATH}/pareto-acquisition:/var/tmp/pareto-acquisition"
                    )],
                    options: Some("--network=host".to_owned()),
                }),
                script: None,
                background: false,
                environment: Some(worker_environment(request)),
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::time::Duration;

    use super::*;
    use crate::BatchJobName;

    fn scale_request(worker_class: ElasticWorkerClass) -> FleetScaleRequest {
        FleetScaleRequest {
            worker_class,
            task_count: NonZeroU32::new(3).expect("non-zero"),
            job_name: BatchJobName::parse("pareto-test-1").expect("valid name"),
            provisioning_model: crate::ProvisioningModel::default(),
            region: "us-west1".to_owned(),
            worker_image: "us-west1-docker.pkg.dev/p/pareto/pipeline:tag".to_owned(),
            gpu_decode_image: Some("us-west1-docker.pkg.dev/p/pareto/gpu-decode:tag".to_owned()),
            gpu_family: GpuFamily::default(),
            boot_image: None,
            machine_type_override: None,
            service_account_email: "pareto-batch-worker@p.iam.gserviceaccount.com".to_owned(),
            data_root: "gs://bucket/prod".to_owned(),
            max_jobs: Some(NonZeroU32::new(1).expect("non-zero")),
            retention: FleetWorkerRetention::IdleExit {
                idle_timeout: Duration::from_mins(30),
            },
            plain_environment: vec![("TEMPORAL_ADDRESS".to_owned(), "host:7233".to_owned())],
            secret_environment: vec![(
                "TEMPORAL_API_KEY".to_owned(),
                "projects/p/secrets/pareto-temporal-api-key/versions/latest".to_owned(),
            )],
        }
    }

    fn rendered(worker_class: ElasticWorkerClass) -> serde_json::Value {
        serde_json::to_value(batch_job_for_scale_request(&scale_request(worker_class)))
            .expect("payload serializes")
    }

    #[test]
    fn gpu_media_jobs_request_one_spot_l4_with_drivers_and_sidecar() {
        let job = rendered(ElasticWorkerClass::GpuMedia);
        assert_eq!(job["taskGroups"][0]["taskCount"], "3");
        assert_eq!(job["taskGroups"][0]["parallelism"], "3");
        assert_eq!(job["taskGroups"][0]["taskCountPerNode"], "1");
        let instance = &job["allocationPolicy"]["instances"][0];
        assert_eq!(instance["installGpuDrivers"], true);
        assert_eq!(instance["policy"]["provisioningModel"], "SPOT");
        assert_eq!(
            instance["policy"].get("reservation"),
            None,
            "only FLEX_START carries the reservation opt-out"
        );
        assert_eq!(instance["policy"]["machineType"], "g2-standard-12");
        assert_eq!(instance["policy"]["accelerators"][0]["type"], "nvidia-l4");
        assert_eq!(instance["policy"]["accelerators"][0]["count"], "1");

        let runnables = job["taskGroups"][0]["taskSpec"]["runnables"]
            .as_array()
            .expect("runnables array");
        assert_eq!(runnables.len(), 3, "prepare script + sidecar + worker");
        assert!(
            runnables[0]["script"]["text"]
                .as_str()
                .expect("script text")
                .contains("chmod 1777"),
        );
        assert_eq!(
            runnables[1]["background"], true,
            "the gpu-decode sidecar runs in the background"
        );
        assert_eq!(
            runnables[1]["environment"]["variables"]["GPU_DECODE_TRANSCODE_ROOT"],
            "/var/tmp/pareto-gpu-conversion"
        );
        let worker_commands = runnables[2]["container"]["commands"]
            .as_array()
            .expect("worker commands");
        let command_strings: Vec<&str> = worker_commands
            .iter()
            .map(|value| value.as_str().expect("command string"))
            .collect();
        assert_eq!(
            command_strings,
            [
                "worker",
                "--class",
                "gpu-media",
                "--data-dir",
                "gs://bucket/prod",
                "--idle-timeout",
                "1800s",
                "--max-jobs",
                "1",
            ]
        );
        assert_eq!(
            runnables[2]["environment"]["secretVariables"]["TEMPORAL_API_KEY"],
            "projects/p/secrets/pareto-temporal-api-key/versions/latest"
        );
    }

    #[test]
    fn cpu_jobs_are_gpu_free_single_container_spot_tasks() {
        let job = rendered(ElasticWorkerClass::Cpu);
        let instance = &job["allocationPolicy"]["instances"][0];
        assert_eq!(
            instance.get("installGpuDrivers"),
            None,
            "false serializes away entirely"
        );
        assert_eq!(instance["policy"]["machineType"], "n2-standard-8");
        assert_eq!(instance["policy"]["accelerators"], serde_json::json!(null));
        let runnables = job["taskGroups"][0]["taskSpec"]["runnables"]
            .as_array()
            .expect("runnables array");
        assert_eq!(runnables.len(), 2, "prepare script + worker");
        assert_eq!(runnables[1]["container"]["commands"][2], "cpu");
        assert_eq!(job["labels"]["pareto-worker-class"], "cpu");
        assert_eq!(job["labels"]["pareto-fleet"], "worker");
    }

    #[test]
    fn spot_reclaim_is_the_only_batch_retried_exit_code() {
        let job = rendered(ElasticWorkerClass::Cpu);
        let task_spec = &job["taskGroups"][0]["taskSpec"];
        assert_eq!(task_spec["maxRetryCount"], 3);
        assert_eq!(task_spec["lifecyclePolicies"][0]["action"], "RETRY_TASK");
        assert_eq!(
            task_spec["lifecyclePolicies"][0]["actionCondition"]["exitCodes"][0],
            50001
        );
        assert_eq!(task_spec["maxRunDuration"], "86400s");
    }

    #[test]
    fn machine_type_override_replaces_the_class_default() {
        let mut request = scale_request(ElasticWorkerClass::Cpu);
        request.machine_type_override = Some("c3-standard-22-lssd".to_owned());
        let job = serde_json::to_value(batch_job_for_scale_request(&request))
            .expect("payload serializes");
        assert_eq!(
            job["allocationPolicy"]["instances"][0]["policy"]["machineType"],
            "c3-standard-22-lssd"
        );
    }

    #[test]
    fn g4_gpu_media_boots_the_prebaked_grid_image_on_hyperdisk() {
        let mut request = scale_request(ElasticWorkerClass::GpuMedia);
        request.gpu_family = GpuFamily::G4;
        request.boot_image = Some("projects/p/global/images/family/pareto-g4-media".to_owned());
        let job = serde_json::to_value(batch_job_for_scale_request(&request))
            .expect("payload serializes");
        let instance = &job["allocationPolicy"]["instances"][0];
        // Batch cannot install the Blackwell driver; the baked image carries it.
        assert_eq!(instance.get("installGpuDrivers"), None);
        let policy = &instance["policy"];
        assert_eq!(policy["machineType"], "g4-standard-24");
        assert_eq!(policy["accelerators"][0]["type"], "nvidia-rtx-pro-6000");
        assert_eq!(policy["accelerators"][0]["count"], "1");
        // G4 rejects pd-* disks; both boot and scratch are hyperdisk, and the
        // boot disk boots the pre-baked GRID image.
        assert_eq!(policy["bootDisk"]["type"], "hyperdisk-balanced");
        assert_eq!(
            policy["bootDisk"]["image"],
            "projects/p/global/images/family/pareto-g4-media"
        );
        assert_eq!(policy["disks"][0]["newDisk"]["type"], "hyperdisk-balanced");
    }

    #[test]
    fn warm_workers_never_idle_exit_and_survive_vm_level_failures() {
        let mut request = scale_request(ElasticWorkerClass::Cpu);
        request.retention = FleetWorkerRetention::Warm;
        let job = serde_json::to_value(batch_job_for_scale_request(&request))
            .expect("payload serializes");
        let task_spec = &job["taskGroups"][0]["taskSpec"];
        let worker_commands: Vec<&str> = task_spec["runnables"][1]["container"]["commands"]
            .as_array()
            .expect("worker commands")
            .iter()
            .map(|value| value.as_str().expect("command string"))
            .collect();
        assert!(
            !worker_commands.contains(&"--idle-timeout"),
            "a warm worker must poll indefinitely: {worker_commands:?}"
        );
        assert_eq!(task_spec["maxRetryCount"], 10);
        assert_eq!(task_spec["maxRunDuration"], "604800s");
        let retried_exit_codes = &task_spec["lifecyclePolicies"][0]["actionCondition"]["exitCodes"];
        assert_eq!(
            retried_exit_codes,
            &serde_json::json!([50001, 50002, 50003, 50006]),
            "Spot reclaim + VM-level failures self-heal; the weekly recycle does not"
        );
    }

    #[test]
    fn standard_provisioning_is_the_spot_drought_escape_hatch() {
        let mut request = scale_request(ElasticWorkerClass::GpuMedia);
        request.provisioning_model = crate::ProvisioningModel::Standard;
        let job = serde_json::to_value(batch_job_for_scale_request(&request))
            .expect("payload serializes");
        let policy = &job["allocationPolicy"]["instances"][0]["policy"];
        assert_eq!(policy["provisioningModel"], "STANDARD");
        assert_eq!(
            policy.get("reservation"),
            None,
            "only FLEX_START carries the reservation opt-out"
        );
    }

    #[test]
    fn flex_start_provisioning_queues_on_dws_and_opts_out_of_reservations() {
        let mut request = scale_request(ElasticWorkerClass::GpuMedia);
        request.provisioning_model = crate::ProvisioningModel::FlexStart;
        let job = serde_json::to_value(batch_job_for_scale_request(&request))
            .expect("payload serializes");
        let policy = &job["allocationPolicy"]["instances"][0]["policy"];
        assert_eq!(policy["provisioningModel"], "FLEX_START");
        assert_eq!(
            policy["reservation"], "NO_RESERVATION",
            "Batch rejects FLEX_START unless the policy explicitly opts out of reservations"
        );
    }
}

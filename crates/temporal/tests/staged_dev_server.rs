//! Staged-workflow round-trip against a REAL Temporal dev server.
//!
//! Gated on `PARETO_TEST_TEMPORAL=1` with a `temporal server start-dev`
//! reachable at the standard environment configuration (unset environment
//! targets `localhost:7233`). The default `cargo test` run skips it, so CI
//! and offline machines stay green.
//!
//! What this exercises that unit tests cannot: workflow/macro registration of
//! `ParetoStagedJobWorkflow`, activity starts with per-step options on a real
//! server, the SDK `join_all` gather under genuine replay (this harness
//! caught the `FuturesUnordered` foreign-waker nondeterminism, TMPRL1100),
//! memo progress/result projection through `DescribeWorkflowExecution`,
//! the plan -> chunks -> finalize -> publish sequencing, and a bounded
//! worker's idle-exit after a terminally failed step (#198).
//!
//! Tests may run concurrently and their workers poll the same class queue,
//! so the fake step executor's behavior is a pure function of the JOB
//! (dataset id + step), never of which worker ran it.

use std::sync::Arc;
use std::time::Duration;

use pareto_jobs::{
    JobControlPlane, JobExecutionFailure, JobKind, JobStatus, JobSubmission, StagedChunkRange,
    StagedChunkSummary, StagedPlanSummary, StagedStep, WorkerClass,
};
use pareto_temporal::{TemporalJobControlPlane, TemporalWorkerConfig, WorkerLifecycleBounds};

fn dev_server_gate_open() -> bool {
    std::env::var("PARETO_TEST_TEMPORAL").is_ok_and(|value| value == "1")
}

/// The whole-job executor never runs in these tests (ingest routes to the
/// staged workflow); a delivery reaching it is a routing bug.
fn fake_executor() -> pareto_jobs::JobExecutor {
    Arc::new(move |request, _reporter| {
        Box::pin(async move {
            Err(JobExecutionFailure::business_terminal(format!(
                "unexpected whole-job delivery for {:?} {}",
                request.kind,
                request.dataset.dataset_id.as_str()
            )))
        })
    })
}

/// Every staged step succeeds with a canned result: the plan is 3 chunks of
/// 10 episodes; chunk 1 of any `staged-failing-*` dataset and the finalize
/// of any `staged-finalize-failing-*` dataset fail business-terminally;
/// finalize/publish return summaries naming their build dir.
fn fake_staged_executor() -> pareto_jobs::StagedStepExecutor {
    Arc::new(move |request, _reporter| {
        Box::pin(async move {
            match request.step {
                StagedStep::PlanBuild => Ok(serde_json::to_value(StagedPlanSummary {
                    build_dir: "builds/feedfacefeedface".to_owned(),
                    chunks: (0..3)
                        .map(|chunk_index| StagedChunkRange {
                            chunk_index,
                            start_position: u64::from(chunk_index) * 10,
                            end_position_exclusive: (u64::from(chunk_index) + 1) * 10,
                        })
                        .collect(),
                    total_episodes: 30,
                    already_complete: false,
                })
                .expect("serialize the plan summary")),
                StagedStep::BuildChunk { chunk, .. } => {
                    if request
                        .dataset
                        .dataset_id
                        .as_str()
                        .starts_with("staged-failing")
                        && chunk.chunk_index == 1
                    {
                        return Err(JobExecutionFailure::business_terminal(
                            "synthetic chunk failure",
                        ));
                    }
                    Ok(serde_json::to_value(StagedChunkSummary {
                        chunk_index: chunk.chunk_index,
                        episodes: 10,
                        frames_indexed: 1_000,
                        episodes_quarantined: 0,
                    })
                    .expect("serialize the chunk summary"))
                }
                StagedStep::FinalizeBuild { build_dir } => {
                    if request
                        .dataset
                        .dataset_id
                        .as_str()
                        .starts_with("staged-finalize-failing")
                    {
                        return Err(JobExecutionFailure::business_terminal(
                            "synthetic finalize failure",
                        ));
                    }
                    Ok(serde_json::json!({"finalized": build_dir}))
                }
                StagedStep::PublishBuild { build_dir } => {
                    Ok(serde_json::json!({"published": build_dir}))
                }
            }
        })
    })
}

/// Runs a worker on its own OS thread (the worker future is not `Send`) and
/// returns the channel carrying `run_worker`'s result. An unbounded worker
/// never sends — its receiver is dropped and the test process exit reaps the
/// leaked thread; a bounded worker's exit is the observable under test.
fn spawn_worker_thread(
    worker_class: WorkerClass,
    activity_slots: usize,
    lifecycle_bounds: WorkerLifecycleBounds,
) -> std::sync::mpsc::Receiver<anyhow::Result<()>> {
    let (run_result_sender, run_result_receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let worker_runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("worker runtime");
        let run_outcome = worker_runtime.block_on(pareto_temporal::run_worker(
            TemporalWorkerConfig {
                worker_class,
                activity_slots,
                lifecycle_bounds,
                metrics_bind_address: None,
                // 0/0 epochs = unfenced: these tests exercise the staged
                // workflow, not the min-build fence.
                worker_build_epoch: 0,
            },
            fake_executor(),
            fake_staged_executor(),
        ));
        if let Err(worker_error) = &run_outcome {
            eprintln!("dev-server worker exited: {worker_error}");
        }
        let _ = run_result_sender.send(run_outcome);
    });
    run_result_receiver
}

async fn wait_for_terminal(
    control_plane: &TemporalJobControlPlane,
    job_id: &str,
) -> pareto_jobs::JobView {
    for _ in 0..600 {
        if let Some(view) = control_plane.get_job(job_id).await.expect("get job")
            && view.status().is_terminal()
        {
            return view;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("job {job_id} never reached a terminal state on the dev server");
}

fn unique_dataset_id(prefix: &str) -> String {
    format!(
        "{prefix}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_millis()
    )
}

fn public_dataset(dataset_id: &str) -> pareto_api_types::ScopedDatasetId {
    pareto_api_types::ScopedDatasetId::parse(pareto_api_types::DataScope::Public, dataset_id)
        .expect("valid test dataset id")
}

#[tokio::test]
async fn staged_ingest_runs_plan_chunks_finalize_and_publishes() {
    if !dev_server_gate_open() {
        eprintln!("skipping: set PARETO_TEST_TEMPORAL=1 with a local temporal dev server");
        return;
    }
    let _forever_running_worker = spawn_worker_thread(
        WorkerClass::GpuEmbedding,
        4,
        WorkerLifecycleBounds::default(),
    );
    let client = pareto_temporal::connect_client()
        .await
        .expect("connect to the dev server");
    let control_plane = TemporalJobControlPlane::new(client, 0);

    let dataset_id = unique_dataset_id("staged-smoke");
    let outcome = control_plane
        .start_job(JobSubmission {
            dataset: public_dataset(&dataset_id),
            kind: JobKind::Ingest,
            spec: serde_json::json!({"path": "gs://smoke/raw"}),
            actor: "dev-server-smoke".to_owned(),
        })
        .await
        .expect("start the staged ingest");
    let job_id = outcome.job_id().to_owned();
    assert_eq!(job_id, format!("ingest-{dataset_id}"));

    let job_view = wait_for_terminal(&control_plane, &job_id).await;
    assert_eq!(
        job_view.status(),
        JobStatus::Succeeded,
        "staged job error: {:?}",
        job_view.error()
    );
    assert_eq!(
        job_view.progress_or_result(),
        Some(&serde_json::json!({"published": "builds/feedfacefeedface"})),
        "the staged job's terminal result is the publish step's result"
    );
    assert_eq!(job_view.kind, JobKind::Ingest);
    assert_eq!(job_view.dataset.dataset_id.as_str(), dataset_id);
}

#[tokio::test]
async fn staged_ingest_with_a_failing_chunk_finishes_siblings_then_fails() {
    if !dev_server_gate_open() {
        eprintln!("skipping: set PARETO_TEST_TEMPORAL=1 with a local temporal dev server");
        return;
    }
    let _forever_running_worker = spawn_worker_thread(
        WorkerClass::GpuEmbedding,
        4,
        WorkerLifecycleBounds::default(),
    );
    let client = pareto_temporal::connect_client()
        .await
        .expect("connect to the dev server");
    let control_plane = TemporalJobControlPlane::new(client, 0);

    let dataset_id = unique_dataset_id("staged-failing");
    let outcome = control_plane
        .start_job(JobSubmission {
            dataset: public_dataset(&dataset_id),
            kind: JobKind::Ingest,
            spec: serde_json::json!({"path": "gs://smoke/raw"}),
            actor: "dev-server-smoke".to_owned(),
        })
        .await
        .expect("start the staged ingest");

    let job_view = wait_for_terminal(&control_plane, outcome.job_id()).await;
    assert_eq!(job_view.status(), JobStatus::Failed);
    assert!(
        job_view.error().is_some_and(
            |error| error.contains("chunk 1") && error.contains("synthetic chunk failure")
        ),
        "staged error names the failed chunk: {:?}",
        job_view.error()
    );
}

/// The #198 regression: a business-terminal FINALIZE failure must return the
/// worker to idle, so its idle-timeout bound fires and `run_worker` exits
/// `Ok`. Runs on the otherwise-unpolled gpu-media queue with production's
/// single activity slot; the job is submitted BEFORE the worker spawns so
/// the idle timer cannot expire during dev-server startup latency.
#[tokio::test]
async fn staged_finalize_terminal_failure_frees_the_worker_for_idle_exit() {
    if !dev_server_gate_open() {
        eprintln!("skipping: set PARETO_TEST_TEMPORAL=1 with a local temporal dev server");
        return;
    }
    let client = pareto_temporal::connect_client()
        .await
        .expect("connect to the dev server");
    let control_plane = TemporalJobControlPlane::new(client, 0);

    let dataset_id = unique_dataset_id("staged-finalize-failing");
    let outcome = control_plane
        .start_job(JobSubmission {
            dataset: public_dataset(&dataset_id),
            kind: JobKind::Conversion,
            // The abc_to_lerobot discriminator routes this staged conversion
            // to the gpu-media class queue no sibling test's worker polls.
            spec: serde_json::json!({"converter": {"converter": "abc_to_lerobot"}}),
            actor: "dev-server-smoke".to_owned(),
        })
        .await
        .expect("start the staged conversion");

    let worker_exit_receiver = spawn_worker_thread(
        WorkerClass::GpuMedia,
        1,
        WorkerLifecycleBounds {
            max_jobs: None,
            idle_timeout: Some(Duration::from_secs(10)),
        },
    );

    let job_view = wait_for_terminal(&control_plane, outcome.job_id()).await;
    assert_eq!(job_view.status(), JobStatus::Failed);
    assert!(
        job_view
            .error()
            .is_some_and(|error| error.contains("finalize step failed")
                && error.contains("synthetic finalize failure")),
        "staged error names the failed finalize: {:?}",
        job_view.error()
    );

    // running_jobs returned to zero ⇒ the idle bound fires ⇒ run_worker
    // exits Ok — the invariant the leaked guard/slot broke in production.
    let run_outcome = tokio::task::spawn_blocking(move || {
        worker_exit_receiver.recv_timeout(Duration::from_secs(30))
    })
    .await
    .expect("join the blocking receive")
    .expect("the worker must idle-exit after the terminal finalize failure");
    run_outcome.expect("idle-exit is a graceful Ok shutdown");
}

//! `pareto acquire`: durable source acquisition before format conversion.

use std::path::Path;

use anyhow::Context;
use serde::Deserialize;
use pareto_acquisition::{MaterializationProgress, materialize_acquisition};

use crate::args::{
    AcquireArgs, AcquireOperationArgs, HuggingFaceAcquireArgs, MaterializeAcquisitionArgs,
};
use crate::commands::print_envelope;
use crate::context::CliContext;
use crate::contract::{EnvelopeKind, JobSubmittedData};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ExactFilesDocument {
    Array(Vec<String>),
    Object {
        files: Vec<String>,
        repo_id: Option<String>,
        revision: Option<String>,
    },
}

struct ExactFilesSelection {
    files: Vec<String>,
    repo_id: Option<String>,
    revision: Option<String>,
}

impl ExactFilesDocument {
    fn into_selection(self) -> ExactFilesSelection {
        match self {
            Self::Array(files) => ExactFilesSelection {
                files,
                repo_id: None,
                revision: None,
            },
            Self::Object {
                files,
                repo_id,
                revision,
            } => ExactFilesSelection {
                files,
                repo_id,
                revision,
            },
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("materialization is worker-local; do not pass --server")]
struct MaterializationIsDirectOnly;

#[derive(Debug, thiserror::Error)]
#[error("acquisition is a durable job; pass --server or set PARETO_SERVER_URL")]
struct AcquisitionRequiresServer;

pub(crate) async fn run(args: AcquireArgs, context: &CliContext) -> anyhow::Result<()> {
    match args.operation {
        AcquireOperationArgs::HuggingFace(hugging_face_args) => {
            let Some(client) = context.server_client()? else {
                return Err(AcquisitionRequiresServer.into());
            };
            submit_hugging_face_acquisition(hugging_face_args, &client).await
        }
        AcquireOperationArgs::Materialize(materialize_args) => {
            if context.server_url.is_some() {
                return Err(MaterializationIsDirectOnly.into());
            }
            materialize_completed_acquisition(materialize_args).await
        }
    }
}

async fn submit_hugging_face_acquisition(
    args: HuggingFaceAcquireArgs,
    client: &crate::server_client::ServerClient,
) -> anyhow::Result<()> {
    let exact_files_selection = read_exact_files(&args.files_from)?;
    validate_planned_repo_id(&args.repo_id, exact_files_selection.repo_id.as_deref())?;
    let revision = resolve_revision(args.revision, exact_files_selection.revision)?;
    let destination = args.destination.to_str().with_context(|| {
        format!(
            "acquisition destination {} must be valid UTF-8",
            args.destination.display()
        )
    })?;
    let dataset = args.dataset.unwrap_or_else(|| args.acquisition_id.clone());
    let request = pareto_api_types::CreateAcquisitionJobRequest {
        dataset: dataset.clone(),
        acquisition_id: args.acquisition_id,
        repo_id: args.repo_id,
        repo_type: args.repo_type.to_api_dto(),
        revision,
        files: exact_files_selection.files,
        destination: destination.to_owned(),
        batch_size: Some(u32::try_from(args.batch_size).context("batch size is too large")?),
        max_download_workers: Some(
            u32::try_from(args.max_download_workers)
                .context("download worker count is too large")?,
        ),
        max_upload_workers: Some(
            u32::try_from(args.max_upload_workers).context("upload worker count is too large")?,
        ),
        xet_high_performance: Some(args.xet_high_performance),
    };
    let job_id = client.submit_acquisition(&request).await?;
    let submitted = JobSubmittedData {
        job_id: job_id.clone(),
        job_kind: "acquisition".to_owned(),
        dataset,
    };
    if args.json {
        print_envelope(EnvelopeKind::JobSubmitted, &submitted)?;
    } else {
        println!("acquisition job: {job_id}");
        println!("status: /api/jobs/{job_id}");
    }
    Ok(())
}

fn resolve_revision(
    explicit_revision: Option<String>,
    planned_revision: Option<String>,
) -> anyhow::Result<String> {
    Ok(match (explicit_revision, planned_revision) {
        (Some(explicit_revision), Some(planned_revision))
            if explicit_revision != planned_revision =>
        {
            anyhow::bail!(
                "exact-file plan targets revision {planned_revision:?}, not explicit revision {explicit_revision:?}"
            );
        }
        (Some(explicit_revision), _) => explicit_revision,
        (None, Some(planned_revision)) => planned_revision,
        (None, None) => "main".to_owned(),
    })
}

fn validate_planned_repo_id(repo_id: &str, planned_repo_id: Option<&str>) -> anyhow::Result<()> {
    if let Some(planned_repo_id) = planned_repo_id
        && planned_repo_id != repo_id
    {
        anyhow::bail!("exact-file plan targets repo {planned_repo_id:?}, not {repo_id:?}");
    }
    Ok(())
}

async fn materialize_completed_acquisition(args: MaterializeAcquisitionArgs) -> anyhow::Result<()> {
    let storage = open_storage(&args.source, "acquisition source")?;
    let summary = materialize_acquisition(
        &storage,
        &args.acquisition_id,
        &args.output_dir,
        args.max_concurrent_files,
        &report_materialization_progress,
    )
    .await?;
    if args.json {
        print_envelope(EnvelopeKind::MaterializationSummary, &summary)?;
    } else {
        println!("acquisition: {}", summary.acquisition_id);
        println!("revision: {}", summary.resolved_revision);
        println!("destination: {}", summary.destination);
        println!("files: {}", summary.total_files);
        println!("bytes: {}", summary.total_bytes);
        println!("reused files: {}", summary.already_materialized_files);
    }
    Ok(())
}

fn open_storage(path: &Path, label: &str) -> anyhow::Result<pareto_storage::Storage> {
    let storage_uri = path
        .to_str()
        .with_context(|| format!("{label} {} must be valid UTF-8", path.display()))?;
    let storage_root = pareto_storage::parse_storage_root(storage_uri)
        .with_context(|| format!("parsing {label} {storage_uri:?}"))?;
    pareto_storage::Storage::open(&storage_root, &pareto_storage::gcs_auth_from_env())
        .with_context(|| format!("opening {label} {storage_uri}"))
}

fn read_exact_files(path: &Path) -> anyhow::Result<ExactFilesSelection> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("reading exact file selection from {}", path.display()))?;
    let document: ExactFilesDocument = serde_json::from_slice(&bytes)
        .with_context(|| format!("parsing exact file selection from {}", path.display()))?;
    Ok(document.into_selection())
}

fn report_materialization_progress(progress: MaterializationProgress) {
    match progress {
        MaterializationProgress::Started {
            total_files,
            already_materialized_files,
        } => eprintln!(
            "materialization started: {total_files} files ({already_materialized_files} already local)"
        ),
        MaterializationProgress::FileMaterialized {
            materialized_files,
            total_files,
            materialized_bytes,
        } => eprintln!(
            "materialized {materialized_files}/{total_files} files ({materialized_bytes} bytes local)"
        ),
        MaterializationProgress::Finished {
            total_files,
            total_bytes,
            destination,
        } => eprintln!(
            "materialization complete: {total_files} files, {total_bytes} bytes at {destination}"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_file_document_accepts_array_and_named_shape() {
        let array: ExactFilesDocument = serde_json::from_str(r#"["a", "b"]"#).expect("array");
        let object: ExactFilesDocument =
            serde_json::from_str(r#"{"repo_id":"org/repo","revision":"main","files":["a","b"]}"#)
                .expect("object");
        assert_eq!(array.into_selection().files, vec!["a", "b"]);
        assert_eq!(object.into_selection().files, vec!["a", "b"]);
    }
}

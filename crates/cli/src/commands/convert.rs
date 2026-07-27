//! `pareto convert`: submit durable dataset normalization work.

use crate::args::{
    MediaConverterConversionArgs, ConvertArgs, ConverterArgs, PreparedCamerasArg,
    PreparedLerobotConversionArgs,
};
use crate::commands::print_envelope;
use crate::context::CliContext;
use crate::contract::{EnvelopeKind, JobSubmittedData};

#[derive(Debug, thiserror::Error)]
#[error("conversion is a durable worker job; pass --server or set PARETO_SERVER_URL")]
struct ConversionRequiresServer;

pub(crate) async fn run(args: ConvertArgs, context: &CliContext) -> anyhow::Result<()> {
    let Some(client) = context.server_client()? else {
        return Err(ConversionRequiresServer.into());
    };
    match args.converter {
        ConverterArgs::MediaConverter(conversion_args) => {
            submit_media_converter(conversion_args, &client).await
        }
        ConverterArgs::Prepared(conversion_args) => {
            submit_prepared_lerobot(conversion_args, &client).await
        }
    }
}

async fn submit_prepared_lerobot(
    args: PreparedLerobotConversionArgs,
    client: &crate::server_client::ServerClient,
) -> anyhow::Result<()> {
    let request = pareto_api_types::CreateConversionJobRequest {
        dataset: args.dataset.clone(),
        max_skipped_episodes: None,
        acquisition_id: args.acquisition_id,
        acquisition_source: args.acquisition_source,
        dataset_destination: args.destination,
        converter: pareto_api_types::DatasetConverterRequest::PreparedLerobotSubset {
            repository: args.repository,
            revision: args.revision,
            tasks: (!args.task.is_empty()).then_some(args.task),
            max_episodes_per_task: args.max_episodes_per_task,
            cameras: Some(match args.cameras {
                PreparedCamerasArg::AllRgb => pareto_api_types::PreparedCamerasRequest::AllRgb,
                PreparedCamerasArg::AllViews => pareto_api_types::PreparedCamerasRequest::AllViews,
            }),
            primary_camera: args.primary_camera,
            max_materialization_files: Some(args.max_materialization_files),
            max_publish_files: Some(args.max_publish_files),
        },
    };
    let job_id = client.submit_conversion(&request).await?;
    print_submission(job_id, args.dataset, args.json)
}

fn print_submission(job_id: String, dataset: String, json: bool) -> anyhow::Result<()> {
    let submitted = JobSubmittedData {
        job_id: job_id.clone(),
        job_kind: "conversion".to_owned(),
        dataset,
    };
    if json {
        print_envelope(EnvelopeKind::JobSubmitted, &submitted)?;
    } else {
        println!("conversion job: {job_id}");
        println!("status: /api/jobs/{job_id}");
    }
    Ok(())
}

async fn submit_media_converter(
    args: MediaConverterConversionArgs,
    client: &crate::server_client::ServerClient,
) -> anyhow::Result<()> {
    let request = pareto_api_types::CreateConversionJobRequest {
        dataset: args.dataset.clone(),
        max_skipped_episodes: None,
        acquisition_id: args.acquisition_id,
        acquisition_source: args.acquisition_source,
        dataset_destination: args.destination,
        converter: pareto_api_types::DatasetConverterRequest::MediaConverter {
            lerobot_repo_id: Some(args.lerobot_repo_id),
            robot_type: Some(args.robot_type),
            image_height: Some(args.image_height),
            image_width: Some(args.image_width),
            worker_count: Some(args.workers),
            gpu_count: args.gpu_count,
            gpu_constant_quality: Some(args.gpu_constant_quality),
            gpu_preset: Some(args.gpu_preset),
            gpu_batch_size: Some(args.gpu_batch_size),
        },
    };
    let job_id = client.submit_conversion(&request).await?;
    print_submission(job_id, args.dataset, args.json)
}

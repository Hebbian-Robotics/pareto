//! `pareto index`: build a search index for a dataset.
//!
//! Direct mode runs the indexing pipeline in-process; proxy mode registers
//! the dataset via `POST /api/datasets` and follows the server's SSE progress
//! stream. Progress goes to stderr in both modes; `--json` prints one
//! `index_report` envelope on stdout.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Context;
use pareto_index::{
    BackfillOutcome, BackfillSpec, EpisodeBackfillScope, EpisodeSampleSpec,
    GPU_DECODE_CONCURRENCY_ENV_VAR, GPU_DECODE_URL_ENV_VAR, GpuDecodeConfig, IndexConfig,
    IndexProgress, OpenedIndex, RRD_EXPORT_CMD_ENV_VAR, RRD_EXPORT_ENV_VAR,
    RrdExportEnvironmentSetting, RrdExportSettings, ValidatedIndexConfig, build_dir_for_nanos,
    build_index, publish_build, read_active_snapshot, resolve_gpu_service_configs,
};

use crate::args::IndexArgs;
use crate::commands::{
    announce_embedding_provider, open_dataset, open_index_storage, print_envelope,
    resolve_index_dir,
};
use crate::context::CliContext;
use crate::contract::{EnvelopeKind, IndexReportData};
use crate::server_client::{ServerClient, ServerProgressEvent};

/// Env var overriding the embedding concurrency for `pareto index`; the
/// `--embed-concurrency` flag wins over it (flag > env > the library default
/// of 8).
pub(crate) const PARETO_EMBED_CONCURRENCY_ENV_VAR: &str = "PARETO_EMBED_CONCURRENCY";

/// Env var overriding the media-stage pair concurrency for `pareto index`; the
/// `--media-concurrency` flag wins over it (flag > env > the library default
/// of half the cores).
pub(crate) const PARETO_MEDIA_CONCURRENCY_ENV_VAR: &str = "PARETO_MEDIA_CONCURRENCY";
const PENDING_DIRECT_BUILD_FILE_NAME: &str = "pending-direct-build.json";

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct PendingDirectBuild {
    build_dir: String,
}

struct PreparedDirectBuild {
    expected_active_build: pareto_index::ActiveBuildSnapshot,
    build_dir: String,
    storage: pareto_storage::Storage,
}

pub(crate) async fn run(args: IndexArgs, context: &CliContext) -> anyhow::Result<()> {
    let embed_concurrency = resolve_concurrency_knob(
        args.embed_concurrency,
        std::env::var(PARETO_EMBED_CONCURRENCY_ENV_VAR)
            .ok()
            .as_deref(),
        PARETO_EMBED_CONCURRENCY_ENV_VAR,
    )?;
    let media_concurrency = resolve_concurrency_knob(
        args.media_concurrency,
        std::env::var(PARETO_MEDIA_CONCURRENCY_ENV_VAR)
            .ok()
            .as_deref(),
        PARETO_MEDIA_CONCURRENCY_ENV_VAR,
    )?;
    let report = if let Some(client) = context.server_client()? {
        index_via_server(&args, embed_concurrency, media_concurrency, &client).await?
    } else {
        let direct_gpu_decode_config = resolve_gpu_service_configs(
            std::env::var(GPU_DECODE_URL_ENV_VAR).ok().as_deref(),
            std::env::var(GPU_DECODE_CONCURRENCY_ENV_VAR)
                .ok()
                .as_deref(),
        )
        .context("resolving GPU service ingest configuration")?;
        Box::pin(index_directly(
            &args,
            embed_concurrency,
            media_concurrency,
            direct_gpu_decode_config,
        ))
        .await?
    };

    eprintln!(
        "indexed {} episodes, {} frames{}",
        report.episodes,
        report.frames_indexed,
        report
            .index_dir
            .as_deref()
            .map_or_else(String::new, |index_dir| format!(" -> {index_dir}")),
    );
    if args.json {
        print_envelope(EnvelopeKind::IndexReport, &report)?;
    }
    Ok(())
}

/// Resolves a concurrency knob shared by `--embed-concurrency` and
/// `--media-concurrency`: the flag wins over the named env var; a blank env
/// value counts as unset. `None` means "unset" — the library default applies
/// downstream (an omitted knob is no behavior change for existing callers).
/// The `>= 1` requirement is left to the shared `== 0` config check (direct
/// mode) / the server's register validation (proxy mode), so a `0` flows
/// through unchanged and that single check owns the error.
///
/// # Errors
///
/// Returns an error only when the env var is set to a non-integer.
fn resolve_concurrency_knob(
    flag_value: Option<u32>,
    env_value: Option<&str>,
    env_var_name: &str,
) -> anyhow::Result<Option<u32>> {
    if let Some(flag_value) = flag_value {
        return Ok(Some(flag_value));
    }
    let Some(trimmed_env) = env_value.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    let parsed = trimmed_env.parse::<u32>().with_context(|| {
        format!("{env_var_name} must be a positive integer, got {trimmed_env:?}")
    })?;
    Ok(Some(parsed))
}

/// Direct mode: the full pipeline in-process.
async fn index_directly(
    args: &IndexArgs,
    embed_concurrency: Option<u32>,
    media_concurrency: Option<u32>,
    gpu_decode_config: Option<GpuDecodeConfig>,
) -> anyhow::Result<IndexReportData> {
    let index_location = resolve_index_dir(&args.dataset_path, args.index_dir.as_deref());
    let storage = open_index_storage(&index_location)?;
    let prepared_direct_build = prepare_direct_build(&storage, args.overwrite).await?;
    let direct_build_storage = prepared_direct_build.storage.clone();
    let direct_build_dir = prepared_direct_build.build_dir;
    let expected_active_build = prepared_direct_build.expected_active_build;
    let provider = pareto_embed::provider_from_env()
        .await
        .context("selecting embedding provider")?;
    announce_embedding_provider(provider.as_ref());

    tokio::task::spawn_blocking(pareto_media::ensure_ffmpeg)
        .await
        .context("ffmpeg setup task failed")?
        .context("preparing ffmpeg")?;

    let dataset = open_dataset(args.dataset_path.clone()).await?;

    let mut config = IndexConfig::new();
    config.sample_fps = args.fps;
    config.frame_max_dim = args.max_dim;
    config.preview_heights = args.preview_heights.clone();
    config.preview_crf = args.preview_crf;
    config.cameras = args.cameras.clone();
    config.episodes = args
        .episodes
        .as_ref()
        .map(|episodes_spec| episodes_spec.0.clone());
    config.episode_sample = resolve_episode_sample(args)?;
    let index_rrd_backfill = resolve_index_rrd_backfill(
        args.rrd_export,
        std::env::var(RRD_EXPORT_ENV_VAR).ok().as_deref(),
        std::env::var(RRD_EXPORT_CMD_ENV_VAR).ok().as_deref(),
    )?;
    // An omitted knob keeps the library default; a `0` (flag or env) flows
    // through to `build_index`'s `== 0` config checks.
    if let Some(embed_concurrency) = embed_concurrency {
        config.embed_concurrency =
            usize::try_from(embed_concurrency).expect("a u32 concurrency fits usize");
    }
    if let Some(media_concurrency) = media_concurrency {
        config.media_concurrency =
            usize::try_from(media_concurrency).expect("a u32 concurrency fits usize");
    }
    config.gpu_decode = gpu_decode_config;
    config.overwrite = false;

    let config = ValidatedIndexConfig::try_from(config)?;
    let progress_printer = ProgressPrinter::default();
    let report = build_index(
        &dataset,
        provider,
        &direct_build_storage,
        &config,
        &|progress_event| {
            progress_printer.print_library_event(&progress_event);
        },
    )
    .await
    .context("building index")?;
    publish_build(&storage, &direct_build_dir, &expected_active_build)
        .await
        .context("publishing direct index build")?;
    storage
        .delete(PENDING_DIRECT_BUILD_FILE_NAME)
        .await
        .context("clearing completed direct-build state")?;
    let rrd_written =
        materialize_direct_post_index_artifacts(&storage, &dataset, index_rrd_backfill).await;

    Ok(IndexReportData {
        dataset_id: None,
        index_dir: Some(index_location.display().to_string()),
        episodes: report.episodes,
        frames_indexed: report.frames_indexed,
        previews_written: Some(report.previews_written),
        rrd_written,
        elapsed_secs: Some(report.elapsed_secs),
    })
}

async fn prepare_direct_build(
    storage: &pareto_storage::Storage,
    overwrite: bool,
) -> anyhow::Result<PreparedDirectBuild> {
    let expected_active_build = read_active_snapshot(storage)
        .await
        .context("reading the active index publication")?;
    let pending_direct_build = storage
        .get_json::<PendingDirectBuild>(PENDING_DIRECT_BUILD_FILE_NAME)
        .await
        .context("reading pending direct-build state")?;
    // An interrupted direct build resumes AUTOMATICALLY off its durable
    // chunk markers; --overwrite abandons it and starts fresh.
    let interrupted_build_dir = pending_direct_build.as_ref().and_then(|pending| {
        let already_active = expected_active_build
            .pointer
            .as_ref()
            .is_some_and(|pointer| pointer.build_dir == pending.build_dir);
        (!overwrite && !already_active).then(|| pending.build_dir.clone())
    });
    let build_dir = if let Some(interrupted_build_dir) = interrupted_build_dir {
        tracing::info!(
            build_dir = %interrupted_build_dir,
            "resuming the interrupted direct build off its chunk markers"
        );
        interrupted_build_dir
    } else {
        anyhow::ensure!(
            overwrite || expected_active_build.pointer.is_none(),
            "the index already has an active build; pass --overwrite to replace it"
        );
        if overwrite
            && let Some(abandoned_build) = pending_direct_build
            && expected_active_build
                .pointer
                .as_ref()
                .is_none_or(|pointer| pointer.build_dir != abandoned_build.build_dir)
        {
            storage
                .delete_prefix(&abandoned_build.build_dir)
                .await
                .context("deleting the abandoned direct build")?;
        }
        let unix_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .context("system clock is before the Unix epoch")?
            .as_nanos();
        let build_dir = build_dir_for_nanos(unix_nanos);
        storage
            .put_json_atomically(
                PENDING_DIRECT_BUILD_FILE_NAME,
                &PendingDirectBuild {
                    build_dir: build_dir.clone(),
                },
            )
            .await
            .context("recording pending direct-build state")?;
        build_dir
    };
    Ok(PreparedDirectBuild {
        storage: storage.child(&build_dir),
        expected_active_build,
        build_dir,
    })
}

/// Best-effort post-publication artifacts for direct indexing. RRD generation
/// deliberately enters through the same typed backfill executor as the
/// standalone CLI and durable worker paths.
async fn materialize_direct_post_index_artifacts(
    storage: &pareto_storage::Storage,
    dataset: &pareto_lerobot::Dataset,
    index_rrd_backfill: IndexRrdBackfill,
) -> Option<u64> {
    // Precompute the consistency sidecar so `pareto consistency` and the serve
    // path read cached JSON instead of rescanning parquet. A sidecar failure
    // must not fail an otherwise-good build.
    match OpenedIndex::open(storage.clone()).await {
        Ok(built_index) => {
            if let Err(sidecar_error) =
                pareto_analytics::refresh_consistency_sidecar(&built_index, dataset).await
            {
                tracing::warn!(%sidecar_error, "failed to precompute the consistency sidecar");
            }
        }
        Err(open_error) => {
            tracing::warn!(%open_error, "could not reopen the fresh index to precompute consistency");
        }
    }

    let IndexRrdBackfill::Enabled { command_override } = index_rrd_backfill else {
        return None;
    };
    let rrd_operation = BackfillSpec::Rrd {
        scope: EpisodeBackfillScope::All,
        rrd_export_command_override: command_override,
    };
    let rrd_result = async {
        let active_snapshot = pareto_index::read_active_snapshot(storage).await?;
        pareto_index::execute_backfill(storage, &active_snapshot, Some(dataset), &rrd_operation)
            .await
    }
    .await;
    match rrd_result {
        Ok(BackfillOutcome::Rrd(rrd_outcome)) => Some(rrd_outcome.recordings_written),
        Ok(unexpected_outcome) => {
            tracing::warn!(
                ?unexpected_outcome,
                "RRD backfill returned an unexpected artifact outcome"
            );
            Some(0)
        }
        Err(rrd_error) => {
            tracing::warn!(%rrd_error, "failed to backfill Rerun recording sidecars");
            Some(0)
        }
    }
}

/// Resolves the post-publication RRD backfill: enabled by the `--rrd-export`
/// compatibility flag OR a truthy [`RRD_EXPORT_ENV_VAR`]; the exporter command
/// comes from [`RRD_EXPORT_CMD_ENV_VAR`] (default: `rrd-export` on `PATH`).
/// `None` (neither source enables it) skips the backfill entirely.
#[derive(Debug, Clone, PartialEq, Eq)]
enum IndexRrdBackfill {
    Disabled,
    Enabled { command_override: Option<String> },
}

fn resolve_index_rrd_backfill(
    flag_enabled: bool,
    env_enable_value: Option<&str>,
    env_command_value: Option<&str>,
) -> anyhow::Result<IndexRrdBackfill> {
    let environment_enables_backfill = if flag_enabled {
        false
    } else {
        match RrdExportSettings::parse_environment_setting(env_enable_value) {
            RrdExportEnvironmentSetting::Disabled => false,
            RrdExportEnvironmentSetting::Enabled => true,
            RrdExportEnvironmentSetting::Unknown { raw_value } => {
                anyhow::bail!(
                    "{RRD_EXPORT_ENV_VAR} must be one of 0, 1, false, or true, got {raw_value:?}"
                );
            }
        }
    };
    if !flag_enabled && !environment_enables_backfill {
        return Ok(IndexRrdBackfill::Disabled);
    }
    Ok(IndexRrdBackfill::Enabled {
        command_override: env_command_value.map(str::to_owned),
    })
}

/// Builds the optional index-time sample spec from `--max-episodes`/`--sample`:
/// `None` when no cap was requested (index everything), else a validated spec
/// (`--max-episodes` must be at least 1). Shared shape with the server's
/// the server registration parser, keeping direct and proxy modes consistent.
fn resolve_episode_sample(args: &IndexArgs) -> anyhow::Result<Option<EpisodeSampleSpec>> {
    // A per-task cap takes precedence: it is a distinct sampling mode (keep at
    // most N per task/instruction), not a distribution of --max-episodes.
    if let Some(max_per_task) = args.max_episodes_per_task {
        let spec = EpisodeSampleSpec::per_task(
            usize::try_from(max_per_task).expect("a u32 per-task cap fits usize"),
        )
        .context("invalid --max-episodes-per-task")?;
        return Ok(Some(spec));
    }
    let Some(max_episodes) = args.max_episodes else {
        return Ok(None);
    };
    let spec = EpisodeSampleSpec::new(
        usize::try_from(max_episodes).expect("a u32 episode cap fits usize"),
        args.sample.to_index_strategy(),
    )
    .context("invalid --max-episodes")?;
    Ok(Some(spec))
}

/// Proxy mode: register on the server, stream its SSE progress to stderr.
async fn index_via_server(
    args: &IndexArgs,
    embed_concurrency: Option<u32>,
    media_concurrency: Option<u32>,
    client: &ServerClient,
) -> anyhow::Result<IndexReportData> {
    anyhow::ensure!(
        args.index_dir.is_none(),
        "--index-dir cannot be used with --server: the server manages its own index directories"
    );
    anyhow::ensure!(
        !args.rrd_export,
        "--rrd-export cannot be used with --server: the RRD backfill is a server deployment \
         concern, scheduled by setting PARETO_RRD_EXPORT=1 in the server's environment"
    );

    let dataset_path = args
        .dataset_path
        .to_str()
        .context("dataset path must be valid UTF-8 to send to the server")?;
    let progress_printer = ProgressPrinter::default();
    let outcome = client
        .register_and_index(
            pareto_api_types::RegisterDatasetRequest {
                path: dataset_path.to_owned(),
                name: args.name.clone(),
                sample_fps: Some(args.fps),
                frame_max_dim: Some(args.max_dim),
                preview_heights: Some(args.preview_heights.clone()),
                preview_crf: Some(args.preview_crf),
                cameras: args.cameras.clone(),
                episodes: args
                    .episodes
                    .as_ref()
                    .map(|episodes_spec| episodes_spec.0.clone()),
                max_episodes: args.max_episodes,
                sample: Some(args.sample.to_api_dto()),
                max_episodes_per_task: args.max_episodes_per_task,
                embed_concurrency,
                media_concurrency,
                overwrite: Some(args.overwrite),
            },
            |server_event| progress_printer.print_server_event(server_event),
        )
        .await?;

    Ok(IndexReportData {
        dataset_id: Some(outcome.dataset_id),
        index_dir: None,
        episodes: outcome.episodes,
        frames_indexed: outcome.frames_indexed,
        previews_written: None,
        rrd_written: None,
        elapsed_secs: None,
    })
}

/// Streams single-line progress updates to stderr; the formatting logic is
/// shared between the direct pipeline callback and the server SSE stream.
///
/// `frames_total_estimate` is an UPPER BOUND (`sum(ceil(duration * fps))`);
/// the final frame count can fall a few frames short of it, so it is rendered
/// as `~N` and never treated as a completion criterion.
#[derive(Default)]
pub(crate) struct ProgressPrinter {
    episodes_total: AtomicU32,
    episodes_done: AtomicU32,
    frames_done: AtomicU64,
}

impl ProgressPrinter {
    fn print_library_event(&self, progress_event: &IndexProgress) {
        match progress_event {
            IndexProgress::Started {
                total_episodes,
                cameras,
            } => self.on_started(*total_episodes, cameras),
            IndexProgress::EpisodeStarted { episode_index } => {
                tracing::debug!(episode_index, "episode started");
            }
            IndexProgress::FramesEmbedded {
                frames_done,
                frames_total_estimate,
            } => self.on_frames_embedded(*frames_done, *frames_total_estimate),
            IndexProgress::EpisodeFinished {
                episode_index,
                frames,
            } => {
                tracing::debug!(episode_index, frames, "episode finished");
                self.on_episode_finished();
            }
            IndexProgress::Finished { frames_indexed } => self.on_finished(*frames_indexed),
        }
    }

    /// The proxy-side twin of [`ProgressPrinter::print_library_event`],
    /// working on the parsed SSE payloads.
    pub(crate) fn print_server_event(&self, server_event: &ServerProgressEvent) {
        match server_event {
            ServerProgressEvent::Progress(payload) => self.print_server_progress_payload(payload),
            ServerProgressEvent::Status { status, .. } => {
                eprintln!("server dataset status: {status}");
            }
            // Terminal failures become errors in the client; nothing to print.
            ServerProgressEvent::Failed { .. } => {}
            ServerProgressEvent::Unknown { event_type, .. } => {
                tracing::warn!(event_type, "unknown server progress event; ignoring it");
            }
        }
    }

    fn print_server_progress_payload(&self, payload: &pareto_api_types::IndexProgressDto) {
        match payload {
            pareto_api_types::IndexProgressDto::Started {
                total_episodes,
                cameras,
            } => self.on_started(*total_episodes, cameras),
            pareto_api_types::IndexProgressDto::EpisodeStarted { episode_index } => {
                tracing::debug!(episode_index, "episode started");
            }
            pareto_api_types::IndexProgressDto::FramesEmbedded {
                frames_done,
                frames_total_estimate,
            } => self.on_frames_embedded(*frames_done, *frames_total_estimate),
            pareto_api_types::IndexProgressDto::EpisodeFinished {
                episode_index,
                frames,
            } => {
                tracing::debug!(episode_index, frames, "episode finished");
                self.on_episode_finished();
            }
            pareto_api_types::IndexProgressDto::Finished { frames_indexed } => {
                self.on_finished(*frames_indexed);
            }
        }
    }

    fn on_started(&self, total_episodes: u32, cameras: &[String]) {
        self.episodes_total.store(total_episodes, Ordering::Relaxed);
        eprintln!(
            "indexing {total_episodes} episodes, cameras: {}",
            cameras.join(", ")
        );
    }

    fn on_frames_embedded(&self, frames_done: u64, frames_total_estimate: u64) {
        self.frames_done.store(frames_done, Ordering::Relaxed);
        let episodes_done = self.episodes_done.load(Ordering::Relaxed);
        let episodes_total = self.episodes_total.load(Ordering::Relaxed);
        eprint!(
            "\repisodes {episodes_done}/{episodes_total}  \
             frames {frames_done}/~{frames_total_estimate}   "
        );
    }

    fn on_episode_finished(&self) {
        self.episodes_done.fetch_add(1, Ordering::Relaxed);
    }

    fn on_finished(&self, frames_indexed: u64) {
        let episodes_total = self.episodes_total.load(Ordering::Relaxed);
        eprintln!(
            "\repisodes {episodes_total}/{episodes_total}  \
             frames {frames_indexed} embedded          "
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrency_knob_flag_wins_over_the_environment_variable() {
        let resolved =
            resolve_concurrency_knob(Some(16), Some("4"), PARETO_EMBED_CONCURRENCY_ENV_VAR)
                .expect("flag resolves");
        assert_eq!(resolved, Some(16), "the flag must win over the env var");
    }

    #[test]
    fn concurrency_knob_falls_back_to_the_environment_variable() {
        let resolved =
            resolve_concurrency_knob(None, Some(" 4 "), PARETO_MEDIA_CONCURRENCY_ENV_VAR)
                .expect("env resolves");
        assert_eq!(
            resolved,
            Some(4),
            "a set env var applies when no flag is given (and is trimmed)"
        );
    }

    #[test]
    fn concurrency_knob_is_unset_when_neither_flag_nor_a_nonblank_env_is_given() {
        assert_eq!(
            resolve_concurrency_knob(None, None, PARETO_EMBED_CONCURRENCY_ENV_VAR)
                .expect("no source resolves to None"),
            None,
            "no flag and no env means the library default applies downstream"
        );
        assert_eq!(
            resolve_concurrency_knob(None, Some("   "), PARETO_EMBED_CONCURRENCY_ENV_VAR)
                .expect("blank env resolves to None"),
            None,
            "a blank env value counts as unset"
        );
    }

    #[test]
    fn concurrency_knob_passes_a_zero_through_to_the_shared_check() {
        // A `0` is not rejected here; it flows through so the single
        // `== 0` config check (direct mode) / register validation (proxy
        // mode) owns the error.
        assert_eq!(
            resolve_concurrency_knob(Some(0), None, PARETO_EMBED_CONCURRENCY_ENV_VAR)
                .expect("zero flows"),
            Some(0)
        );
        assert_eq!(
            resolve_concurrency_knob(None, Some("0"), PARETO_MEDIA_CONCURRENCY_ENV_VAR)
                .expect("zero flows"),
            Some(0)
        );
    }

    #[test]
    fn concurrency_knob_rejects_a_non_integer_environment_variable() {
        assert!(
            resolve_concurrency_knob(None, Some("lots"), PARETO_EMBED_CONCURRENCY_ENV_VAR).is_err(),
            "a non-integer env var must be a hard error"
        );
    }

    #[test]
    fn rrd_export_is_disabled_unless_the_flag_or_a_truthy_env_enables_it() {
        assert!(
            matches!(
                resolve_index_rrd_backfill(false, None, None).expect("resolves"),
                IndexRrdBackfill::Disabled
            ),
            "neither source set means no export"
        );
        assert!(
            matches!(
                resolve_index_rrd_backfill(false, Some("0"), None).expect("resolves"),
                IndexRrdBackfill::Disabled
            ),
            "a falsy env value does not enable the export"
        );
        assert!(
            matches!(
                resolve_index_rrd_backfill(true, None, None).expect("resolves"),
                IndexRrdBackfill::Enabled {
                    command_override: None
                }
            ),
            "the flag alone enables the export"
        );
        assert!(
            matches!(
                resolve_index_rrd_backfill(false, Some("1"), None).expect("resolves"),
                IndexRrdBackfill::Enabled {
                    command_override: None
                }
            ),
            "a truthy env value alone enables the export"
        );
    }

    #[test]
    fn rrd_export_command_override_is_honored() {
        assert_eq!(
            resolve_index_rrd_backfill(true, None, Some("uv run rrd-export")).expect("resolves"),
            IndexRrdBackfill::Enabled {
                command_override: Some("uv run rrd-export".to_owned())
            }
        );
    }

    #[test]
    fn unknown_rrd_export_environment_value_is_rejected() {
        let error = resolve_index_rrd_backfill(false, Some("treu"), None)
            .expect_err("a misspelled setting must not silently disable RRD backfill");
        assert!(
            error.to_string().contains("treu"),
            "the invalid value must be visible in the error: {error}"
        );
    }

    #[test]
    fn rrd_export_flag_overrides_an_unknown_environment_value() {
        assert!(matches!(
            resolve_index_rrd_backfill(true, Some("treu"), None)
                .expect("the explicit flag enables RRD backfill"),
            IndexRrdBackfill::Enabled { .. }
        ));
    }
}

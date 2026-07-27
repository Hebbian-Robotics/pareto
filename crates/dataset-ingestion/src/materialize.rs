use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use serde::Serialize;
use serde_json::Value;
use pareto_lerobot::{Dataset, export_subset_preserving_packed_videos};

use crate::{
    DatasetIngestionError, PACKED_SUBSET_PLAN_SCHEMA_VERSION, PackedSubsetPlan, PlannedEpisode,
    SourceEpisodeInventory, SourceVideoSegment, inventory_dataset,
};

pub const PROVENANCE_RELATIVE_PATH: &str = "meta/pareto/provenance.json";
pub const EPISODE_ANNOTATIONS_RELATIVE_PATH: &str = "meta/pareto/episodes.parquet";

/// Observable result of a completed local packed-subset materialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaterializationReport {
    pub episodes_written: u32,
    pub frames_written: u64,
    pub source_data_files_read: usize,
    pub source_video_files_copied: usize,
}

/// Boundary-parsed proof that a serialized plan still describes the opened
/// source dataset exactly. File-writing code consumes this refined type rather
/// than trusting duplicated raw fields in the plan.
struct ValidatedPackedSubsetPlan<'plan> {
    plan: &'plan PackedSubsetPlan,
    source_episode_indices: Vec<u32>,
}

impl<'plan> ValidatedPackedSubsetPlan<'plan> {
    fn parse(
        dataset: &Dataset,
        plan: &'plan PackedSubsetPlan,
    ) -> Result<Self, DatasetIngestionError> {
        validate_plan_header(dataset, plan)?;
        let source_inventory = inventory_dataset(dataset)?;
        let source_episode_by_index: BTreeMap<u32, &SourceEpisodeInventory> = source_inventory
            .iter()
            .map(|source_episode| (source_episode.source_episode_index, source_episode))
            .collect();
        if source_episode_by_index.len() != source_inventory.len() {
            return Err(DatasetIngestionError::InvalidPlan {
                detail: "opened dataset inventory contains duplicate source episode indices"
                    .to_owned(),
            });
        }

        let mut source_episode_indices = Vec::with_capacity(plan.episodes.len());
        let mut recomputed_total_frames = 0_u64;
        let mut recomputed_data_files = BTreeSet::new();
        let mut recomputed_video_files: BTreeMap<String, BTreeSet<String>> = plan
            .retained_cameras
            .iter()
            .map(|camera| (camera.clone(), BTreeSet::new()))
            .collect();

        for (canonical_episode_position, planned_episode) in plan.episodes.iter().enumerate() {
            validate_planned_episode_index(canonical_episode_position, planned_episode)?;
            let source_episode = source_episode_by_index
                .get(&planned_episode.source_episode_index)
                .ok_or_else(|| DatasetIngestionError::InvalidPlan {
                    detail: format!(
                        "planned source episode {} is absent from the opened dataset",
                        planned_episode.source_episode_index
                    ),
                })?;
            validate_planned_episode_source_facts(
                planned_episode,
                source_episode,
                &plan.retained_cameras,
            )?;

            source_episode_indices.push(planned_episode.source_episode_index);
            recomputed_total_frames = recomputed_total_frames
                .checked_add(planned_episode.length_frames)
                .ok_or_else(|| DatasetIngestionError::InvalidPlan {
                    detail: "planned frame count exceeds u64 range".to_owned(),
                })?;
            recomputed_data_files.insert(planned_episode.source_data_file.clone());
            for (camera, segment) in &planned_episode.video_segments {
                recomputed_video_files
                    .get_mut(camera)
                    .expect("validated retained camera has a video-file set")
                    .insert(segment.source_file.clone());
            }
        }

        if source_episode_indices.iter().collect::<BTreeSet<_>>().len()
            != source_episode_indices.len()
        {
            return Err(DatasetIngestionError::InvalidPlan {
                detail: "plan contains duplicate source episode indices".to_owned(),
            });
        }
        if source_episode_indices
            .windows(2)
            .any(|adjacent| adjacent[0] >= adjacent[1])
        {
            return Err(DatasetIngestionError::InvalidPlan {
                detail: "plan source episode indices are not in deterministic ascending order"
                    .to_owned(),
            });
        }
        if recomputed_total_frames != plan.total_frames {
            return Err(DatasetIngestionError::InvalidPlan {
                detail: format!(
                    "plan total_frames is {}, but selected episodes contain {recomputed_total_frames}",
                    plan.total_frames
                ),
            });
        }
        if recomputed_data_files != plan.source_data_files_to_rewrite {
            return Err(DatasetIngestionError::InvalidPlan {
                detail: "plan data-file inventory does not match its episodes".to_owned(),
            });
        }
        if recomputed_video_files != plan.source_video_files_to_copy {
            return Err(DatasetIngestionError::InvalidPlan {
                detail: "plan video-file inventory does not match its episodes".to_owned(),
            });
        }

        Ok(Self {
            plan,
            source_episode_indices,
        })
    }

    fn retained_cameras(&self) -> &[String] {
        &self.plan.retained_cameras
    }
}

/// Materializes a validated plan into a local, self-contained `LeRobot` v3
/// subset without re-encoding video.
///
/// The standard dataset files are accompanied by a frozen JSON provenance
/// plan and a compact parquet annotation table. The writer adds a namespaced
/// `pareto` extension to `meta/info.json` declaring the primary camera and the
/// absence of recomputed source-global statistics.
///
/// # Errors
///
/// Returns [`DatasetIngestionError::InvalidPlan`] before writing when the plan
/// no longer matches the opened dataset. Export, parquet, JSON, and filesystem
/// failures propagate with context after the destination has been claimed.
pub fn materialize_packed_subset(
    dataset: &Dataset,
    plan: &PackedSubsetPlan,
    destination_root: &Path,
) -> Result<MaterializationReport, DatasetIngestionError> {
    let validated_plan = ValidatedPackedSubsetPlan::parse(dataset, plan)?;
    let export_episodes =
        pareto_lerobot::ExportEpisodes::try_from(validated_plan.source_episode_indices.clone())?;
    // Conversion materializes from a locally staged source dataset, so the
    // local-source proof applies; an object-store dataset would be a caller
    // bug surfaced here.
    let inputs_materialized = pareto_lerobot::ExportInputsMaterialized::for_local_source(dataset)?;
    let export_report = export_subset_preserving_packed_videos(
        dataset,
        &export_episodes,
        validated_plan.retained_cameras(),
        destination_root,
        inputs_materialized,
    )?;
    write_episode_annotations(destination_root, plan)?;
    write_pareto_info_extension(destination_root, plan)?;

    // Reopening exercises the same metadata invariants every downstream
    // registration/index build relies on before the output is reported done.
    let materialized_dataset = Dataset::open(destination_root)?;
    if materialized_dataset.episodes().len() != plan.episodes.len() {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "materialized dataset episode count differs from its plan".to_owned(),
        });
    }
    // The frozen provenance is also the local completion marker. Write it only
    // after every standard and Pareto-specific output has been validated, so a
    // preempted worker can distinguish a complete directory from partial
    // scratch without trusting file existence alone.
    write_frozen_provenance(destination_root, plan)?;

    Ok(MaterializationReport {
        episodes_written: export_report.episodes_written,
        frames_written: export_report.frames_written,
        source_data_files_read: plan.source_data_files_to_rewrite.len(),
        source_video_files_copied: plan
            .source_video_files_to_copy
            .values()
            .map(BTreeSet::len)
            .sum(),
    })
}

/// Materializes ONE contiguous episode range of a validated plan into
/// `destination_root` as final-shaped artifacts: the range's data parquet
/// at `data/chunk-000/file-{range_index:03}.parquet`, its episodes-metadata
/// file, and its packed videos at their source-relative (final) keys.
/// Frame rows keep SOURCE task indices, and every global index derives from
/// the plan, so concurrent ranges are fully independent. The caller
/// finalizes `meta/info.json`, `meta/tasks.parquet` (the SOURCE table,
/// verbatim), and the pareto sidecars once over all ranges with
/// [`finalize_packed_subset_meta`].
///
/// # Errors
///
/// Returns [`DatasetIngestionError::InvalidPlan`] before writing when the
/// plan no longer matches the opened dataset or the range is empty/out of
/// bounds; export failures propagate with context.
pub fn materialize_packed_subset_range(
    dataset: &Dataset,
    plan: &PackedSubsetPlan,
    range_index: u32,
    episode_positions: std::ops::Range<usize>,
    destination_root: &Path,
) -> Result<MaterializationReport, DatasetIngestionError> {
    let validated_plan = ValidatedPackedSubsetPlan::parse(dataset, plan)?;
    let range_episodes = plan
        .episodes
        .get(episode_positions.clone())
        .ok_or_else(|| DatasetIngestionError::InvalidPlan {
            detail: format!(
                "range {}..{} exceeds the plan's {}-episode selection",
                episode_positions.start,
                episode_positions.end,
                plan.episodes.len()
            ),
        })?;
    let Some(first_episode) = range_episodes.first() else {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "the episode range is empty; nothing to materialize".to_owned(),
        });
    };
    let frames_before: u64 = plan.episodes[..episode_positions.start]
        .iter()
        .map(|episode| episode.length_frames)
        .sum();
    let placement = pareto_lerobot::ExportRangePlacement {
        output_file_index: range_index,
        episode_index_base: first_episode.canonical_episode_index,
        frames_before,
    };
    let source_indices: Vec<u32> = range_episodes
        .iter()
        .map(|episode| episode.source_episode_index)
        .collect();
    let export_episodes = pareto_lerobot::ExportEpisodes::try_from(source_indices)?;
    let inputs_materialized = pareto_lerobot::ExportInputsMaterialized::for_local_source(dataset)?;
    let export_report = pareto_lerobot::export_episode_range_preserving_packed_videos(
        dataset,
        &export_episodes,
        validated_plan.retained_cameras(),
        destination_root,
        inputs_materialized,
        placement,
    )?;
    Ok(MaterializationReport {
        episodes_written: export_report.episodes_written,
        frames_written: export_report.frames_written,
        source_data_files_read: range_episodes
            .iter()
            .map(|episode| episode.source_data_file.as_str())
            .collect::<BTreeSet<_>>()
            .len(),
        source_video_files_copied: range_episodes
            .iter()
            .flat_map(|episode| {
                episode
                    .video_segments
                    .values()
                    .map(|segment| segment.source_file.as_str())
            })
            .collect::<BTreeSet<_>>()
            .len(),
    })
}

/// Writes the plan-derived finalization meta after every range landed: the
/// pareto annotations sidecar, the `meta/info.json` pareto extension, and
/// the frozen provenance LAST (the completion seal). `meta/info.json` and
/// `meta/tasks.parquet` must already exist at `destination_root` — the
/// caller writes info totals and copies the SOURCE task table verbatim,
/// matching the ranges' preserved task indices. The caller also owns any
/// reopen validation of the assembled dataset.
///
/// # Errors
///
/// Propagates parquet/JSON/filesystem failures with context.
pub fn finalize_packed_subset_meta(
    plan: &PackedSubsetPlan,
    destination_root: &Path,
) -> Result<(), DatasetIngestionError> {
    write_episode_annotations(destination_root, plan)?;
    write_pareto_info_extension(destination_root, plan)?;
    write_frozen_provenance(destination_root, plan)?;
    Ok(())
}

fn validate_plan_header(
    dataset: &Dataset,
    plan: &PackedSubsetPlan,
) -> Result<(), DatasetIngestionError> {
    if plan.schema_version != PACKED_SUBSET_PLAN_SCHEMA_VERSION {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: format!(
                "unsupported packed-subset plan schema {}",
                plan.schema_version
            ),
        });
    }
    if plan.episodes.is_empty() {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "packed-subset plan has no episodes".to_owned(),
        });
    }
    if plan.source_dataset.repository.trim().is_empty()
        || plan.source_dataset.revision.trim().is_empty()
    {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "plan source repository and revision must not be empty".to_owned(),
        });
    }
    if plan.selection_policy.trim().is_empty() {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "plan selection policy must not be empty".to_owned(),
        });
    }
    let retained_camera_set: BTreeSet<&str> =
        plan.retained_cameras.iter().map(String::as_str).collect();
    if retained_camera_set.is_empty() || retained_camera_set.len() != plan.retained_cameras.len() {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "plan retained cameras must be non-empty and unique".to_owned(),
        });
    }
    if !retained_camera_set.contains(plan.primary_camera.as_str()) {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "plan primary camera is not retained".to_owned(),
        });
    }
    let source_rgb_cameras: BTreeSet<String> =
        dataset.info().rgb_video_keys().into_iter().collect();
    if !source_rgb_cameras.contains(&plan.primary_camera) {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "plan primary camera is not a classified source RGB camera".to_owned(),
        });
    }
    // Retained views may be RGB or depth, never an unclassified feature.
    let mut classified_source_cameras = source_rgb_cameras;
    classified_source_cameras.extend(dataset.info().depth_video_keys());
    for retained_camera in &plan.retained_cameras {
        if !classified_source_cameras.contains(retained_camera) {
            return Err(DatasetIngestionError::InvalidPlan {
                detail: format!(
                    "plan camera {retained_camera:?} is not a classified source camera"
                ),
            });
        }
    }
    Ok(())
}

fn validate_planned_episode_index(
    canonical_episode_position: usize,
    planned_episode: &PlannedEpisode,
) -> Result<(), DatasetIngestionError> {
    let expected_canonical_episode_index =
        u32::try_from(canonical_episode_position).map_err(|_| {
            DatasetIngestionError::InvalidPlan {
                detail: "planned episode count exceeds u32 range".to_owned(),
            }
        })?;
    if planned_episode.canonical_episode_index != expected_canonical_episode_index {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: format!(
                "plan episode at position {canonical_episode_position} has canonical index {}",
                planned_episode.canonical_episode_index
            ),
        });
    }
    if planned_episode.annotation.task_family.trim().is_empty()
        || planned_episode.annotation.instruction.trim().is_empty()
    {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: format!(
                "planned episode {} has an empty family or instruction",
                planned_episode.canonical_episode_index
            ),
        });
    }
    Ok(())
}

fn validate_planned_episode_source_facts(
    planned_episode: &PlannedEpisode,
    source_episode: &SourceEpisodeInventory,
    retained_cameras: &[String],
) -> Result<(), DatasetIngestionError> {
    if planned_episode.length_frames != source_episode.length_frames
        || planned_episode.source_tasks != source_episode.source_tasks
        || planned_episode.source_dataset_from_index != source_episode.source_dataset_from_index
        || planned_episode.source_dataset_to_index != source_episode.source_dataset_to_index
        || planned_episode.source_data_chunk_index != source_episode.source_data_chunk_index
        || planned_episode.source_data_file_index != source_episode.source_data_file_index
        || planned_episode.source_data_file != source_episode.source_data_file
    {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: format!(
                "planned source facts for episode {} do not match the opened dataset",
                planned_episode.source_episode_index
            ),
        });
    }
    let planned_camera_set: BTreeSet<&str> = planned_episode
        .video_segments
        .keys()
        .map(String::as_str)
        .collect();
    let retained_camera_set: BTreeSet<&str> = retained_cameras.iter().map(String::as_str).collect();
    if planned_camera_set != retained_camera_set {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: format!(
                "planned episode {} does not contain exactly the retained cameras",
                planned_episode.source_episode_index
            ),
        });
    }
    for (camera, planned_segment) in &planned_episode.video_segments {
        let source_segment = source_episode.video_segments.get(camera).ok_or_else(|| {
            DatasetIngestionError::InvalidPlan {
                detail: format!(
                    "source episode {} has no segment for planned camera {camera:?}",
                    planned_episode.source_episode_index
                ),
            }
        })?;
        validate_planned_video_segment(
            planned_episode.source_episode_index,
            camera,
            planned_segment,
            source_segment,
        )?;
    }
    Ok(())
}

fn validate_planned_video_segment(
    source_episode_index: u32,
    camera: &str,
    planned_segment: &SourceVideoSegment,
    source_segment: &SourceVideoSegment,
) -> Result<(), DatasetIngestionError> {
    if planned_segment != source_segment {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: format!(
                "planned video segment for source episode {source_episode_index}, camera {camera:?} does not match the opened dataset"
            ),
        });
    }
    Ok(())
}

fn write_episode_annotations(
    destination_root: &Path,
    plan: &PackedSubsetPlan,
) -> Result<(), DatasetIngestionError> {
    let annotation_path = destination_root.join(EPISODE_ANNOTATIONS_RELATIVE_PATH);
    if let Some(parent) = annotation_path.parent() {
        fs::create_dir_all(parent).map_err(|source| DatasetIngestionError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let batch = RecordBatch::try_from_iter([
        (
            "episode_index",
            Arc::new(Int64Array::from_iter_values(
                plan.episodes
                    .iter()
                    .map(|episode| i64::from(episode.canonical_episode_index)),
            )) as ArrayRef,
        ),
        (
            "source_episode_index",
            Arc::new(Int64Array::from_iter_values(
                plan.episodes
                    .iter()
                    .map(|episode| i64::from(episode.source_episode_index)),
            )) as ArrayRef,
        ),
        (
            "task_family",
            Arc::new(StringArray::from_iter_values(
                plan.episodes
                    .iter()
                    .map(|episode| episode.annotation.task_family.as_str()),
            )) as ArrayRef,
        ),
        (
            "instruction",
            Arc::new(StringArray::from_iter_values(
                plan.episodes
                    .iter()
                    .map(|episode| episode.annotation.instruction.as_str()),
            )) as ArrayRef,
        ),
    ])?;
    let properties = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .build();
    let annotation_file =
        File::create(&annotation_path).map_err(|source| DatasetIngestionError::Io {
            path: annotation_path.clone(),
            source,
        })?;
    let mut writer = ArrowWriter::try_new(annotation_file, batch.schema(), Some(properties))
        .map_err(|source| DatasetIngestionError::Parquet {
            path: annotation_path.clone(),
            source,
        })?;
    writer
        .write(&batch)
        .map_err(|source| DatasetIngestionError::Parquet {
            path: annotation_path.clone(),
            source,
        })?;
    writer
        .close()
        .map_err(|source| DatasetIngestionError::Parquet {
            path: annotation_path,
            source,
        })?;
    Ok(())
}

fn write_frozen_provenance(
    destination_root: &Path,
    plan: &PackedSubsetPlan,
) -> Result<(), DatasetIngestionError> {
    let provenance_path = destination_root.join(PROVENANCE_RELATIVE_PATH);
    let provenance_json =
        serde_json::to_vec_pretty(plan).map_err(|source| DatasetIngestionError::Json {
            context: "serializing packed-subset provenance".to_owned(),
            source,
        })?;
    fs::write(&provenance_path, provenance_json).map_err(|source| DatasetIngestionError::Io {
        path: provenance_path,
        source,
    })
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum AggregateStatsStatus {
    NotComputedForSubset,
}

#[derive(Debug, Serialize)]
struct ParetoDatasetInfoExtension<'a> {
    schema_version: u32,
    primary_camera: &'a str,
    episode_annotations_path: &'static str,
    provenance_path: &'static str,
    aggregate_stats_status: AggregateStatsStatus,
}

fn write_pareto_info_extension(
    destination_root: &Path,
    plan: &PackedSubsetPlan,
) -> Result<(), DatasetIngestionError> {
    let info_path = destination_root.join("meta/info.json");
    let info_text = fs::read_to_string(&info_path).map_err(|source| DatasetIngestionError::Io {
        path: info_path.clone(),
        source,
    })?;
    let mut info_document: Value =
        serde_json::from_str(&info_text).map_err(|source| DatasetIngestionError::Json {
            context: "reading materialized info.json".to_owned(),
            source,
        })?;
    let info_object =
        info_document
            .as_object_mut()
            .ok_or_else(|| DatasetIngestionError::InvalidPlan {
                detail: "materialized info.json root is not an object".to_owned(),
            })?;
    let extension = ParetoDatasetInfoExtension {
        schema_version: 1,
        primary_camera: &plan.primary_camera,
        episode_annotations_path: EPISODE_ANNOTATIONS_RELATIVE_PATH,
        provenance_path: PROVENANCE_RELATIVE_PATH,
        aggregate_stats_status: AggregateStatsStatus::NotComputedForSubset,
    };
    info_object.insert(
        "pareto".to_owned(),
        serde_json::to_value(extension).map_err(|source| DatasetIngestionError::Json {
            context: "serializing Pareto info.json extension".to_owned(),
            source,
        })?,
    );
    let rewritten_info = serde_json::to_vec_pretty(&info_document).map_err(|source| {
        DatasetIngestionError::Json {
            context: "serializing materialized info.json".to_owned(),
            source,
        }
    })?;
    fs::write(&info_path, rewritten_info).map_err(|source| DatasetIngestionError::Io {
        path: info_path,
        source,
    })
}

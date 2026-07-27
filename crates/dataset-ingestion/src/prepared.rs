//! GENERIC prepared-subset planning: select episodes and camera views from
//! one already-packed `LeRobot` v3 source revision. No dataset-named logic —
//! the spec carries the source identity and the selection knobs, and the
//! planner composes the same inventory/plan core the named planners wrapped.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use pareto_lerobot::Dataset;

use crate::DatasetIngestionError;
use crate::packed_subset::{
    CameraSelection, CanonicalEpisodeAnnotation, DatasetAdapter, EpisodeSelection,
    PackedSubsetPlan, SourceDatasetRevision, SourceEpisodeInventory, build_packed_subset_plan,
    inventory_dataset,
};

/// Which episodes of the source a prepared conversion keeps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum PreparedEpisodeSelection {
    /// Every episode of the source revision.
    All,
    /// Every episode whose task list intersects the named tasks.
    Tasks { tasks: Vec<String> },
    /// At most `max_per_task` episodes from EACH task family, in source
    /// order (no global cap; task diversity is preserved).
    PerTaskCap { max_per_task: u32 },
}

/// Which camera views survive normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreparedCameraSelection {
    /// Every classified RGB camera.
    AllRgb,
    /// Every classified camera view, RGB and depth alike. The primary (and
    /// everything embeddable downstream) stays RGB.
    AllViews,
}

/// A generic prepared-subset specification: the immutable source revision
/// plus the selection knobs. Replaces the dataset-named planners.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedSubsetSpec {
    /// Hugging Face repository id of the packed source (e.g.
    /// `example-org/robot-dataset`).
    pub repository: String,
    /// Immutable source revision (commit hash) the plan pins.
    pub revision: String,
    /// Which episodes to keep.
    pub episodes: PreparedEpisodeSelection,
    /// Which camera views to keep.
    pub cameras: PreparedCameraSelection,
    /// Default display view; `None` = the source's first RGB camera.
    pub primary_camera: Option<String>,
}

/// Plans a generic prepared subset of `dataset` per `spec`.
///
/// # Errors
///
/// Returns [`DatasetIngestionError::InvalidPlan`] when the selection is
/// empty, a named task matches nothing, or the primary camera is not a
/// classified RGB camera.
pub fn plan_prepared_subset(
    dataset: &Dataset,
    spec: &PreparedSubsetSpec,
) -> Result<PackedSubsetPlan, DatasetIngestionError> {
    let source_inventory = inventory_dataset(dataset)?;
    let episode_selections = select_prepared_episodes(&source_inventory, &spec.episodes)?;
    let primary_camera = match &spec.primary_camera {
        Some(primary_camera) => primary_camera.clone(),
        None => dataset
            .info()
            .rgb_video_keys()
            .first()
            .cloned()
            .ok_or_else(|| DatasetIngestionError::InvalidPlan {
                detail: "the source has no classified RGB cameras".to_owned(),
            })?,
    };
    let camera_selection = match spec.cameras {
        PreparedCameraSelection::AllRgb => CameraSelection::all_rgb(dataset.info(), primary_camera),
        PreparedCameraSelection::AllViews => {
            CameraSelection::all_views(dataset.info(), primary_camera)
        }
    }?;
    build_packed_subset_plan(
        SourceDatasetRevision {
            repository: spec.repository.clone(),
            revision: spec.revision.clone(),
            adapter: DatasetAdapter::GenericLerobotV3,
        },
        selection_policy_text(&spec.episodes),
        &source_inventory,
        &episode_selections,
        &camera_selection,
    )
}

/// Human-readable provenance line recorded on the plan.
fn selection_policy_text(episodes: &PreparedEpisodeSelection) -> String {
    match episodes {
        PreparedEpisodeSelection::All => "all episodes of the source revision".to_owned(),
        PreparedEpisodeSelection::Tasks { tasks } => {
            format!("all episodes of {} named task(s)", tasks.len())
        }
        PreparedEpisodeSelection::PerTaskCap { max_per_task } => {
            format!("at most {max_per_task} episodes per task family, in source order")
        }
    }
}

/// The canonical search annotation of one source episode: multi-task
/// episodes join their tasks deterministically; the instruction is the
/// human-readable task text.
fn annotation_for(source_tasks: &[String]) -> CanonicalEpisodeAnnotation {
    let task_family = if source_tasks.is_empty() {
        "untasked".to_owned()
    } else {
        source_tasks.join("+")
    };
    let instruction = task_family.replace('_', " ");
    CanonicalEpisodeAnnotation {
        task_family,
        instruction,
    }
}

fn select_prepared_episodes(
    source_inventory: &[SourceEpisodeInventory],
    episodes: &PreparedEpisodeSelection,
) -> Result<Vec<EpisodeSelection>, DatasetIngestionError> {
    let selections: Vec<EpisodeSelection> = match episodes {
        PreparedEpisodeSelection::All => source_inventory
            .iter()
            .map(|episode| EpisodeSelection {
                source_episode_index: episode.source_episode_index,
                annotation: annotation_for(&episode.source_tasks),
            })
            .collect(),
        PreparedEpisodeSelection::Tasks { tasks } => {
            if tasks.is_empty() {
                return Err(DatasetIngestionError::InvalidPlan {
                    detail: "the task selection is empty; use mode \"all\" to keep every episode"
                        .to_owned(),
                });
            }
            let requested_tasks: BTreeSet<&str> = tasks.iter().map(String::as_str).collect();
            let mut matched_tasks: BTreeSet<&str> = BTreeSet::new();
            let selections: Vec<EpisodeSelection> = source_inventory
                .iter()
                .filter(|episode| {
                    let matches = episode
                        .source_tasks
                        .iter()
                        .any(|task| requested_tasks.contains(task.as_str()));
                    if matches {
                        for task in &episode.source_tasks {
                            if let Some(&requested) = requested_tasks.get(task.as_str()) {
                                matched_tasks.insert(requested);
                            }
                        }
                    }
                    matches
                })
                .map(|episode| EpisodeSelection {
                    source_episode_index: episode.source_episode_index,
                    annotation: annotation_for(&episode.source_tasks),
                })
                .collect();
            let unmatched: Vec<&str> = requested_tasks
                .difference(&matched_tasks)
                .copied()
                .collect();
            if !unmatched.is_empty() {
                return Err(DatasetIngestionError::InvalidPlan {
                    detail: format!(
                        "named task(s) match no source episode: {}",
                        unmatched.join(", ")
                    ),
                });
            }
            selections
        }
        PreparedEpisodeSelection::PerTaskCap { max_per_task } => {
            if *max_per_task == 0 {
                return Err(DatasetIngestionError::InvalidPlan {
                    detail: "max_per_task must be at least 1".to_owned(),
                });
            }
            let cap = *max_per_task as usize;
            let mut kept_per_family: BTreeMap<String, usize> = BTreeMap::new();
            source_inventory
                .iter()
                .filter_map(|episode| {
                    let annotation = annotation_for(&episode.source_tasks);
                    let kept = kept_per_family
                        .entry(annotation.task_family.clone())
                        .or_insert(0);
                    if *kept >= cap {
                        return None;
                    }
                    *kept += 1;
                    Some(EpisodeSelection {
                        source_episode_index: episode.source_episode_index,
                        annotation,
                    })
                })
                .collect()
        }
    };
    if selections.is_empty() {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "the episode selection is empty; nothing to convert".to_owned(),
        });
    }
    Ok(selections)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inventory_episode(index: u32, tasks: &[&str]) -> SourceEpisodeInventory {
        SourceEpisodeInventory {
            source_episode_index: index,
            length_frames: 10,
            source_tasks: tasks.iter().map(|task| (*task).to_owned()).collect(),
            source_dataset_from_index: u64::from(index) * 10,
            source_dataset_to_index: (u64::from(index) + 1) * 10,
            source_data_chunk_index: 0,
            source_data_file_index: 0,
            source_data_file: "data/chunk-000/file-000.parquet".to_owned(),
            video_segments: BTreeMap::new(),
        }
    }

    #[test]
    fn select_all_keeps_every_episode_with_task_derived_annotations() {
        let inventory = vec![
            inventory_episode(0, &["fold_the_cloth"]),
            inventory_episode(1, &[]),
        ];
        let selections =
            select_prepared_episodes(&inventory, &PreparedEpisodeSelection::All).expect("all");
        assert_eq!(selections.len(), 2);
        assert_eq!(selections[0].annotation.task_family, "fold_the_cloth");
        assert_eq!(selections[0].annotation.instruction, "fold the cloth");
        assert_eq!(selections[1].annotation.task_family, "untasked");
    }

    #[test]
    fn task_selection_errors_on_tasks_that_match_nothing() {
        let inventory = vec![inventory_episode(0, &["fold_the_cloth"])];
        let error = select_prepared_episodes(
            &inventory,
            &PreparedEpisodeSelection::Tasks {
                tasks: vec!["fold_the_cloth".to_owned(), "wash_the_dishes".to_owned()],
            },
        )
        .expect_err("unmatched task must fail loud");
        assert!(error.to_string().contains("wash_the_dishes"));
    }

    #[test]
    fn per_task_cap_keeps_source_order_and_every_family() {
        let inventory = vec![
            inventory_episode(0, &["a"]),
            inventory_episode(1, &["a"]),
            inventory_episode(2, &["b"]),
            inventory_episode(3, &["a"]),
        ];
        let selections = select_prepared_episodes(
            &inventory,
            &PreparedEpisodeSelection::PerTaskCap { max_per_task: 2 },
        )
        .expect("capped");
        let kept: Vec<u32> = selections
            .iter()
            .map(|selection| selection.source_episode_index)
            .collect();
        assert_eq!(kept, vec![0, 1, 2]);
    }

    #[test]
    fn empty_or_degenerate_selections_fail_loud() {
        let inventory = vec![inventory_episode(0, &["a"])];
        assert!(
            select_prepared_episodes(
                &inventory,
                &PreparedEpisodeSelection::Tasks { tasks: Vec::new() }
            )
            .is_err()
        );
        assert!(
            select_prepared_episodes(
                &inventory,
                &PreparedEpisodeSelection::PerTaskCap { max_per_task: 0 }
            )
            .is_err()
        );
        assert!(select_prepared_episodes(&[], &PreparedEpisodeSelection::All).is_err());
    }
}

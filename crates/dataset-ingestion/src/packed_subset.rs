use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use pareto_lerobot::{Dataset, DatasetInfo};

use crate::DatasetIngestionError;

/// Dataset-specific interpretation used to produce a canonical plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "name", rename_all = "snake_case")]
pub enum DatasetAdapter {
    GenericLerobotV3,
    /// Forward-compatible: preserves an adapter name from a saved plan that
    /// this binary does not know yet, so old binaries can read plans written
    /// by newer ones.
    Other(String),
}

/// Immutable identity of the published source used by a plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceDatasetRevision {
    pub repository: String,
    pub revision: String,
    pub adapter: DatasetAdapter,
}

/// Search-facing semantics kept separately from the source `LeRobot` task table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalEpisodeAnnotation {
    /// Stable normalized category used for balancing and faceted filtering.
    pub task_family: String,
    /// Natural-language instruction retained for display and text search.
    pub instruction: String,
}

/// One packed source-video segment referenced by an episode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceVideoSegment {
    pub source_file: String,
    pub chunk_index: u32,
    pub file_index: u32,
    pub from_timestamp: f64,
    pub to_timestamp: f64,
}

/// Source facts needed to select episodes and later rewrite packed metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceEpisodeInventory {
    pub source_episode_index: u32,
    pub length_frames: u64,
    pub source_tasks: Vec<String>,
    pub source_dataset_from_index: u64,
    pub source_dataset_to_index: u64,
    pub source_data_chunk_index: u32,
    pub source_data_file_index: u32,
    pub source_data_file: String,
    pub video_segments: BTreeMap<String, SourceVideoSegment>,
}

/// A requested source episode and its canonical search annotation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodeSelection {
    pub source_episode_index: u32,
    pub annotation: CanonicalEpisodeAnnotation,
}

/// Which source cameras survive normalization and which is the default view.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CameraSelection {
    retained_cameras: Vec<String>,
    primary_camera: String,
}

impl CameraSelection {
    /// Retains every classified RGB camera while naming an explicit primary.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetIngestionError::InvalidPlan`] when `primary_camera` is
    /// not one of the source's classified RGB cameras.
    pub fn all_rgb(
        dataset_info: &DatasetInfo,
        primary_camera: impl Into<String>,
    ) -> Result<Self, DatasetIngestionError> {
        Self::new(dataset_info.rgb_video_keys(), primary_camera)
    }

    /// Retains every classified camera — RGB and depth alike — while naming
    /// an explicit primary. The primary must be RGB: it is the default view
    /// consumers embed and render.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetIngestionError::InvalidPlan`] when `primary_camera` is
    /// not one of the source's classified RGB cameras.
    pub fn all_views(
        dataset_info: &DatasetInfo,
        primary_camera: impl Into<String>,
    ) -> Result<Self, DatasetIngestionError> {
        let primary_camera = primary_camera.into();
        if !dataset_info.rgb_video_keys().contains(&primary_camera) {
            return Err(DatasetIngestionError::InvalidPlan {
                detail: format!("primary camera {primary_camera:?} is not a classified RGB camera"),
            });
        }
        let mut retained_cameras = dataset_info.rgb_video_keys();
        retained_cameras.extend(dataset_info.depth_video_keys());
        Self::new(retained_cameras, primary_camera)
    }

    /// Retains only the named RGB camera.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetIngestionError::InvalidPlan`] when the camera is not a
    /// classified RGB feature of `dataset_info`.
    pub fn only_rgb(
        dataset_info: &DatasetInfo,
        primary_camera: impl Into<String>,
    ) -> Result<Self, DatasetIngestionError> {
        let primary_camera = primary_camera.into();
        if !dataset_info.rgb_video_keys().contains(&primary_camera) {
            return Err(DatasetIngestionError::InvalidPlan {
                detail: format!("primary camera {primary_camera:?} is not a classified RGB camera"),
            });
        }
        Self::new(vec![primary_camera.clone()], primary_camera)
    }

    /// Creates an explicit camera selection.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetIngestionError::InvalidPlan`] for an empty selection,
    /// duplicate retained cameras, or a primary camera that is not retained.
    pub fn new(
        retained_cameras: Vec<String>,
        primary_camera: impl Into<String>,
    ) -> Result<Self, DatasetIngestionError> {
        let primary_camera = primary_camera.into();
        if retained_cameras.is_empty() {
            return Err(DatasetIngestionError::InvalidPlan {
                detail: "at least one camera must be retained".to_owned(),
            });
        }
        let unique_camera_count = retained_cameras.iter().collect::<BTreeSet<_>>().len();
        if unique_camera_count != retained_cameras.len() {
            return Err(DatasetIngestionError::InvalidPlan {
                detail: "retained camera names must be unique".to_owned(),
            });
        }
        if !retained_cameras.contains(&primary_camera) {
            return Err(DatasetIngestionError::InvalidPlan {
                detail: format!("primary camera {primary_camera:?} is not retained"),
            });
        }
        Ok(Self {
            retained_cameras,
            primary_camera,
        })
    }

    #[must_use]
    pub fn retained_cameras(&self) -> &[String] {
        &self.retained_cameras
    }

    #[must_use]
    pub fn primary_camera(&self) -> &str {
        &self.primary_camera
    }
}

/// One canonical episode with enough source location data for a later writer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedEpisode {
    pub canonical_episode_index: u32,
    pub source_episode_index: u32,
    pub length_frames: u64,
    pub source_tasks: Vec<String>,
    pub annotation: CanonicalEpisodeAnnotation,
    pub source_dataset_from_index: u64,
    pub source_dataset_to_index: u64,
    pub source_data_chunk_index: u32,
    pub source_data_file_index: u32,
    pub source_data_file: String,
    pub video_segments: BTreeMap<String, SourceVideoSegment>,
}

/// Version 2 renamed `retained_rgb_cameras` to `retained_cameras`: retained
/// views may now include classified depth cameras (the primary stays RGB).
pub const PACKED_SUBSET_PLAN_SCHEMA_VERSION: u32 = 2;

/// Deterministic, serializable input to a future CPU normalization activity.
///
/// Data parquet objects are listed as rewrite inputs because selected rows and
/// episode indices must change. Video objects are listed as whole-file copies;
/// their selected episode timestamp ranges remain in [`Self::episodes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackedSubsetPlan {
    pub schema_version: u32,
    pub source_dataset: SourceDatasetRevision,
    pub selection_policy: String,
    pub retained_cameras: Vec<String>,
    pub primary_camera: String,
    pub episodes: Vec<PlannedEpisode>,
    pub total_frames: u64,
    pub source_data_files_to_rewrite: BTreeSet<String>,
    pub source_video_files_to_copy: BTreeMap<String, BTreeSet<String>>,
}

impl PackedSubsetPlan {
    /// Every packed payload object that must have been acquired before this
    /// plan can be materialized. Metadata files are intentionally excluded:
    /// [`Dataset::open`] validates those at the source-dataset boundary.
    #[must_use]
    pub fn required_packed_source_files(&self) -> BTreeSet<&str> {
        self.source_data_files_to_rewrite
            .iter()
            .map(String::as_str)
            .chain(
                self.source_video_files_to_copy
                    .values()
                    .flat_map(|source_files| source_files.iter().map(String::as_str)),
            )
            .collect()
    }
}

/// Builds a stable inventory without downloading packed data or video files.
///
/// # Errors
///
/// Returns a `LeRobot` metadata/path error if a source object's relative key
/// cannot be resolved.
pub fn inventory_dataset(
    dataset: &Dataset,
) -> Result<Vec<SourceEpisodeInventory>, DatasetIngestionError> {
    dataset
        .episodes()
        .iter()
        .map(|source_episode| {
            let video_segments = source_episode
                .video_segments
                .iter()
                .map(|(camera, segment)| {
                    Ok((
                        camera.clone(),
                        SourceVideoSegment {
                            source_file: dataset.video_segment_relative_key(segment)?,
                            chunk_index: segment.chunk_index,
                            file_index: segment.file_index,
                            from_timestamp: segment.from_timestamp,
                            to_timestamp: segment.to_timestamp,
                        },
                    ))
                })
                .collect::<Result<BTreeMap<_, _>, DatasetIngestionError>>()?;
            Ok(SourceEpisodeInventory {
                source_episode_index: source_episode.episode_index,
                length_frames: source_episode.length_frames,
                source_tasks: source_episode.tasks.clone(),
                source_dataset_from_index: source_episode.dataset_from_index,
                source_dataset_to_index: source_episode.dataset_to_index,
                source_data_chunk_index: source_episode.data_chunk_index,
                source_data_file_index: source_episode.data_file_index,
                source_data_file: dataset
                    .episode_data_relative_key(source_episode.episode_index)?,
                video_segments,
            })
        })
        .collect()
}

/// Re-indexes selected source episodes in source order and inventories every
/// packed object required to materialize them.
///
/// # Errors
///
/// Returns [`DatasetIngestionError::InvalidPlan`] for an empty selection,
/// duplicate or unknown episode indices, invalid annotations, or missing
/// selected-camera segments.
pub fn build_packed_subset_plan(
    source_dataset: SourceDatasetRevision,
    selection_policy: impl Into<String>,
    source_inventory: &[SourceEpisodeInventory],
    episode_selections: &[EpisodeSelection],
    camera_selection: &CameraSelection,
) -> Result<PackedSubsetPlan, DatasetIngestionError> {
    validate_source_revision(&source_dataset)?;
    let selection_policy = selection_policy.into();
    if selection_policy.trim().is_empty() {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "selection policy must not be empty".to_owned(),
        });
    }
    if episode_selections.is_empty() {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "at least one episode must be selected".to_owned(),
        });
    }

    let source_episode_by_index = index_source_inventory(source_inventory)?;
    let sorted_selections = sort_and_validate_episode_selections(episode_selections)?;

    let mut total_frames = 0_u64;
    let mut source_data_files_to_rewrite = BTreeSet::new();
    let mut source_video_files_to_copy: BTreeMap<String, BTreeSet<String>> = camera_selection
        .retained_cameras()
        .iter()
        .map(|camera| (camera.clone(), BTreeSet::new()))
        .collect();
    let mut episodes = Vec::with_capacity(sorted_selections.len());

    for (canonical_episode_position, selection) in sorted_selections.into_iter().enumerate() {
        validate_annotation(&selection.annotation, selection.source_episode_index)?;
        let source_episode = source_episode_by_index
            .get(&selection.source_episode_index)
            .ok_or_else(|| DatasetIngestionError::InvalidPlan {
                detail: format!(
                    "selected source episode {} is absent from the inventory",
                    selection.source_episode_index
                ),
            })?;
        let selected_video_segments = camera_selection
            .retained_cameras()
            .iter()
            .map(|camera| {
                let segment = source_episode.video_segments.get(camera).ok_or_else(|| {
                    DatasetIngestionError::InvalidPlan {
                        detail: format!(
                            "source episode {} has no segment for retained camera {camera:?}",
                            source_episode.source_episode_index
                        ),
                    }
                })?;
                Ok((camera.clone(), segment.clone()))
            })
            .collect::<Result<BTreeMap<_, _>, DatasetIngestionError>>()?;

        total_frames = total_frames
            .checked_add(source_episode.length_frames)
            .ok_or_else(|| DatasetIngestionError::InvalidPlan {
                detail: "selected frame count exceeds u64 range".to_owned(),
            })?;
        source_data_files_to_rewrite.insert(source_episode.source_data_file.clone());
        for (camera, segment) in &selected_video_segments {
            source_video_files_to_copy
                .get_mut(camera)
                .expect("every retained camera has a copy-file set")
                .insert(segment.source_file.clone());
        }

        let canonical_episode_index = u32::try_from(canonical_episode_position).map_err(|_| {
            DatasetIngestionError::InvalidPlan {
                detail: "selected episode count exceeds u32 range".to_owned(),
            }
        })?;
        episodes.push(PlannedEpisode {
            canonical_episode_index,
            source_episode_index: source_episode.source_episode_index,
            length_frames: source_episode.length_frames,
            source_tasks: source_episode.source_tasks.clone(),
            annotation: selection.annotation,
            source_dataset_from_index: source_episode.source_dataset_from_index,
            source_dataset_to_index: source_episode.source_dataset_to_index,
            source_data_chunk_index: source_episode.source_data_chunk_index,
            source_data_file_index: source_episode.source_data_file_index,
            source_data_file: source_episode.source_data_file.clone(),
            video_segments: selected_video_segments,
        });
    }

    Ok(PackedSubsetPlan {
        schema_version: PACKED_SUBSET_PLAN_SCHEMA_VERSION,
        source_dataset,
        selection_policy,
        retained_cameras: camera_selection.retained_cameras().to_vec(),
        primary_camera: camera_selection.primary_camera().to_owned(),
        episodes,
        total_frames,
        source_data_files_to_rewrite,
        source_video_files_to_copy,
    })
}

fn index_source_inventory(
    source_inventory: &[SourceEpisodeInventory],
) -> Result<BTreeMap<u32, &SourceEpisodeInventory>, DatasetIngestionError> {
    let source_episode_by_index: BTreeMap<u32, &SourceEpisodeInventory> = source_inventory
        .iter()
        .map(|episode| (episode.source_episode_index, episode))
        .collect();
    if source_episode_by_index.len() != source_inventory.len() {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "source inventory contains duplicate episode indices".to_owned(),
        });
    }
    Ok(source_episode_by_index)
}

fn sort_and_validate_episode_selections(
    episode_selections: &[EpisodeSelection],
) -> Result<Vec<EpisodeSelection>, DatasetIngestionError> {
    let mut sorted_selections = episode_selections.to_vec();
    sorted_selections.sort_by_key(|selection| selection.source_episode_index);
    if sorted_selections
        .windows(2)
        .any(|adjacent| adjacent[0].source_episode_index == adjacent[1].source_episode_index)
    {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "episode selection contains duplicate source episode indices".to_owned(),
        });
    }
    Ok(sorted_selections)
}

fn validate_source_revision(
    source_dataset: &SourceDatasetRevision,
) -> Result<(), DatasetIngestionError> {
    if source_dataset.repository.trim().is_empty() || source_dataset.revision.trim().is_empty() {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: "source repository and immutable revision must not be empty".to_owned(),
        });
    }
    Ok(())
}

fn validate_annotation(
    annotation: &CanonicalEpisodeAnnotation,
    source_episode_index: u32,
) -> Result<(), DatasetIngestionError> {
    if annotation.task_family.trim().is_empty() || annotation.instruction.trim().is_empty() {
        return Err(DatasetIngestionError::InvalidPlan {
            detail: format!(
                "source episode {source_episode_index} must have a non-empty task family and instruction"
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source_episode(
        source_episode_index: u32,
        source_data_file: &str,
        top_video_file: &str,
    ) -> SourceEpisodeInventory {
        SourceEpisodeInventory {
            source_episode_index,
            length_frames: 300,
            source_tasks: vec!["source task".to_owned()],
            source_dataset_from_index: u64::from(source_episode_index) * 300,
            source_dataset_to_index: (u64::from(source_episode_index) + 1) * 300,
            source_data_chunk_index: 0,
            source_data_file_index: source_episode_index / 10,
            source_data_file: source_data_file.to_owned(),
            video_segments: BTreeMap::from([(
                "top".to_owned(),
                SourceVideoSegment {
                    source_file: top_video_file.to_owned(),
                    chunk_index: 0,
                    file_index: source_episode_index / 10,
                    from_timestamp: f64::from(source_episode_index) * 10.0,
                    to_timestamp: (f64::from(source_episode_index) + 1.0) * 10.0,
                },
            )]),
        }
    }

    fn selection(source_episode_index: u32) -> EpisodeSelection {
        EpisodeSelection {
            source_episode_index,
            annotation: CanonicalEpisodeAnnotation {
                task_family: "family".to_owned(),
                instruction: format!("instruction {source_episode_index}"),
            },
        }
    }

    #[test]
    fn plan_reindexes_in_source_order_and_deduplicates_packed_files() {
        let inventory = vec![
            source_episode(2, "data/file-0.parquet", "videos/top/file-0.mp4"),
            source_episode(8, "data/file-0.parquet", "videos/top/file-0.mp4"),
            source_episode(12, "data/file-1.parquet", "videos/top/file-1.mp4"),
        ];
        let plan = build_packed_subset_plan(
            SourceDatasetRevision {
                repository: "owner/dataset".to_owned(),
                revision: "0123456789abcdef".to_owned(),
                adapter: DatasetAdapter::GenericLerobotV3,
            },
            "test policy",
            &inventory,
            &[selection(12), selection(2), selection(8)],
            &CameraSelection::new(vec!["top".to_owned()], "top").unwrap(),
        )
        .unwrap();

        assert_eq!(
            plan.episodes
                .iter()
                .map(|episode| (
                    episode.canonical_episode_index,
                    episode.source_episode_index
                ))
                .collect::<Vec<_>>(),
            vec![(0, 2), (1, 8), (2, 12)]
        );
        assert_eq!(plan.total_frames, 900);
        assert_eq!(plan.source_data_files_to_rewrite.len(), 2);
        assert_eq!(plan.source_video_files_to_copy["top"].len(), 2);
        assert_eq!(
            plan.required_packed_source_files(),
            BTreeSet::from([
                "data/file-0.parquet",
                "data/file-1.parquet",
                "videos/top/file-0.mp4",
                "videos/top/file-1.mp4",
            ])
        );
    }

    fn depth_and_rgb_dataset_info() -> DatasetInfo {
        DatasetInfo::parse_json(
            r#"{
                "codebase_version": "v3.0",
                "robot_type": null,
                "total_episodes": 1,
                "total_frames": 10,
                "total_tasks": 1,
                "fps": 30,
                "splits": { "train": "0:1" },
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "features": {
                    "rgb_top": {
                        "dtype": "video",
                        "shape": [8, 8, 3],
                        "info": { "is_depth_map": false, "video.codec": "av1" }
                    },
                    "depth_top": {
                        "dtype": "video",
                        "shape": [8, 8, 1],
                        "info": { "is_depth_map": true, "video.codec": "ffv1" }
                    }
                }
            }"#,
        )
        .expect("valid synthetic info")
    }

    #[test]
    fn all_views_retains_rgb_and_depth_with_an_rgb_primary() {
        let selection = CameraSelection::all_views(&depth_and_rgb_dataset_info(), "rgb_top")
            .expect("all views selection");
        assert_eq!(
            selection.retained_cameras(),
            &["rgb_top".to_owned(), "depth_top".to_owned()]
        );
        assert_eq!(selection.primary_camera(), "rgb_top");
    }

    #[test]
    fn all_views_rejects_a_depth_primary() {
        let error = CameraSelection::all_views(&depth_and_rgb_dataset_info(), "depth_top")
            .expect_err("a depth primary must be rejected");
        assert!(error.to_string().contains("not a classified RGB camera"));
    }

    #[test]
    fn duplicate_episode_selection_is_rejected() {
        let inventory = vec![source_episode(
            2,
            "data/file-0.parquet",
            "videos/top/file-0.mp4",
        )];
        let error = build_packed_subset_plan(
            SourceDatasetRevision {
                repository: "owner/dataset".to_owned(),
                revision: "0123456789abcdef".to_owned(),
                adapter: DatasetAdapter::GenericLerobotV3,
            },
            "test policy",
            &inventory,
            &[selection(2), selection(2)],
            &CameraSelection::new(vec!["top".to_owned()], "top").unwrap(),
        )
        .unwrap_err();

        assert!(error.to_string().contains("duplicate"));
    }
}

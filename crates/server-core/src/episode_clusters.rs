//! Pure derivation of a dataset's HDBSCAN cluster overview from in-RAM
//! episode metadata and its parsed representativeness ordering. The overview
//! is a function of inputs fixed for an opened index's lifetime, so
//! [`crate::state::OpenedDataset`] caches the unfiltered result; task/flag
//! filtered requests recompute through the same function.

use std::collections::BTreeMap;

use pareto_http_dto::dto::EpisodeBrowseRankingDto;
use pareto_index::{EpisodeMeta, OrderingMethod};

use crate::state::CachedEpisodeRepresentativeness;

/// One dataset-qualified HDBSCAN browse group. Within each dataset, dense
/// clusters are ordered by exploration order (their most representative
/// member's sequence position) and followed by the optional noise group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EpisodeClusterGroup {
    /// Episodes assigned to one detected dense cluster.
    Cluster {
        dataset_id: String,
        /// Non-negative HDBSCAN cluster label.
        cluster_id: u32,
        /// Matching episodes assigned to this cluster.
        episode_count: usize,
        /// Matching episode nearest the cluster centroid.
        representative_episode_index: u32,
        /// The task shared by every episode in this cluster (clustering is
        /// task-scoped, so a cluster never spans tasks). `None` when episode
        /// metadata carries no task labels.
        task: Option<String>,
    },
    /// Episodes HDBSCAN classified as noise rather than a dense cluster.
    Noise {
        dataset_id: String,
        /// Matching noise episodes.
        episode_count: usize,
        /// Matching noise episode nearest any detected cluster centroid.
        representative_episode_index: u32,
    },
}

/// The ordered cluster overview of one dataset's (possibly pre-filtered)
/// episode metadata: dense clusters ordered by their most representative
/// member's sequence position, then the noise group last. `None` when the
/// ordering sidecar was not produced by HDBSCAN.
#[must_use]
pub fn hdbscan_cluster_overview<'metadata>(
    dataset_id: &str,
    ordered_episode_metadata: impl IntoIterator<Item = &'metadata EpisodeMeta>,
    representativeness: &CachedEpisodeRepresentativeness,
) -> Option<Vec<EpisodeClusterGroup>> {
    if representativeness.method() != OrderingMethod::HdbscanV1 {
        return None;
    }
    Some(accumulate_hdbscan_cluster_groups(
        dataset_id,
        ordered_episode_metadata,
        |episode_index| representativeness.ranking_for_episode(episode_index),
    ))
}

#[derive(Debug, Clone)]
struct EpisodeClusterGroupAccumulator {
    first_sequence_index: u32,
    episode_count: usize,
    representative_episode_index: u32,
    /// The cluster's task, captured from any member (clustering is
    /// task-scoped, so every member shares it). `None` for task-less
    /// metadata and for the cross-task noise group.
    task: Option<String>,
}

/// Display label for an episode's task set: the single task in the common
/// case, a joined form for a rare multi-task episode, absent when untasked.
fn episode_task_label(episode_metadata: &EpisodeMeta) -> Option<String> {
    match episode_metadata.tasks.as_slice() {
        [] => None,
        [single_task] => Some(single_task.clone()),
        multiple_tasks => Some(multiple_tasks.join(", ")),
    }
}

fn accumulate_hdbscan_cluster_groups<'metadata>(
    dataset_id: &str,
    ordered_episode_metadata: impl IntoIterator<Item = &'metadata EpisodeMeta>,
    ranking_for_episode: impl Fn(u32) -> Option<EpisodeBrowseRankingDto>,
) -> Vec<EpisodeClusterGroup> {
    let mut cluster_accumulators = BTreeMap::<u32, EpisodeClusterGroupAccumulator>::new();
    let mut noise_accumulator: Option<EpisodeClusterGroupAccumulator> = None;
    for episode_metadata in ordered_episode_metadata {
        let Some(ranking) = ranking_for_episode(episode_metadata.episode_index) else {
            continue;
        };
        match ranking {
            EpisodeBrowseRankingDto::HdbscanCluster {
                sequence_index,
                cluster_id,
                ..
            } => {
                let cluster_accumulator =
                    cluster_accumulators.entry(cluster_id).or_insert_with(|| {
                        EpisodeClusterGroupAccumulator {
                            first_sequence_index: sequence_index,
                            episode_count: 0,
                            representative_episode_index: episode_metadata.episode_index,
                            task: episode_task_label(episode_metadata),
                        }
                    });
                cluster_accumulator.episode_count =
                    cluster_accumulator.episode_count.saturating_add(1);
                if sequence_index < cluster_accumulator.first_sequence_index {
                    cluster_accumulator.first_sequence_index = sequence_index;
                    cluster_accumulator.representative_episode_index =
                        episode_metadata.episode_index;
                }
            }
            EpisodeBrowseRankingDto::HdbscanNoise { sequence_index, .. } => {
                let noise_group = noise_accumulator.get_or_insert(EpisodeClusterGroupAccumulator {
                    first_sequence_index: sequence_index,
                    episode_count: 0,
                    representative_episode_index: episode_metadata.episode_index,
                    // The noise bucket spans tasks; it has no label.
                    task: None,
                });
                noise_group.episode_count = noise_group.episode_count.saturating_add(1);
                if sequence_index < noise_group.first_sequence_index {
                    noise_group.first_sequence_index = sequence_index;
                    noise_group.representative_episode_index = episode_metadata.episode_index;
                }
            }
        }
    }

    let mut ordered_cluster_groups = cluster_accumulators
        .into_iter()
        .map(|(cluster_id, accumulator)| {
            (
                accumulator.first_sequence_index,
                EpisodeClusterGroup::Cluster {
                    dataset_id: dataset_id.to_owned(),
                    cluster_id,
                    episode_count: accumulator.episode_count,
                    representative_episode_index: accumulator.representative_episode_index,
                    task: accumulator.task,
                },
            )
        })
        .collect::<Vec<_>>();
    ordered_cluster_groups
        .sort_unstable_by_key(|(first_sequence_index, _group)| *first_sequence_index);
    let mut cluster_groups = ordered_cluster_groups
        .into_iter()
        .map(|(_first_sequence_index, group)| group)
        .collect::<Vec<_>>();
    if let Some(noise_group) = noise_accumulator {
        cluster_groups.push(EpisodeClusterGroup::Noise {
            dataset_id: dataset_id.to_owned(),
            episode_count: noise_group.episode_count,
            representative_episode_index: noise_group.representative_episode_index,
        });
    }
    cluster_groups
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn episode_metadata(episode_index: u32, tasks: &[&str]) -> EpisodeMeta {
        EpisodeMeta {
            episode_index,
            tasks: tasks.iter().map(|task| (*task).to_owned()).collect(),
            length_frames: 100,
            cameras: vec!["observation.images.front".to_owned()],
            depth_cameras: Vec::new(),
            preview_renditions: BTreeMap::new(),
            representative_preview_frames: Vec::new(),
        }
    }

    fn cluster_ranking(sequence_index: u32, cluster_id: u32) -> EpisodeBrowseRankingDto {
        EpisodeBrowseRankingDto::HdbscanCluster {
            sequence_index,
            cluster_id,
            distance_from_cluster_centroid: 0.1,
        }
    }

    fn noise_ranking(sequence_index: u32) -> EpisodeBrowseRankingDto {
        EpisodeBrowseRankingDto::HdbscanNoise {
            sequence_index,
            distance_from_nearest_cluster_centroid: 0.9,
        }
    }

    #[test]
    fn groups_are_ordered_by_representative_sequence_position_with_noise_last() {
        let episode_metadata_by_position = vec![
            episode_metadata(0, &["stack cups"]),
            episode_metadata(1, &["fold shirt"]),
            episode_metadata(2, &["fold shirt"]),
            episode_metadata(3, &[]),
            episode_metadata(4, &["stack cups"]),
        ];
        let rankings: HashMap<u32, EpisodeBrowseRankingDto> = HashMap::from([
            (0, cluster_ranking(2, 1)),
            (1, cluster_ranking(0, 0)),
            (2, cluster_ranking(3, 0)),
            (3, noise_ranking(4)),
            (4, cluster_ranking(1, 1)),
        ]);

        let cluster_groups = accumulate_hdbscan_cluster_groups(
            "alpha",
            &episode_metadata_by_position,
            |episode_index| rankings.get(&episode_index).copied(),
        );

        assert_eq!(
            cluster_groups,
            vec![
                EpisodeClusterGroup::Cluster {
                    dataset_id: "alpha".to_owned(),
                    cluster_id: 0,
                    episode_count: 2,
                    representative_episode_index: 1,
                    task: Some("fold shirt".to_owned()),
                },
                EpisodeClusterGroup::Cluster {
                    dataset_id: "alpha".to_owned(),
                    cluster_id: 1,
                    episode_count: 2,
                    representative_episode_index: 4,
                    task: Some("stack cups".to_owned()),
                },
                EpisodeClusterGroup::Noise {
                    dataset_id: "alpha".to_owned(),
                    episode_count: 1,
                    representative_episode_index: 3,
                },
            ]
        );
    }

    #[test]
    fn unranked_episodes_are_excluded_from_every_group() {
        let episode_metadata_by_position = vec![
            episode_metadata(0, &["fold shirt"]),
            episode_metadata(1, &["fold shirt"]),
        ];
        let rankings: HashMap<u32, EpisodeBrowseRankingDto> =
            HashMap::from([(0, cluster_ranking(0, 7))]);

        let cluster_groups = accumulate_hdbscan_cluster_groups(
            "alpha",
            &episode_metadata_by_position,
            |episode_index| rankings.get(&episode_index).copied(),
        );

        assert_eq!(
            cluster_groups,
            vec![EpisodeClusterGroup::Cluster {
                dataset_id: "alpha".to_owned(),
                cluster_id: 7,
                episode_count: 1,
                representative_episode_index: 0,
                task: Some("fold shirt".to_owned()),
            }]
        );
    }

    #[test]
    fn a_multi_task_episode_labels_its_cluster_with_the_joined_tasks() {
        let episode_metadata_by_position =
            vec![episode_metadata(9, &["fold shirt", "place on shelf"])];
        let cluster_groups = accumulate_hdbscan_cluster_groups(
            "alpha",
            &episode_metadata_by_position,
            |_episode_index| Some(cluster_ranking(0, 0)),
        );

        let [EpisodeClusterGroup::Cluster { task, .. }] = cluster_groups.as_slice() else {
            panic!("expected exactly one cluster group");
        };
        assert_eq!(task.as_deref(), Some("fold shirt, place on shelf"));
    }

    #[test]
    fn empty_metadata_produces_no_groups() {
        let cluster_groups = accumulate_hdbscan_cluster_groups(
            "alpha",
            std::iter::empty::<&EpisodeMeta>(),
            |_episode_index| None,
        );
        assert!(cluster_groups.is_empty());
    }
}

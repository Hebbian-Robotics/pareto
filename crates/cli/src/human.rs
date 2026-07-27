//! Pure text-formatting helpers for the human (non-`--json`) output of the
//! capabilities, datasets, annotation, and analytics subcommands. Compact and
//! monospace-friendly; the machine interface is the JSON envelope.

use std::fmt::Write as _;

use crate::contract::{
    AnnotationData, CapabilitiesData, ConsistencyReportData, DatasetSummaryData,
    DuplicateGroupsData, EpisodeNeighborData, ProbeCoverageData, SimilarEpisodesData,
    TriageReportData,
};
use crate::table::{compact_table, compact_table_lines, truncate_with_ellipsis};

/// Maximum characters of free-text columns (probes, values, notes).
const TEXT_COLUMN_MAX_CHARS: usize = 40;

pub(crate) fn format_capabilities(capabilities: &CapabilitiesData) -> String {
    let mut rendered = String::new();
    let _ = writeln!(rendered, "pareto {}", capabilities.cli_version);
    let _ = writeln!(
        rendered,
        "json contract:       {}",
        capabilities.json_contract
    );
    let _ = writeln!(
        rendered,
        "index format:        {}",
        capabilities.index_format_version
    );
    let _ = writeln!(
        rendered,
        "embedding provider:  {} (default from env)",
        capabilities.embedding_provider_default
    );
    let _ = writeln!(
        rendered,
        "writes:              {}",
        if capabilities.writes_require_admin {
            "gated (legacy CLI operator credential required)"
        } else {
            "open (no legacy CLI operator credential)"
        }
    );
    match (&capabilities.server_url, capabilities.server_reachable) {
        (Some(server_url), Some(true)) => {
            let _ = writeln!(rendered, "server:              {server_url} (reachable)");
        }
        (Some(server_url), _) => {
            let _ = writeln!(rendered, "server:              {server_url} (UNREACHABLE)");
        }
        (None, _) => {
            let _ = writeln!(rendered, "server:              none (direct mode)");
        }
    }
    let _ = writeln!(
        rendered,
        "verbs:               {}",
        capabilities.verbs.join(", ")
    );
    rendered
}

pub(crate) fn format_datasets_table(datasets: &[DatasetSummaryData]) -> String {
    let mut rendered = String::new();
    let _ = writeln!(rendered, "{} datasets", datasets.len());
    if datasets.is_empty() {
        return rendered;
    }
    let mut table = compact_table(&["id", "status", "episodes", "frames"], &[2, 3]);
    for dataset in datasets {
        table.add_row(vec![
            dataset.id.clone(),
            dataset.status.clone(),
            dataset
                .total_episodes
                .map_or_else(|| "-".to_owned(), |count| count.to_string()),
            dataset
                .total_frames_indexed
                .map_or_else(|| "-".to_owned(), |count| count.to_string()),
        ]);
    }
    for line in compact_table_lines(&table) {
        let _ = writeln!(rendered, "{line}");
    }
    rendered
}

pub(crate) fn format_annotation_line(annotation: &AnnotationData) -> String {
    let note_suffix = annotation
        .note
        .as_deref()
        .map_or_else(String::new, |note| format!("  note: {note}"));
    format!(
        "{}  episode {}  {} = {}  by {} at {}{note_suffix}\n",
        annotation.id,
        annotation.episode_index,
        annotation.key,
        annotation.value,
        annotation.actor,
        annotation.created_unix_secs,
    )
}

pub(crate) fn format_annotations_table(annotations: &[AnnotationData]) -> String {
    let mut rendered = String::new();
    let _ = writeln!(rendered, "{} annotations", annotations.len());
    if annotations.is_empty() {
        return rendered;
    }
    let mut table = compact_table(&["id", "episode", "key", "value", "actor", "note"], &[1]);
    for annotation in annotations {
        table.add_row(vec![
            annotation.id.clone(),
            annotation.episode_index.to_string(),
            annotation.key.clone(),
            truncate_with_ellipsis(&annotation.value.to_string(), TEXT_COLUMN_MAX_CHARS),
            annotation.actor.clone(),
            truncate_with_ellipsis(
                annotation.note.as_deref().unwrap_or(""),
                TEXT_COLUMN_MAX_CHARS,
            ),
        ]);
    }
    for line in compact_table_lines(&table) {
        let _ = writeln!(rendered, "{line}");
    }
    rendered
}

pub(crate) fn format_similar_table(data: &SimilarEpisodesData) -> String {
    let mut rendered = String::new();
    let scope = data.camera.as_deref().unwrap_or("all cameras (pooled)");
    let target = data
        .against
        .as_deref()
        .map_or_else(String::new, |against| format!(" in {against}"));
    let _ = writeln!(
        rendered,
        "{} neighbors of episode {}{target} (camera scope: {scope})",
        data.neighbors.len(),
        data.episode_index,
    );
    if data.neighbors.is_empty() {
        return rendered;
    }
    let mut table = compact_table(&["rank", "episode", "score", "camera"], &[0, 1, 2]);
    for (rank, neighbor) in (1..).zip(&data.neighbors) {
        table.add_row(vec![
            rank.to_string(),
            neighbor.episode_index.to_string(),
            format!("{:.3}", neighbor.score),
            neighbor.camera.clone(),
        ]);
    }
    for line in compact_table_lines(&table) {
        let _ = writeln!(rendered, "{line}");
    }
    rendered
}

pub(crate) fn format_duplicate_groups_table(data: &DuplicateGroupsData) -> String {
    let mut rendered = String::new();
    let _ = writeln!(
        rendered,
        "{} duplicate groups at threshold {}",
        data.groups.len(),
        data.threshold,
    );
    if data.groups.is_empty() {
        return rendered;
    }
    let mut table = compact_table(&["group", "mean sim", "episodes"], &[0, 1]);
    for (group_number, group) in (1..).zip(&data.groups) {
        table.add_row(vec![
            group_number.to_string(),
            format!("{:.3}", group.mean_pairwise_similarity),
            group
                .episode_indices
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", "),
        ]);
    }
    for line in compact_table_lines(&table) {
        let _ = writeln!(rendered, "{line}");
    }
    rendered
}

pub(crate) fn format_coverage_table(data: &ProbeCoverageData) -> String {
    let mut rendered = String::new();
    let _ = writeln!(
        rendered,
        "{} probes at relative threshold {}",
        data.probes.len(),
        data.relative_threshold,
    );
    let mut table = compact_table(
        &["probe", "covered", "ratio", "mean top", "thinnest episodes"],
        &[1, 2, 3],
    );
    for probe in &data.probes {
        let thinnest = probe
            .thinnest_episodes
            .iter()
            .map(|entry| format!("{} ({:.3})", entry.episode_index, entry.score))
            .collect::<Vec<_>>()
            .join(", ");
        let ratio_percent = probe.coverage_ratio * 100.0;
        table.add_row(vec![
            truncate_with_ellipsis(&probe.probe, TEXT_COLUMN_MAX_CHARS),
            probe.episodes_covered.to_string(),
            format!("{ratio_percent:.1}%"),
            format!("{:.3}", probe.mean_top_score),
            thinnest,
        ]);
    }
    for line in compact_table_lines(&table) {
        let _ = writeln!(rendered, "{line}");
    }
    rendered
}

pub(crate) fn format_consistency_report(data: &ConsistencyReportData) -> String {
    let mut rendered = String::new();
    let _ = writeln!(
        rendered,
        "consistency of {} over {} episodes",
        data.dataset, data.episode_count,
    );
    let visual_percent = data.visual_consistency * 100.0;
    let overall_percent = data.overall_consistency * 100.0;
    let _ = writeln!(rendered, "visual consistency:     {visual_percent:.1}%");
    if data.trajectory_available {
        let trajectory_percent = data.trajectory_consistency * 100.0;
        let _ = writeln!(rendered, "trajectory consistency: {trajectory_percent:.1}%");
    } else {
        let _ = writeln!(
            rendered,
            "trajectory consistency: n/a (dataset declares no action/state feature)"
        );
    }
    if data.endpoint_available {
        let endpoint_percent = data.endpoint_consistency * 100.0;
        let _ = writeln!(rendered, "endpoint consistency:   {endpoint_percent:.1}%");
    } else {
        let _ = writeln!(
            rendered,
            "endpoint consistency:   n/a (too few episodes to score start/end agreement)"
        );
    }
    let _ = writeln!(rendered, "overall consistency:    {overall_percent:.1}%");
    if data.least_consistent.is_empty() {
        return rendered;
    }
    let _ = writeln!(
        rendered,
        "{} least-consistent episodes (worst first)",
        data.least_consistent.len(),
    );
    let mut table = compact_table(&["episode", "visual dev", "score", "flags"], &[0, 1, 2]);
    for episode in &data.least_consistent {
        // Show trajectory and endpoint flags together (the endpoint start/end
        // agreement flags are just as actionable as the motion flags).
        let all_flags: Vec<String> = episode
            .trajectory_flags
            .iter()
            .chain(&episode.endpoint_flags)
            .map(ToString::to_string)
            .collect();
        let flags = if all_flags.is_empty() {
            "-".to_owned()
        } else {
            all_flags.join(", ")
        };
        table.add_row(vec![
            episode.episode_index.to_string(),
            format!("{:.3}", episode.visual_deviation),
            format!("{:.3}", episode.combined_outlier_score),
            flags,
        ]);
    }
    for line in compact_table_lines(&table) {
        let _ = writeln!(rendered, "{line}");
    }
    rendered
}

pub(crate) fn format_triage_report(data: &TriageReportData) -> String {
    let mut rendered = String::new();
    let covered_count = data
        .episodes
        .iter()
        .filter(|episode| episode.covered)
        .count();
    let _ = writeln!(
        rendered,
        "triaged {} rollout episodes against {}: {covered_count} covered, {} uncovered \
         (threshold {})",
        data.episodes.len(),
        data.training,
        data.uncovered.len(),
        data.threshold,
    );
    if !data.skipped_episodes.is_empty() {
        let skipped = data
            .skipped_episodes
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(rendered, "skipped (not in the rollout index): {skipped}");
    }
    if !data.episodes.is_empty() {
        let mut table = compact_table(
            &["episode", "best", "covered", "nearest training episodes"],
            &[0, 1, 2],
        );
        for episode in &data.episodes {
            table.add_row(vec![
                episode.episode_index.to_string(),
                episode
                    .best_score
                    .map_or_else(|| "-".to_owned(), |score| format!("{score:.3}")),
                if episode.covered { "yes" } else { "NO" }.to_owned(),
                format_neighbor_summaries(&episode.neighbors),
            ]);
        }
        for line in compact_table_lines(&table) {
            let _ = writeln!(rendered, "{line}");
        }
    }
    if !data.uncovered.is_empty() {
        let gaps = data
            .uncovered
            .iter()
            .map(|entry| {
                let best = entry
                    .best_score
                    .map_or_else(|| "no match".to_owned(), |score| format!("{score:.3}"));
                format!("{} ({best})", entry.episode_index)
            })
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(rendered, "uncovered, worst first: {gaps}");
    }
    rendered
}

fn format_neighbor_summaries(neighbors: &[EpisodeNeighborData]) -> String {
    if neighbors.is_empty() {
        return "(none)".to_owned();
    }
    neighbors
        .iter()
        .map(|neighbor| format!("{} ({:.3})", neighbor.episode_index, neighbor.score))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use crate::contract::{DuplicateGroupData, EpisodeConsistencyData, build_triage_report};

    use super::*;

    fn neighbor(episode_index: u32, score: f32) -> EpisodeNeighborData {
        EpisodeNeighborData {
            episode_index,
            camera: "*".to_owned(),
            score,
        }
    }

    #[test]
    fn similar_table_lists_neighbors_with_scores() {
        let rendered = format_similar_table(&SimilarEpisodesData {
            dataset: "/d".to_owned(),
            episode_index: 3,
            camera: None,
            against: None,
            neighbors: vec![neighbor(7, 0.912), neighbor(1, 0.5)],
        });
        assert!(rendered.contains("2 neighbors of episode 3"));
        assert!(rendered.contains("0.912"));
        assert!(rendered.contains('7'));
    }

    #[test]
    fn duplicate_groups_table_lists_members() {
        let rendered = format_duplicate_groups_table(&DuplicateGroupsData {
            dataset: "/d".to_owned(),
            threshold: 0.97,
            groups: vec![DuplicateGroupData {
                episode_indices: vec![2, 5, 9],
                mean_pairwise_similarity: 0.981,
            }],
        });
        assert!(rendered.contains("1 duplicate groups at threshold 0.97"));
        assert!(rendered.contains("2, 5, 9"));
        assert!(rendered.contains("0.981"));
    }

    #[test]
    fn triage_report_lists_uncovered_worst_first() {
        let report = build_triage_report(
            "/r".to_owned(),
            "/t".to_owned(),
            0.9,
            3,
            vec![
                (0, vec![neighbor(10, 0.95)]),
                (1, vec![neighbor(11, 0.2)]),
                (2, Vec::new()),
            ],
            Vec::new(),
        );
        let rendered = format_triage_report(&report);
        assert!(rendered.contains("1 covered, 2 uncovered"));
        assert!(rendered.contains("uncovered, worst first: 2 (no match), 1 (0.200)"));
    }

    #[test]
    fn consistency_report_renders_scores_and_flagged_outliers() {
        let rendered = format_consistency_report(&ConsistencyReportData {
            dataset: "/d".to_owned(),
            outlier_limit: 20,
            iqr_k: 1.5,
            episode_count: 6,
            visual_consistency: 0.9,
            trajectory_consistency: 0.833,
            endpoint_consistency: 0.833,
            overall_consistency: 0.866,
            trajectory_available: true,
            endpoint_available: true,
            least_consistent: vec![EpisodeConsistencyData {
                episode_index: 5,
                visual_deviation: 0.02,
                trajectory_flags: vec![
                    pareto_analytics::ConsistencyMetric::Duration,
                    pareto_analytics::ConsistencyMetric::Jerk,
                ],
                endpoint_flags: vec![pareto_analytics::ConsistencyMetric::StartPose],
                combined_outlier_score: 0.4,
                preview_urls: None,
            }],
        });
        assert!(rendered.contains("6 episodes"));
        assert!(rendered.contains("90.0%"), "visual score in {rendered}");
        assert!(rendered.contains("duration, jerk"), "flags in {rendered}");
        assert!(
            rendered.contains("start_pose"),
            "endpoint flags render alongside trajectory flags: {rendered}"
        );
        assert!(rendered.contains('5'));
    }

    #[test]
    fn consistency_report_marks_the_trajectory_axis_unavailable() {
        let rendered = format_consistency_report(&ConsistencyReportData {
            dataset: "/d".to_owned(),
            outlier_limit: 20,
            iqr_k: 1.5,
            episode_count: 3,
            visual_consistency: 0.8,
            trajectory_consistency: 0.8,
            endpoint_consistency: 0.8,
            overall_consistency: 0.8,
            trajectory_available: false,
            endpoint_available: false,
            least_consistent: Vec::new(),
        });
        assert!(
            rendered.contains("n/a"),
            "an unavailable trajectory axis is called out: {rendered}"
        );
    }
}

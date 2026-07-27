//! Pure text-formatting helpers for the `search` subcommand's human output,
//! plus the compact borderless table style every human-readable listing
//! shares (see [`compact_table`]).

use std::collections::BTreeSet;
use std::fmt::Write as _;

use comfy_table::{CellAlignment, Table, presets};

use crate::contract::{DatasetSearchResultsData, SearchResultsData};

/// Maximum characters of the task column before truncation.
pub(crate) const TASK_COLUMN_MAX_CHARS: usize = 40;

/// Maximum characters of the dataset column (shown only for multi-dataset
/// results) before truncation.
pub(crate) const DATASET_COLUMN_MAX_CHARS: usize = 20;

/// Truncates `text` to at most `max_chars` characters, replacing the tail
/// with a single `…` when anything was cut. Character-aware, so multi-byte
/// text is never split inside a code point.
///
/// Cell text is pre-truncated with this instead of comfy-table's width
/// constraints because those only apply under its dynamic arrangement, which
/// sizes the table to the terminal — output here must stay deterministic.
pub(crate) fn truncate_with_ellipsis(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let kept: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{kept}…")
}

/// Builds the empty compact table every human-readable listing shares:
/// borderless, two spaces between columns, one header row, and right
/// alignment for the (numeric) columns listed in `right_aligned_columns`.
pub(crate) fn compact_table(header: &[&str], right_aligned_columns: &[usize]) -> Table {
    let mut table = Table::new();
    table.load_preset(presets::NOTHING);
    table.set_header(header.to_vec());
    for (column_index, column) in table.column_iter_mut().enumerate() {
        column.set_padding((0, 2));
        if right_aligned_columns.contains(&column_index) {
            column.set_cell_alignment(CellAlignment::Right);
        }
    }
    table
}

/// Renders a [`compact_table`] one line per string, trailing padding trimmed.
/// The header is the first line and every row is exactly one line (content
/// arrangement is disabled and no cell contains a newline), so callers can
/// splice per-row plain-text detail lines between rows.
pub(crate) fn compact_table_lines(table: &Table) -> Vec<String> {
    table
        .lines()
        .map(|line| line.trim_end().to_owned())
        .collect()
}

/// Renders episode-ranked search results as a compact table: rank, episode
/// index, score (3 decimals), duration, evidence-frame times, and the task
/// text truncated to [`TASK_COLUMN_MAX_CHARS`]. When the results span more
/// than one dataset (a cross-dataset search), a `dataset` column is inserted so
/// each ranked episode stays attributable. With `include_evidence_frame_ids`,
/// each episode row is followed by one indented line per evidence frame.
pub(crate) fn format_search_results_table(
    results: &SearchResultsData,
    include_evidence_frame_ids: bool,
) -> String {
    let mut rendered = String::new();
    let _ = writeln!(
        rendered,
        "{} episodes (from {} frame hits) for query {:?}",
        results.episodes.len(),
        results.total_frame_hits,
        results.query,
    );
    if results.episodes.is_empty() {
        return rendered;
    }
    let show_dataset_column = results_span_multiple_datasets(results);
    let mut table = if show_dataset_column {
        compact_table(
            &[
                "rank",
                "dataset",
                "episode",
                "score",
                "duration",
                "top frames (s)",
                "task",
            ],
            &[0, 2, 3, 4],
        )
    } else {
        compact_table(
            &[
                "rank",
                "episode",
                "score",
                "duration",
                "top frames (s)",
                "task",
            ],
            &[0, 1, 2, 3],
        )
    };
    for (rank, episode) in (1..).zip(&results.episodes) {
        let frame_times = episode
            .frames
            .iter()
            .map(|frame| format!("{:.1}", frame.t_sec))
            .collect::<Vec<_>>()
            .join(", ");
        let mut row = vec![
            rank.to_string(),
            episode.episode_index.to_string(),
            format!("{:.3}", episode.score),
            format!("{:.1}s", episode.duration_secs),
            frame_times,
            truncate_with_ellipsis(&episode.tasks.join("; "), TASK_COLUMN_MAX_CHARS),
        ];
        if show_dataset_column {
            row.insert(
                1,
                truncate_with_ellipsis(&episode.dataset, DATASET_COLUMN_MAX_CHARS),
            );
        }
        table.add_row(row);
    }
    // comfy-table cannot interleave non-table lines, so the evidence-frame
    // detail lines are spliced between the rendered row lines instead.
    let mut table_lines = compact_table_lines(&table).into_iter();
    let header_line = table_lines
        .next()
        .expect("a table with a header renders at least one line");
    let _ = writeln!(rendered, "{header_line}");
    for (row_line, episode) in table_lines.zip(&results.episodes) {
        let _ = writeln!(rendered, "{row_line}");
        if include_evidence_frame_ids {
            for frame in &episode.frames {
                let _ = writeln!(
                    rendered,
                    "      {}  camera={}  t={:.1}s  score={:.3}",
                    frame.frame_id, frame.camera, frame.t_sec, frame.score,
                );
            }
        }
    }
    rendered
}

/// Maximum characters of the dataset column in the dataset-ranked table.
pub(crate) const DATASET_RANK_COLUMN_MAX_CHARS: usize = 30;

/// Renders dataset-ranked search results as a compact table: rank, dataset,
/// score (3 decimals), matching-episode count, and the best evidence episode's
/// task text (truncated to [`TASK_COLUMN_MAX_CHARS`]).
pub(crate) fn format_dataset_search_results_table(results: &DatasetSearchResultsData) -> String {
    let mut rendered = String::new();
    let _ = writeln!(
        rendered,
        "{} datasets (of {} matching) for query {:?}",
        results.datasets.len(),
        results.total_dataset_hits,
        results.query,
    );
    if results.datasets.is_empty() {
        return rendered;
    }
    let mut table = compact_table(
        &["rank", "dataset", "score", "match eps", "top episode task"],
        &[0, 2, 3],
    );
    for (rank, dataset_hit) in (1..).zip(&results.datasets) {
        let top_task = dataset_hit
            .episodes
            .first()
            .map(|episode| truncate_with_ellipsis(&episode.tasks.join("; "), TASK_COLUMN_MAX_CHARS))
            .unwrap_or_default();
        table.add_row(vec![
            rank.to_string(),
            truncate_with_ellipsis(&dataset_hit.dataset, DATASET_RANK_COLUMN_MAX_CHARS),
            format!("{:.3}", dataset_hit.score),
            dataset_hit.matching_episode_count.to_string(),
            top_task,
        ]);
    }
    for line in compact_table_lines(&table) {
        let _ = writeln!(rendered, "{line}");
    }
    rendered
}

/// Whether the ranked episodes come from more than one dataset (the trigger
/// for rendering the dataset column).
fn results_span_multiple_datasets(results: &SearchResultsData) -> bool {
    results
        .episodes
        .iter()
        .map(|episode| episode.dataset.as_str())
        .collect::<BTreeSet<&str>>()
        .len()
        > 1
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::contract::{DatasetHitData, EpisodeHitData, FrameHitData};

    use super::*;

    fn sample_frame_hit(frame_id: &str, t_sec: f32, score: f32) -> FrameHitData {
        FrameHitData {
            frame_id: frame_id.to_string(),
            episode_index: 3,
            camera: "observation.images.up".to_string(),
            t_sec,
            frame_index: 0,
            score,
            thumb_path: format!("/idx/assets/thumbs/{frame_id}.jpg"),
            thumb_url: None,
        }
    }

    fn sample_results(task: &str) -> SearchResultsData {
        SearchResultsData {
            query: "pink lego brick".to_string(),
            total_frame_hits: 12,
            episodes: vec![EpisodeHitData {
                dataset: "robot-data".to_string(),
                episode_index: 3,
                score: 0.8125,
                tasks: vec![task.to_string()],
                length_frames: 240,
                duration_secs: 8.0,
                cameras: vec!["observation.images.up".to_string()],
                frames: vec![
                    sample_frame_hit("ep00003-observation-images-up-00000", 0.0, 0.83),
                    sample_frame_hit("ep00003-observation-images-up-00002", 2.0, 0.79),
                ],
                preview_paths: Some(BTreeMap::from([(
                    "observation.images.up".to_string(),
                    "/idx/assets/previews/ep00003-observation-images-up.mp4".to_string(),
                )])),
                preview_urls: None,
            }],
        }
    }

    #[test]
    fn truncate_keeps_short_text_unchanged() {
        assert_eq!(
            truncate_with_ellipsis("pick the brick", 40),
            "pick the brick"
        );
        assert_eq!(truncate_with_ellipsis("exactly", 7), "exactly");
    }

    #[test]
    fn truncate_cuts_long_text_to_max_chars_ending_with_ellipsis() {
        let truncated = truncate_with_ellipsis("abcdefghij", 5);
        assert_eq!(truncated, "abcd…");
        assert_eq!(truncated.chars().count(), 5);
    }

    #[test]
    fn truncate_never_splits_multi_byte_characters() {
        let truncated = truncate_with_ellipsis("ééééé", 3);
        assert_eq!(truncated, "éé…");
    }

    #[test]
    fn table_lists_rank_episode_score_duration_times_and_task() {
        let rendered = format_search_results_table(&sample_results("pick the brick"), false);
        let episode_row = rendered
            .lines()
            .nth(2)
            .expect("table must have an episode row");
        assert!(episode_row.contains("   1"), "rank in {episode_row:?}");
        assert!(
            episode_row.contains('3'),
            "episode index in {episode_row:?}"
        );
        assert!(
            episode_row.contains("0.812"),
            "3-decimal score in {episode_row:?}"
        );
        assert!(episode_row.contains("8.0s"), "duration in {episode_row:?}");
        assert!(
            episode_row.contains("0.0, 2.0"),
            "frame times in {episode_row:?}"
        );
        assert!(
            episode_row.contains("pick the brick"),
            "task in {episode_row:?}"
        );
    }

    #[test]
    fn single_dataset_results_omit_the_dataset_column() {
        let rendered = format_search_results_table(&sample_results("pick the brick"), false);
        let header = rendered.lines().nth(1).expect("header row");
        assert!(
            !header.contains("dataset"),
            "a single-dataset result must not render the dataset column: {header:?}"
        );
    }

    #[test]
    fn multi_dataset_results_render_a_dataset_column_with_each_episodes_dataset() {
        let mut results = sample_results("pick the brick");
        let mut second_episode = results.episodes[0].clone();
        second_episode.episode_index = 7;
        second_episode.dataset = "other-dataset".to_string();
        results.episodes.push(second_episode);

        let rendered = format_search_results_table(&results, false);
        let header = rendered.lines().nth(1).expect("header row");
        assert!(
            header.contains("dataset"),
            "multi-dataset results must render the dataset column: {header:?}"
        );
        assert!(
            rendered.contains("robot-data"),
            "each episode's dataset id must appear: {rendered}"
        );
        assert!(rendered.contains("other-dataset"));
    }

    #[test]
    fn table_truncates_overlong_tasks() {
        let long_task = "put the pink lego brick into the transparent sorting box carefully";
        let rendered = format_search_results_table(&sample_results(long_task), false);
        assert!(!rendered.contains(long_task));
        assert!(rendered.contains('…'));
    }

    #[test]
    fn evidence_frame_ids_appear_only_when_requested() {
        let results = sample_results("pick the brick");
        let compact = format_search_results_table(&results, false);
        assert!(!compact.contains("ep00003-observation-images-up-00000"));
        let verbose = format_search_results_table(&results, true);
        assert!(verbose.contains("ep00003-observation-images-up-00000"));
        assert!(verbose.contains("ep00003-observation-images-up-00002"));
    }

    #[test]
    fn empty_results_render_the_summary_line_only() {
        let empty_results = SearchResultsData {
            query: "a cat".to_string(),
            total_frame_hits: 0,
            episodes: Vec::new(),
        };
        let rendered = format_search_results_table(&empty_results, true);
        assert_eq!(rendered.lines().count(), 1);
        assert!(rendered.contains("0 episodes"));
    }

    fn sample_dataset_results() -> DatasetSearchResultsData {
        DatasetSearchResultsData {
            query: "pick tasks".to_string(),
            total_dataset_hits: 3,
            datasets: vec![DatasetHitData {
                dataset: "robot-data".to_string(),
                score: 0.8125,
                matching_episode_count: 7,
                episodes: vec![EpisodeHitData {
                    dataset: "robot-data".to_string(),
                    episode_index: 3,
                    score: 0.9,
                    tasks: vec!["pick the pink brick".to_string()],
                    length_frames: 240,
                    duration_secs: 8.0,
                    cameras: vec!["observation.images.up".to_string()],
                    frames: Vec::new(),
                    preview_paths: None,
                    preview_urls: None,
                }],
            }],
        }
    }

    #[test]
    fn dataset_table_lists_rank_dataset_score_match_count_and_top_task() {
        let rendered = format_dataset_search_results_table(&sample_dataset_results());
        assert!(
            rendered.contains("1 datasets (of 3 matching)"),
            "summary line in {rendered:?}"
        );
        let dataset_row = rendered
            .lines()
            .nth(2)
            .expect("table must have a dataset row");
        assert!(dataset_row.contains("   1"), "rank in {dataset_row:?}");
        assert!(
            dataset_row.contains("robot-data"),
            "dataset id in {dataset_row:?}"
        );
        assert!(
            dataset_row.contains("0.812"),
            "3-decimal score in {dataset_row:?}"
        );
        assert!(
            dataset_row.contains('7'),
            "matching-episode count in {dataset_row:?}"
        );
        assert!(
            dataset_row.contains("pick the pink brick"),
            "top episode task in {dataset_row:?}"
        );
    }

    #[test]
    fn empty_dataset_results_render_the_summary_line_only() {
        let empty = DatasetSearchResultsData {
            query: "a cat".to_string(),
            total_dataset_hits: 0,
            datasets: Vec::new(),
        };
        let rendered = format_dataset_search_results_table(&empty);
        assert_eq!(rendered.lines().count(), 1);
        assert!(rendered.contains("0 datasets"));
    }
}

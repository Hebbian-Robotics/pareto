use nutype::nutype;
use pareto_analytics::EpisodeSelection;
use pareto_index::OpenedIndex;

/// A non-blank exact task selected at the HTTP boundary.
#[nutype(
    validate(predicate = |task| !task.trim().is_empty()),
    derive(Debug, Clone, PartialEq, Eq, AsRef)
)]
pub(crate) struct ExactTaskFilter(String);

impl ExactTaskFilter {
    /// Parses an optional query value. Blank values mean no exact filter;
    /// non-blank values preserve their bytes so exact matching stays exact.
    pub(crate) fn parse(raw_task_exact: Option<&str>) -> Option<Self> {
        raw_task_exact.and_then(|task| Self::try_new(task.to_owned()).ok())
    }

    pub(crate) fn as_str(&self) -> &str {
        self.as_ref()
    }

    pub(crate) fn matches(&self, episode_tasks: &[String]) -> bool {
        episode_tasks.iter().any(|task| task == self.as_ref())
    }
}

/// Resolves an exact task into the analytics crate's explicit episode scope.
/// Missing metadata naturally yields an empty explicit scope, never a fallback
/// to whole-dataset analytics.
pub(crate) fn analytics_episode_selection(
    index: &OpenedIndex,
    exact_task_filter: Option<&ExactTaskFilter>,
) -> EpisodeSelection {
    let Some(exact_task_filter) = exact_task_filter else {
        return EpisodeSelection::All;
    };
    let episode_indices = (0..index.indexed_episode_metadata_count().unwrap_or_default())
        .filter_map(|ordered_position| {
            let episode_metadata =
                index.indexed_episode_metadata_at_ordered_position(ordered_position)?;
            exact_task_filter
                .matches(&episode_metadata.tasks)
                .then_some(episode_metadata.episode_index)
        });
    EpisodeSelection::only(episode_indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_task_filter_is_case_sensitive_and_matches_complete_entries() {
        let exact_task = ExactTaskFilter::parse(Some("pick red cube")).expect("exact task");
        assert!(exact_task.matches(&["place cube".to_owned(), "pick red cube".to_owned(),]));
        assert!(!exact_task.matches(&["pick red cube carefully".to_owned()]));
        assert!(!exact_task.matches(&["Pick red cube".to_owned()]));
        assert!(ExactTaskFilter::parse(Some("  ")).is_none());
    }
}

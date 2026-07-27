use std::collections::BTreeSet;

/// Which episodes an analytics operation considers.
///
/// The explicit `All` variant keeps unscoped calls distinct from an empty
/// selection, which intentionally means "an empty task scope" rather than
/// silently falling back to the whole dataset.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum EpisodeSelection {
    /// Consider every episode in the index.
    #[default]
    All,
    /// Consider only these episode indices. An empty set selects nothing.
    Only(BTreeSet<u32>),
}

impl EpisodeSelection {
    /// Builds an explicit selection while de-duplicating episode indices.
    #[must_use]
    pub fn only(episode_indices: impl IntoIterator<Item = u32>) -> Self {
        Self::Only(episode_indices.into_iter().collect())
    }

    /// Whether one episode belongs to this analytics scope.
    #[must_use]
    pub fn includes(&self, episode_index: u32) -> bool {
        match self {
            Self::All => true,
            Self::Only(episode_indices) => episode_indices.contains(&episode_index),
        }
    }

    /// Whether the operation can use whole-dataset cached artifacts.
    #[must_use]
    pub fn is_all(&self) -> bool {
        matches!(self, Self::All)
    }

    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, Self::Only(episode_indices) if episode_indices.is_empty())
    }

    pub(crate) fn lance_filter_clause(&self) -> Option<String> {
        match self {
            Self::All => None,
            Self::Only(episode_indices) if episode_indices.is_empty() => None,
            Self::Only(episode_indices) => Some(format!(
                "episode_index IN ({})",
                episode_indices
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_selection_deduplicates_and_never_falls_back_to_all() {
        let selection = EpisodeSelection::only([4, 2, 4]);

        assert!(selection.includes(2));
        assert!(selection.includes(4));
        assert!(!selection.includes(3));
        assert_eq!(
            selection.lance_filter_clause().as_deref(),
            Some("episode_index IN (2, 4)")
        );
        assert!(EpisodeSelection::only([]).is_empty());
        assert!(!EpisodeSelection::only([]).is_all());
    }
}

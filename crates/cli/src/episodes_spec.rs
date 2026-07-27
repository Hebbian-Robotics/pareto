//! Parser for the `EPISODES_SPEC` grammar shared by `index`, `search`, and
//! `export`: a comma-separated list of episode indices and inclusive ranges,
//! e.g. `"0,3,7-9"` expands to `[0, 3, 7, 8, 9]`.

use anyhow::{Context, bail};
use pareto_api_types::NonEmptyEpisodeSelection;

/// A parsed `EPISODES_SPEC`: episode indices de-duplicated while preserving
/// first-occurrence order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EpisodesSpec(pub(crate) Vec<u32>);

/// Parses an `EPISODES_SPEC` like `"0,3,7-9"` into `[0, 3, 7, 8, 9]`.
///
/// Ranges are inclusive on both ends. Duplicates are dropped while preserving
/// the first occurrence order. Empty specs, empty items, reversed ranges, and
/// non-numeric items are rejected.
pub(crate) fn parse_episodes_spec(spec: &str) -> anyhow::Result<EpisodesSpec> {
    if spec.trim().is_empty() {
        bail!("episodes spec is empty; expected a comma-separated list like \"0,3,7-9\"");
    }
    let mut parsed_items = Vec::new();
    for raw_item in spec.split(',') {
        let item = raw_item.trim();
        if item.is_empty() {
            bail!(
                "episodes spec {spec:?} contains an empty item; \
                 expected a comma-separated list like \"0,3,7-9\""
            );
        }
        parsed_items.push(expand_spec_item(item)?);
    }
    let normalized_selection = NonEmptyEpisodeSelection::new(parsed_items.into_iter().flatten())
        .map_err(anyhow::Error::new)
        .with_context(|| format!("invalid episodes spec {spec:?}"))?;
    Ok(EpisodesSpec(normalized_selection.into_inner()))
}

/// Expands one comma-separated item: either a single index (`"7"`) or an
/// inclusive range (`"7-9"`).
fn expand_spec_item(item: &str) -> anyhow::Result<std::ops::RangeInclusive<u32>> {
    match item.split_once('-') {
        None => {
            let episode_index = parse_episode_index(item)?;
            Ok(episode_index..=episode_index)
        }
        Some((raw_range_start, raw_range_end)) => {
            let range_start = parse_episode_index(raw_range_start.trim())
                .with_context(|| format!("in range {item:?}"))?;
            let range_end = parse_episode_index(raw_range_end.trim())
                .with_context(|| format!("in range {item:?}"))?;
            if range_start > range_end {
                bail!("range {item:?} is reversed; expected start <= end");
            }
            Ok(range_start..=range_end)
        }
    }
}

fn parse_episode_index(text: &str) -> anyhow::Result<u32> {
    text.parse::<u32>()
        .with_context(|| format!("invalid episode index {text:?}; expected a non-negative integer"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_expecting_success(spec: &str) -> Vec<u32> {
        parse_episodes_spec(spec)
            .unwrap_or_else(|parse_error| panic!("spec {spec:?} must parse: {parse_error:#}"))
            .0
    }

    fn parse_expecting_error(spec: &str) -> String {
        match parse_episodes_spec(spec) {
            Ok(parsed_spec) => panic!("spec {spec:?} must be rejected, got {parsed_spec:?}"),
            Err(parse_error) => format!("{parse_error:#}"),
        }
    }

    #[test]
    fn parses_a_single_index() {
        assert_eq!(parse_expecting_success("5"), vec![5]);
    }

    #[test]
    fn parses_a_comma_list() {
        assert_eq!(parse_expecting_success("0,3,17"), vec![0, 3, 17]);
    }

    #[test]
    fn parses_an_inclusive_range() {
        assert_eq!(parse_expecting_success("7-9"), vec![7, 8, 9]);
    }

    #[test]
    fn parses_the_documented_mixed_example() {
        assert_eq!(parse_expecting_success("0,3,7-9"), vec![0, 3, 7, 8, 9]);
    }

    #[test]
    fn a_single_element_range_is_valid() {
        assert_eq!(parse_expecting_success("1-1"), vec![1]);
    }

    #[test]
    fn dedups_while_preserving_first_occurrence_order() {
        assert_eq!(parse_expecting_success("3,1,3,2-4,1"), vec![3, 1, 2, 4]);
    }

    #[test]
    fn tolerates_whitespace_around_items_and_range_ends() {
        assert_eq!(parse_expecting_success(" 0 , 2 - 4 "), vec![0, 2, 3, 4]);
    }

    #[test]
    fn rejects_an_empty_spec() {
        assert!(parse_expecting_error("").contains("empty"));
        assert!(parse_expecting_error("   ").contains("empty"));
    }

    #[test]
    fn rejects_empty_items() {
        assert!(parse_expecting_error("1,,2").contains("empty item"));
        assert!(parse_expecting_error("1,").contains("empty item"));
        assert!(parse_expecting_error(",1").contains("empty item"));
    }

    #[test]
    fn rejects_a_reversed_range() {
        assert!(parse_expecting_error("9-7").contains("reversed"));
    }

    #[test]
    fn rejects_non_numeric_items() {
        assert!(parse_expecting_error("a").contains("invalid episode index"));
        assert!(parse_expecting_error("1-b").contains("invalid episode index"));
        assert!(parse_expecting_error("1.5").contains("invalid episode index"));
    }

    #[test]
    fn rejects_a_double_dashed_range() {
        assert!(parse_expecting_error("1-2-3").contains("invalid episode index"));
    }

    #[test]
    fn rejects_open_ended_and_negative_looking_items() {
        assert!(parse_expecting_error("7-").contains("invalid episode index"));
        assert!(parse_expecting_error("-7").contains("invalid episode index"));
    }

    #[test]
    fn rejects_specs_expanding_beyond_the_safety_cap() {
        assert!(parse_expecting_error("0-2000000").contains("more than"));
    }
}

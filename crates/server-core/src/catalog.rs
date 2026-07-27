//! Dataset-catalog domain helpers shared by every catalog adapter.

use std::time::{SystemTime, UNIX_EPOCH};

use pareto_jobs::DatasetRecord;

/// Wall-clock Unix seconds stamped on a newly registered dataset.
pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// Allocates the id for a new dataset rooted at `dataset_root`: a slug of the
/// requested name when one is given (conversion destinations often end in a
/// generic `/lerobot` segment), otherwise of the root's directory name;
/// de-duplicated against `existing` with `-2`, `-3`, ... suffixes. The caller
/// must have already checked that the root itself is not registered (id reuse
/// happens at that level).
pub fn allocate_dataset_id(
    existing: &[DatasetRecord],
    dataset_root: &str,
    requested_name: Option<&str>,
) -> String {
    let slug_source = requested_name.map_or_else(
        || {
            std::path::Path::new(dataset_root).file_name().map_or_else(
                || "dataset".to_owned(),
                |file_name| file_name.to_string_lossy().into_owned(),
            )
        },
        ToOwned::to_owned,
    );
    let base_slug = slugify(&slug_source);
    let mut candidate_id = base_slug.clone();
    let mut dedup_suffix = 2_u32;
    while existing.iter().any(|entry| entry.id == candidate_id) {
        candidate_id = format!("{base_slug}-{dedup_suffix}");
        dedup_suffix += 1;
    }
    candidate_id
}

/// Lowercases and maps every non-alphanumeric run to a single `-`, trimming
/// leading/trailing dashes; an empty result becomes `"dataset"`.
fn slugify(name: &str) -> String {
    let mut slug = String::with_capacity(name.len());
    let mut previous_was_dash = false;
    for character in name.chars() {
        if character.is_ascii_alphanumeric() {
            slug.push(character.to_ascii_lowercase());
            previous_was_dash = false;
        } else if !previous_was_dash && !slug.is_empty() {
            slug.push('-');
            previous_was_dash = true;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    if slug.is_empty() {
        "dataset".to_owned()
    } else {
        slug
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(id: &str, dataset_root: &str) -> DatasetRecord {
        DatasetRecord {
            scope: pareto_api_types::DataScope::Public,
            id: id.to_owned(),
            dataset_root: dataset_root.to_owned(),
            created_at_unix_secs: 1,
            tags: std::collections::BTreeSet::default(),
        }
    }

    #[test]
    fn slugify_lowercases_and_dashes_non_alphanumerics() {
        assert_eq!(slugify("robot_data"), "robot-data");
        assert_eq!(slugify("My Data Set!"), "my-data-set");
        assert_eq!(slugify("--weird..name--"), "weird-name");
        assert_eq!(slugify(""), "dataset");
        assert_eq!(slugify("___"), "dataset");
    }

    #[test]
    fn colliding_slugs_get_numeric_suffixes() {
        let mut existing = Vec::new();
        let first_id = allocate_dataset_id(&existing, "/a/my_set", None);
        existing.push(record(&first_id, "/a/my_set"));
        let second_id = allocate_dataset_id(&existing, "/b/my_set", None);
        existing.push(record(&second_id, "/b/my_set"));
        let third_id = allocate_dataset_id(&existing, "/c/my-set", None);
        assert_eq!(first_id, "my-set");
        assert_eq!(second_id, "my-set-2");
        assert_eq!(third_id, "my-set-3");
    }

    #[test]
    fn a_requested_name_overrides_the_generic_directory_segment() {
        let existing = vec![record("existing-dataset", "/x/lerobot")];
        assert_eq!(
            allocate_dataset_id(&existing, "/datasets/robot-dataset/lerobot", None),
            "lerobot"
        );
        assert_eq!(
            allocate_dataset_id(
                &existing,
                "/datasets/robot-dataset/lerobot",
                Some("Robot Dataset"),
            ),
            "robot-dataset"
        );
        assert_eq!(
            allocate_dataset_id(&existing, "/y/lerobot", Some("existing-dataset"),),
            "existing-dataset-2"
        );
    }
}

//! Behavior tests for the one-object-per-annotation store: round-trips,
//! filtering, key/value boundary rejections, concurrency (distinct ids, both
//! persist), remove-missing, and forward-compatible reads. No fixture dataset
//! needed — every test runs over a local [`Storage`] in a tempdir.

use std::sync::Arc;

use pareto_index::{AnnotationKey, AnnotationRemoval, AnnotationStore, IndexError};
use pareto_storage::{GcsAuth, Storage, parse_storage_root};

/// Opens a local [`Storage`] rooted at a fresh tempdir; the guard keeps the
/// directory alive for the test.
fn local_storage() -> (tempfile::TempDir, Storage) {
    let scratch = tempfile::tempdir().expect("tempdir");
    let root = parse_storage_root(scratch.path().to_str().expect("utf-8 tempdir"))
        .expect("bare path parses to a local root");
    let storage = Storage::open(&root, &GcsAuth::Default).expect("open local storage");
    (scratch, storage)
}

async fn open_store(storage: Storage) -> AnnotationStore {
    AnnotationStore::open(storage).await.expect("open store")
}

fn parse_key(raw_key: &str) -> AnnotationKey {
    AnnotationKey::parse(raw_key).expect("valid key")
}

#[tokio::test]
async fn add_list_filter_and_remove_round_trip() {
    let (_scratch, storage) = local_storage();
    let store = open_store(storage).await;

    let blur_annotation = store
        .add(
            "tester",
            3,
            parse_key("quality/blur-score"),
            serde_json::json!(0.75),
            Some("motion blur on the wrist camera".to_owned()),
        )
        .await
        .expect("add blur");
    let outcome_annotation = store
        .add(
            "labeler-bot",
            5,
            parse_key("outcome/success"),
            serde_json::json!(true),
            None,
        )
        .await
        .expect("add outcome");

    // Unfiltered list is sorted by creation order (blur was added first).
    let all_annotations = store.list(None, None).await.expect("list all");
    assert_eq!(all_annotations.len(), 2);
    assert_eq!(all_annotations[0], blur_annotation);
    assert_eq!(all_annotations[1], outcome_annotation);
    assert_ne!(blur_annotation.id, outcome_annotation.id);
    assert!(blur_annotation.created_unix_secs > 0);
    assert_eq!(blur_annotation.actor, "tester");
    assert_eq!(blur_annotation.episode_index, 3);
    assert_eq!(
        blur_annotation.note.as_deref(),
        Some("motion blur on the wrist camera")
    );

    // Episode filter.
    let episode_five = store.list(Some(5), None).await.expect("list episode 5");
    assert_eq!(episode_five, vec![outcome_annotation.clone()]);
    assert!(store.list(Some(99), None).await.expect("list").is_empty());

    // Key-prefix filter selects a namespace.
    let quality_namespace = store
        .list(None, Some("quality/"))
        .await
        .expect("list prefix");
    assert_eq!(quality_namespace, vec![blur_annotation.clone()]);
    assert!(
        store
            .list(None, Some("nope/"))
            .await
            .expect("list")
            .is_empty()
    );

    // Combined filters.
    let both = store
        .list(Some(3), Some("quality/"))
        .await
        .expect("list combined");
    assert_eq!(both.len(), 1);

    // Remove deletes the object.
    assert_eq!(
        store.remove(&blur_annotation.id).await.expect("remove"),
        AnnotationRemoval::Removed
    );
    let after_removal = store.list(None, None).await.expect("list after removal");
    assert_eq!(after_removal, vec![outcome_annotation]);

    // Removing again (or a never-existing id) is NotFound, not an error.
    assert_eq!(
        store
            .remove(&blur_annotation.id)
            .await
            .expect("second remove"),
        AnnotationRemoval::NotFound
    );
    assert_eq!(
        store
            .remove("ann-does-not-exist")
            .await
            .expect("unknown remove"),
        AnnotationRemoval::NotFound
    );
}

#[tokio::test]
async fn annotations_persist_across_store_instances() {
    let (_scratch, storage) = local_storage();
    let added = open_store(storage.child(""))
        .await
        .add(
            "tester",
            1,
            parse_key("quality/ok"),
            serde_json::json!("fine"),
            None,
        )
        .await
        .expect("add");

    let reopened_store = open_store(storage).await;
    let listed = reopened_store.list(None, None).await.expect("list");
    assert_eq!(listed, vec![added]);
}

#[tokio::test]
async fn non_scalar_values_are_rejected_and_nothing_is_written() {
    let (_scratch, storage) = local_storage();
    let store = open_store(storage).await;
    for bad_value in [
        serde_json::json!(null),
        serde_json::json!([1, 2, 3]),
        serde_json::json!({"nested": 1}),
    ] {
        let rejection = store
            .add("tester", 0, parse_key("ns/key"), bad_value, None)
            .await
            .expect_err("non-scalar value must be rejected");
        assert!(
            matches!(rejection, IndexError::InvalidAnnotationValue { .. }),
            "unexpected error: {rejection}"
        );
    }
    assert!(store.list(None, None).await.expect("list").is_empty());
}

#[test]
fn malformed_keys_are_rejected_at_the_parse_boundary() {
    for bad_key in ["noslash", "/x", "x/", "A/b", "a/b c", "a//b"] {
        let rejection = AnnotationKey::parse(bad_key).expect_err("must reject");
        assert!(matches!(rejection, IndexError::InvalidAnnotationKey { .. }));
    }
}

#[tokio::test]
async fn concurrent_adds_get_distinct_ids_and_all_persist() {
    let (_scratch, storage) = local_storage();
    let store = Arc::new(open_store(storage).await);
    let adds_per_task = 10;

    let mut handles = Vec::new();
    for (actor, episode_index) in [("task-a", 1_u32), ("task-b", 2_u32)] {
        let store = Arc::clone(&store);
        handles.push(tokio::spawn(async move {
            for _ in 0..adds_per_task {
                store
                    .add(
                        actor,
                        episode_index,
                        parse_key("stress/marker"),
                        serde_json::json!(episode_index),
                        None,
                    )
                    .await
                    .expect("concurrent add");
            }
        }));
    }
    for handle in handles {
        handle.await.expect("join add task");
    }

    let all_annotations = store.list(None, None).await.expect("list");
    assert_eq!(all_annotations.len(), 2 * adds_per_task);
    let unique_ids: std::collections::HashSet<&str> = all_annotations
        .iter()
        .map(|annotation| annotation.id.as_str())
        .collect();
    assert_eq!(unique_ids.len(), 2 * adds_per_task, "ids must be unique");
    for actor in ["task-a", "task-b"] {
        let actor_count = all_annotations
            .iter()
            .filter(|annotation| annotation.actor == actor)
            .count();
        assert_eq!(actor_count, adds_per_task);
    }
}

#[tokio::test]
async fn unparseable_annotation_objects_are_skipped_and_the_rest_fold() {
    let (_scratch, storage) = local_storage();
    let store = open_store(storage.child("")).await;
    let first = store
        .add(
            "tester",
            0,
            parse_key("ns/first"),
            serde_json::json!(1),
            None,
        )
        .await
        .expect("first add");
    let second = store
        .add(
            "tester",
            0,
            parse_key("ns/second"),
            serde_json::json!(2),
            None,
        )
        .await
        .expect("second add");

    // A future writer drops an object this build cannot parse into the same
    // prefix; reads must skip it and still fold the readable annotations.
    storage
        .put_bytes("annotations/ann-garbage.json", b"not json at all".to_vec())
        .await
        .expect("write unparseable object");

    let listed = store.list(None, None).await.expect("list");
    assert_eq!(listed, vec![first, second]);
}

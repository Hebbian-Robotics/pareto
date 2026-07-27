//! Behavior tests for a local-filesystem [`Storage`]: the same API surface the
//! GCS path uses, exercised over a tempdir so it runs everywhere.

use serde::{Deserialize, Serialize};
use pareto_storage::{FetchOutcome, GcsAuth, PutOutcome, Storage, StorageError, parse_storage_root};

/// Opens a local [`Storage`] rooted at a fresh tempdir. Returns the guard so
/// the directory outlives the storage handle.
fn local_storage() -> (tempfile::TempDir, Storage) {
    let scratch = tempfile::tempdir().expect("tempdir");
    let root = parse_storage_root(scratch.path().to_str().expect("utf-8 tempdir"))
        .expect("bare path parses to a local root");
    // GcsAuth is ignored for a local root.
    let storage = Storage::open(&root, &GcsAuth::Default).expect("open local storage");
    (scratch, storage)
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Manifest {
    dataset: String,
    episodes: u32,
}

#[tokio::test]
async fn put_then_get_round_trips_the_bytes() {
    let (_scratch, storage) = local_storage();

    storage
        .put_bytes("a/data.bin", b"pareto".to_vec())
        .await
        .expect("put");
    let got = storage.get_bytes("a/data.bin").await.expect("get");

    assert_eq!(got.as_deref(), Some(b"pareto".as_slice()));
}

#[tokio::test]
async fn get_bytes_on_a_missing_key_is_none_not_an_error() {
    let (_scratch, storage) = local_storage();

    let got = storage.get_bytes("does/not/exist").await.expect("get");

    assert_eq!(got, None);
}

#[tokio::test]
async fn get_to_file_publishes_the_complete_object_at_a_nested_destination() {
    let (_storage_directory, storage) = local_storage();
    let destination_directory = tempfile::tempdir().expect("destination tempdir");
    let destination_path = destination_directory
        .path()
        .join("nested")
        .join("artifact.bin");
    let expected_bytes = vec![0x5a; 128 * 1024 + 37];
    storage
        .put_bytes("artifacts/source.bin", expected_bytes.clone())
        .await
        .expect("seed source object");

    let fetch_outcome = storage
        .get_to_file("artifacts/source.bin", &destination_path)
        .await
        .expect("fetch object to file");

    assert_eq!(fetch_outcome, FetchOutcome::Fetched);
    assert_eq!(
        tokio::fs::read(&destination_path)
            .await
            .expect("read fetched destination"),
        expected_bytes
    );
    let partial_path = destination_path.with_extension("bin.partial");
    assert!(
        !tokio::fs::try_exists(&partial_path)
            .await
            .expect("inspect partial destination"),
        "a completed fetch must not leave its partial sibling"
    );
}

#[tokio::test]
async fn put_json_then_get_json_round_trips_the_value() {
    let (_scratch, storage) = local_storage();
    let manifest = Manifest {
        dataset: "acme".to_owned(),
        episodes: 12,
    };

    storage
        .put_json("acme/manifest.json", &manifest)
        .await
        .expect("put_json");
    let got: Option<Manifest> = storage
        .get_json("acme/manifest.json")
        .await
        .expect("get_json");

    assert_eq!(got, Some(manifest));
}

#[tokio::test]
async fn get_json_on_a_missing_key_is_none() {
    let (_scratch, storage) = local_storage();

    let got: Option<Manifest> = storage.get_json("missing.json").await.expect("get_json");

    assert_eq!(got, None);
}

#[tokio::test]
async fn exists_reflects_presence_and_absence() {
    let (_scratch, storage) = local_storage();

    assert!(!storage.exists("k").await.expect("exists before"));
    storage.put_bytes("k", b"v".to_vec()).await.expect("put");
    assert!(storage.exists("k").await.expect("exists after"));
}

#[tokio::test]
async fn list_returns_keys_under_the_prefix_relative_to_the_root() {
    let (_scratch, storage) = local_storage();
    storage
        .put_bytes("a/1.txt", b"1".to_vec())
        .await
        .expect("put");
    storage
        .put_bytes("a/2.txt", b"2".to_vec())
        .await
        .expect("put");
    storage
        .put_bytes("b/3.txt", b"3".to_vec())
        .await
        .expect("put");

    let mut listing_progress = Vec::new();
    let under_a = storage
        .list_with_progress("a", |objects_discovered| {
            listing_progress.push(objects_discovered);
        })
        .await
        .expect("list a with progress");
    assert_eq!(under_a, vec!["a/1.txt".to_owned(), "a/2.txt".to_owned()]);
    assert_eq!(listing_progress, vec![1, 2]);

    let everything = storage.list("").await.expect("list all");
    assert_eq!(
        everything,
        vec![
            "a/1.txt".to_owned(),
            "a/2.txt".to_owned(),
            "b/3.txt".to_owned()
        ]
    );
}

#[tokio::test]
async fn put_if_absent_creates_first_then_reports_already_exists() {
    let (_scratch, storage) = local_storage();

    let first = storage
        .put_if_absent("locks/build.lock", b"owner-1".to_vec())
        .await
        .expect("first create");
    let second = storage
        .put_if_absent("locks/build.lock", b"owner-2".to_vec())
        .await
        .expect("second create");

    assert_eq!(first, PutOutcome::Created);
    assert_eq!(second, PutOutcome::AlreadyExists);
    // The losing writer must NOT have overwritten the winner's marker.
    let held = storage.get_bytes("locks/build.lock").await.expect("get");
    assert_eq!(held.as_deref(), Some(b"owner-1".as_slice()));
}

#[tokio::test]
async fn put_file_if_absent_streams_and_preserves_the_first_immutable_object() {
    let (scratch, storage) = local_storage();
    let source_path = scratch.path().join("large-source.bin");
    let source_bytes = vec![0x5a; 17 * 1024 * 1024 + 37];
    std::fs::write(&source_path, &source_bytes).expect("write source fixture");

    let first = storage
        .put_file_if_absent("raw/source.bin", &source_path)
        .await
        .expect("first file publish");
    let second = storage
        .put_file_if_absent("raw/source.bin", &source_path)
        .await
        .expect("idempotent file publish");

    assert_eq!(first, PutOutcome::Created);
    assert_eq!(second, PutOutcome::AlreadyExists);
    assert_eq!(
        storage
            .get_bytes("raw/source.bin")
            .await
            .expect("read published file")
            .as_deref(),
        Some(source_bytes.as_slice())
    );
    assert!(
        storage
            .list("raw")
            .await
            .expect("list published files")
            .iter()
            .all(|key| !key.contains(".upload-")),
        "temporary upload objects must be removed"
    );
}

#[tokio::test]
async fn put_file_if_absent_rejects_an_existing_object_with_a_different_size() {
    let (scratch, storage) = local_storage();
    storage
        .put_bytes("raw/source.bin", b"old".to_vec())
        .await
        .expect("seed conflicting object");
    let source_path = scratch.path().join("source.bin");
    std::fs::write(&source_path, b"new-and-longer").expect("write source fixture");

    let error = storage
        .put_file_if_absent("raw/source.bin", &source_path)
        .await
        .expect_err("size conflict must fail");

    assert!(matches!(error, StorageError::UnexpectedObjectSize { .. }));
}

#[tokio::test]
async fn put_file_if_absent_publishes_an_empty_file_without_multipart_parts() {
    let (_storage_directory, storage) = local_storage();
    let source_directory = tempfile::tempdir().expect("source tempdir");
    let source_path = source_directory.path().join("empty.bin");
    std::fs::write(&source_path, []).expect("empty source file");

    assert_eq!(
        storage
            .put_file_if_absent("raw/empty.bin", &source_path)
            .await
            .expect("publish empty file"),
        PutOutcome::Created
    );
    assert_eq!(
        storage
            .get_bytes("raw/empty.bin")
            .await
            .expect("read empty file")
            .expect("empty file exists")
            .len(),
        0
    );
}

#[tokio::test]
async fn delete_removes_the_object_and_is_idempotent_on_a_missing_key() {
    let (_scratch, storage) = local_storage();
    storage.put_bytes("k", b"v".to_vec()).await.expect("put");

    storage.delete("k").await.expect("delete present");
    assert_eq!(storage.get_bytes("k").await.expect("get"), None);

    // Deleting an already-absent key is a success (idempotent).
    storage.delete("k").await.expect("delete missing is ok");
}

#[tokio::test]
async fn delete_prefix_removes_a_whole_subtree_and_returns_the_count() {
    let (_scratch, storage) = local_storage();
    storage
        .put_bytes("sub/x", b"x".to_vec())
        .await
        .expect("put");
    storage
        .put_bytes("sub/y", b"y".to_vec())
        .await
        .expect("put");
    storage
        .put_bytes("sub/nested/z", b"z".to_vec())
        .await
        .expect("put");
    storage
        .put_bytes("keep/outside", b"keep".to_vec())
        .await
        .expect("put");

    let deleted = storage.delete_prefix("sub").await.expect("delete_prefix");

    assert_eq!(deleted, 3);
    assert!(storage.list("sub").await.expect("list sub").is_empty());
    // A sibling prefix is untouched.
    assert_eq!(storage.list("keep").await.expect("list keep").len(), 1);
}

#[tokio::test]
async fn child_scopes_keys_listings_and_lance_uris_under_the_subkey() {
    let (_scratch, storage) = local_storage();
    let index = storage.child("indexes/acme");

    // A key written through the child lands under the subkey when viewed from
    // the parent, and lists relative to the child from the child.
    index
        .put_bytes("manifest.json", b"{}".to_vec())
        .await
        .expect("child put");
    assert_eq!(
        index.list("").await.expect("child list"),
        vec!["manifest.json".to_owned()]
    );
    assert_eq!(
        storage.list("").await.expect("parent list"),
        vec!["indexes/acme/manifest.json".to_owned()]
    );
    assert_eq!(
        storage
            .get_bytes("indexes/acme/manifest.json")
            .await
            .expect("parent get")
            .as_deref(),
        Some(b"{}".as_slice())
    );

    // The child's lance URI points one level deeper than the parent's.
    assert!(
        index
            .lance_table_uri("frames.lance")
            .ends_with("indexes/acme/frames.lance")
    );
    assert!(index.describe().ends_with("indexes/acme"));
}

#[test]
fn lance_storage_options_is_empty_for_a_local_root() {
    let (_scratch, storage) = local_storage();
    assert!(
        storage.lance_storage_options().is_empty(),
        "a local root needs no lance storage options"
    );
    // A child of a local root inherits the (empty) option set.
    assert!(
        storage
            .child("indexes/acme")
            .lance_storage_options()
            .is_empty()
    );
}

#[test]
fn lance_storage_options_carries_the_bearer_token_only_for_gcs_bearer_auth() {
    // Building a GCS handle with a bearer token does no network I/O.
    let root = parse_storage_root("gs://bucket/prefix").expect("gs root");
    let bearer = Storage::open(&root, &GcsAuth::BearerToken("tok-123".to_owned()))
        .expect("open gcs with bearer");
    assert_eq!(
        bearer.lance_storage_options(),
        vec![("google_storage_token".to_owned(), "tok-123".to_owned())]
    );
    // A child shares the parent's auth, so it surfaces the same token.
    assert_eq!(
        bearer.child("indexes/acme").lance_storage_options(),
        vec![("google_storage_token".to_owned(), "tok-123".to_owned())]
    );

    // GcsAuth::Default lets lance resolve credentials itself: no options.
    let default_auth = Storage::open(&root, &GcsAuth::Default).expect("open gcs default");
    assert!(default_auth.lance_storage_options().is_empty());
}

#[test]
fn lance_table_uri_for_a_local_root_is_an_absolute_path_under_the_root() {
    let (scratch, storage) = local_storage();
    let uri = storage.lance_table_uri("index/frames.lance");

    assert!(
        std::path::Path::new(&uri).is_absolute(),
        "local lance uri must be absolute, got {uri}"
    );
    assert!(uri.ends_with("index/frames.lance"), "got {uri}");
    // Describes the (canonical) root, no secrets.
    assert!(
        storage.describe().contains(
            scratch
                .path()
                .file_name()
                .expect("tempdir name")
                .to_str()
                .expect("utf-8")
        )
    );
}

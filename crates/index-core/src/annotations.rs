//! Persistent, namespaced episode annotations stored on the index
//! [`Storage`], one object per annotation.
//!
//! # Storage model
//!
//! Each annotation is a standalone JSON object at
//! `annotations/{id}.json` under the index root. Object stores have no append
//! and no rename, so there is NO shared log and NO write lock: a unique key per
//! annotation makes every write an independent create. Listing folds the
//! `annotations/` prefix and reads each object.
//!
//! # Ids
//!
//! A new id is `ann-{uuid-v7}`. The UUID's leading unix-millisecond timestamp
//! makes an in-process listing sort chronologically (the `uuid` crate's shared
//! v7 context keeps same-millisecond ids monotonic within a process), and its
//! random bits make a cross-process collision astronomically unlikely. As a
//! hard guarantee, [`AnnotationStore::add`] writes with `put_if_absent` and
//! regenerates the id on the (vanishingly rare) collision, so a duplicate id
//! never silently clobbers an existing annotation.
//!
//! # Forward compatibility
//!
//! An object that fails to deserialize into an [`Annotation`] is skipped with a
//! warning (a newer writer may have written something this build cannot read);
//! unknown fields inside a readable object are ignored by serde, so newer
//! writers can extend records without breaking older readers.

use std::cmp::Ordering as ComparisonOrdering;
use std::collections::HashMap;
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

use nutype::nutype;
use serde::{Deserialize, Serialize};
use pareto_storage::{PutOutcome, Storage};

use crate::error::IndexError;

/// Retry budget for allocating a collision-free annotation id via
/// `put_if_absent`. One retry is already effectively impossible to reach; the
/// budget only bounds a pathological storage fault.
const MAX_ANNOTATION_ID_ATTEMPTS: usize = 8;

/// Key prefix (relative to the index root) under which annotation objects live.
const ANNOTATIONS_PREFIX: &str = "annotations/";

/// Reserved annotation key used to persist the mutually-exclusive episode
/// curation flag. Application callers should use the typed curation helpers
/// instead of writing this key through the generic annotation API.
pub const CURATION_FLAG_ANNOTATION_KEY: &str = "curation/flag";

/// A namespaced annotation key of the shape `namespace/key`, e.g.
/// `quality/gripper-occluded`. Both parts are non-empty and restricted to
/// `[a-z0-9_.-]+`. Parsed once at the boundary via [`AnnotationKey::parse`];
/// downstream code can trust the shape. Serializes as the plain string.
#[nutype(
    validate(predicate = |raw_key| is_valid_annotation_key(raw_key)),
    derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, AsRef, Serialize, Deserialize)
)]
pub struct AnnotationKey(String);

fn is_valid_annotation_key(raw_key: &str) -> bool {
    raw_key
        .split_once('/')
        .is_some_and(|(namespace, key_name)| {
            !namespace.is_empty()
                && !key_name.is_empty()
                && namespace.chars().all(is_allowed_key_character)
                && key_name.chars().all(is_allowed_key_character)
        })
}

impl AnnotationKey {
    /// Parses `namespace/key` (both parts non-empty, `[a-z0-9_.-]+` only).
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::InvalidAnnotationKey`] when the shape or the
    /// character set is violated.
    pub fn parse(raw_key: &str) -> Result<Self, IndexError> {
        let Some((namespace, key_name)) = raw_key.split_once('/') else {
            return Err(IndexError::InvalidAnnotationKey {
                detail: format!("{raw_key:?} must have the shape \"namespace/key\""),
            });
        };
        for (part_label, part) in [("namespace", namespace), ("key", key_name)] {
            if part.is_empty() {
                return Err(IndexError::InvalidAnnotationKey {
                    detail: format!("{raw_key:?} has an empty {part_label} part"),
                });
            }
            if !part.chars().all(is_allowed_key_character) {
                return Err(IndexError::InvalidAnnotationKey {
                    detail: format!(
                        "{raw_key:?} {part_label} part must match [a-z0-9_.-]+ \
                         (lowercase ascii, digits, '_', '.', '-')"
                    ),
                });
            }
        }
        Ok(Self::try_new(raw_key.to_owned())
            .expect("the domain-specific validation above proves the annotation key invariant"))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        self.as_ref()
    }
}

fn is_allowed_key_character(character: char) -> bool {
    character.is_ascii_lowercase() || character.is_ascii_digit() || "_.-".contains(character)
}

impl fmt::Display for AnnotationKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_ref())
    }
}

impl TryFrom<String> for AnnotationKey {
    type Error = IndexError;

    fn try_from(raw_key: String) -> Result<Self, Self::Error> {
        Self::parse(&raw_key)
    }
}

impl From<AnnotationKey> for String {
    fn from(key: AnnotationKey) -> Self {
        key.into_inner()
    }
}

/// One episode annotation, as returned by [`AnnotationStore::add`] and
/// [`AnnotationStore::list`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Annotation {
    /// Unique id (`ann-{uuid-v7}`), the handle for
    /// [`AnnotationStore::remove`] and the object key stem.
    pub id: String,
    /// Unix timestamp (seconds) when the annotation was added.
    pub created_unix_secs: u64,
    /// Who added it (free-form: a username, service name, model id, …).
    pub actor: String,
    /// Namespaced key, e.g. `quality/gripper-occluded`.
    pub key: AnnotationKey,
    /// Scalar payload. Restricted to JSON string | number | bool at the
    /// [`AnnotationStore::add`] boundary; the field stays `serde_json::Value`
    /// (rather than a refined scalar type) because the object store and the
    /// HTTP surface both speak raw JSON — a documented exception, guarded by
    /// [`AnnotationStore::add`] rejecting arrays/objects/null.
    pub value: serde_json::Value,
    /// Episode the annotation is attached to.
    pub episode_index: u32,
    /// Optional free-form human note.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Monotonic logical revision used only by the reserved curation flag.
    /// Generic and legacy annotation objects omit it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curation_revision: Option<u64>,
}

/// Human curation state assigned to an episode. Exactly one variant may be
/// active for an episode at a time; absence means the episode is unflagged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EpisodeCurationFlag {
    Good,
    Bad,
    NeedsReview,
    FlaggedOutlier,
}

impl EpisodeCurationFlag {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Good => "good",
            Self::Bad => "bad",
            Self::NeedsReview => "needs-review",
            Self::FlaggedOutlier => "flagged-outlier",
        }
    }

    /// Parses the scalar annotation payload used by the reserved key.
    #[must_use]
    pub fn from_annotation_value(value: &serde_json::Value) -> Option<Self> {
        match value.as_str() {
            Some("good") => Some(Self::Good),
            Some("bad") => Some(Self::Bad),
            Some("needs-review") => Some(Self::NeedsReview),
            Some("flagged-outlier") => Some(Self::FlaggedOutlier),
            _ => None,
        }
    }
}

/// The current typed curation flag plus the annotation object that owns it.
#[derive(Debug, Clone, PartialEq)]
pub struct EpisodeCurationFlagAssignment {
    pub annotation: Annotation,
    pub flag: EpisodeCurationFlag,
}

/// Outcome of replacing an episode's curation flag. Repeating the same write
/// is an explicit success without creating another annotation object.
/// Concurrent writers may leave multiple physical objects because object
/// stores provide no cross-replica transaction; readers still expose exactly
/// one logical state through [`current_episode_curation_flags`]'s deterministic
/// last-write-wins order.
#[derive(Debug, Clone, PartialEq)]
pub enum EpisodeCurationFlagUpdate {
    Unchanged(EpisodeCurationFlagAssignment),
    Replaced {
        assignment: EpisodeCurationFlagAssignment,
        removed_annotation_ids: Vec<String>,
    },
}

/// Outcome of [`AnnotationStore::remove`]. Both variants are successes the
/// caller branches on; removing an id that never existed (or was already
/// removed) is [`AnnotationRemoval::NotFound`], not an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum AnnotationRemoval {
    /// The annotation object was deleted; it no longer lists.
    Removed,
    /// No annotation with that id exists; nothing was deleted.
    NotFound,
}

/// Annotation store for one index, backed by the index [`Storage`] (one object
/// per annotation under `annotations/`; see the module docs).
#[derive(Debug)]
pub struct AnnotationStore {
    storage: Storage,
}

/// Values shared by the public annotation writers and the collision-safe
/// object creation loop.
struct NewAnnotation<'a> {
    actor: &'a str,
    episode_index: u32,
    key: AnnotationKey,
    value: serde_json::Value,
    note: Option<String>,
    curation_revision: Option<u64>,
}

impl AnnotationStore {
    /// Opens the store for the index rooted at `storage`. Annotation objects
    /// are created lazily on the first [`AnnotationStore::add`].
    ///
    /// # Errors
    ///
    /// Currently infallible, but returns `Result` for symmetry with the rest of
    /// the async storage API (and so callers need not change if opening grows a
    /// validation step).
    #[allow(clippy::unused_async)] // async + Result for API symmetry; phase 2 awaits this.
    pub async fn open(storage: Storage) -> Result<Self, IndexError> {
        Ok(Self { storage })
    }

    /// Writes one annotation as its own object and returns it (with its
    /// generated id and timestamp).
    ///
    /// The object is written with `put_if_absent`, so a generated id that
    /// collides with an existing object never clobbers it: the id is
    /// regenerated and the write retried, up to [`MAX_ANNOTATION_ID_ATTEMPTS`].
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::InvalidAnnotationValue`] for a non-scalar `value`
    /// (arrays, objects, and null are rejected), [`IndexError::Storage`] on a
    /// write failure, and [`IndexError::AnnotationIdCollision`] if every
    /// generated id in the retry budget already existed (astronomically
    /// unlikely; a real occurrence signals a storage fault).
    pub async fn add(
        &self,
        actor: &str,
        episode_index: u32,
        key: AnnotationKey,
        value: serde_json::Value,
        note: Option<String>,
    ) -> Result<Annotation, IndexError> {
        self.add_with_id_generator(
            NewAnnotation {
                actor,
                episode_index,
                key,
                value,
                note,
                curation_revision: None,
            },
            new_annotation_id,
        )
        .await
    }

    /// The collision-safe write loop [`AnnotationStore::add`] delegates to,
    /// generic over the id source so the retry path is unit-testable with an
    /// injected generator.
    async fn add_with_id_generator(
        &self,
        new_annotation: NewAnnotation<'_>,
        mut generate_id: impl FnMut() -> String,
    ) -> Result<Annotation, IndexError> {
        validate_annotation_value(&new_annotation.value)?;
        let created_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        for _attempt in 0..MAX_ANNOTATION_ID_ATTEMPTS {
            let annotation = Annotation {
                id: generate_id(),
                created_unix_secs,
                actor: new_annotation.actor.to_owned(),
                key: new_annotation.key.clone(),
                value: new_annotation.value.clone(),
                episode_index: new_annotation.episode_index,
                note: new_annotation.note.clone(),
                curation_revision: new_annotation.curation_revision,
            };
            match self
                .storage
                .put_json_if_absent(&annotation_object_key(&annotation.id), &annotation)
                .await?
            {
                PutOutcome::Created => return Ok(annotation),
                // The generated id already exists; fall through to the next
                // loop iteration to regenerate and retry rather than
                // overwriting the existing annotation.
                PutOutcome::AlreadyExists => {}
            }
        }
        Err(IndexError::AnnotationIdCollision {
            attempts: MAX_ANNOTATION_ID_ATTEMPTS,
        })
    }

    /// Lists annotations, optionally filtered by episode and/or a plain string
    /// prefix of the key (e.g. `"quality/"` selects one namespace), sorted by
    /// `(created_unix_secs, id)` — which is insertion order for annotations
    /// added within one process (the id's leading uuid-v7 timestamp breaks
    /// same-second ties).
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Storage`] when listing or reading an object fails.
    pub async fn list(
        &self,
        episode_index: Option<u32>,
        key_prefix: Option<&str>,
    ) -> Result<Vec<Annotation>, IndexError> {
        let object_keys = self.storage.list(ANNOTATIONS_PREFIX).await?;
        let mut annotations: Vec<Annotation> = Vec::with_capacity(object_keys.len());
        for object_key in object_keys {
            let Some(object_bytes) = self.storage.get_bytes(&object_key).await? else {
                // A concurrent remove deleted the object between list and read.
                continue;
            };
            match serde_json::from_slice::<Annotation>(&object_bytes) {
                Ok(annotation) => annotations.push(annotation),
                Err(parse_error) => tracing::warn!(
                    object_key,
                    %parse_error,
                    "skipping unparseable annotation object (forward compatibility)"
                ),
            }
        }
        annotations.retain(|annotation| {
            episode_index.is_none_or(|wanted| annotation.episode_index == wanted)
                && key_prefix.is_none_or(|prefix| annotation.key.as_str().starts_with(prefix))
        });
        annotations.sort_by(|left, right| {
            left.created_unix_secs
                .cmp(&right.created_unix_secs)
                .then_with(|| left.id.cmp(&right.id))
        });
        Ok(annotations)
    }

    /// Deletes the annotation object with `id`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Storage`] on a storage failure.
    pub async fn remove(&self, id: &str) -> Result<AnnotationRemoval, IndexError> {
        let object_key = annotation_object_key(id);
        if !self.storage.exists(&object_key).await? {
            return Ok(AnnotationRemoval::NotFound);
        }
        self.storage.delete(&object_key).await?;
        Ok(AnnotationRemoval::Removed)
    }

    /// Lists only reserved curation-flag annotations, retaining malformed
    /// payloads so replacement/clear operations can clean them up.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Storage`] when annotation objects cannot be
    /// listed or read.
    pub async fn list_curation_flag_annotations(
        &self,
        episode_index: Option<u32>,
    ) -> Result<Vec<Annotation>, IndexError> {
        let mut annotations = self
            .list(episode_index, Some(CURATION_FLAG_ANNOTATION_KEY))
            .await?;
        annotations.retain(|annotation| annotation.key.as_str() == CURATION_FLAG_ANNOTATION_KEY);
        Ok(annotations)
    }

    /// Replaces the episode's curation state with one typed flag. The new
    /// object is created before stale objects are removed, so a later delete
    /// failure cannot erase the requested state. Two replicas may both create
    /// before either observes the other; that can leave duplicate physical
    /// objects, but [`current_episode_curation_flags`] resolves them to one
    /// logical last-write-wins flag.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError`] when the replacement object cannot be created or
    /// a stale curation object cannot be removed.
    pub async fn set_curation_flag(
        &self,
        actor: &str,
        episode_index: u32,
        flag: EpisodeCurationFlag,
    ) -> Result<EpisodeCurationFlagUpdate, IndexError> {
        let existing_annotations = self
            .list_curation_flag_annotations(Some(episode_index))
            .await?;
        if existing_annotations.len() == 1
            && EpisodeCurationFlag::from_annotation_value(&existing_annotations[0].value)
                == Some(flag)
        {
            return Ok(EpisodeCurationFlagUpdate::Unchanged(
                EpisodeCurationFlagAssignment {
                    annotation: existing_annotations[0].clone(),
                    flag,
                },
            ));
        }

        let annotation = self
            .add_with_id_generator(
                NewAnnotation {
                    actor,
                    episode_index,
                    key: AnnotationKey::parse(CURATION_FLAG_ANNOTATION_KEY)?,
                    value: serde_json::Value::String(flag.as_str().to_owned()),
                    note: None,
                    curation_revision: Some(next_curation_revision(&existing_annotations)),
                },
                new_annotation_id,
            )
            .await?;
        let mut removed_annotation_ids = Vec::with_capacity(existing_annotations.len());
        for existing_annotation in existing_annotations {
            if self.remove(&existing_annotation.id).await? == AnnotationRemoval::Removed {
                removed_annotation_ids.push(existing_annotation.id);
            }
        }
        Ok(EpisodeCurationFlagUpdate::Replaced {
            assignment: EpisodeCurationFlagAssignment { annotation, flag },
            removed_annotation_ids,
        })
    }

    /// Clears every reserved curation object for an episode, including unknown
    /// payloads written by a newer or older client. Returns ids actually
    /// removed so the server can emit the same events as generic removals.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Storage`] when curation objects cannot be listed
    /// or removed.
    pub async fn clear_curation_flag(&self, episode_index: u32) -> Result<Vec<String>, IndexError> {
        let existing_annotations = self
            .list_curation_flag_annotations(Some(episode_index))
            .await?;
        let mut removed_annotation_ids = Vec::with_capacity(existing_annotations.len());
        for existing_annotation in existing_annotations {
            if self.remove(&existing_annotation.id).await? == AnnotationRemoval::Removed {
                removed_annotation_ids.push(existing_annotation.id);
            }
        }
        Ok(removed_annotation_ids)
    }
}

fn next_curation_revision(existing_annotations: &[Annotation]) -> u64 {
    existing_annotations
        .iter()
        .filter_map(|annotation| annotation.curation_revision)
        .max()
        .unwrap_or_default()
        .saturating_add(1)
}

/// Resolves one logical current flag per episode regardless of input order.
/// Last-write-wins compares the curation logical revision, then the immutable
/// object id for simultaneous writers. Objects without a revision fall back to
/// their creation time, then the id. Malformed reserved payloads are ignored
/// for forward compatibility instead of erasing a known state.
#[must_use]
pub fn current_episode_curation_flags(
    annotations: &[Annotation],
) -> HashMap<u32, EpisodeCurationFlagAssignment> {
    let mut assignments = HashMap::new();
    for annotation in annotations {
        if annotation.key.as_str() != CURATION_FLAG_ANNOTATION_KEY {
            continue;
        }
        let Some(flag) = EpisodeCurationFlag::from_annotation_value(&annotation.value) else {
            tracing::warn!(
                annotation_id = %annotation.id,
                episode_index = annotation.episode_index,
                value = %annotation.value,
                "ignoring unknown curation flag annotation value"
            );
            continue;
        };
        let candidate_assignment = EpisodeCurationFlagAssignment {
            annotation: annotation.clone(),
            flag,
        };
        match assignments.entry(annotation.episode_index) {
            std::collections::hash_map::Entry::Vacant(vacant_entry) => {
                vacant_entry.insert(candidate_assignment);
            }
            std::collections::hash_map::Entry::Occupied(mut occupied_entry) => {
                if compare_annotation_creation_order(
                    &occupied_entry.get().annotation,
                    &candidate_assignment.annotation,
                ) == ComparisonOrdering::Less
                {
                    occupied_entry.insert(candidate_assignment);
                }
            }
        }
    }
    assignments
}

fn compare_annotation_creation_order(left: &Annotation, right: &Annotation) -> ComparisonOrdering {
    match (left.curation_revision, right.curation_revision) {
        (Some(left_revision), Some(right_revision)) => left_revision
            .cmp(&right_revision)
            .then_with(|| left.id.cmp(&right.id)),
        (Some(_), None) => ComparisonOrdering::Greater,
        (None, Some(_)) => ComparisonOrdering::Less,
        (None, None) => left
            .created_unix_secs
            .cmp(&right.created_unix_secs)
            .then_with(|| left.id.cmp(&right.id)),
    }
}

/// The storage key of an annotation object: `annotations/{id}.json`.
fn annotation_object_key(id: &str) -> String {
    format!("{ANNOTATIONS_PREFIX}{id}.json")
}

/// Generates a fresh annotation id (see the module docs for the format and
/// uniqueness/ordering rationale).
fn new_annotation_id() -> String {
    format!("ann-{}", uuid::Uuid::now_v7())
}

/// Accepts exactly the scalar JSON types (string | number | bool).
fn validate_annotation_value(value: &serde_json::Value) -> Result<(), IndexError> {
    match value {
        serde_json::Value::String(_)
        | serde_json::Value::Number(_)
        | serde_json::Value::Bool(_) => Ok(()),
        serde_json::Value::Null => Err(IndexError::InvalidAnnotationValue {
            detail: "null is not a valid annotation value; use string, number, or bool".to_owned(),
        }),
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => {
            Err(IndexError::InvalidAnnotationValue {
                detail: "annotation values must be scalar (string, number, or bool); \
                         arrays and objects are rejected"
                    .to_owned(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annotation_key_parse_accepts_the_documented_shape() {
        for valid_key in ["quality/blur", "team-a/needs_review", "a1/b.2-c_3"] {
            let key = AnnotationKey::parse(valid_key).expect(valid_key);
            assert_eq!(key.as_str(), valid_key);
            assert_eq!(key.to_string(), valid_key);
        }
    }

    #[test]
    fn annotation_key_parse_rejects_malformed_shapes() {
        for invalid_key in [
            "",
            "noslash",
            "/leading",
            "trailing/",
            "UPPER/case",
            "ns/Case",
            "ns/sp ace",
            "ns//double",
            "ns/key/extra",
            "ns/uni\u{e9}",
        ] {
            let rejection = AnnotationKey::parse(invalid_key)
                .expect_err(&format!("{invalid_key:?} must be rejected"));
            assert!(
                matches!(rejection, IndexError::InvalidAnnotationKey { .. }),
                "unexpected error for {invalid_key:?}: {rejection}"
            );
        }
    }

    #[test]
    fn annotation_key_serde_round_trips_as_a_plain_string() {
        let key = AnnotationKey::parse("quality/blur").expect("valid key");
        let key_json = serde_json::to_string(&key).expect("serialize");
        assert_eq!(key_json, "\"quality/blur\"");
        let parsed: AnnotationKey = serde_json::from_str(&key_json).expect("deserialize");
        assert_eq!(parsed, key);
        assert!(serde_json::from_str::<AnnotationKey>("\"BAD/key\"").is_err());
    }

    #[test]
    fn scalar_values_pass_and_non_scalars_are_rejected() {
        for scalar_value in [
            serde_json::json!("blurry"),
            serde_json::json!(0.75),
            serde_json::json!(-3),
            serde_json::json!(true),
        ] {
            validate_annotation_value(&scalar_value).expect("scalar must pass");
        }
        for non_scalar_value in [
            serde_json::json!(null),
            serde_json::json!([1, 2]),
            serde_json::json!({"nested": true}),
        ] {
            let rejection =
                validate_annotation_value(&non_scalar_value).expect_err("must be rejected");
            assert!(matches!(
                rejection,
                IndexError::InvalidAnnotationValue { .. }
            ));
        }
    }

    #[test]
    fn annotation_ids_are_distinct_and_sort_by_creation_order_in_process() {
        let first = new_annotation_id();
        let second = new_annotation_id();
        assert_ne!(first, second);
        assert!(
            first < second,
            "the uuid-v7 timestamp+counter must make ids sort by creation order: \
             {first} vs {second}"
        );
        assert!(first.starts_with("ann-"));
    }

    fn curation_annotation(id: &str, created_unix_secs: u64, flag: &str) -> Annotation {
        Annotation {
            id: id.to_owned(),
            created_unix_secs,
            actor: "reviewer".to_owned(),
            key: AnnotationKey::parse(CURATION_FLAG_ANNOTATION_KEY).expect("curation key"),
            value: serde_json::json!(flag),
            episode_index: 8,
            note: None,
            curation_revision: None,
        }
    }

    fn revisioned_curation_annotation(id: &str, curation_revision: u64, flag: &str) -> Annotation {
        Annotation {
            curation_revision: Some(curation_revision),
            ..curation_annotation(id, 100, flag)
        }
    }

    #[test]
    fn curation_revision_orders_non_overlapping_writes_without_wall_clock_ordering() {
        let newer_revision_with_smaller_id =
            revisioned_curation_annotation("ann-00000000-0000-7000-8000-000000000001", 2, "bad");
        let older_revision_with_larger_id =
            revisioned_curation_annotation("ann-ffffffff-ffff-7fff-bfff-ffffffffffff", 1, "good");

        let resolved = current_episode_curation_flags(&[
            newer_revision_with_smaller_id.clone(),
            older_revision_with_larger_id,
        ]);

        let assignment = resolved.get(&8).expect("episode flag");
        assert_eq!(assignment.flag, EpisodeCurationFlag::Bad);
        assert_eq!(assignment.annotation.id, newer_revision_with_smaller_id.id);
    }

    #[test]
    fn current_curation_flag_without_revisions_is_last_write_wins_across_input_order() {
        let older = curation_annotation("ann-ffffffff-ffff-7fff-bfff-ffffffffffff", 100, "good");
        let newer_same_second_with_larger_id = curation_annotation(
            "ann-00000000-0000-7000-8000-000000000001",
            200,
            "flagged-outlier",
        );

        for shuffled_annotations in [
            vec![newer_same_second_with_larger_id.clone(), older.clone()],
            vec![older.clone(), newer_same_second_with_larger_id.clone()],
        ] {
            let resolved = current_episode_curation_flags(&shuffled_annotations);
            let assignment = resolved.get(&8).expect("episode flag");
            assert_eq!(assignment.flag, EpisodeCurationFlag::FlaggedOutlier);
            assert_eq!(
                assignment.annotation.id,
                newer_same_second_with_larger_id.id
            );
        }
    }

    fn local_test_storage() -> (tempfile::TempDir, Storage) {
        let scratch = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open_local_for_tests(scratch.path());
        (scratch, storage)
    }

    #[tokio::test]
    async fn two_adds_never_share_an_id() {
        let (_scratch, storage) = local_test_storage();
        let store = AnnotationStore::open(storage).await.expect("open store");
        let first = store
            .add(
                "actor",
                0,
                AnnotationKey::parse("quality/a").expect("key"),
                serde_json::json!(1),
                None,
            )
            .await
            .expect("first add");
        let second = store
            .add(
                "actor",
                0,
                AnnotationKey::parse("quality/b").expect("key"),
                serde_json::json!(2),
                None,
            )
            .await
            .expect("second add");
        assert_ne!(first.id, second.id, "distinct adds must get distinct ids");
        assert_eq!(
            store.list(None, None).await.expect("list").len(),
            2,
            "both annotations must persist as separate objects"
        );
    }

    #[tokio::test]
    async fn a_colliding_id_is_retried_rather_than_clobbering() {
        let (_scratch, storage) = local_test_storage();
        let store = AnnotationStore::open(storage).await.expect("open store");

        // Plant an annotation whose id the generator will hand out first.
        let planted = store
            .add_with_id_generator(
                NewAnnotation {
                    actor: "original-actor",
                    episode_index: 7,
                    key: AnnotationKey::parse("quality/original").expect("key"),
                    value: serde_json::json!("keep me"),
                    note: None,
                    curation_revision: None,
                },
                || "ann-collision".to_owned(),
            )
            .await
            .expect("plant the colliding id");
        assert_eq!(planted.id, "ann-collision");

        // The next add's generator yields the SAME id first (a forced
        // collision), then a fresh one; add must retry onto the fresh id.
        let mut generated_ids = ["ann-collision", "ann-fresh"].into_iter();
        let added = store
            .add_with_id_generator(
                NewAnnotation {
                    actor: "new-actor",
                    episode_index: 9,
                    key: AnnotationKey::parse("quality/new").expect("key"),
                    value: serde_json::json!("brand new"),
                    note: None,
                    curation_revision: None,
                },
                move || generated_ids.next().expect("enough ids").to_owned(),
            )
            .await
            .expect("add must retry onto the fresh id");
        assert_eq!(
            added.id, "ann-fresh",
            "the collision must force a retry onto a fresh id"
        );

        // The planted annotation was NOT clobbered by the colliding write.
        let planted_after = store
            .list(Some(7), None)
            .await
            .expect("list planted episode");
        assert_eq!(
            planted_after,
            vec![planted],
            "put_if_absent must leave the pre-existing annotation untouched"
        );
    }

    #[tokio::test]
    async fn curation_flag_replacement_is_mutually_exclusive_and_idempotent() {
        let (_scratch, storage) = local_test_storage();
        let store = AnnotationStore::open(storage).await.expect("open store");

        let first_update = store
            .set_curation_flag("reviewer", 12, EpisodeCurationFlag::NeedsReview)
            .await
            .expect("set first flag");
        assert!(matches!(
            first_update,
            EpisodeCurationFlagUpdate::Replaced { .. }
        ));

        let second_update = store
            .set_curation_flag("reviewer", 12, EpisodeCurationFlag::Bad)
            .await
            .expect("replace flag");
        let second_assignment = match second_update {
            EpisodeCurationFlagUpdate::Replaced {
                assignment,
                removed_annotation_ids,
            } => {
                assert_eq!(removed_annotation_ids.len(), 1);
                assignment
            }
            EpisodeCurationFlagUpdate::Unchanged(_) => panic!("different flag must replace"),
        };
        assert_eq!(second_assignment.flag, EpisodeCurationFlag::Bad);

        let repeated_update = store
            .set_curation_flag("reviewer", 12, EpisodeCurationFlag::Bad)
            .await
            .expect("repeat flag");
        assert!(matches!(
            repeated_update,
            EpisodeCurationFlagUpdate::Unchanged(_)
        ));
        let stored_annotations = store
            .list_curation_flag_annotations(Some(12))
            .await
            .expect("list flags");
        assert_eq!(stored_annotations, vec![second_assignment.annotation]);
    }

    #[tokio::test]
    async fn clearing_a_curation_flag_removes_the_episode_from_the_flag_map() {
        let (_scratch, storage) = local_test_storage();
        let store = AnnotationStore::open(storage).await.expect("open store");
        store
            .set_curation_flag("reviewer", 3, EpisodeCurationFlag::Good)
            .await
            .expect("set flag");

        let removed_ids = store.clear_curation_flag(3).await.expect("clear flag");
        assert_eq!(removed_ids.len(), 1);
        let remaining = store
            .list_curation_flag_annotations(None)
            .await
            .expect("list flags");
        assert!(current_episode_curation_flags(&remaining).is_empty());
        assert!(
            store
                .clear_curation_flag(3)
                .await
                .expect("repeat clear")
                .is_empty()
        );
    }
}

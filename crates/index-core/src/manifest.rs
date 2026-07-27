use std::path::PathBuf;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::IndexError;

/// Storage key of the manifest, relative to the index root.
pub const MANIFEST_FILE_NAME: &str = "manifest.json";
pub const SUPPORTED_MANIFEST_VERSION: u32 = 2;

/// Whether a published index is a servable checkpoint or the final build.
///
/// The custom serialization preserves the established manifest fields
/// (`complete` and `target_total_episodes`) for existing indexes, rolling
/// deployments, and binary rollback while keeping contradictory combinations
/// out of the in-process domain model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexPublicationState {
    /// More episodes are expected; every currently published artifact is
    /// nevertheless self-consistent and servable.
    Checkpoint { target_total_episodes: u32 },
    /// The index covers its full requested selection.
    Complete,
}

impl IndexPublicationState {
    #[must_use]
    pub const fn is_complete(self) -> bool {
        matches!(self, Self::Complete)
    }

    #[must_use]
    pub const fn target_total_episodes(self) -> Option<u32> {
        match self {
            Self::Checkpoint {
                target_total_episodes,
            } => Some(target_total_episodes),
            Self::Complete => None,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct IndexPublicationStateWire {
    complete: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    target_total_episodes: Option<u32>,
}

impl Serialize for IndexPublicationState {
    fn serialize<ManifestSerializer>(
        &self,
        serializer: ManifestSerializer,
    ) -> Result<ManifestSerializer::Ok, ManifestSerializer::Error>
    where
        ManifestSerializer: Serializer,
    {
        IndexPublicationStateWire {
            complete: self.is_complete(),
            target_total_episodes: self.target_total_episodes(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for IndexPublicationState {
    fn deserialize<ManifestDeserializer>(
        deserializer: ManifestDeserializer,
    ) -> Result<Self, ManifestDeserializer::Error>
    where
        ManifestDeserializer: Deserializer<'de>,
    {
        let wire_state = IndexPublicationStateWire::deserialize(deserializer)?;
        match (wire_state.complete, wire_state.target_total_episodes) {
            (true, None) => Ok(Self::Complete),
            (false, Some(target_total_episodes)) => Ok(Self::Checkpoint {
                target_total_episodes,
            }),
            (true, Some(_)) => Err(ManifestDeserializer::Error::custom(
                "a complete index manifest must not declare target_total_episodes",
            )),
            (false, None) => Err(ManifestDeserializer::Error::custom(
                "a checkpoint index manifest must declare target_total_episodes",
            )),
        }
    }
}

/// Metadata describing one servable index publication, stored as JSON at the
/// `manifest.json` key of the index root.
///
/// Checkpoint manifests expose a self-consistent partial build; the complete
/// manifest is the final seal written after all derived artifacts.
///
/// An index is married to its embedding model: `embedding_model_id` records
/// the exact provider model, and search refuses providers whose id differs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexManifest {
    /// Manifest format version. Readers require the current version.
    pub version: u32,
    /// Canonicalized root of the `LeRobot` dataset that was indexed.
    pub dataset_root: PathBuf,
    /// [`pareto_embed::EmbeddingProvider::model_id`] of the provider used.
    pub embedding_model_id: String,
    /// Length of every vector in the frames table.
    pub embedding_dimension: usize,
    /// Frames sampled per second of episode video.
    pub sample_fps: f64,
    /// `max(width, height)` cap applied to sampled frames (never upscaled).
    pub frame_max_dim: u32,
    /// Smallest configured preview rung (always even). Previews are now a
    /// per-camera quality ladder; the actual renditions written for each episode
    /// camera are recorded in the episode-metadata table. This field keeps
    /// the manifest's historical single-height shape as the base rung.
    pub preview_height: u32,
    /// Original `LeRobot` camera keys that were indexed, in indexing order.
    pub cameras_indexed: Vec<String>,
    /// Number of episodes indexed. While `complete` is `false` this is the
    /// number of episodes PUBLISHED SO FAR — every published artifact (frame
    /// rows, pooled episode rows, the episode-metadata table) covers exactly
    /// these episodes.
    pub total_episodes: u32,
    /// Number of frame rows in the `LanceDB` table.
    pub total_frames_indexed: u64,
    /// Unix timestamp (seconds) when the index build finished (or when this
    /// checkpoint was published, while `complete` is `false`).
    pub created_at_unix_secs: u64,
    /// Completeness and the checkpoint target as one non-contradictory state.
    #[serde(flatten)]
    pub publication_state: IndexPublicationState,
}

impl IndexManifest {
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.publication_state.is_complete()
    }

    #[must_use]
    pub const fn target_total_episodes(&self) -> Option<u32> {
        self.publication_state.target_total_episodes()
    }

    /// Parses and validates manifest JSON bytes read from storage.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Json`] when the bytes are not valid manifest JSON
    /// and [`IndexError::UnsupportedManifestVersion`] when the version is not
    /// the current supported version.
    pub fn from_json_bytes(manifest_bytes: &[u8]) -> Result<Self, IndexError> {
        let manifest: Self =
            serde_json::from_slice(manifest_bytes).map_err(|source| IndexError::Json {
                context: MANIFEST_FILE_NAME.to_owned(),
                source,
            })?;
        if manifest.version != SUPPORTED_MANIFEST_VERSION {
            return Err(IndexError::UnsupportedManifestVersion {
                found: manifest.version,
            });
        }
        Ok(manifest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example_manifest() -> IndexManifest {
        IndexManifest {
            version: SUPPORTED_MANIFEST_VERSION,
            dataset_root: PathBuf::from("/datasets/example"),
            embedding_model_id: "mock/deterministic-v1".to_owned(),
            embedding_dimension: 1408,
            sample_fps: 1.0,
            frame_max_dim: 512,
            preview_height: 360,
            cameras_indexed: vec![
                "observation.images.up".to_owned(),
                "observation.images.side".to_owned(),
            ],
            total_episodes: 3,
            total_frames_indexed: 51,
            created_at_unix_secs: 1_760_000_000,
            publication_state: IndexPublicationState::Complete,
        }
    }

    #[test]
    fn manifest_round_trips_through_json_bytes() {
        let manifest = example_manifest();
        let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
        let parsed = IndexManifest::from_json_bytes(&manifest_bytes).unwrap();
        assert_eq!(parsed, manifest);
    }

    #[test]
    fn publication_states_preserve_the_existing_manifest_fields() {
        let complete_value = serde_json::to_value(example_manifest()).unwrap();
        assert_eq!(complete_value["complete"], true);
        assert!(complete_value.get("target_total_episodes").is_none());

        let checkpoint_manifest = IndexManifest {
            publication_state: IndexPublicationState::Checkpoint {
                target_total_episodes: 8,
            },
            ..example_manifest()
        };
        let checkpoint_value = serde_json::to_value(&checkpoint_manifest).unwrap();
        assert_eq!(checkpoint_value["complete"], false);
        assert_eq!(checkpoint_value["target_total_episodes"], 8);
        assert_eq!(
            serde_json::from_value::<IndexManifest>(checkpoint_value).unwrap(),
            checkpoint_manifest
        );
    }

    #[test]
    fn contradictory_legacy_publication_fields_are_rejected() {
        let mut complete_with_target = serde_json::to_value(example_manifest()).unwrap();
        complete_with_target["target_total_episodes"] = serde_json::json!(8);
        assert!(serde_json::from_value::<IndexManifest>(complete_with_target).is_err());

        let mut checkpoint_without_target = serde_json::to_value(example_manifest()).unwrap();
        checkpoint_without_target["complete"] = serde_json::json!(false);
        assert!(serde_json::from_value::<IndexManifest>(checkpoint_without_target).is_err());
    }

    #[test]
    fn current_manifest_version_is_readable() {
        let manifest = example_manifest();
        let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
        assert_eq!(
            IndexManifest::from_json_bytes(&manifest_bytes).unwrap(),
            manifest
        );
    }

    #[test]
    fn manifest_json_uses_the_documented_field_names() {
        let manifest_value = serde_json::to_value(example_manifest()).unwrap();
        for expected_field in [
            "version",
            "dataset_root",
            "embedding_model_id",
            "embedding_dimension",
            "sample_fps",
            "frame_max_dim",
            "preview_height",
            "cameras_indexed",
            "total_episodes",
            "total_frames_indexed",
            "created_at_unix_secs",
        ] {
            assert!(
                manifest_value.get(expected_field).is_some(),
                "manifest JSON is missing field {expected_field:?}"
            );
        }
    }

    #[test]
    fn manifest_with_unsupported_version_is_rejected() {
        let mut manifest = example_manifest();
        manifest.version = SUPPORTED_MANIFEST_VERSION + 1;
        let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
        let error = IndexManifest::from_json_bytes(&manifest_bytes).unwrap_err();
        assert!(
            matches!(error, IndexError::UnsupportedManifestVersion { found: 3 }),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn legacy_manifest_version_is_rejected() {
        let mut manifest = example_manifest();
        manifest.version = SUPPORTED_MANIFEST_VERSION - 1;
        let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
        let error = IndexManifest::from_json_bytes(&manifest_bytes).unwrap_err();
        assert!(matches!(
            error,
            IndexError::UnsupportedManifestVersion { found: 1 }
        ));
    }

    #[test]
    fn malformed_manifest_is_a_json_error() {
        let error = IndexManifest::from_json_bytes(b"{ not json").unwrap_err();
        assert!(matches!(error, IndexError::Json { .. }));
    }
}

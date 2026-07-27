use std::collections::HashMap;

use pareto_storage::Storage;

use crate::episode_meta::{DatasetEpisodeAverages, EpisodeMeta, IndexEpisodeMeta};
use crate::error::IndexError;
use crate::manifest::{IndexManifest, MANIFEST_FILE_NAME};
use crate::paths;
use crate::series::EpisodeSeries;
use crate::{EPISODES_TABLE, FRAMES_TABLE};

/// A complete index opened for querying.
///
/// Wraps the [`Storage`] handle rooted at the index, the parsed
/// [`IndexManifest`], the `LanceDB` connection, and the open `frames` table.
/// Asset paths are exposed RELATIVE to the `assets/` prefix (unchanged from the
/// filesystem layout) by [`OpenedIndex::thumb_rel_path`] /
/// [`OpenedIndex::preview_rel_path`]; a caller reads an asset through
/// [`OpenedIndex::storage`] at the key `assets/<rel_path>`.
pub struct OpenedIndex {
    storage: Storage,
    manifest: IndexManifest,
    /// The denormalized per-episode metadata snapshot, when present. A partial
    /// checkpoint may omit it until final publication.
    episode_meta: Option<IndexEpisodeMeta>,
    /// Constant-time episode-index lookup into `episode_meta.episodes`.
    ///
    /// Metadata rows are expected to contain unique episode indices. Building
    /// this with `or_insert` preserves first-match behavior for malformed data.
    episode_meta_positions_by_index: HashMap<u32, usize>,
    /// Positions into `episode_meta.episodes`, ordered by episode index once at
    /// open time. Duplicate indices repeat their first position so ordered
    /// scans preserve [`Self::episode_meta`]'s first-match behavior.
    episode_meta_positions_in_episode_order: Vec<usize>,
    connection: lancedb::Connection,
    table: lancedb::Table,
    /// Serializes and memoizes [`crate::ensure_episode_embeddings`]'s validation
    /// or missing-table materialization for callers sharing this instance.
    /// Transient I/O failures are not cached, but a validated table or a typed
    /// manifest inconsistency never repeats the storage work on later calls.
    episode_embeddings_cache: tokio::sync::Mutex<Option<CachedEpisodeEmbeddingsState>>,
}

/// Stable result of checking episode embeddings for one immutable opened-index
/// view. The public ensure function translates this internal cache entry into
/// its success status or typed [`IndexError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachedEpisodeEmbeddingsState {
    Available {
        rows: u64,
    },
    Inconsistent {
        expected_pooled_rows: u64,
        actual_pooled_rows: u64,
    },
}

// Manual impl because `lancedb::Connection` has no `Debug`; the storage
// description and manifest identify the index unambiguously.
impl std::fmt::Debug for OpenedIndex {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OpenedIndex")
            .field("storage", &self.storage.describe())
            .field("manifest", &self.manifest)
            .finish_non_exhaustive()
    }
}

impl OpenedIndex {
    /// Opens the index rooted at `storage`: loads and validates the manifest,
    /// then opens the `frames` table.
    ///
    /// Also loads the episode metadata Lance table. A partial checkpoint may
    /// omit the table until final publication.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::NotAnIndex`] when `manifest.json` is absent
    /// (including partial locations left by an aborted build),
    /// [`IndexError::UnsupportedManifestVersion`] for manifest versions outside
    /// the supported range, [`IndexError::MissingRequiredArtifact`] when a complete manifest
    /// has no episode metadata, [`IndexError::Json`] when the manifest cannot
    /// be parsed, [`IndexError::Storage`] when artifacts cannot be read, and
    /// [`IndexError::Lance`] when the table cannot be opened.
    pub async fn open(storage: Storage) -> Result<Self, IndexError> {
        let manifest = match storage.get_bytes(MANIFEST_FILE_NAME).await? {
            Some(manifest_bytes) => IndexManifest::from_json_bytes(&manifest_bytes)?,
            None => {
                return Err(IndexError::NotAnIndex {
                    root: storage.describe(),
                });
            }
        };
        let connection = connect_lance(&storage).await?;
        let episode_meta =
            crate::episode_metadata_table::load_episode_metadata_table(&connection).await?;
        if episode_meta.is_none() && manifest.is_complete() {
            return Err(IndexError::MissingRequiredArtifact {
                root: storage.describe(),
                artifact: crate::episode_metadata_table::EPISODE_METADATA_TABLE.to_owned(),
            });
        }
        let (episode_meta_positions_by_index, episode_meta_positions_in_episode_order) =
            episode_meta.as_ref().map_or_else(
                || (HashMap::new(), Vec::new()),
                build_episode_meta_position_indexes,
            );
        let table = connection.open_table(FRAMES_TABLE).execute().await?;
        Ok(Self {
            storage,
            manifest,
            episode_meta,
            episode_meta_positions_by_index,
            episode_meta_positions_in_episode_order,
            connection,
            table,
            episode_embeddings_cache: tokio::sync::Mutex::new(None),
        })
    }

    /// The [`Storage`] handle rooted at this index (used to read assets and,
    /// for annotations, opened as an [`crate::AnnotationStore`]).
    #[must_use]
    pub fn storage(&self) -> &Storage {
        &self.storage
    }

    #[must_use]
    pub fn manifest(&self) -> &IndexManifest {
        &self.manifest
    }

    /// Whether this index carries denormalized per-episode metadata. A partial
    /// checkpoint may return `false` until final publication.
    #[must_use]
    pub fn has_episode_meta(&self) -> bool {
        self.episode_meta.is_some()
    }

    /// The denormalized metadata for one episode, or `None` when a partial
    /// checkpoint has no sidecar yet or the sidecar does not carry this episode.
    /// Lookup is constant-time regardless of sidecar size.
    #[must_use]
    pub fn episode_meta(&self, episode_index: u32) -> Option<&EpisodeMeta> {
        lookup_episode_meta(
            self.episode_meta.as_ref()?,
            &self.episode_meta_positions_by_index,
            episode_index,
        )
    }

    /// Number of denormalized episode records available to ordered metadata
    /// scans, or `None` while a partial checkpoint has no sidecar.
    #[must_use]
    pub fn indexed_episode_metadata_count(&self) -> Option<usize> {
        self.episode_meta
            .as_ref()
            .map(|_| self.episode_meta_positions_in_episode_order.len())
    }

    /// Metadata at `ordered_position`, where positions are sorted by ascending
    /// episode index. Returns `None` while a partial checkpoint has no metadata
    /// sidecar or when the position is outside the indexed selection.
    ///
    /// Duplicate episode indices occupy duplicate ordered positions, each
    /// resolving to the first matching sidecar record for compatibility with
    /// [`Self::episode_meta`].
    #[must_use]
    pub fn indexed_episode_metadata_at_ordered_position(
        &self,
        ordered_position: usize,
    ) -> Option<&EpisodeMeta> {
        lookup_ordered_episode_meta(
            self.episode_meta.as_ref()?,
            &self.episode_meta_positions_in_episode_order,
            ordered_position,
        )
    }

    /// The DATASET fps recorded in the sidecar (for duration math), or `None`
    /// while a partial checkpoint has no sidecar. Present whenever
    /// [`Self::episode_meta`] returns a value.
    #[must_use]
    pub fn episode_meta_dataset_fps(&self) -> Option<f64> {
        self.episode_meta.as_ref().map(|sidecar| sidecar.fps)
    }

    /// Episode averages calculated from the already-loaded indexed metadata.
    #[must_use]
    pub fn dataset_episode_averages(&self) -> Option<DatasetEpisodeAverages> {
        self.episode_meta
            .as_ref()
            .and_then(|sidecar| DatasetEpisodeAverages::from_indexed_episodes(&sidecar.episodes))
    }

    /// The episode indices this index was built over, from the denormalized
    /// metadata snapshot; `None` while a partial checkpoint has none. Used
    /// by artifact planning and per-episode operations.
    #[must_use]
    pub fn indexed_episode_indices(&self) -> Option<Vec<u32>> {
        self.episode_meta.as_ref().map(|sidecar| {
            sidecar
                .episodes
                .iter()
                .map(|episode| episode.episode_index)
                .collect()
        })
    }

    /// Clones the loaded metadata snapshot for mutation-oriented backfills.
    #[must_use]
    pub fn episode_metadata_snapshot(&self) -> Option<IndexEpisodeMeta> {
        self.episode_meta.clone()
    }

    /// The downsampled state/action series for one episode, read on demand from
    /// the `series/` sidecar written at build time. `None` while a partial
    /// publication has not produced that episode's series object yet.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Storage`] when the series object cannot be read or
    /// is not valid series JSON.
    pub async fn episode_series(
        &self,
        episode_index: u32,
    ) -> Result<Option<EpisodeSeries>, IndexError> {
        Ok(self
            .storage
            .get_json(&paths::series_storage_key(episode_index))
            .await?)
    }

    /// Whether the precomputed dataset consistency report sidecar
    /// (`consistency.json`) is present. Dataset-free, analogous to
    /// [`Self::has_episode_meta`].
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Storage`] when the existence check fails.
    pub async fn has_consistency_report(&self) -> Result<bool, IndexError> {
        Ok(self.storage.exists(paths::CONSISTENCY_FILE_NAME).await?)
    }

    /// The raw JSON bytes of the precomputed consistency report sidecar, or
    /// `None` when absent.
    ///
    /// Returns bytes rather than a typed report (unlike [`Self::episode_meta`])
    /// because the report type lives in `pareto-analytics`, which depends on this
    /// crate — a typed accessor here would be a dependency cycle. The analytics
    /// crate parses and staleness-checks these bytes.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Storage`] when the read fails.
    pub async fn consistency_report_bytes(&self) -> Result<Option<Vec<u8>>, IndexError> {
        Ok(self.storage.get_bytes(paths::CONSISTENCY_FILE_NAME).await?)
    }

    /// Writes (overwriting) the precomputed consistency report sidecar bytes.
    /// The analytics crate owns the byte format; this is the storage primitive it
    /// writes through.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Storage`] when the write fails.
    pub async fn write_consistency_report_bytes(&self, bytes: Vec<u8>) -> Result<(), IndexError> {
        self.storage
            .put_bytes(paths::CONSISTENCY_FILE_NAME, bytes)
            .await?;
        Ok(())
    }

    /// The raw bytes of one episode's cached Rerun recording sidecar
    /// (`assets/rrd/ep{episode:05}.rrd`), or `None` when its deferred backfill
    /// has not completed yet.
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::Storage`] when the read fails.
    pub async fn episode_rrd_bytes(
        &self,
        episode_index: u32,
    ) -> Result<Option<Vec<u8>>, IndexError> {
        Ok(self
            .storage
            .get_bytes(&paths::rrd_storage_key(episode_index))
            .await?)
    }

    /// The `LanceDB` frames table (schema documented on [`FRAMES_TABLE`]).
    #[must_use]
    pub fn table(&self) -> &lancedb::Table {
        &self.table
    }

    /// Opens the `LanceDB` episodes table (schema documented on
    /// [`EPISODES_TABLE`]).
    ///
    /// # Errors
    ///
    /// Returns [`IndexError::EpisodesNotMaterialized`] when the table does
    /// not exist yet — call [`crate::ensure_episode_embeddings`] first — and
    /// [`IndexError::Lance`] for any other `LanceDB` failure.
    pub async fn episodes_table(&self) -> Result<lancedb::Table, IndexError> {
        match self.connection.open_table(EPISODES_TABLE).execute().await {
            Ok(episodes_table) => Ok(episodes_table),
            Err(lancedb::Error::TableNotFound { .. }) => Err(IndexError::EpisodesNotMaterialized {
                root: self.storage.describe(),
            }),
            Err(other_error) => Err(IndexError::Lance(other_error)),
        }
    }

    /// The underlying `LanceDB` connection (tables live directly under the
    /// index root).
    pub fn connection(&self) -> &lancedb::Connection {
        &self.connection
    }

    /// In-process serialized cache around the episodes-table validation or
    /// missing-table materialization (see [`crate::ensure_episode_embeddings`]).
    pub fn episode_embeddings_cache(
        &self,
    ) -> &tokio::sync::Mutex<Option<CachedEpisodeEmbeddingsState>> {
        &self.episode_embeddings_cache
    }

    /// Thumbnail path relative to the `assets/` prefix: `thumbs/{frame_id}.jpg`.
    /// Read it from storage at the key `assets/{that}`.
    #[must_use]
    pub fn thumb_rel_path(frame_id: &str) -> String {
        paths::thumb_rel_path(frame_id)
    }

    /// Preview clip path relative to the `assets/` prefix, for one rendition:
    /// `previews/ep{episode_index:05}-{camera_sanitized}-{height}p.mp4`. Read it
    /// from storage at the key `assets/{that}`. Prefer the per-camera renditions
    /// recorded in the episode sidecar ([`EpisodeMeta::renditions_for`]); this
    /// helper reconstructs a rung's path when you already know its height.
    #[must_use]
    pub fn preview_rel_path(episode_index: u32, camera: &str, height: u32) -> String {
        paths::preview_rel_path(episode_index, camera, height)
    }

    /// Replaces every non-alphanumeric character of a camera key with `-`
    /// (the form used inside frame ids and asset file names).
    #[must_use]
    pub fn sanitize_camera(camera: &str) -> String {
        paths::sanitize_camera_key(camera)
    }
}

fn build_episode_meta_position_indexes(
    episode_metadata: &IndexEpisodeMeta,
) -> (HashMap<u32, usize>, Vec<usize>) {
    let mut positions_by_episode_index = HashMap::with_capacity(episode_metadata.episodes.len());
    for (position, episode) in episode_metadata.episodes.iter().enumerate() {
        positions_by_episode_index
            .entry(episode.episode_index)
            .or_insert(position);
    }

    let mut positions_in_episode_order: Vec<usize> = (0..episode_metadata.episodes.len()).collect();
    positions_in_episode_order.sort_unstable_by_key(|position| {
        (
            episode_metadata.episodes[*position].episode_index,
            *position,
        )
    });
    for position in &mut positions_in_episode_order {
        let episode_index = episode_metadata.episodes[*position].episode_index;
        *position = positions_by_episode_index[&episode_index];
    }

    (positions_by_episode_index, positions_in_episode_order)
}

fn lookup_episode_meta<'metadata>(
    episode_metadata: &'metadata IndexEpisodeMeta,
    positions_by_episode_index: &HashMap<u32, usize>,
    episode_index: u32,
) -> Option<&'metadata EpisodeMeta> {
    let position = positions_by_episode_index.get(&episode_index)?;
    episode_metadata.episodes.get(*position)
}

fn lookup_ordered_episode_meta<'metadata>(
    episode_metadata: &'metadata IndexEpisodeMeta,
    positions_in_episode_order: &[usize],
    ordered_position: usize,
) -> Option<&'metadata EpisodeMeta> {
    let sidecar_position = positions_in_episode_order.get(ordered_position)?;
    episode_metadata.episodes.get(*sidecar_position)
}

/// How long a reader may keep serving a cached table version before it
/// re-checks the object store. Complete indexes are immutable except for
/// deferred Lance-native artifacts such as the ANN index, so a serve process
/// opened before that backfill adopts the new index within this window without
/// paying a consistency check on every query.
const READER_CONSISTENCY_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);

/// Connects `LanceDB` to the index root (tables live directly under it, so the
/// `frames` table is stored at `<root>/frames.lance`), passing the bearer-token
/// storage option when the root is a `gs://` prefix with a bearer token.
///
/// Reads may be up to [`READER_CONSISTENCY_INTERVAL`] stale. Use
/// [`connect_lance_read_modify_write`] instead for any caller that reads rows
/// in order to write them back.
///
/// # Errors
///
/// Returns [`IndexError::Lance`] when the database connection cannot be opened.
pub async fn connect_lance(storage: &Storage) -> Result<lancedb::Connection, IndexError> {
    connect_lance_with_read_consistency(storage, READER_CONSISTENCY_INTERVAL).await
}

/// Connects `LanceDB` with STRONG read consistency: every read re-checks the
/// object store for a newer table version.
///
/// A read-modify-write caller must not be served a cached version. Rows that
/// are written WHOLE — the episode metadata rows the preview backfill folds
/// renditions into — turn a stale read into silent data loss: the writer folds
/// its additions into a row that predates a peer's commit and writes that back,
/// erasing entries which were already durable. Nothing downstream can detect
/// it, so the read has to be current.
///
/// # Errors
///
/// Returns [`IndexError::Lance`] when the database connection cannot be opened.
pub async fn connect_lance_read_modify_write(
    storage: &Storage,
) -> Result<lancedb::Connection, IndexError> {
    connect_lance_with_read_consistency(storage, std::time::Duration::ZERO).await
}

async fn connect_lance_with_read_consistency(
    storage: &Storage,
    read_consistency_interval: std::time::Duration,
) -> Result<lancedb::Connection, IndexError> {
    // lancedb connects to the DATABASE directory (the index root). A local root
    // yields a trailing slash from the empty-table-key join; trim it so lance
    // sees a clean directory path.
    let database_uri = storage.lance_table_uri("");
    let database_uri = database_uri.trim_end_matches('/');
    let mut builder =
        lancedb::connect(database_uri).read_consistency_interval(read_consistency_interval);
    for (option_key, option_value) in storage.lance_storage_options() {
        builder = builder.storage_option(option_key, option_value);
    }
    Ok(builder.execute().await?)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    use super::*;

    fn complete_manifest() -> IndexManifest {
        IndexManifest {
            version: crate::manifest::SUPPORTED_MANIFEST_VERSION,
            dataset_root: PathBuf::from("/datasets/example"),
            embedding_model_id: "mock/deterministic-v1".to_owned(),
            embedding_dimension: 4,
            sample_fps: 1.0,
            frame_max_dim: 512,
            preview_height: 480,
            cameras_indexed: vec!["observation.images.up".to_owned()],
            total_episodes: 1,
            total_frames_indexed: 1,
            created_at_unix_secs: 1,
            publication_state: crate::IndexPublicationState::Complete,
        }
    }

    fn episode_metadata(episode_index: u32, length_frames: u64) -> EpisodeMeta {
        EpisodeMeta {
            episode_index,
            tasks: Vec::new(),
            length_frames,
            cameras: Vec::new(),
            depth_cameras: Vec::new(),
            preview_renditions: BTreeMap::new(),
            representative_preview_frames: Vec::new(),
        }
    }

    #[test]
    fn associated_path_helpers_match_the_asset_layout() {
        assert_eq!(
            OpenedIndex::thumb_rel_path("ep00001-cam-00002"),
            "thumbs/ep00001-cam-00002.jpg"
        );
        assert_eq!(
            OpenedIndex::preview_rel_path(1, "observation.images.up", 720),
            "previews/ep00001-observation-images-up-720p.mp4"
        );
        assert_eq!(
            OpenedIndex::sanitize_camera("observation.images.up"),
            "observation-images-up"
        );
    }

    #[tokio::test]
    async fn complete_index_without_episode_metadata_is_rejected() {
        let scratch = tempfile::tempdir().expect("tempdir");
        let storage = Storage::open_local_for_tests(scratch.path());
        storage
            .put_json(MANIFEST_FILE_NAME, &complete_manifest())
            .await
            .expect("write complete manifest");

        let error = OpenedIndex::open(storage)
            .await
            .expect_err("complete indexes require episode metadata");

        assert!(matches!(
            error,
            IndexError::MissingRequiredArtifact { artifact, .. }
                if artifact == crate::episode_metadata_table::EPISODE_METADATA_TABLE
        ));
    }

    #[test]
    fn episode_metadata_lookup_handles_unsorted_records_and_preserves_first_match() {
        let sidecar = IndexEpisodeMeta {
            fps: 30.0,
            episodes: vec![
                episode_metadata(9, 90),
                episode_metadata(2, 20),
                episode_metadata(9, 999),
                episode_metadata(5, 50),
            ],
        };
        let (positions_by_episode_index, positions_in_episode_order) =
            build_episode_meta_position_indexes(&sidecar);

        assert_eq!(
            lookup_episode_meta(&sidecar, &positions_by_episode_index, 2)
                .expect("episode 2")
                .length_frames,
            20
        );
        assert_eq!(
            lookup_episode_meta(&sidecar, &positions_by_episode_index, 9)
                .expect("first episode 9")
                .length_frames,
            90,
            "duplicate indices retain the former linear lookup's first match"
        );
        assert!(lookup_episode_meta(&sidecar, &positions_by_episode_index, 7).is_none());

        let ordered_episode_indices: Vec<u32> = (0..positions_in_episode_order.len())
            .map(|ordered_position| {
                lookup_ordered_episode_meta(&sidecar, &positions_in_episode_order, ordered_position)
                    .expect("ordered metadata")
                    .episode_index
            })
            .collect();
        assert_eq!(ordered_episode_indices, vec![2, 5, 9, 9]);
        assert_eq!(
            lookup_ordered_episode_meta(&sidecar, &positions_in_episode_order, 3)
                .expect("duplicate episode 9")
                .length_frames,
            90,
            "ordered duplicate positions also retain first-match metadata"
        );
    }
}

//! Durable episode metadata stored as one dataset row plus one row per episode.

use arrow_array::{Array, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use std::sync::Arc;

use crate::episode_meta::{EpisodeMeta, IndexEpisodeMeta};
use crate::error::IndexError;
use pareto_storage::Storage;

pub const EPISODE_METADATA_TABLE: &str = "episode_metadata";
pub const EPISODE_METADATA_REVISION_FILE_NAME: &str = "episode_metadata_revision.json";
const DATASET_METADATA_KEY: &str = "dataset";
const EPISODE_METADATA_KEY_PREFIX: &str = "episode:";
const EPISODE_METADATA_REVISION_VERSION: u32 = 2;

#[derive(Debug, Clone, PartialEq)]
pub enum EpisodeMetadataTableEpisode {
    TableAbsent,
    EpisodeAbsent,
    Present(EpisodeMeta),
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct EpisodeMetadataRevision {
    version: u32,
    table_version: u64,
}

#[must_use]
pub fn episode_metadata_table_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("key", DataType::Utf8, false),
        Field::new("episode_index", DataType::Int64, true),
        Field::new("metadata_json", DataType::Utf8, true),
        Field::new("dataset_fps", DataType::Float64, true),
    ]))
}

/// Builds the dataset row and one row for every episode.
///
/// # Errors
///
/// Returns an error when episode JSON serialization or Arrow batch assembly fails.
pub fn episode_metadata_record_batch(
    metadata: &IndexEpisodeMeta,
) -> Result<RecordBatch, IndexError> {
    metadata_rows_record_batch(Some(metadata.fps), &metadata.episodes)
}

/// The single row-serialization point for the metadata table: the dataset row
/// (when `dataset_fps` is given) followed by one row per episode. Both the
/// build-time table creation and the backfill row merge go through here, so
/// row encoding cannot drift between writers.
fn metadata_rows_record_batch(
    dataset_fps: Option<f64>,
    episodes: &[EpisodeMeta],
) -> Result<RecordBatch, IndexError> {
    let row_count = episodes.len() + usize::from(dataset_fps.is_some());
    let mut keys = Vec::with_capacity(row_count);
    let mut episode_indices = Vec::with_capacity(row_count);
    let mut metadata_json_values = Vec::with_capacity(row_count);
    let mut dataset_fps_values = Vec::with_capacity(row_count);

    if let Some(fps) = dataset_fps {
        keys.push(DATASET_METADATA_KEY.to_owned());
        episode_indices.push(None);
        metadata_json_values.push(None);
        dataset_fps_values.push(Some(fps));
    }
    for episode in episodes {
        keys.push(episode_metadata_key(episode.episode_index));
        episode_indices.push(Some(i64::from(episode.episode_index)));
        metadata_json_values.push(Some(serde_json::to_string(episode).map_err(|source| {
            IndexError::Json {
                context: format!("serialize episode {} metadata", episode.episode_index),
                source,
            }
        })?));
        dataset_fps_values.push(None);
    }

    RecordBatch::try_new(
        episode_metadata_table_schema(),
        vec![
            Arc::new(StringArray::from(keys)),
            Arc::new(Int64Array::from(episode_indices)),
            Arc::new(StringArray::from(metadata_json_values)),
            Arc::new(Float64Array::from(dataset_fps_values)),
        ],
    )
    .map_err(IndexError::from)
}

/// Loads the complete metadata table, or `None` when the table is absent.
///
/// # Errors
///
/// Returns an error when the Lance table cannot be queried or a row is malformed.
pub async fn load_episode_metadata_table(
    connection: &lancedb::Connection,
) -> Result<Option<IndexEpisodeMeta>, IndexError> {
    let table_names = connection.table_names().execute().await?;
    if !table_names
        .iter()
        .any(|name| name == EPISODE_METADATA_TABLE)
    {
        return Ok(None);
    }
    let table = connection
        .open_table(EPISODE_METADATA_TABLE)
        .execute()
        .await?;
    let mut batches = table
        .query()
        .select(Select::Columns(vec![
            "key".to_owned(),
            "episode_index".to_owned(),
            "metadata_json".to_owned(),
            "dataset_fps".to_owned(),
        ]))
        .execute()
        .await?;
    let mut dataset_fps = None;
    let mut episodes = Vec::new();
    while let Some(batch) = batches.try_next().await? {
        let keys = required_string_column(&batch, "key")?;
        let metadata_json_values = required_string_column(&batch, "metadata_json")?;
        let dataset_fps_values = required_float64_column(&batch, "dataset_fps")?;
        for row_index in 0..batch.num_rows() {
            if keys.value(row_index) == DATASET_METADATA_KEY {
                if !dataset_fps_values.is_null(row_index) {
                    dataset_fps = Some(dataset_fps_values.value(row_index));
                }
            } else if keys
                .value(row_index)
                .starts_with(EPISODE_METADATA_KEY_PREFIX)
                && !metadata_json_values.is_null(row_index)
            {
                episodes.push(
                    serde_json::from_str::<EpisodeMeta>(metadata_json_values.value(row_index))
                        .map_err(|source| IndexError::Json {
                            context: format!(
                                "deserialize {} metadata table row",
                                keys.value(row_index)
                            ),
                            source,
                        })?,
                );
            }
        }
    }
    let fps = dataset_fps.ok_or_else(|| IndexError::MissingRequiredArtifact {
        root: EPISODE_METADATA_TABLE.to_owned(),
        artifact: "dataset metadata row".to_owned(),
    })?;
    episodes.sort_unstable_by_key(|episode| episode.episode_index);
    Ok(Some(IndexEpisodeMeta { fps, episodes }))
}

/// Loads one episode through a key predicate without scanning every metadata row.
///
/// # Errors
///
/// Returns an error when the Lance query fails, the row is duplicated, or its JSON is malformed.
pub async fn load_episode_metadata_table_episode(
    connection: &lancedb::Connection,
    episode_index: u32,
) -> Result<EpisodeMetadataTableEpisode, IndexError> {
    let Some(table) = open_episode_metadata_table(connection).await? else {
        return Ok(EpisodeMetadataTableEpisode::TableAbsent);
    };
    let episode_key = episode_metadata_key(episode_index);
    let mut batches = table
        .query()
        .only_if(format!("key = {}", sql_string_literal(&episode_key)))
        .select(Select::Columns(vec!["metadata_json".to_owned()]))
        .limit(2)
        .execute()
        .await?;
    let mut matching_episode = None;
    while let Some(batch) = batches.try_next().await? {
        let metadata_json_values = required_string_column(&batch, "metadata_json")?;
        for row_index in 0..batch.num_rows() {
            if metadata_json_values.is_null(row_index) {
                continue;
            }
            if matching_episode.is_some() {
                return Err(IndexError::MissingRequiredArtifact {
                    root: EPISODE_METADATA_TABLE.to_owned(),
                    artifact: format!("exactly one metadata row for {episode_key}"),
                });
            }
            matching_episode = Some(
                serde_json::from_str::<EpisodeMeta>(metadata_json_values.value(row_index))
                    .map_err(|source| IndexError::Json {
                        context: format!("deserialize {episode_key} metadata table row"),
                        source,
                    })?,
            );
        }
    }
    Ok(matching_episode.map_or(
        EpisodeMetadataTableEpisode::EpisodeAbsent,
        EpisodeMetadataTableEpisode::Present,
    ))
}

/// How many episode keys one `key IN (...)` predicate names. Bounds the SQL
/// expression size; larger requests loop over batches.
const EPISODE_KEY_PREDICATE_BATCH: usize = 512;

/// Loads the metadata rows for `episode_indices` through key predicates,
/// without scanning every row. Returns `None` when the table is absent;
/// episodes without a row are simply missing from the map.
///
/// # Errors
///
/// Returns an error when a Lance query fails, a row is duplicated, or its
/// JSON is malformed.
pub async fn load_episode_metadata_table_episodes(
    connection: &lancedb::Connection,
    episode_indices: &[u32],
) -> Result<Option<std::collections::BTreeMap<u32, EpisodeMeta>>, IndexError> {
    let Some(table) = open_episode_metadata_table(connection).await? else {
        return Ok(None);
    };
    let mut episodes_by_index = std::collections::BTreeMap::new();
    for episode_index_batch in episode_indices.chunks(EPISODE_KEY_PREDICATE_BATCH) {
        let key_list = episode_index_batch
            .iter()
            .map(|episode_index| sql_string_literal(&episode_metadata_key(*episode_index)))
            .collect::<Vec<_>>()
            .join(", ");
        let mut batches = table
            .query()
            .only_if(format!("key IN ({key_list})"))
            .select(Select::Columns(vec!["metadata_json".to_owned()]))
            .execute()
            .await?;
        while let Some(batch) = batches.try_next().await? {
            let metadata_json_values = required_string_column(&batch, "metadata_json")?;
            for row_index in 0..batch.num_rows() {
                if metadata_json_values.is_null(row_index) {
                    continue;
                }
                let episode: EpisodeMeta = serde_json::from_str(
                    metadata_json_values.value(row_index),
                )
                .map_err(|source| IndexError::Json {
                    context: "deserialize an episode metadata table row".to_owned(),
                    source,
                })?;
                let episode_index = episode.episode_index;
                if episodes_by_index.insert(episode_index, episode).is_some() {
                    return Err(IndexError::MissingRequiredArtifact {
                        root: EPISODE_METADATA_TABLE.to_owned(),
                        artifact: format!(
                            "exactly one metadata row for {}",
                            episode_metadata_key(episode_index)
                        ),
                    });
                }
            }
        }
    }
    Ok(Some(episodes_by_index))
}

/// Replaces the given episode rows in ONE Lance commit (a key-matched
/// merge-insert), then publishes the resulting table version as the serve
/// revision. Rows must already exist: episodes absent from the table are NOT
/// inserted — the metadata row set is fixed at build time.
///
/// One commit per batch — not one per row — is what keeps concurrent backfill
/// workers from starving Lance's manifest commit loop; see the preview
/// recorder in `pareto-index-backfill` for the writer concurrency contract.
///
/// # Errors
///
/// Returns an error when the table is absent, serialization fails, or the
/// Lance merge or revision publication fails.
pub async fn merge_episode_metadata_table_rows(
    connection: &lancedb::Connection,
    storage: &Storage,
    episodes: &[EpisodeMeta],
) -> Result<(), IndexError> {
    if episodes.is_empty() {
        return Ok(());
    }
    let Some(table) = open_episode_metadata_table(connection).await? else {
        return Err(IndexError::MissingRequiredArtifact {
            root: storage.describe(),
            artifact: EPISODE_METADATA_TABLE.to_owned(),
        });
    };
    let batch = metadata_rows_record_batch(None, episodes)?;
    let schema = batch.schema();
    let mut merge_insert = table.merge_insert(&["key"]);
    merge_insert.when_matched_update_all(None);
    merge_insert
        .execute(Box::new(arrow_array::RecordBatchIterator::new(
            vec![Ok(batch)],
            schema,
        )))
        .await?;
    // Reopen the table so the published revision observes the committed Lance
    // version rather than this handle's pre-merge cached version.
    synchronize_episode_metadata_revision(connection, storage).await
}

async fn open_episode_metadata_table(
    connection: &lancedb::Connection,
) -> Result<Option<lancedb::Table>, IndexError> {
    let table_names = connection.table_names().execute().await?;
    if !table_names
        .iter()
        .any(|name| name == EPISODE_METADATA_TABLE)
    {
        return Ok(None);
    }
    Ok(Some(
        connection
            .open_table(EPISODE_METADATA_TABLE)
            .execute()
            .await?,
    ))
}

/// Publishes the current Lance table version as the serve-cache revision.
///
/// # Errors
///
/// Returns an error when the table is missing or its version marker cannot be read or written.
pub async fn synchronize_episode_metadata_revision(
    connection: &lancedb::Connection,
    storage: &Storage,
) -> Result<(), IndexError> {
    let table = open_episode_metadata_table(connection)
        .await?
        .ok_or_else(|| IndexError::MissingRequiredArtifact {
            root: storage.describe(),
            artifact: EPISODE_METADATA_TABLE.to_owned(),
        })?;
    synchronize_episode_metadata_revision_for_table(&table, storage).await
}

async fn synchronize_episode_metadata_revision_for_table(
    table: &lancedb::Table,
    storage: &Storage,
) -> Result<(), IndexError> {
    let table_version = table.version().await?;
    loop {
        let Some(versioned_revision_bytes) = storage
            .get_versioned_bytes(EPISODE_METADATA_REVISION_FILE_NAME)
            .await?
        else {
            let proposed_revision = EpisodeMetadataRevision {
                version: EPISODE_METADATA_REVISION_VERSION,
                table_version,
            };
            if storage
                .put_json_if_absent(EPISODE_METADATA_REVISION_FILE_NAME, &proposed_revision)
                .await?
                == pareto_storage::PutOutcome::Created
            {
                return Ok(());
            }
            continue;
        };
        let existing_revision =
            serde_json::from_slice::<EpisodeMetadataRevision>(&versioned_revision_bytes.value).ok();
        if existing_revision.as_ref().is_some_and(|revision| {
            revision.version == EPISODE_METADATA_REVISION_VERSION
                && revision.table_version >= table_version
        }) {
            return Ok(());
        }
        let proposed_revision = EpisodeMetadataRevision {
            version: EPISODE_METADATA_REVISION_VERSION,
            table_version: existing_revision.map_or(table_version, |revision| {
                revision.table_version.max(table_version)
            }),
        };
        if storage
            .put_json_if_version(
                EPISODE_METADATA_REVISION_FILE_NAME,
                &proposed_revision,
                &versioned_revision_bytes,
            )
            .await?
            == pareto_storage::ConditionalPutOutcome::Updated
        {
            return Ok(());
        }
    }
}

fn sql_string_literal(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}

#[must_use]
pub fn episode_metadata_key(episode_index: u32) -> String {
    format!("{EPISODE_METADATA_KEY_PREFIX}{episode_index}")
}

fn required_string_column<'a>(
    batch: &'a RecordBatch,
    column_name: &str,
) -> Result<&'a StringArray, IndexError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| IndexError::InvalidConfig {
            detail: format!("episode metadata table column {column_name:?} is not utf8"),
        })
}

fn required_float64_column<'a>(
    batch: &'a RecordBatch,
    column_name: &str,
) -> Result<&'a Float64Array, IndexError> {
    batch
        .column_by_name(column_name)
        .and_then(|column| column.as_any().downcast_ref::<Float64Array>())
        .ok_or_else(|| IndexError::InvalidConfig {
            detail: format!("episode metadata table column {column_name:?} is not float64"),
        })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn test_episode(episode_index: u32, task: &str) -> EpisodeMeta {
        EpisodeMeta {
            episode_index,
            tasks: vec![task.to_owned()],
            length_frames: 90,
            cameras: vec!["observation.images.top".to_owned()],
            depth_cameras: Vec::new(),
            preview_renditions: BTreeMap::new(),
            representative_preview_frames: Vec::new(),
        }
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn metadata_table_round_trips_and_merges_rows_in_one_commit() {
        let temp_dir = tempfile::tempdir().expect("tempdir");
        let parsed_root =
            pareto_storage::parse_storage_root(temp_dir.path().to_str().expect("utf-8 tempdir"))
                .expect("parse local storage root");
        let storage = Storage::open(&parsed_root, &pareto_storage::GcsAuth::Default)
            .expect("open local storage");
        let connection = crate::opened::connect_lance(&storage)
            .await
            .expect("connect lance");
        let initial_metadata = IndexEpisodeMeta {
            fps: 30.0,
            episodes: vec![
                test_episode(3, "fold towel"),
                test_episode(7, "pick cube"),
                test_episode(9, "stack blocks"),
            ],
        };
        connection
            .create_table(
                EPISODE_METADATA_TABLE,
                vec![episode_metadata_record_batch(&initial_metadata).expect("record batch")],
            )
            .execute()
            .await
            .expect("create metadata table");
        let table = connection
            .open_table(EPISODE_METADATA_TABLE)
            .execute()
            .await
            .expect("open metadata table");
        let version_before_merge = table.version().await.expect("table version");

        // Merge two updated rows: exactly ONE new Lance version, untouched
        // rows preserved, and no phantom insert for the dataset row.
        let mut updated_episode_3 = initial_metadata.episodes[0].clone();
        updated_episode_3.tasks = vec!["fold towel (revised)".to_owned()];
        let mut updated_episode_9 = initial_metadata.episodes[2].clone();
        updated_episode_9.tasks = vec!["stack blocks (revised)".to_owned()];
        merge_episode_metadata_table_rows(
            &connection,
            &storage,
            &[updated_episode_3.clone(), updated_episode_9.clone()],
        )
        .await
        .expect("merge episode rows");
        table.checkout_latest().await.expect("refresh table handle");
        assert_eq!(
            table.version().await.expect("table version"),
            version_before_merge + 1,
            "a multi-row merge must land as exactly one Lance commit"
        );

        assert_eq!(
            load_episode_metadata_table_episodes(&connection, &[3, 7, 9, 999])
                .await
                .expect("load episode metadata rows")
                .expect("current-format table"),
            BTreeMap::from([
                (3, updated_episode_3.clone()),
                (7, initial_metadata.episodes[1].clone()),
                (9, updated_episode_9.clone()),
            ])
        );
        assert_eq!(
            load_episode_metadata_table_episode(&connection, 7)
                .await
                .expect("load one episode metadata row"),
            EpisodeMetadataTableEpisode::Present(initial_metadata.episodes[1].clone())
        );
        assert_eq!(
            load_episode_metadata_table_episode(&connection, 999)
                .await
                .expect("query absent episode metadata row"),
            EpisodeMetadataTableEpisode::EpisodeAbsent
        );

        let loaded_metadata = load_episode_metadata_table(&connection)
            .await
            .expect("load metadata table")
            .expect("metadata table exists");
        assert_eq!(
            loaded_metadata.episodes,
            vec![
                updated_episode_3,
                initial_metadata.episodes[1].clone(),
                updated_episode_9
            ]
        );
        assert!(
            storage
                .exists(EPISODE_METADATA_REVISION_FILE_NAME)
                .await
                .expect("revision marker exists")
        );
    }
}

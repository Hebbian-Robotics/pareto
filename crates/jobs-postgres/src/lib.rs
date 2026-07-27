//! Postgres adapter for the dataset catalog.
//!
//! One piece remains here: [`PgCatalog`], the dataset registry in the
//! `pareto_datasets` table. Job state lives entirely in the job control plane
//! (Temporal, adapted by `pareto-temporal`) — the former `pareto_jobs` table
//! is dropped by migration 0009.
//!
//! [`connect_and_migrate`] opens the pool and applies the control-plane
//! migrations.
//!
use std::collections::BTreeSet;

use async_trait::async_trait;
use secrecy::{ExposeSecret as _, SecretString};
use sqlx::Row;
use sqlx::postgres::PgRow;
use sqlx::types::Json;
use pareto_api_types::{DataScope, ScopedDatasetId};
use pareto_jobs::{Catalog, DatasetRecord, DatasetRegistrationOutcome, DatasetTag, JobsError};

pub use sqlx::PgPool;

/// Opaque, redacted Postgres connection URL for the control plane.
#[derive(Clone, Debug)]
pub struct ControlPlaneDatabaseUrl(SecretString);

impl ControlPlaneDatabaseUrl {
    /// Validates a database URL at its configuration boundary.
    ///
    /// # Errors
    ///
    /// Returns an error when the configured value is blank.
    pub fn parse(unvalidated_database_url: impl Into<String>) -> Result<Self, JobsError> {
        let database_url = unvalidated_database_url.into();
        let database_url = database_url.trim();
        if database_url.is_empty() {
            return Err(JobsError::Backend(
                "the control-plane database URL must not be blank".to_owned(),
            ));
        }
        Ok(Self(SecretString::from(database_url.to_owned())))
    }

    fn expose_at_sqlx_boundary(&self) -> &str {
        self.0.expose_secret()
    }
}

/// Opens a connection pool on `database_url` (sqlx's default pool size) and
/// applies the control-plane migrations.
///
/// # Errors
///
/// Returns [`JobsError::Backend`] when the pool cannot be opened or a
/// migration fails.
pub async fn connect_and_migrate(
    database_url: &ControlPlaneDatabaseUrl,
) -> Result<PgPool, JobsError> {
    let pool = PgPool::connect(database_url.expose_at_sqlx_boundary())
        .await
        .map_err(|connect_error| {
            JobsError::Backend(format!("connecting to Postgres: {connect_error}"))
        })?;
    run_control_plane_migrations(&pool).await?;
    Ok(pool)
}

/// Opens a connection pool capped at `max_connections` and applies the
/// control-plane migrations. Workers use a small cap so an elastic fleet of
/// many processes stays within the Cloud SQL instance's connection budget;
/// the API server keeps the default pool.
///
/// # Errors
///
/// Returns [`JobsError::Backend`] when the pool cannot be opened or a
/// migration fails.
pub async fn connect_and_migrate_with_max_connections(
    database_url: &ControlPlaneDatabaseUrl,
    max_connections: std::num::NonZeroU32,
) -> Result<PgPool, JobsError> {
    let pool = sqlx::postgres::PgPoolOptions::new()
        .max_connections(max_connections.get())
        .connect(database_url.expose_at_sqlx_boundary())
        .await
        .map_err(|connect_error| {
            JobsError::Backend(format!("connecting to Postgres: {connect_error}"))
        })?;
    run_control_plane_migrations(&pool).await?;
    Ok(pool)
}

async fn run_control_plane_migrations(pool: &PgPool) -> Result<(), JobsError> {
    sqlx::migrate!("./migrations")
        .run(pool)
        .await
        .map_err(|migrate_error| {
            JobsError::Backend(format!("running control-plane migrations: {migrate_error}"))
        })?;
    Ok(())
}

fn backend_error(context: &str, error: impl std::fmt::Display) -> JobsError {
    JobsError::Backend(format!("{context}: {error}"))
}

fn unix_secs_to_u64(value: i64) -> u64 {
    u64::try_from(value).unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Catalog
// ---------------------------------------------------------------------------

/// [`Catalog`] over the `pareto_datasets` table.
pub struct PgCatalog {
    pool: PgPool,
}

impl PgCatalog {
    #[must_use]
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }
}

fn dataset_record_from_row(row: &PgRow) -> Result<DatasetRecord, JobsError> {
    let scope_key: String = row.get("scope_key");
    Ok(DatasetRecord {
        scope: DataScope::parse_scope_key(&scope_key).map_err(|parse_error| {
            JobsError::Backend(format!(
                "catalog row contains invalid scope key {scope_key:?}: {parse_error}"
            ))
        })?,
        id: row.get("id"),
        dataset_root: row.get("dataset_root"),
        created_at_unix_secs: unix_secs_to_u64(row.get("created_at_unix_secs")),
        tags: row
            .get::<Json<std::collections::BTreeSet<DatasetTag>>, _>("tags")
            .0,
    })
}

#[async_trait]
impl Catalog for PgCatalog {
    async fn register_dataset(
        &self,
        proposed_record: DatasetRecord,
    ) -> Result<DatasetRegistrationOutcome, JobsError> {
        let inserted_row = sqlx::query(
            "INSERT INTO pareto_datasets
                (scope_key, id, dataset_root, created_at_unix_secs, tags)
             VALUES ($1, $2, $3, $4, $5)
             ON CONFLICT DO NOTHING
             RETURNING *",
        )
        .bind(proposed_record.scope.scope_key())
        .bind(&proposed_record.id)
        .bind(&proposed_record.dataset_root)
        .bind(i64::try_from(proposed_record.created_at_unix_secs).unwrap_or(i64::MAX))
        .bind(Json(&proposed_record.tags))
        .fetch_optional(&self.pool)
        .await
        .map_err(|query_error| backend_error("registering a dataset record", query_error))?;
        if let Some(inserted_row) = inserted_row {
            return Ok(DatasetRegistrationOutcome::Registered(
                dataset_record_from_row(&inserted_row)?,
            ));
        }

        // A unique-constraint conflict may have waited for another
        // transaction. Follow it with a new statement so READ COMMITTED sees
        // the winner even when it committed after the INSERT snapshot began.
        if let Some(existing_record) = self
            .find_dataset_by_root(&proposed_record.scope, &proposed_record.dataset_root)
            .await?
        {
            return Ok(DatasetRegistrationOutcome::Registered(existing_record));
        }
        let proposed_dataset =
            ScopedDatasetId::parse(proposed_record.scope.clone(), proposed_record.id.clone())
                .map_err(|parse_error| {
                    JobsError::Backend(format!("proposed dataset id is invalid: {parse_error}"))
                })?;
        if let Some(existing_record) = self.get_dataset(&proposed_dataset).await? {
            return Ok(DatasetRegistrationOutcome::DatasetIdConflict { existing_record });
        }
        Err(JobsError::Backend(format!(
            "dataset registration for id {:?} and root {:?} conflicted, but no conflicting record was visible",
            proposed_record.id, proposed_record.dataset_root
        )))
    }

    async fn replace_dataset_tags(
        &self,
        dataset: &ScopedDatasetId,
        tags: BTreeSet<DatasetTag>,
    ) -> Result<Option<DatasetRecord>, JobsError> {
        let updated_row = sqlx::query(
            "UPDATE pareto_datasets
             SET tags = $2
             WHERE scope_key = $3 AND id = $1
             RETURNING *",
        )
        .bind(dataset.dataset_id.as_str())
        .bind(Json(&tags))
        .bind(dataset.scope.scope_key())
        .fetch_optional(&self.pool)
        .await
        .map_err(|query_error| backend_error("replacing dataset tags", query_error))?;
        updated_row
            .as_ref()
            .map(dataset_record_from_row)
            .transpose()
    }

    async fn delete_dataset(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Result<Option<DatasetRecord>, JobsError> {
        let deleted_row = sqlx::query(
            "DELETE FROM pareto_datasets
             WHERE scope_key = $2 AND id = $1
             RETURNING *",
        )
        .bind(dataset.dataset_id.as_str())
        .bind(dataset.scope.scope_key())
        .fetch_optional(&self.pool)
        .await
        .map_err(|query_error| backend_error("deleting a dataset record", query_error))?;
        deleted_row
            .as_ref()
            .map(dataset_record_from_row)
            .transpose()
    }

    async fn get_dataset(
        &self,
        dataset: &ScopedDatasetId,
    ) -> Result<Option<DatasetRecord>, JobsError> {
        let row = sqlx::query("SELECT * FROM pareto_datasets WHERE scope_key = $2 AND id = $1")
            .bind(dataset.dataset_id.as_str())
            .bind(dataset.scope.scope_key())
            .fetch_optional(&self.pool)
            .await
            .map_err(|query_error| backend_error("reading a dataset record", query_error))?;
        row.as_ref().map(dataset_record_from_row).transpose()
    }

    async fn find_dataset_by_root(
        &self,
        scope: &DataScope,
        dataset_root: &str,
    ) -> Result<Option<DatasetRecord>, JobsError> {
        let row =
            sqlx::query("SELECT * FROM pareto_datasets WHERE scope_key = $2 AND dataset_root = $1")
                .bind(dataset_root)
                .bind(scope.scope_key())
                .fetch_optional(&self.pool)
                .await
                .map_err(|query_error| backend_error("finding a dataset by root", query_error))?;
        row.as_ref().map(dataset_record_from_row).transpose()
    }

    async fn list_datasets(&self, scope: &DataScope) -> Result<Vec<DatasetRecord>, JobsError> {
        let rows = sqlx::query("SELECT * FROM pareto_datasets WHERE scope_key = $1 ORDER BY seq")
            .bind(scope.scope_key())
            .fetch_all(&self.pool)
            .await
            .map_err(|query_error| backend_error("listing dataset records", query_error))?;
        rows.iter().map(dataset_record_from_row).collect()
    }

    async fn list_all_datasets(&self) -> Result<Vec<DatasetRecord>, JobsError> {
        let rows = sqlx::query("SELECT * FROM pareto_datasets ORDER BY seq")
            .fetch_all(&self.pool)
            .await
            .map_err(|query_error| backend_error("listing all dataset records", query_error))?;
        rows.iter().map(dataset_record_from_row).collect()
    }
}

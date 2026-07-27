//! Shared HTTP wire types for the pareto API.
//!
//! These are the JSON bodies exchanged by API clients and the server, so each
//! wire contract is declared once instead of mirrored on both sides. The CLI's
//! user-facing output envelope remains a separate boundary and is populated
//! from these protocol types after decoding.
//!
//! `utoipa::ToSchema` is derived only under the `schema` feature (the server
//! enables it for `OpenAPI` generation); the CLI depends on this crate without it,
//! so it never pulls utoipa.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The only currently supported episode-selection manifest schema.
pub const EPISODE_SELECTION_MANIFEST_SCHEMA_V1: &str = "pareto.episode-selection/v1";

/// Hard ceiling shared by inline CLI selections and selection manifests.
pub const MAX_EPISODE_SELECTION_INDICES: usize = 1_000_000;

/// A dataset identifier accepted at an external boundary.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct DatasetId(String);

impl DatasetId {
    /// Validates and normalizes a dataset id.
    ///
    /// Dataset ids are URL path values throughout the API. They may contain
    /// any printable non-whitespace text except `/`, but are bounded so a
    /// malformed manifest cannot become an unbounded identifier.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetIdParseError`] when the value is empty, too long, or
    /// contains whitespace or `/`.
    pub fn parse(unvalidated_dataset_id: impl Into<String>) -> Result<Self, DatasetIdParseError> {
        let unvalidated_dataset_id = unvalidated_dataset_id.into();
        let normalized_dataset_id = unvalidated_dataset_id.trim();
        if normalized_dataset_id.is_empty() {
            return Err(DatasetIdParseError::Empty);
        }
        if normalized_dataset_id.chars().count() > 256 {
            return Err(DatasetIdParseError::TooLong);
        }
        if normalized_dataset_id
            .chars()
            .any(|character| character.is_whitespace() || character == '/')
        {
            return Err(DatasetIdParseError::InvalidCharacter);
        }
        Ok(Self(normalized_dataset_id.to_owned()))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    #[must_use]
    pub fn into_inner(self) -> String {
        self.0
    }
}

impl<'de> Deserialize<'de> for DatasetId {
    fn deserialize<Deserializer>(deserializer: Deserializer) -> Result<Self, Deserializer::Error>
    where
        Deserializer: serde::Deserializer<'de>,
    {
        let unvalidated_dataset_id = String::deserialize(deserializer)?;
        Self::parse(unvalidated_dataset_id).map_err(serde::de::Error::custom)
    }
}

/// Why a dataset id could not cross the typed boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetIdParseError {
    Empty,
    TooLong,
    InvalidCharacter,
}

impl std::fmt::Display for DatasetIdParseError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => formatter.write_str("dataset id must not be empty"),
            Self::TooLong => formatter.write_str("dataset id must not exceed 256 characters"),
            Self::InvalidCharacter => {
                formatter.write_str("dataset id must not contain `/` or whitespace")
            }
        }
    }
}

impl std::error::Error for DatasetIdParseError {}

/// Maximum length of one organization identifier.
pub const MAX_ORGANIZATION_ID_LENGTH: usize = 128;

/// A verified WorkOS-compatible organization identifier.
///
/// The conservative URL-safe alphabet keeps the value safe in request
/// headers, object-storage prefixes, and durable workflow keys without
/// additional escaping.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
#[serde(transparent)]
pub struct OrganizationId(String);

impl OrganizationId {
    /// Validates an organization identifier at an authentication or CLI
    /// boundary.
    ///
    /// # Errors
    ///
    /// Returns [`OrganizationIdParseError`] when the value is blank, too
    /// long, or contains characters outside the URL-safe identifier alphabet.
    pub fn parse(
        unvalidated_organization_id: impl Into<String>,
    ) -> Result<Self, OrganizationIdParseError> {
        let unvalidated_organization_id = unvalidated_organization_id.into();
        let normalized_organization_id = unvalidated_organization_id.trim();
        if normalized_organization_id.is_empty() {
            return Err(OrganizationIdParseError::Empty);
        }
        if normalized_organization_id.len() > MAX_ORGANIZATION_ID_LENGTH {
            return Err(OrganizationIdParseError::TooLong);
        }
        if !normalized_organization_id
            .bytes()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, b'_' | b'-'))
        {
            return Err(OrganizationIdParseError::InvalidCharacter);
        }
        Ok(Self(normalized_organization_id.to_owned()))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    #[must_use]
    pub fn into_inner(self) -> String {
        self.0
    }
}

impl<'de> Deserialize<'de> for OrganizationId {
    fn deserialize<Deserializer>(deserializer: Deserializer) -> Result<Self, Deserializer::Error>
    where
        Deserializer: serde::Deserializer<'de>,
    {
        let unvalidated_organization_id = String::deserialize(deserializer)?;
        Self::parse(unvalidated_organization_id).map_err(serde::de::Error::custom)
    }
}

/// Why an organization identifier could not cross the typed boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrganizationIdParseError {
    Empty,
    TooLong,
    InvalidCharacter,
}

impl std::fmt::Display for OrganizationIdParseError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => formatter.write_str("organization id must not be empty"),
            Self::TooLong => write!(
                formatter,
                "organization id must not exceed {MAX_ORGANIZATION_ID_LENGTH} bytes"
            ),
            Self::InvalidCharacter => formatter
                .write_str("organization id may contain only ASCII letters, digits, `_`, and `-`"),
        }
    }
}

impl std::error::Error for OrganizationIdParseError {}

/// The tenant boundary applied to every dataset, job, event, and storage key.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DataScope {
    /// Historical public-beta data. This remains the deserialization default
    /// for durable records written before tenancy existed.
    #[default]
    Public,
    /// Data owned by one verified organization.
    Organization { organization_id: OrganizationId },
}

impl DataScope {
    /// Stable catalog key. This is also the prefix of organization-scoped
    /// durable dataset keys.
    #[must_use]
    pub fn scope_key(&self) -> String {
        match self {
            Self::Public => "public".to_owned(),
            Self::Organization { organization_id } => {
                format!("organization/{}", organization_id.as_str())
            }
        }
    }

    /// Parses the catalog's stable scope key.
    ///
    /// # Errors
    ///
    /// Returns [`DataScopeKeyParseError`] for unknown encodings or invalid
    /// organization identifiers.
    pub fn parse_scope_key(scope_key: &str) -> Result<Self, DataScopeKeyParseError> {
        if scope_key == "public" {
            return Ok(Self::Public);
        }
        let Some(organization_id) = scope_key.strip_prefix("organization/") else {
            return Err(DataScopeKeyParseError::UnknownScope(scope_key.to_owned()));
        };
        OrganizationId::parse(organization_id)
            .map(|organization_id| Self::Organization { organization_id })
            .map_err(DataScopeKeyParseError::InvalidOrganizationId)
    }

    /// Stable key used wherever a dataset identity must include its tenant.
    /// Public keys deliberately remain the historical bare dataset id.
    #[must_use]
    pub fn dataset_key(&self, dataset_id: &str) -> String {
        match self {
            Self::Public => dataset_id.to_owned(),
            Self::Organization { organization_id } => {
                format!("organization/{}/{}", organization_id.as_str(), dataset_id)
            }
        }
    }

    /// Storage prefix for one dataset's index. Existing public objects remain
    /// at `indexes/{dataset_id}`.
    #[must_use]
    pub fn index_storage_prefix(&self, dataset_id: &str) -> String {
        match self {
            Self::Public => format!("indexes/{dataset_id}"),
            Self::Organization { organization_id } => format!(
                "organizations/{}/indexes/{dataset_id}",
                organization_id.as_str()
            ),
        }
    }
}

/// Failure to decode a durable catalog scope key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataScopeKeyParseError {
    UnknownScope(String),
    InvalidOrganizationId(OrganizationIdParseError),
}

impl std::fmt::Display for DataScopeKeyParseError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownScope(scope_key) => {
                write!(formatter, "unknown data scope key {scope_key:?}")
            }
            Self::InvalidOrganizationId(parse_error) => parse_error.fmt(formatter),
        }
    }
}

impl std::error::Error for DataScopeKeyParseError {}

/// A dataset id paired with the tenant scope that gives it meaning.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopedDatasetId {
    #[serde(default)]
    pub scope: DataScope,
    pub dataset_id: DatasetId,
}

impl ScopedDatasetId {
    /// Validates the dataset component while preserving the already-validated
    /// scope.
    ///
    /// # Errors
    ///
    /// Returns [`DatasetIdParseError`] when `dataset_id` is not a valid URL
    /// path identifier.
    pub fn parse(
        scope: DataScope,
        dataset_id: impl Into<String>,
    ) -> Result<Self, DatasetIdParseError> {
        Ok(Self {
            scope,
            dataset_id: DatasetId::parse(dataset_id)?,
        })
    }

    #[must_use]
    pub fn durable_key(&self) -> String {
        self.scope.dataset_key(self.dataset_id.as_str())
    }

    /// Storage prefix for this exact tenant-qualified dataset.
    #[must_use]
    pub fn index_storage_prefix(&self) -> String {
        self.scope.index_storage_prefix(self.dataset_id.as_str())
    }

    /// Decodes the reversible durable dataset key. Historical bare keys remain
    /// public.
    ///
    /// # Errors
    ///
    /// Returns [`ScopedDatasetIdParseError`] when either identifier component
    /// is invalid or an organization key is incomplete.
    pub fn parse_durable_key(durable_key: &str) -> Result<Self, ScopedDatasetIdParseError> {
        let Some(organization_key_suffix) = durable_key.strip_prefix("organization/") else {
            return Self::parse(DataScope::Public, durable_key)
                .map_err(ScopedDatasetIdParseError::InvalidDatasetId);
        };
        let Some((unvalidated_organization_id, unvalidated_dataset_id)) =
            organization_key_suffix.split_once('/')
        else {
            return Err(ScopedDatasetIdParseError::IncompleteOrganizationKey);
        };
        let organization_id = OrganizationId::parse(unvalidated_organization_id)
            .map_err(ScopedDatasetIdParseError::InvalidOrganizationId)?;
        Self::parse(
            DataScope::Organization { organization_id },
            unvalidated_dataset_id,
        )
        .map_err(ScopedDatasetIdParseError::InvalidDatasetId)
    }
}

/// Failure to decode a scoped durable dataset key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScopedDatasetIdParseError {
    IncompleteOrganizationKey,
    InvalidOrganizationId(OrganizationIdParseError),
    InvalidDatasetId(DatasetIdParseError),
}

impl std::fmt::Display for ScopedDatasetIdParseError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IncompleteOrganizationKey => {
                formatter.write_str("organization dataset key must include a dataset id")
            }
            Self::InvalidOrganizationId(parse_error) => parse_error.fmt(formatter),
            Self::InvalidDatasetId(parse_error) => parse_error.fmt(formatter),
        }
    }
}

impl std::error::Error for ScopedDatasetIdParseError {}

/// A non-empty, bounded episode selection with stable insertion order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonEmptyEpisodeSelection(Vec<u32>);

impl NonEmptyEpisodeSelection {
    /// Owns all selection normalization: non-empty validation, the one-million
    /// cap, de-duplication, and first-occurrence order preservation.
    ///
    /// # Errors
    ///
    /// Returns [`EpisodeSelectionValidationError`] when no unique episode is
    /// selected or the normalized selection exceeds the safety cap.
    pub fn new(
        unvalidated_episode_indices: impl IntoIterator<Item = u32>,
    ) -> Result<Self, EpisodeSelectionValidationError> {
        let mut normalized_episode_indices = Vec::new();
        let mut seen_episode_indices = std::collections::HashSet::new();
        for episode_index in unvalidated_episode_indices {
            if !seen_episode_indices.insert(episode_index) {
                continue;
            }
            if normalized_episode_indices.len() >= MAX_EPISODE_SELECTION_INDICES {
                return Err(EpisodeSelectionValidationError::TooLarge);
            }
            normalized_episode_indices.push(episode_index);
        }
        if normalized_episode_indices.is_empty() {
            return Err(EpisodeSelectionValidationError::Empty);
        }
        Ok(Self(normalized_episode_indices))
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.0
    }

    #[must_use]
    pub fn into_inner(self) -> Vec<u32> {
        self.0
    }
}

/// Why an episode selection failed its smart constructor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpisodeSelectionValidationError {
    Empty,
    TooLarge,
}

impl std::fmt::Display for EpisodeSelectionValidationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => formatter.write_str("episode selection must not be empty"),
            Self::TooLarge => write!(
                formatter,
                "episode selection must not contain more than {MAX_EPISODE_SELECTION_INDICES} indices"
            ),
        }
    }
}

impl std::error::Error for EpisodeSelectionValidationError {}

/// Finite wire values returned by `GET /api/access`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    ViewData,
    CurateData,
    ExportData,
    ManageDatasets,
    ManageJobs,
}

/// Effective access granted to the principal represented by the request.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessResponse {
    pub scope: DataScope,
    pub capabilities: Vec<Capability>,
    /// `true` exactly when the server runs in gated mode (an admin token is
    /// configured): privileged endpoints require an authorization bearer token,
    /// while public reads stay open. `false` in open mode.
    pub writes_require_admin: bool,
}

/// Typed schema discriminator serialized as the manifest's string value.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EpisodeSelectionManifestSchema {
    #[serde(rename = "pareto.episode-selection/v1")]
    ParetoEpisodeSelectionV1,
}

/// Browser-to-CLI handoff for an ordered episode selection.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EpisodeSelectionManifestDto {
    pub schema: EpisodeSelectionManifestSchema,
    pub dataset_id: String,
    pub episode_indices: Vec<u32>,
}

/// Validated domain representation of a known selection manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodeSelectionManifest {
    pub dataset_id: DatasetId,
    pub episode_selection: NonEmptyEpisodeSelection,
}

impl From<EpisodeSelectionManifest> for EpisodeSelectionManifestDto {
    fn from(manifest: EpisodeSelectionManifest) -> Self {
        Self {
            schema: EpisodeSelectionManifestSchema::ParetoEpisodeSelectionV1,
            dataset_id: manifest.dataset_id.into_inner(),
            episode_indices: manifest.episode_selection.into_inner(),
        }
    }
}

/// Success-side manifest parsing outcome. Unknown schema strings are retained
/// so callers can explain forward-version incompatibility precisely.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EpisodeSelectionManifestParseOutcome {
    Parsed(EpisodeSelectionManifest),
    UnsupportedSchema { schema: String },
}

/// Failure to decode or validate a manifest with a supported schema.
#[derive(Debug)]
pub enum EpisodeSelectionManifestParseError {
    MalformedJson(serde_json::Error),
    InvalidKnownPayload(serde_json::Error),
    InvalidDatasetId(DatasetIdParseError),
    InvalidEpisodeSelection(EpisodeSelectionValidationError),
}

impl std::fmt::Display for EpisodeSelectionManifestParseError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MalformedJson(parse_error) => {
                write!(
                    formatter,
                    "selection manifest is malformed JSON: {parse_error}"
                )
            }
            Self::InvalidKnownPayload(parse_error) => {
                write!(
                    formatter,
                    "selection manifest payload is invalid: {parse_error}"
                )
            }
            Self::InvalidDatasetId(validation_error) => validation_error.fmt(formatter),
            Self::InvalidEpisodeSelection(validation_error) => validation_error.fmt(formatter),
        }
    }
}

impl std::error::Error for EpisodeSelectionManifestParseError {}

/// Parses the loose envelope before decoding a supported version. This keeps
/// unknown schema strings observable instead of defaulting them to v1.
///
/// # Errors
///
/// Returns [`EpisodeSelectionManifestParseError`] when the JSON envelope is
/// malformed or a known-version payload fails typed validation.
pub fn parse_episode_selection_manifest(
    manifest_json: &str,
) -> Result<EpisodeSelectionManifestParseOutcome, EpisodeSelectionManifestParseError> {
    #[derive(Deserialize)]
    struct LooseManifestEnvelope {
        schema: String,
    }

    let loose_envelope: LooseManifestEnvelope = serde_json::from_str(manifest_json)
        .map_err(EpisodeSelectionManifestParseError::MalformedJson)?;
    if loose_envelope.schema != EPISODE_SELECTION_MANIFEST_SCHEMA_V1 {
        return Ok(EpisodeSelectionManifestParseOutcome::UnsupportedSchema {
            schema: loose_envelope.schema,
        });
    }

    let manifest_dto: EpisodeSelectionManifestDto = serde_json::from_str(manifest_json)
        .map_err(EpisodeSelectionManifestParseError::InvalidKnownPayload)?;
    let dataset_id = DatasetId::parse(manifest_dto.dataset_id)
        .map_err(EpisodeSelectionManifestParseError::InvalidDatasetId)?;
    let episode_selection = NonEmptyEpisodeSelection::new(manifest_dto.episode_indices)
        .map_err(EpisodeSelectionManifestParseError::InvalidEpisodeSelection)?;
    Ok(EpisodeSelectionManifestParseOutcome::Parsed(
        EpisodeSelectionManifest {
            dataset_id,
            episode_selection,
        },
    ))
}

/// Error payload returned by every failing API route.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiErrorBody {
    /// Machine-readable error code, e.g. `dataset_not_found`.
    pub code: String,
    /// Human-readable message.
    pub message: String,
}

// ---------------------------------------------------------------------------
// Canonical response schemas
// ---------------------------------------------------------------------------

/// Index status of a registered dataset.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetStatus {
    /// Registered but never indexed (or the previous index was removed).
    Unindexed,
    /// An indexing task is currently running.
    Indexing,
    /// A complete index exists on disk.
    Indexed,
    /// The most recent indexing run failed.
    Failed,
}

/// One dataset in the `GET /api/datasets` listing. The manifest-derived
/// fields are present only when `status` is `indexed`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetSummary {
    /// Catalog id used in every other route.
    pub id: String,
    pub status: DatasetStatus,
    /// Episodes in the index. For a PARTIALLY published index (a
    /// checkpoint-publishing build still running) this is the browsable
    /// count so far; see `target_total_episodes`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_episodes: Option<u32>,
    /// Present exactly when the index is PARTIAL: the full selection size the
    /// running build is working toward (`total_episodes` of
    /// `target_total_episodes` done so far).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_total_episodes: Option<u32>,
    /// Frame rows in the index.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_frames_indexed: Option<u64>,
    /// Original `LeRobot` camera keys that were indexed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cameras_indexed: Option<Vec<String>>,
    /// Embedding model the index is married to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_model_id: Option<String>,
    /// Frames sampled per second of episode video.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_fps: Option<f64>,
    /// Sorted, de-duplicated curation tags from the dataset catalog.
    pub tags: Vec<String>,
}

/// Response of `GET /api/datasets`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetsResponse {
    pub datasets: Vec<DatasetSummary>,
}

/// Response of `POST /api/datasets` (202: indexing started).
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterDatasetResponse {
    pub id: String,
    /// Id of the durable ingest job driving the build; observable via
    /// `GET /api/jobs/{id}`.
    pub job_id: String,
    pub status: DatasetStatus,
}

/// Response of `POST /api/datasets/attach` (201: catalog-only attach, no
/// build). The dataset already had a complete index, so it reports `indexed`
/// immediately and carries no ingest `job_id`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachDatasetResponse {
    pub id: String,
    pub status: DatasetStatus,
}

/// Mirror of `pareto_index::IndexProgress`, serialized with the same
/// `{"type": ...}` `snake_case` tag as the SSE progress events.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum IndexProgressDto {
    /// Emitted once before any work.
    Started {
        total_episodes: u32,
        cameras: Vec<String>,
    },
    /// An episode's sampling/embedding began.
    EpisodeStarted { episode_index: u32 },
    /// A frame was embedded. `frames_total_estimate` is an UPPER BOUND; the
    /// final `frames_done` can fall slightly short of it.
    FramesEmbedded {
        frames_done: u64,
        frames_total_estimate: u64,
    },
    /// Every camera of an episode finished.
    EpisodeFinished { episode_index: u32, frames: u64 },
    /// The manifest was written; the index is complete.
    Finished { frames_indexed: u64 },
}

/// Response of `GET /api/datasets/{id}`: the summary fields plus live
/// indexing progress, failure details, and dataset-metadata extras.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetDetail {
    pub id: String,
    pub status: DatasetStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_episodes: Option<u32>,
    /// Present exactly when the index is PARTIAL (see `DatasetSummary`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_total_episodes: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_frames_indexed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cameras_indexed: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_model_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_fps: Option<f64>,
    /// Sorted, de-duplicated curation tags from the dataset catalog.
    pub tags: Vec<String>,
    /// Latest progress event while `status` is `indexing`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<IndexProgressDto>,
    /// Failure message when `status` is `failed`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Episode count from the dataset metadata (`None` when the dataset root
    /// cannot be read).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub episode_count: Option<u32>,
    /// Real episode indices from the dataset metadata, in dataset order —
    /// possibly NON-CONTIGUOUS (e.g. an exported subset), so consumers must
    /// not assume `0..episode_count` (`None` when the dataset root cannot be
    /// read).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub episode_indices: Option<Vec<u32>>,
    /// Unique natural-language tasks from the dataset metadata (`None` when
    /// the dataset root cannot be read).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tasks: Option<Vec<String>>,
}

/// One frame-level hit: the evidence backing an [`EpisodeHitDto`].
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameHitDto {
    /// Unique frame id, also the thumbnail asset key.
    pub frame_id: String,
    pub episode_index: u32,
    /// Original `LeRobot` camera key.
    pub camera: String,
    /// Episode-relative timestamp in seconds (0 = episode start).
    pub t_sec: f32,
    /// Frame number within the episode at the dataset fps.
    pub frame_index: i64,
    /// Cosine similarity between the query and this frame, in `[-1, 1]`.
    pub score: f32,
    /// Absolute thumbnail URL (`/assets/{dataset_id}/thumbs/...`).
    pub thumb_url: String,
}

/// One neutral, query-free frame used to preview an episode card.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreviewFrameDto {
    /// Unique frame id, also the thumbnail asset key.
    pub frame_id: String,
    /// Original `LeRobot` camera key.
    pub camera: String,
    /// Episode-relative timestamp in seconds (0 = episode start).
    pub t_sec: f32,
    /// Frame number within the episode at the dataset fps.
    pub frame_index: i64,
    /// Absolute thumbnail URL (`/assets/{dataset_id}/thumbs/...`).
    pub thumb_url: String,
}

/// One ranked episode with its top evidence frames.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeHitDto {
    /// Id of the dataset this episode came from. Always present; with a
    /// cross-dataset search scope (`datasets=`, `dataset=*`, or none) it
    /// disambiguates which dataset each ranked episode — and its asset URLs —
    /// belongs to.
    pub dataset: String,
    pub episode_index: u32,
    /// Blended episode score (`0.7 * max + 0.3 * mean(top 3)` frame scores).
    pub score: f32,
    pub tasks: Vec<String>,
    /// Episode length in dataset frames (at the dataset fps).
    pub length_frames: u64,
    pub duration_secs: f64,
    /// Cameras indexed for this episode (original `LeRobot` keys).
    pub cameras: Vec<String>,
    /// Top evidence frames, sorted by descending score.
    pub frames: Vec<FrameHitDto>,
    /// Camera key -> absolute preview clip URL.
    pub preview_urls: BTreeMap<String, String>,
    /// Current typed curation flag; `None` means unflagged.
    pub curation_flag: Option<EpisodeCurationFlagDto>,
}

/// Response of `GET /api/search`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponse {
    /// The query text as given.
    pub query: String,
    /// Candidate frame rows remaining after all filters.
    pub total_frame_hits: usize,
    /// Ranked episodes, best first.
    pub episodes: Vec<EpisodeHitDto>,
}

/// One dataset ranked by how well its best episodes match the query, with a
/// few of those episodes as evidence.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetHitDto {
    /// Id of the ranked dataset.
    pub dataset: String,
    /// Blended dataset score (`0.7 * max + 0.3 * mean(top 3)` episode scores).
    pub score: f32,
    /// Episodes with >= 1 frame hit after filters (before evidence
    /// truncation) — how broadly the dataset matched.
    pub matching_episode_count: usize,
    /// Top evidence episodes, best first, each with its own asset URLs.
    pub episodes: Vec<EpisodeHitDto>,
}

/// Response of `GET /api/search/datasets`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetSearchResponse {
    /// The query text as given.
    pub query: String,
    /// Datasets with any matching episode, before the `min_score` and
    /// `limit_datasets` steps.
    pub total_dataset_hits: usize,
    /// Ranked datasets, best first.
    pub datasets: Vec<DatasetHitDto>,
}

/// Lifecycle state of an export job.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportJobStatus {
    Queued,
    Running,
    Done,
    Failed,
}

/// Summary of a finished export. Deserialize is required because the report
/// round-trips through the durable job record's progress field.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportReportDto {
    pub episodes_written: u32,
    pub frames_written: u64,
    pub dest_path: String,
}

/// Response of `GET /api/exports/{id}`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportStatusResponse {
    pub status: ExportJobStatus,
    /// Present when `status` is `done`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report: Option<ExportReportDto>,
    /// Present when `status` is `failed`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// What a job does (mirror of `pareto_jobs::JobKind`).
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobKindDto {
    Acquisition,
    Conversion,
    Ingest,
    Export,
    Backfill,
}

/// Lifecycle state of a job (mirror of `pareto_jobs::JobStatus`).
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatusDto {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

/// Public API projection of `pareto_jobs::JobView` (the latest run of a job
/// id — resubmitting a dataset's singleton kinds reuses the id with a fresh
/// run).
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecordDto {
    /// Job id (deterministic per submission identity, e.g. `ingest-{dataset}`).
    pub id: String,
    /// What the job does.
    pub kind: JobKindDto,
    /// Dataset the job operates on.
    pub dataset_id: String,
    /// Opaque job parameters (the validated request that created it). Job
    /// record routes require admin access because specs may contain paths.
    /// Briefly `{}` right after start, before the control plane records it.
    #[cfg_attr(feature = "schema", schema(value_type = Object))]
    pub spec: serde_json::Value,
    /// Current lifecycle state.
    pub status: JobStatusDto,
    /// Latest progress snapshot while live (an `IndexProgress` payload for
    /// ingests, pipeline progress for acquisitions/conversions); the recorded
    /// terminal result once succeeded (export report, backfill completion).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "schema", schema(value_type = Option<Object>))]
    pub progress: Option<serde_json::Value>,
    /// Stable index build directory of this ingest run. Attempts within the
    /// run reuse it; non-ingest jobs omit it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub build_dir: Option<String>,
    /// Execution attempt within the current run (0 until first claim).
    pub attempts: u32,
    /// Terminal failure reason when `status` is `failed`; while `running`,
    /// why the previous attempt died (absent unless the current attempt is a
    /// retry).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Durable principal attribution, or the sanitized telemetry label for an
    /// anonymous action in open mode.
    pub actor: String,
    /// Start time of the latest run (Unix seconds).
    pub created_at_unix_secs: u64,
    /// Last observed change (Unix seconds).
    pub updated_at_unix_secs: u64,
}

/// Response of `GET /api/jobs`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobsResponse {
    /// Matching job records, newest first.
    pub jobs: Vec<JobRecordDto>,
}

/// One episode annotation (mirror of `pareto_index::Annotation`).
///
/// Annotations live in the index directory but survive index rebuilds, and
/// may reference episodes that are absent from the current index (e.g. after
/// re-indexing a subset) — consumers must tolerate unknown episode indices.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnnotationDto {
    /// Unique annotation id, the handle for `DELETE /api/annotations/...`.
    pub id: String,
    /// Unix timestamp (seconds) when the annotation was added.
    pub created_unix_secs: u64,
    /// Durable principal attribution, or the sanitized telemetry label for an
    /// anonymous action in open mode.
    pub actor: String,
    /// Namespaced key of the shape `namespace/key`, both parts
    /// `[a-z0-9_.-]+`, e.g. `quality/gripper-occluded`.
    pub key: String,
    /// Scalar payload: JSON string, number, or bool.
    #[cfg_attr(feature = "schema", schema(value_type = Object))]
    pub value: serde_json::Value,
    /// Episode the annotation is attached to.
    pub episode_index: u32,
    /// Optional free-form human note.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Response of `GET /api/annotations`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnnotationsResponse {
    /// Live annotations in chronological (add) order.
    pub annotations: Vec<AnnotationDto>,
}

/// Response of `DELETE /api/annotations/{dataset_id}/{annotation_id}`.
/// Removing an id that never existed (or was already removed) is a SUCCESS
/// with `removed: false`, not an error.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoveAnnotationResponse {
    /// `true` when a live annotation was removed; `false` when no live
    /// annotation with that id existed.
    pub removed: bool,
}

/// One `(episode_index, score)` pair, used by analytics coverage lists and
/// the `search_executed` event's `top` digest.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EpisodeScoreDto {
    pub episode_index: u32,
    /// Cosine similarity in `[-1, 1]`.
    pub score: f32,
}

/// One episode ranked by pooled-vector similarity (mirror of
/// `pareto_analytics::EpisodeNeighbor`), enriched with everything the shared
/// episode card needs so clients do not need per-neighbor detail requests.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeNeighborDto {
    pub episode_index: u32,
    /// Camera scope of the matched pooled row: the original `LeRobot` camera
    /// key, or `*` for the all-cameras pooled row (returned when the query
    /// did not filter by camera).
    pub camera: String,
    /// Cosine similarity of the pooled episode vectors, in `[-1, 1]`.
    pub score: f32,
    pub tasks: Vec<String>,
    /// Episode length in dataset frames (at the dataset fps).
    pub length_frames: u64,
    /// Episode duration derived from the target index metadata sidecar fps.
    pub duration_secs: f64,
    /// Original `LeRobot` camera keys indexed for this episode.
    pub cameras: Vec<String>,
    /// Lowest-rung preview clip URL keyed by original camera name.
    pub preview_urls: BTreeMap<String, String>,
    /// Current typed curation flag; `None` means unflagged.
    pub curation_flag: Option<EpisodeCurationFlagDto>,
    /// Up to five chronological frames from the first indexed camera. These
    /// are neutral previews rather than similarity evidence.
    pub representative_preview_frames: Vec<PreviewFrameDto>,
}

/// Response of `GET /api/analytics/similar`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimilarEpisodesResponse {
    /// Dataset the query episode lives in.
    pub dataset: String,
    /// The query episode.
    pub episode_index: u32,
    /// Camera scope of the comparison; absent means the all-cameras pooled
    /// vectors were compared.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    /// Dataset the neighbors were searched in; absent means the query's own
    /// dataset (in which case the query episode itself is excluded).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub against: Option<String>,
    /// Neighbors sorted by descending score.
    pub neighbors: Vec<EpisodeNeighborDto>,
}

/// One group of near-duplicate episodes (mirror of
/// `pareto_analytics::DuplicateGroup`).
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuplicateGroupDto {
    /// Members in ascending episode order; always at least two. Groups are
    /// TRANSITIVE closures of the pairwise threshold.
    pub episode_indices: Vec<u32>,
    /// Mean cosine over ALL member pairs (including below-threshold pairs
    /// pulled in transitively).
    pub mean_pairwise_similarity: f32,
}

/// Response of `GET /api/analytics/dupes`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuplicateGroupsResponse {
    pub dataset: String,
    /// The similarity threshold that was applied.
    pub threshold: f32,
    /// Groups sorted by size descending (ties by smallest member episode).
    pub groups: Vec<DuplicateGroupDto>,
}

/// Coverage of one probe (mirror of `pareto_analytics::ProbeCoverage`).
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeCoverageDto {
    /// The probe text this report describes.
    pub probe: String,
    /// Episodes whose score reached `relative_threshold * best episode
    /// score`.
    pub episodes_covered: usize,
    /// `episodes_covered / total episodes in the index`.
    pub coverage_ratio: f32,
    /// Mean over episodes of the per-episode (max-frame) score.
    pub mean_top_score: f32,
    /// Up to five best-scoring episodes, best first.
    pub top_episodes: Vec<EpisodeScoreDto>,
    /// Up to five WORST-scoring episodes, worst first — the gap signal when
    /// hunting missing coverage.
    pub thinnest_episodes: Vec<EpisodeScoreDto>,
}

/// Response of `POST /api/analytics/coverage`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoverageResponse {
    pub dataset: String,
    /// The relative threshold that was applied.
    pub relative_threshold: f32,
    /// One report per probe, in request order.
    pub probes: Vec<ProbeCoverageDto>,
}

/// One least-consistent (outlier) episode with per-camera preview evidence
/// (mirror of `pareto_analytics::EpisodeConsistency` plus asset URLs).
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeConsistencyDto {
    pub episode_index: u32,
    /// `1 - cosine(episode pooled vector, dataset centroid)`; higher = more
    /// visually off from the dataset as a whole.
    pub visual_deviation: f32,
    /// Which action metrics were IQR outliers for this episode (subset of
    /// `duration`, `jerk`, `peak_velocity`, `motionless_fraction`,
    /// `final_pose`); empty when trajectory data is unavailable.
    #[cfg_attr(feature = "schema", schema(value_type = Vec<String>))]
    pub trajectory_flags: Vec<String>,
    /// Which START/END agreement signals were outliers for this episode (subset
    /// of `start_pose`, `end_pose`, `visual_start`, `visual_end`) — its first or
    /// last joint pose / camera view disagrees with the dataset norm. Empty when
    /// the endpoint axis is unavailable or the episode agrees.
    #[cfg_attr(feature = "schema", schema(value_type = Vec<String>))]
    pub endpoint_flags: Vec<String>,
    /// Blend used for ranking (higher = more inconsistent).
    pub combined_outlier_score: f32,
    /// Camera key -> absolute preview clip URL, evidence for eyeballing the
    /// outlier episode.
    pub preview_urls: BTreeMap<String, String>,
}

/// Response of `GET /api/analytics/consistency` (mirror of
/// `pareto_analytics::ConsistencyReport` plus the dataset id and per-outlier
/// preview evidence). All consistency scores are in `[0, 1]`, higher = more
/// consistent.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsistencyReportDto {
    pub dataset: String,
    /// Episodes considered (the index's pooled all-cameras rows).
    pub episode_count: usize,
    /// Mean cosine of each episode's pooled vector to the dataset centroid,
    /// clamped to `[0, 1]`.
    pub visual_consistency: f32,
    /// `1 - (episodes flagged on any trajectory metric / episode_count)`;
    /// mirrors `visual_consistency` when trajectory data is unavailable.
    pub trajectory_consistency: f32,
    /// `1 - (episodes whose start OR end pose / camera view disagrees with the
    /// dataset norm / episode_count)`; mirrors `visual_consistency` when the
    /// endpoint axis is unavailable.
    pub endpoint_consistency: f32,
    /// Mean of the two available axes; equals `visual_consistency` when
    /// trajectory data is unavailable. The endpoint axis is reported on its own
    /// (`endpoint_consistency`), not folded in here.
    pub overall_consistency: f32,
    /// `false` when the dataset declares neither an `action` nor an
    /// `observation.state` feature.
    pub trajectory_available: bool,
    /// `false` when neither the joint-state nor the visual endpoint channel had
    /// enough episodes to score start/end agreement.
    pub endpoint_available: bool,
    /// Ranked most-inconsistent first, up to `outlier_limit` episodes.
    pub least_consistent: Vec<EpisodeConsistencyDto>,
    /// Per-task-group action variance over normalized time (WHERE demonstrations
    /// diverge). `None` when the report was computed without the raw dataset or
    /// the dataset declares no action / state feature.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variance_heatmap: Option<ActionVarianceHeatmapDto>,
}

/// One task group's action variance over normalized time (mirror of
/// `pareto_analytics::TaskGroupVariance`).
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskGroupVarianceDto {
    /// The task-group key: the episode's tasks joined with `'\n'`.
    pub task: String,
    /// Episodes pooled into this group's variance.
    pub episode_count: usize,
    /// Action dimensions in `variance`.
    pub action_dims: usize,
    /// `variance[dim][timestep]`: the across-episode variance of action
    /// dimension `dim` at normalized time `timestep / (timestep_count - 1)`.
    pub variance: Vec<Vec<f32>>,
}

/// The dataset's action-variance heatmap (mirror of
/// `pareto_analytics::ActionVarianceHeatmap`).
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionVarianceHeatmapDto {
    /// Normalized-time columns per group row.
    pub timestep_count: usize,
    /// Per task group, ranked by episode count descending.
    pub groups: Vec<TaskGroupVarianceDto>,
}

impl DatasetStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unindexed => "unindexed",
            Self::Indexing => "indexing",
            Self::Indexed => "indexed",
            Self::Failed => "failed",
        }
    }
}

/// Non-progress control payloads emitted by the progress SSE endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProgressControlPayload {
    Failed {
        error: String,
    },
    Status {
        status: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
}

#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "completion", rename_all = "snake_case")]
pub enum BackfillCompletionResponse {
    Completed {
        result: serde_json::Value,
    },
    Superseded {
        operation: serde_json::Value,
        target: serde_json::Value,
    },
}

/// Response of a first-class job submission endpoint.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateJobResponse {
    pub job_id: String,
}

/// Response of `POST /api/exports` (202: export job queued).
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateExportResponse {
    /// Id for polling `GET /api/exports/{id}` and inspecting its job record.
    pub export_id: String,
}

/// Response of `POST /api/backfills`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateBackfillResponse {
    /// Durable job id; inspect it through `GET /api/jobs/{id}`.
    pub job_id: String,
}

/// Hugging Face repository namespace for an acquisition job.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HuggingFaceRepoTypeDto {
    Model,
    Dataset,
    Space,
}

/// Request body of `POST /api/jobs/acquisitions`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateAcquisitionJobRequest {
    /// Stable target dataset id used to group all pipeline stages.
    pub dataset: String,
    /// Stable acquisition checkpoint and manifest id.
    pub acquisition_id: String,
    pub repo_id: String,
    pub repo_type: HuggingFaceRepoTypeDto,
    /// Branch, tag, or immutable commit. Task plans normally provide a commit.
    pub revision: String,
    /// Exact repository-relative source files; globs are unsupported.
    pub files: Vec<String>,
    /// Durable GCS storage root for raw objects and the manifest.
    pub destination: String,
    /// Exact files reconstructed per resumable batch; omitted defaults to 128.
    pub batch_size: Option<u32>,
    /// Concurrent downloads inside the official Hugging Face CLI.
    pub max_download_workers: Option<u32>,
    /// Concurrent durable-storage uploads after each batch.
    pub max_upload_workers: Option<u32>,
    /// Enable hf-xet high-performance mode on the acquisition worker.
    pub xet_high_performance: Option<bool>,
}

/// Request body of `POST /api/jobs/conversions`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateConversionJobRequest {
    /// Stable target dataset id used to group all pipeline stages.
    pub dataset: String,
    /// Completed acquisition manifest to materialize.
    pub acquisition_id: String,
    /// Durable storage root containing the acquisition.
    pub acquisition_source: String,
    /// Empty durable root where the converted `LeRobot` dataset is published.
    pub dataset_destination: String,
    pub converter: DatasetConverterRequest,
    /// Accept up to this many SKIPPED episodes at finalize (unsupported
    /// camera stations, unconformable timing) instead of the default
    /// 1%/floor-8 budget that treats mass skipping as a systemic converter
    /// problem. Does not change the conversion's content identity: a
    /// resubmission with a budget adopts every episode the default-budget
    /// run already sealed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_skipped_episodes: Option<u32>,
}

/// Converter selected for one dataset conversion job.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "converter", rename_all = "snake_case", deny_unknown_fields)]
pub enum DatasetConverterRequest {
    /// External protobuf-MCAP to `LeRobot` v3 using mandatory GPU video media.
    MediaConverter {
        /// Repository id recorded in `LeRobot` metadata.
        lerobot_repo_id: Option<String>,
        /// Robot type recorded in `LeRobot` metadata.
        robot_type: Option<String>,
        image_height: Option<u32>,
        image_width: Option<u32>,
        worker_count: Option<u32>,
        /// Omitted selects every GPU exposed by the assigned worker sidecar.
        gpu_count: Option<u32>,
        gpu_constant_quality: Option<u32>,
        gpu_preset: Option<String>,
        gpu_batch_size: Option<u32>,
    },
    /// Select and normalize a prepared packed `LeRobot` v3 source without
    /// decoding or re-encoding its videos. GENERIC: the request carries the
    /// source identity and selection knobs (no dataset-named policies).
    PreparedLerobotSubset {
        /// Hugging Face repository id of the packed source.
        repository: String,
        /// Immutable source revision (commit hash) the plan pins.
        revision: String,
        /// Keep only episodes of these tasks; omitted keeps every episode.
        /// Mutually exclusive with `max_episodes_per_task`.
        tasks: Option<Vec<String>>,
        /// Keep at most N episodes per task family, in source order;
        /// omitted keeps every selected episode.
        max_episodes_per_task: Option<u32>,
        /// Camera views to keep; omitted keeps every RGB camera.
        cameras: Option<PreparedCamerasRequest>,
        /// Default display view; omitted uses the source's first RGB camera.
        primary_camera: Option<String>,
        /// Concurrent acquired files reconstructed on the CPU worker.
        max_materialization_files: Option<u32>,
        /// Concurrent normalized files published to durable storage.
        max_publish_files: Option<u32>,
    },
}

/// Camera views a prepared conversion keeps.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PreparedCamerasRequest {
    /// Every classified RGB camera.
    AllRgb,
    /// Every camera view, RGB and depth alike.
    AllViews,
}

/// How `max_episodes` chooses which episodes to sample when registering a
/// dataset. Wire mirror of `pareto_index::EpisodeSampleStrategy` (kebab-case).
/// The `->` mapping onto the library enum lives with the consumer (the server),
/// keeping this crate a dependency-free leaf.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EpisodeSampleStrategyDto {
    /// The first N episodes in native order.
    First,
    /// N episodes evenly spaced across the whole dataset (deterministic even
    /// stride).
    Uniform,
    /// N episodes allocated across tasks proportionally to task size, then
    /// even-strided within each task.
    StratifiedByTask,
    /// Like `stratified-by-task`, but strides each task's episodes in
    /// episode-length order, preserving the length distribution (including
    /// short/long outliers) in the sample.
    StratifiedByTaskAndLength,
}

/// Request body of `POST /api/datasets`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterDatasetRequest {
    /// Location of the `LeRobot` v3 dataset root: a local filesystem path or an
    /// object-store URI (`gs://bucket/prefix`).
    pub path: String,
    /// Preferred dataset id (slugified before use). Omitted means the id is
    /// derived from the root's last path segment — a poor default when
    /// conversion destinations end in a generic segment such as `/lerobot`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Frames sampled per second of episode video (default 1.0).
    pub sample_fps: Option<f64>,
    /// `max(width, height)` cap for sampled frames (default 512).
    pub frame_max_dim: Option<u32>,
    /// Preview quality ladder: each rung an even height in `2..=2160`. A rung is
    /// emitted per DISTINCT height `<=` the source (never upscaling). Omitted
    /// means the default `[480, 720, 1080]`.
    pub preview_heights: Option<Vec<u32>>,
    /// h264 CRF for preview clips (0..=51, lower = higher quality). Omitted means
    /// the default 20.
    pub preview_crf: Option<u32>,
    /// Camera keys to index; omitted means every camera.
    pub cameras: Option<Vec<String>>,
    /// Episode indices to index; omitted means every episode.
    pub episodes: Option<Vec<u32>>,
    /// Cap indexing to a representative sample of at most this many episodes
    /// (`>= 1`), drawn from the selected episodes; omitted indexes them all.
    pub max_episodes: Option<u32>,
    /// How `max_episodes` picks the sampled episodes; omitted defaults to
    /// `stratified-by-task`. Ignored when `max_episodes` is omitted.
    pub sample: Option<EpisodeSampleStrategyDto>,
    /// Index at most N episodes PER task/instruction (length-strided within each
    /// task), keeping every task — maximizes task diversity. Takes precedence
    /// over `max_episodes`/`sample` when set (`>= 1`).
    pub max_episodes_per_task: Option<u32>,
    /// Maximum concurrent embedding batches in flight (`>= 1`); omitted means
    /// the default 8. The self-hosted SigLIP provider is not client-side
    /// rate-limited, so this is the throughput control there.
    pub embed_concurrency: Option<u32>,
    /// Maximum (episode, camera) pairs whose ffmpeg media stage runs at once
    /// (`>= 1`); omitted means the default (half the server's cores).
    pub media_concurrency: Option<u32>,
    /// Required (as `true`) to re-index a dataset that is already indexed.
    pub overwrite: Option<bool>,
}

/// Request body of `POST /api/datasets/attach`: register a dataset that
/// ALREADY has a built index, adding it to the catalog WITHOUT starting any
/// ingest/build. This is the catalog-only foundation that
/// [`RegisterDatasetRequest`] (register + build) composes on top of.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttachDatasetRequest {
    /// Location of the `LeRobot` v3 dataset root whose index already exists: a
    /// local filesystem path or an object-store URI (`gs://bucket/prefix`).
    pub path: String,
}

/// Request body of `POST /api/datasets/{id}/reindex`: re-run the ingest/index
/// build for an ALREADY-REGISTERED dataset, identified by its catalog id. The
/// server resolves the source root from the catalog, so the caller does not
/// repeat the raw path. Every field mirrors the indexing knobs of
/// [`RegisterDatasetRequest`] (minus `path`); all are optional and omitted
/// fields fall back to the server/library defaults.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReindexDatasetRequest {
    /// Frames sampled per second of episode video (default 1.0).
    pub sample_fps: Option<f64>,
    /// `max(width, height)` cap for sampled frames (default 512).
    pub frame_max_dim: Option<u32>,
    /// Preview quality ladder; omitted means the default `[480, 720, 1080]`.
    pub preview_heights: Option<Vec<u32>>,
    /// h264 CRF for preview clips (0..=51); omitted means the default 20.
    pub preview_crf: Option<u32>,
    /// Camera keys to index; omitted means every camera.
    pub cameras: Option<Vec<String>>,
    /// Episode indices to index; omitted means every episode.
    pub episodes: Option<Vec<u32>>,
    /// Cap indexing to a representative sample of at most this many episodes
    /// (`>= 1`); omitted indexes them all.
    pub max_episodes: Option<u32>,
    /// How `max_episodes` picks the sampled episodes; omitted defaults to
    /// `stratified-by-task`. Ignored when `max_episodes` is omitted.
    pub sample: Option<EpisodeSampleStrategyDto>,
    /// Index at most N episodes PER task/instruction; takes precedence over
    /// `max_episodes`/`sample` when set (`>= 1`).
    pub max_episodes_per_task: Option<u32>,
    /// Maximum concurrent embedding batches in flight (`>= 1`); omitted means
    /// the default 8.
    pub embed_concurrency: Option<u32>,
    /// Maximum (episode, camera) pairs in the ffmpeg media stage at once
    /// (`>= 1`); omitted means the server default.
    pub media_concurrency: Option<u32>,
    /// Whether to rebuild when a complete index already exists. Unlike
    /// [`RegisterDatasetRequest::overwrite`], an OMITTED value here defaults to
    /// `true`: rebuilding an indexed dataset is the whole point of reindex.
    pub overwrite: Option<bool>,
}

impl ReindexDatasetRequest {
    /// Builds the [`RegisterDatasetRequest`] this reindex re-runs, pinning the
    /// source `path` the server resolved from the catalog and defaulting an
    /// omitted `overwrite` to `true` (reindex intends to rebuild).
    #[must_use]
    pub fn into_register_request(self, path: String) -> RegisterDatasetRequest {
        RegisterDatasetRequest {
            path,
            // A reindex targets an already-registered id; there is nothing to
            // (re)name.
            name: None,
            sample_fps: self.sample_fps,
            frame_max_dim: self.frame_max_dim,
            preview_heights: self.preview_heights,
            preview_crf: self.preview_crf,
            cameras: self.cameras,
            episodes: self.episodes,
            max_episodes: self.max_episodes,
            sample: self.sample,
            max_episodes_per_task: self.max_episodes_per_task,
            embed_concurrency: self.embed_concurrency,
            media_concurrency: self.media_concurrency,
            overwrite: Some(self.overwrite.unwrap_or(true)),
        }
    }
}

/// Request body of `POST /api/backfills`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateBackfillRequest {
    /// Dataset id from the catalog.
    pub dataset: String,
    /// Artifact to materialize in the dataset's active index build.
    pub operation: BackfillRequest,
    /// Optional operator-chosen label that changes the durable job's identity
    /// and nothing else. Backfill job ids are deterministic over the resolved
    /// spec and a SUCCEEDED id is never re-executed, so re-running an
    /// operation whose identical spec already succeeded on the same build
    /// (e.g. previews after a transcode-pipeline fix) needs a fresh label to
    /// obtain a fresh id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_label: Option<String>,
}

/// Artifact selected for a backfill run.
///
/// The tagged variants keep artifact-specific settings attached only to the
/// artifact that understands them. Omitted preview settings use the same
/// server defaults as indexing (`[480, 720, 1080]`, CRF 20).
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "artifact", rename_all = "snake_case", deny_unknown_fields)]
pub enum BackfillRequest {
    /// Encode missing downscaled preview renditions.
    Previews {
        /// Preview heights; omitted uses the server default.
        preview_heights: Option<Vec<u32>>,
        /// h264 CRF; omitted uses the server default.
        preview_crf: Option<u32>,
        /// Scope the backfill to ONE episode; omitted (with `episode_range`
        /// also omitted) covers the whole dataset. Mutually exclusive with
        /// `episode_range`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        episode_index: Option<u32>,
        /// Scope the backfill to an INCLUSIVE episode-index range — the
        /// fan-out grain for large datasets (a bounded number of range jobs,
        /// each folding its episodes' metadata records into batched Lance
        /// commits, instead of one commit-storming job per episode). Indices
        /// absent from the index are skipped. Mutually exclusive with
        /// `episode_index`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        episode_range: Option<EpisodeIndexRange>,
    },
    /// Generate per-episode Rerun recording sidecars.
    Rrd,
    /// Recompute the episode-ordering (clustering) sidecar over the active
    /// build — repair/refresh after a cluster-service fix or tuning change.
    EpisodeOrdering,
}

/// An inclusive range of episode indices.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EpisodeIndexRange {
    /// First episode index of the range (inclusive).
    pub start_episode_index: u32,
    /// Last episode index of the range (inclusive); must not be below the
    /// start.
    pub end_episode_index: u32,
}

/// Request body of `POST /api/exports`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateExportRequest {
    /// Dataset id from the catalog.
    pub dataset: String,
    /// Episodes to export, re-indexed `0..n` in this order.
    pub episode_indices: Vec<u32>,
    /// Destination directory; must not exist or must be empty.
    pub dest_path: String,
    /// Output video height in pixels; must be even (default 480).
    pub height: Option<u32>,
}

/// Request body of `POST /api/annotations`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateAnnotationRequest {
    /// Dataset id from the catalog.
    pub dataset: String,
    /// Episode the annotation is attached to.
    pub episode_index: u32,
    /// Namespaced key of the shape `namespace/key` (`[a-z0-9_.-]+` parts).
    pub key: String,
    /// Scalar payload: JSON string, number, or bool (arrays, objects, and
    /// null are rejected with 400).
    #[cfg_attr(feature = "schema", schema(value_type = Object))]
    pub value: serde_json::Value,
    /// Optional free-form human note.
    pub note: Option<String>,
}

/// Mutually-exclusive human curation state for one episode. Absence means the
/// episode is unflagged.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EpisodeCurationFlagDto {
    Good,
    Bad,
    NeedsReview,
    FlaggedOutlier,
}

/// Request body of `PUT /api/episodes/{dataset_id}/{episode_index}/flag`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SetEpisodeCurationFlagRequest {
    pub flag: EpisodeCurationFlagDto,
}

/// Request body of `PUT /api/datasets/{id}/tags`. The full normalized set
/// replaces the prior tags atomically at the catalog boundary.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpdateDatasetTagsRequest {
    pub tags: Vec<String>,
}

/// Request body of `POST /api/analytics/coverage`.
#[cfg_attr(feature = "schema", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoverageRequest {
    /// Dataset id from the catalog.
    pub dataset: String,
    /// 1 to 64 natural-language probe texts.
    pub probes: Vec<String>,
    /// Coverage threshold RELATIVE to the best episode score per probe, in
    /// `(0, 1]` (default 0.6).
    pub relative_threshold: Option<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn organization_ids_are_bounded_and_url_safe() {
        assert_eq!(
            OrganizationId::parse(" org_01JACME-tenant ")
                .expect("valid organization id")
                .as_str(),
            "org_01JACME-tenant"
        );
        for invalid_organization_id in ["", "org/acme", "org acme", "org.acme", "org_💥"] {
            assert!(
                OrganizationId::parse(invalid_organization_id).is_err(),
                "{invalid_organization_id:?}"
            );
        }
        assert!(OrganizationId::parse("a".repeat(MAX_ORGANIZATION_ID_LENGTH + 1)).is_err());
    }

    #[test]
    fn refined_identifier_deserialization_uses_their_smart_constructors() {
        assert_eq!(
            serde_json::from_value::<DatasetId>(serde_json::json!(" folding "))
                .expect("valid dataset id deserializes")
                .as_str(),
            "folding"
        );
        assert_eq!(
            serde_json::from_value::<OrganizationId>(serde_json::json!(" org_robotics "))
                .expect("valid organization id deserializes")
                .as_str(),
            "org_robotics"
        );

        for invalid_dataset_id in ["", "folding/private", "folding private"] {
            assert!(
                serde_json::from_value::<DatasetId>(serde_json::json!(invalid_dataset_id)).is_err(),
                "{invalid_dataset_id:?}"
            );
        }
        for invalid_organization_id in ["", "org/private", "org.private"] {
            assert!(
                serde_json::from_value::<OrganizationId>(serde_json::json!(
                    invalid_organization_id
                ))
                .is_err(),
                "{invalid_organization_id:?}"
            );
        }
        assert!(
            serde_json::from_value::<DataScope>(serde_json::json!({
                "kind": "organization",
                "organization_id": "../../public"
            }))
            .is_err()
        );
    }

    #[test]
    fn data_scope_keys_and_dataset_keys_preserve_public_compatibility() {
        assert_eq!(DataScope::Public.scope_key(), "public");
        assert_eq!(DataScope::Public.dataset_key("folding"), "folding");
        assert_eq!(
            DataScope::Public.index_storage_prefix("folding"),
            "indexes/folding"
        );

        let organization_scope = DataScope::Organization {
            organization_id: OrganizationId::parse("org_01JACME").expect("valid organization id"),
        };
        assert_eq!(organization_scope.scope_key(), "organization/org_01JACME");
        assert_eq!(
            organization_scope.dataset_key("folding"),
            "organization/org_01JACME/folding"
        );
        assert_eq!(
            organization_scope.index_storage_prefix("folding"),
            "organizations/org_01JACME/indexes/folding"
        );
        assert_eq!(
            DataScope::parse_scope_key(&organization_scope.scope_key())
                .expect("scope key round-trips"),
            organization_scope
        );

        for scoped_dataset_id in [
            ScopedDatasetId::parse(DataScope::Public, "folding").expect("valid public dataset id"),
            ScopedDatasetId::parse(organization_scope, "folding")
                .expect("valid organization dataset id"),
        ] {
            assert_eq!(
                ScopedDatasetId::parse_durable_key(&scoped_dataset_id.durable_key())
                    .expect("durable dataset key round-trips"),
                scoped_dataset_id
            );
        }
    }

    #[test]
    fn data_scope_rejects_unknown_durable_and_wire_values() {
        assert!(matches!(
            DataScope::parse_scope_key("workspace/acme"),
            Err(DataScopeKeyParseError::UnknownScope(_))
        ));
        assert!(
            serde_json::from_value::<DataScope>(serde_json::json!({"kind": "workspace"})).is_err()
        );
    }

    #[test]
    fn prepared_lerobot_request_serializes_the_generic_selection_spec() {
        let request = CreateConversionJobRequest {
            dataset: "robot-dataset-full".to_owned(),
            acquisition_id: "behavior-source".to_owned(),
            acquisition_source: "gs://source/robot-dataset".to_owned(),
            dataset_destination: "gs://datasets/robot-dataset".to_owned(),
            max_skipped_episodes: None,
            converter: DatasetConverterRequest::PreparedLerobotSubset {
                repository: "example-org/robot-dataset".to_owned(),
                revision: "example-revision".to_owned(),
                tasks: None,
                max_episodes_per_task: None,
                cameras: Some(PreparedCamerasRequest::AllRgb),
                primary_camera: None,
                max_materialization_files: Some(16),
                max_publish_files: Some(8),
            },
        };

        let document = serde_json::to_value(request).expect("request serializes");
        assert_eq!(
            document["converter"]["converter"],
            "prepared_lerobot_subset"
        );
        assert_eq!(
            document["converter"]["repository"],
            "example-org/robot-dataset"
        );
        assert_eq!(document["converter"]["cameras"], "all-rgb");
    }

    #[test]
    fn prepared_cameras_all_views_round_trips_kebab_case() {
        assert_eq!(
            serde_json::to_value(PreparedCamerasRequest::AllViews).expect("serializes"),
            serde_json::json!("all-views")
        );
        assert_eq!(
            serde_json::from_value::<PreparedCamerasRequest>(serde_json::json!("all-views"))
                .expect("deserializes"),
            PreparedCamerasRequest::AllViews
        );
    }

    #[test]
    fn backfill_request_keeps_preview_settings_inside_the_tagged_operation() {
        let request = CreateBackfillRequest {
            dataset: "warehouse-picks".to_owned(),
            operation: BackfillRequest::Previews {
                preview_heights: Some(vec![240, 480]),
                preview_crf: Some(18),
                episode_index: None,
                episode_range: None,
            },
            run_label: None,
        };

        // An omitted episode scope (and run label) leaves the wire shape
        // unchanged: the fields are skipped, not serialized as null.
        assert_eq!(
            serde_json::to_value(request).expect("request serializes"),
            serde_json::json!({
                "dataset": "warehouse-picks",
                "operation": {
                    "artifact": "previews",
                    "preview_heights": [240, 480],
                    "preview_crf": 18
                }
            })
        );
    }

    #[test]
    fn episode_scoped_preview_backfill_carries_the_episode_index_on_the_wire() {
        let request = CreateBackfillRequest {
            dataset: "warehouse-picks".to_owned(),
            operation: BackfillRequest::Previews {
                preview_heights: None,
                preview_crf: None,
                episode_index: Some(7),
                episode_range: None,
            },
            run_label: None,
        };

        let document = serde_json::to_value(request).expect("request serializes");
        assert_eq!(document["operation"]["artifact"], "previews");
        assert_eq!(document["operation"]["episode_index"], 7);

        // A request that predates the episode scope still deserializes: the
        // absent field means the whole dataset.
        let parsed: BackfillRequest = serde_json::from_value(serde_json::json!({
            "artifact": "previews",
            "preview_heights": null,
            "preview_crf": null
        }))
        .expect("a request without the episode scope deserializes");
        assert_eq!(
            parsed,
            BackfillRequest::Previews {
                preview_heights: None,
                preview_crf: None,
                episode_index: None,
                episode_range: None,
            }
        );
    }

    #[test]
    fn reindex_request_defaults_overwrite_to_true_and_pins_the_resolved_path() {
        // An omitted overwrite becomes an explicit rebuild on the register
        // request the server re-runs.
        let register =
            ReindexDatasetRequest::default().into_register_request("/data/ds".to_owned());
        assert_eq!(register.path, "/data/ds");
        assert_eq!(
            register.overwrite,
            Some(true),
            "an omitted reindex overwrite must default to a rebuild"
        );

        // An explicit overwrite=false is preserved (a no-op guard the caller
        // asked for), and the indexing knobs pass through unchanged.
        let register = ReindexDatasetRequest {
            max_episodes: Some(50),
            overwrite: Some(false),
            ..ReindexDatasetRequest::default()
        }
        .into_register_request("/data/ds".to_owned());
        assert_eq!(register.overwrite, Some(false));
        assert_eq!(register.max_episodes, Some(50));
    }

    #[test]
    fn reindex_request_parses_from_an_empty_object() {
        // Clients (and the CLI) may send `{}` to reindex with default knobs.
        let request: ReindexDatasetRequest =
            serde_json::from_str("{}").expect("empty reindex body parses");
        assert!(request.overwrite.is_none());
        assert!(request.max_episodes.is_none());
    }

    #[test]
    fn backfill_request_rejects_unknown_artifacts_and_top_level_fields() {
        for invalid_request in [
            serde_json::json!({
                "dataset": "warehouse-picks",
                "operation": { "artifact": "thumbnails" }
            }),
            serde_json::json!({
                "dataset": "warehouse-picks",
                "operation": { "artifact": "rrd" },
                "priority": "urgent"
            }),
        ] {
            assert!(
                serde_json::from_value::<CreateBackfillRequest>(invalid_request).is_err(),
                "unknown operations or request fields must be rejected"
            );
        }
    }

    #[test]
    fn app_mutation_requests_reject_unknown_fields() {
        let invalid_requests = [
            serde_json::from_value::<AttachDatasetRequest>(serde_json::json!({
                "path": "/datasets/example",
                "overwrite": true
            }))
            .is_err(),
            serde_json::from_value::<CreateExportRequest>(serde_json::json!({
                "dataset": "example",
                "episode_indices": [1],
                "dest_path": "/exports/example",
                "heigth": 480
            }))
            .is_err(),
            serde_json::from_value::<UpdateDatasetTagsRequest>(serde_json::json!({
                "tags": ["reviewed"],
                "replace": true
            }))
            .is_err(),
            serde_json::from_value::<CoverageRequest>(serde_json::json!({
                "dataset": "example",
                "probes": ["pick the cube"],
                "threshold": 0.6
            }))
            .is_err(),
        ];

        assert!(
            invalid_requests.into_iter().all(std::convert::identity),
            "app mutation request typos must be rejected instead of silently defaulting"
        );
    }

    #[test]
    fn selection_manifest_round_trips_and_normalizes_duplicate_order() {
        let outcome = parse_episode_selection_manifest(
            r#"{
                "schema": "pareto.episode-selection/v1",
                "dataset_id": "customer-dataset",
                "episode_indices": [3, 7, 3, 2, 7]
            }"#,
        )
        .expect("known manifest parses");
        let EpisodeSelectionManifestParseOutcome::Parsed(manifest) = outcome else {
            panic!("known schema must parse");
        };
        assert_eq!(manifest.dataset_id.as_str(), "customer-dataset");
        assert_eq!(manifest.episode_selection.as_slice(), [3, 7, 2]);

        let serialized = serde_json::to_value(EpisodeSelectionManifestDto::from(manifest))
            .expect("manifest serializes");
        assert_eq!(serialized["schema"], EPISODE_SELECTION_MANIFEST_SCHEMA_V1);
        assert_eq!(serialized["episode_indices"], serde_json::json!([3, 7, 2]));
    }

    #[test]
    fn selection_manifest_preserves_unknown_schema_strings() {
        let outcome = parse_episode_selection_manifest(
            r#"{
                "schema": "pareto.episode-selection/v9",
                "dataset_id": "customer-dataset",
                "episode_indices": [3]
            }"#,
        )
        .expect("unknown schema is an explicit success-side outcome");
        assert_eq!(
            outcome,
            EpisodeSelectionManifestParseOutcome::UnsupportedSchema {
                schema: "pareto.episode-selection/v9".to_owned()
            }
        );
    }

    #[test]
    fn selection_manifest_rejects_empty_and_oversized_selections() {
        let empty_error = parse_episode_selection_manifest(
            r#"{
                "schema": "pareto.episode-selection/v1",
                "dataset_id": "customer-dataset",
                "episode_indices": []
            }"#,
        )
        .expect_err("empty selections are invalid");
        assert!(empty_error.to_string().contains("must not be empty"));

        let oversized_selection = NonEmptyEpisodeSelection::new(
            0..=u32::try_from(MAX_EPISODE_SELECTION_INDICES).unwrap(),
        )
        .expect_err("the shared cap is enforced");
        assert_eq!(
            oversized_selection,
            EpisodeSelectionValidationError::TooLarge
        );
    }

    #[test]
    fn selection_manifest_distinguishes_malformed_json_from_invalid_known_payloads() {
        assert!(matches!(
            parse_episode_selection_manifest("{"),
            Err(EpisodeSelectionManifestParseError::MalformedJson(_))
        ));
        assert!(matches!(
            parse_episode_selection_manifest(
                r#"{
                    "schema": "pareto.episode-selection/v1",
                    "dataset_id": "customer-dataset",
                    "episode_indices": [3],
                    "unexpected": true
                }"#
            ),
            Err(EpisodeSelectionManifestParseError::InvalidKnownPayload(_))
        ));
    }
}

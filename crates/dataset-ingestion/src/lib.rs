//! Dataset-specific planning at the boundary between published datasets and
//! Pareto's canonical `LeRobot` v3 representation.
//!
//! Prepared `LeRobot` sources do not need GPU pixel conversion. They need
//! deterministic episode selection, explicit camera semantics, immutable
//! source provenance, and an exact inventory of packed data/video objects.
//! This crate owns those pure planning concerns and deliberately does not know
//! about jobs, Temporal, Batch, or worker classes.

mod error;
mod materialize;
mod packed_subset;
mod prepared;

pub use error::DatasetIngestionError;
pub use materialize::{
    EPISODE_ANNOTATIONS_RELATIVE_PATH, MaterializationReport, PROVENANCE_RELATIVE_PATH,
    finalize_packed_subset_meta, materialize_packed_subset, materialize_packed_subset_range,
};
pub use packed_subset::{
    CameraSelection, CanonicalEpisodeAnnotation, DatasetAdapter, EpisodeSelection,
    PACKED_SUBSET_PLAN_SCHEMA_VERSION, PackedSubsetPlan, PlannedEpisode, SourceDatasetRevision,
    SourceEpisodeInventory, SourceVideoSegment, build_packed_subset_plan, inventory_dataset,
};
pub use prepared::{
    PreparedCameraSelection, PreparedEpisodeSelection, PreparedSubsetSpec, plan_prepared_subset,
};

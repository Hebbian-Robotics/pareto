//! Durable acquisition of immutable source files before dataset conversion.
//!
//! Acquisition is deliberately separate from format conversion. A supported
//! transfer client materializes exact source files into local scratch space;
//! [`pareto_storage::Storage`] then publishes them under revision-pinned keys.
//! A durable state object checkpoints every completed batch, while the final
//! manifest is written last and is therefore the completion marker consumed by
//! downstream import jobs.

mod domain;
mod error;
mod hugging_face;
mod materialize;
mod staged;

pub use domain::{
    ACQUISITION_MANIFEST_VERSION, AcquiredObject, AcquisitionManifest, AcquisitionProgress,
    HuggingFaceAcquisitionRequest, HuggingFaceRepoType, MaterializationProgress,
    MaterializationSummary, ValidatedHuggingFaceAcquisitionRequest,
};
pub use error::AcquisitionError;
pub use hugging_face::{
    DEFAULT_HUGGING_FACE_COMMAND, DEFAULT_TRANSFER_STALL_TIMEOUT, HuggingFaceAcquisitionSettings,
    acquire_hugging_face, acquisition_manifest_key,
};
pub use materialize::{
    materialize_acquisition, materialize_acquisition_selection, read_acquisition_manifest,
};
pub use staged::{
    ACQUISITION_PLAN_VERSION, AcquisitionChunkRange, AcquisitionPlan, DEFAULT_TARGET_CHUNK_FILES,
    acquisition_plan_key, chunk_acquisition_id, finalize_staged_acquisition,
    freeze_acquisition_plan, partition_files_into_chunks, read_frozen_acquisition_plan,
    requested_files_key, validate_pinned_revision,
};

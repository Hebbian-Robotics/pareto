/// Acquisition planning, transfer, or publication failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AcquisitionError {
    #[error("invalid acquisition request: {detail}")]
    InvalidRequest { detail: String },

    #[error("acquisition {acquisition_id:?} conflicts with its durable state: {detail}")]
    StateConflict {
        acquisition_id: String,
        detail: String,
    },

    #[error("cannot launch Hugging Face transfer command {program:?}: {source}")]
    TransferLaunch {
        program: String,
        #[source]
        source: std::io::Error,
    },

    #[error("Hugging Face transfer exited with {status}: {stderr}")]
    TransferFailed { status: String, stderr: String },

    #[error(
        "Hugging Face transfer wrote no bytes for {stalled_seconds}s and was killed; \
         the batch resumes on redelivery"
    )]
    TransferStalled { stalled_seconds: u64 },

    #[error("invalid Hugging Face download metadata for {source_path:?}: {detail}")]
    InvalidDownloadMetadata { source_path: String, detail: String },

    #[error("acquisition {acquisition_id:?} has no completed manifest")]
    ManifestNotFound { acquisition_id: String },

    #[error("acquired object {storage_key:?} is missing while materializing {source_path:?}")]
    AcquiredObjectMissing {
        source_path: String,
        storage_key: String,
    },

    #[error("materialized file {path:?} has {actual_size} bytes; expected {expected_size} bytes")]
    UnexpectedMaterializedFileSize {
        path: String,
        expected_size: u64,
        actual_size: u64,
    },

    #[error("filesystem error {context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },

    #[error(transparent)]
    Storage(#[from] pareto_storage::StorageError),
}

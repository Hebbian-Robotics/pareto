use std::path::PathBuf;

/// Failures while reading source annotations or constructing a deterministic
/// canonical subset plan.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DatasetIngestionError {
    #[error("LeRobot dataset error: {0}")]
    Lerobot(#[from] pareto_lerobot::LerobotError),

    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("parquet error at {path}: {source}")]
    Parquet {
        path: PathBuf,
        #[source]
        source: parquet::errors::ParquetError,
    },

    #[error("arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),

    #[error("JSON error while {context}: {source}")]
    Json {
        context: String,
        #[source]
        source: serde_json::Error,
    },

    #[error("invalid dataset ingestion plan: {detail}")]
    InvalidPlan { detail: String },
}

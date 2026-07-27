use std::fmt;
use std::path::PathBuf;

/// Why the export destination guard rejected a destination directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExportDestinationProblem {
    /// The destination resolves to the source dataset root itself.
    SameAsSource,
    /// The destination lies inside the source dataset.
    InsideSource,
    /// The source dataset lies inside the destination.
    ContainsSource,
    /// The destination exists but is not a directory.
    NotADirectory,
    /// The destination directory already contains entries.
    NotEmpty,
    /// Another export currently holds the destination's claim marker.
    AlreadyClaimed,
}

impl fmt::Display for ExportDestinationProblem {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let description = match self {
            Self::SameAsSource => "destination is the source dataset itself",
            Self::InsideSource => "destination is inside the source dataset",
            Self::ContainsSource => "destination contains the source dataset",
            Self::NotADirectory => "destination exists and is not a directory",
            Self::NotEmpty => "destination directory is not empty",
            Self::AlreadyClaimed => "another export is already writing to this destination",
        };
        formatter.write_str(description)
    }
}

/// Errors returned by the `LeRobot` v3 dataset reader and export writer.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LerobotError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON error in {context}: {source}")]
    Json {
        context: String,
        #[source]
        source: serde_json::Error,
    },

    #[error("parquet error at {path}: {source}")]
    Parquet {
        path: PathBuf,
        #[source]
        source: parquet::errors::ParquetError,
    },

    #[error("arrow error: {source}")]
    Arrow {
        #[from]
        source: arrow_schema::ArrowError,
    },

    #[error("missing required column {name:?}")]
    MissingColumn { name: String },

    #[error("unsupported LeRobot codebase version {found:?} (this reader supports v3.x)")]
    UnsupportedVersion { found: String },

    #[error("inconsistent metadata: {detail}")]
    InconsistentMetadata { detail: String },

    #[error("object-store dataset source error while {context}: {detail}")]
    Source { context: String, detail: String },

    #[error("episode {index} not found")]
    EpisodeNotFound { index: u32 },

    #[error(
        "object {relative_key:?} of an object-store dataset is not materialized locally; \
         await the async ensure/prefetch methods before synchronous reads"
    )]
    NotMaterialized { relative_key: String },

    #[error("refusing export destination {dest}: {problem}")]
    ExportDestination {
        dest: PathBuf,
        problem: ExportDestinationProblem,
    },

    #[error("video segment writer failed for camera {camera:?}: {source}")]
    VideoWrite {
        camera: String,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
}

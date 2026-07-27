//! Episode-level semantic search over one or many pareto indexes.
//!
//! [`search_across`] is the core: it embeds a text query once and runs a
//! vector search against each target index's `frames` table, converts
//! distances to cosine similarities, groups frame hits by episode, tags each
//! episode with its dataset, and ranks episodes from every dataset together.
//! [`search`] is the single-dataset wrapper over it. Both return ranked
//! [`EpisodeHit`]s enriched with dataset metadata and asset paths.
//!
//! The episode is the unit of retrieval: frames are evidence. The episode
//! score blends the best frame with the mean of the top three frames
//! (`0.7 * max + 0.3 * mean(top 3)`) so a single noisy frame cannot dominate
//! and short appearances are not diluted away.
//!
//! [`search_datasets`] ranks whole DATASETS by the same query: it reuses the
//! per-index episode search and blends each dataset's best episode scores with
//! the SAME presence formula one level up, so a user with many datasets can
//! find the relevant ones before drilling into episodes. It is
//! presence-oriented (best episodes), not centroid averaging, which would blur
//! a diverse dataset.
//!
//! An index is married to its embedding model: providers whose
//! `model_id`/dimension differ from the manifest are refused with
//! [`SearchError::ModelMismatch`] / [`SearchError::DimensionMismatch`].

mod error;
mod execute;
mod params;
mod results;

pub use error::SearchError;
pub use execute::{SearchTarget, search, search_across, search_datasets};
pub use params::{DatasetSearchOptions, EpisodeSearchOptions, SearchParams};
pub use results::{DatasetHit, DatasetSearchResults, EpisodeHit, FrameHit, SearchResults};

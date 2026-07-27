//! Server-side HTTP adapters: wire projections and domain conversions
//! ([`dto`]), Axum error mapping ([`error`]), and the SSE event bus
//! ([`events`]). Shared client/server wire types are owned by
//! `pareto-api-types` and re-exported from [`dto`] for compatibility.

pub mod dto;
pub mod error;
pub mod events;

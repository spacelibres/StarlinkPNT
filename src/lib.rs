//! StarlinkPNT — Rust implementation.
//!
//! Features:
//! - `native` (default): CLI binary + network TLE fetch.
//! - `wasm`: `wasm-bindgen` exports for the browser (compute-only).

pub mod carrier_phase;
pub mod clock;
pub mod core;
pub mod gnss;
pub mod kalman;
pub mod kalman_full;
pub mod monte_carlo;
pub mod orbit;
pub mod pipeline;
pub mod signal;
pub mod tdoa;

#[cfg(feature = "native")]
pub mod cli;

#[cfg(feature = "wasm")]
pub mod wasm_api;

pub use anyhow::Result;

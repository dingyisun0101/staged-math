//! Local rules read one immutable generation and publish a complete successor.
//! Use [crate::site_model!] for a named, batched, nearest-neighbor rule.
//! The executor supplies precision and placement at preparation.
mod batch;
mod maps;
#[cfg(feature = "cuda")]
mod resident;
mod rule;
#[cfg(feature = "cuda")]
mod trace;

pub use batch::{Batch, Boundary, Initial, Running, Snapshot, program};
pub use maps::{periodic, pointwise};
pub use rule::{Coefficient, Component, Neighborhood, Rule, Variable};

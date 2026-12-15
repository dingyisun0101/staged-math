//! Prepared read-only measurements compose with ordinary live-object observation.
mod definition;
mod target;
pub use definition::{ObservationDefinition, PreparedObservation};
pub(crate) use target::ObservationRequest;
pub use target::ObservationTarget;

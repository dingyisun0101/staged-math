//! Native numerical methods and opt-in deferred mathematical declarations.
//! The native methods are usable without an execution backend.

mod numerical;
pub use numerical::{RungeKutta4, sum_tree};

#[cfg(feature = "deferred")]
mod scalar;
#[cfg(feature = "deferred")]
pub use scalar::{Domain, Real, Scalar};
/// Exact compute types shared by all deferred consumers.
#[cfg(feature = "deferred")]
pub use staged_compute as compute;
#[cfg(feature = "deferred")]
pub use staged_compute::{Error, Result};

#[cfg(feature = "tensor")]
mod operations;
#[cfg(feature = "tensor")]
mod tensor;
#[cfg(feature = "tensor")]
pub use operations::{
    NewObject, PairExpression, PairState, PairUpdate, Pending, Reduction, ResultIn, ThisObject,
};
#[cfg(feature = "tensor")]
pub use tensor::{Axis, Tensor, Vector};

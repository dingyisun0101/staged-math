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

/// CUDA C++ implementation of binary64 RK4 and fixed-order sums. A trusted
/// operation owner supplies the device functions for force and site energy.
#[cfg(feature = "cuda")]
pub const RK4_CUDA: &str = include_str!("rk4.cu");

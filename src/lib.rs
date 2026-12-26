//! Native numerical methods and opt-in deferred mathematical declarations.
//! The native methods are usable without an execution backend.

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(all(feature = "deferred", feature = "fourier"))]
pub mod spectral;
#[cfg(feature = "deferred")]
pub mod stencil;

#[cfg(feature = "discrete")]
pub mod discrete;
#[cfg(feature = "fourier")]
pub mod fourier;
mod iterative;
#[cfg(feature = "linear-algebra")]
pub mod linear;
pub use iterative::{CgReport, SolveError, conjugate_gradient};

mod baoab;
mod blossom;
mod conversion;
mod distance;
mod domain;
mod geometry;
pub mod law;
mod matching;
mod neighbors;
mod numerical;
pub mod random;
pub use baoab::{Baoab, BaoabError, BaoabStep};
pub use conversion::{ExactFrom, IntoDomain};
pub use distance::DISTANCE_VERSION;
pub use domain::{
    Complex, ComplexValue, Domain, Encoding, F32, F64, I32, I64, Integer, Number, Real,
    Representation, U32, U64,
};
pub use geometry::{CartesianSpace, Coordinate, CoordinateSpace, GeometryError};
pub use matching::{DegreeLimits, MatchingError, MatchingRule, PairMatcher};
pub use neighbors::{
    Neighbor, NeighborError, Neighborhood, Pair, PairBuffer, PairMode, PairWorkspace,
};
pub use numerical::{RungeKutta4, sum_tree};

#[cfg(feature = "deferred")]
mod binding;
#[cfg(feature = "deferred")]
mod parameters;
#[cfg(feature = "deferred")]
pub use binding::{
    CombinationDeclaration, ExperimentPrecision, PreparedReal, RealBinding, RealCombinations,
    RealDeclaration, RealPlan, RealProgram, RealWidths,
};
#[cfg(feature = "deferred")]
pub use parameters::{ParameterError, ParameterReal, parameter};
#[cfg(feature = "deferred")]
mod slots;
#[cfg(feature = "deferred")]
pub use slots::{Slots, integers};
#[cfg(feature = "deferred")]
mod scalar;
#[cfg(feature = "deferred")]
pub use scalar::Scalar;
#[cfg(feature = "deferred")]
mod destination;
#[cfg(feature = "deferred")]
pub use destination::{NewObject, ResultIn, ThisObject};
#[cfg(feature = "deferred")]
mod expression;
#[cfg(feature = "deferred")]
pub use expression::{Chain, IntegerLiteral, RealLiteral, ScalarOperand, ScalarState};
/// Exact compute types shared by all deferred consumers.
#[cfg(feature = "deferred")]
pub use staged_compute as compute;
#[cfg(feature = "deferred")]
pub use staged_compute::{Error, Result, SweepCase, SweepResolution};

#[cfg(feature = "tensor")]
mod operations;
#[cfg(feature = "tensor")]
mod pointwise;
#[cfg(feature = "tensor")]
mod tensor;
#[cfg(feature = "tensor")]
pub use operations::{PairExpression, PairState, PairUpdate, Pending, Reduction};
#[cfg(feature = "tensor")]
pub use pointwise::{MatrixOperand, TensorOperand};
#[cfg(feature = "tensor")]
pub use tensor::{Axis, Matrix, MatrixView, Tensor, TensorState, Vector, VectorView};

/// CUDA C++ nearest-image geometry for finite coordinates. The function
/// `staged_geometry_v1::displacement<D>(from, to, periods, out)` takes
/// a null period pointer for open space. A false return indicates overflow.
/// Combine with [DISTANCE_CUDA] for inclusive geometric searches.
#[cfg(feature = "cuda")]
pub const GEOMETRY_CUDA: &str = include_str!("geometry.cu");

/// CUDA C++ implementation of [DISTANCE_VERSION]. Call
/// `staged_distance_v1::length<D>(delta)` on finite displacement components.
/// A positive infinity indicates a length outside the finite range.
#[cfg(feature = "cuda")]
pub const DISTANCE_CUDA: &str = include_str!("distance.cu");

/// One level of [sum_tree] on CUDA. Call `reduce(value, out)` from all
/// 256 lanes of a block, supplying zero for absent terms. Block i writes
/// partial sum i. Use consecutive groups at each subsequent level.
#[cfg(feature = "cuda")]
pub const REDUCE_CUDA: &str = include_str!("reduce.cu");

/// CUDA C++ implementation of binary64 RK4 and fixed-order sums. A trusted
/// operation owner supplies the device functions for force and site energy.
#[cfg(feature = "cuda")]
pub const RK4_CUDA: &str = concat!(
    include_str!("rk4.cu"),
    "\n",
    include_str!("reduce.cu"),
    "\n",
    include_str!("sums.cu")
);

/// Binary64 BAOAB and the same fixed-order sums as RK4. Supply force,
/// bath, term and a registered f64 standard normal in sampler slot zero.
/// Launch both passes on one stream, in order, once per logical step.
#[cfg(feature = "cuda")]
pub const BAOAB_CUDA: &str = concat!(
    include_str!("baoab.cu"),
    "\n",
    include_str!("reduce.cu"),
    "\n",
    include_str!("sums.cu")
);

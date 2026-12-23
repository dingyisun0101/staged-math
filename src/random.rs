//! Explicit seeds and schedule-independent simulation draws. The experiment
//! selects streams once. Numerical kernels receive only copyable coordinates.
//!
//! ```
//! use staged_math::random::{ExperimentRng, NormalTransform, Purpose, Stream};
//! let noise = Purpose::named("chain.force.v1").standard_normal_f64(NormalTransform::Host);
//! let experiment = ExperimentRng::splitmix64_v1(17, [
//!     Stream::paired("baseline", 0, "comparison"),
//!     Stream::paired("variant", 0, "comparison"),
//!     Stream::independent("reference", 0),
//! ], [noise.purpose()])?;
//! let a = experiment.bind("baseline", 0, noise)?.host()?;
//! let b = experiment.bind("variant", 0, noise)?.host()?;
//! assert_eq!(a.at(12).sample(42, 0).to_bits(), b.at(12).sample(42, 0).to_bits());
//! # Ok::<(), staged_math::random::RandomError>(())
//! ```
#[cfg(feature = "cuda")]
mod cuda;
mod error;
#[cfg(feature = "tensor")]
mod events;
#[cfg(feature = "cuda")]
pub use events::CudaEvents;
#[cfg(feature = "tensor")]
pub use events::IndexedEvents;
mod experiment;
mod indexed;
#[cfg(feature = "deferred")]
mod migration;
mod record;
mod sampling;

pub use error::RandomError;
pub use experiment::{ExperimentRng, Purpose, Stream};
pub use indexed::{IndexedRng, RandomEvent, RandomStep, domain};
pub use sampling::{BoundSample, HostSample, NormalTransform, Sample, SampleStep};

#[cfg(feature = "cuda")]
pub use cuda::CudaSample;
#[cfg(feature = "cuda")]
pub use indexed::INDEXED_CUDA;

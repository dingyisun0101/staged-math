//! Explicit seeds and schedule-independent simulation draws. The experiment
//! selects streams once. Numerical kernels receive only copyable coordinates.
//!
//! ```
//! use staged_math::random::{ExperimentRng, Purpose, Stream};
//! let experiment = ExperimentRng::splitmix64_v1(17, [
//!     Stream::paired("baseline", 0, "comparison"),
//!     Stream::paired("variant", 0, "comparison"),
//!     Stream::independent("reference", 0),
//! ], [Purpose::named("chain.force.v1")])?;
//! let force = experiment.purpose("chain.force.v1")?;
//! let draw = |case| -> Result<u64, staged_math::random::RandomError> {
//!     Ok(experiment.stream(case, 0)?.at(12, force).event(42, 0).word(0))
//! };
//! assert_eq!(draw("baseline")?, draw("variant")?);
//! # Ok::<(), staged_math::random::RandomError>(())
//! ```
mod error;
mod experiment;
mod indexed;
mod record;

pub use error::RandomError;
pub use experiment::{ExperimentRng, Purpose, Stream};
pub use indexed::{IndexedRng, RandomEvent, RandomStep, domain};

#[cfg(feature = "cuda")]
pub use indexed::INDEXED_CUDA;

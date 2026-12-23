//! Admission and typed preparation of one or more real representation groups.

mod combinations;
mod experiment;
mod policy;
mod program;
mod sweep;
mod widths;

pub use combinations::{CombinationDeclaration, RealCombinations};
pub use experiment::ExperimentPrecision;
pub use policy::RealBinding;
pub(super) use policy::check_typed_selection;
pub use program::{PreparedReal, RealDeclaration, RealPlan, RealProgram};
pub use widths::RealWidths;

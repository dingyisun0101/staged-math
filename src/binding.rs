//! Admission and typed preparation of one or more real representation groups.

mod combinations;
mod policy;
mod program;
mod widths;

pub use combinations::{CombinationDeclaration, RealCombinations};
pub use policy::RealBinding;
pub(super) use policy::check_typed_selection;
pub use program::{PreparedReal, RealDeclaration, RealPlan, RealProgram};
pub use widths::RealWidths;

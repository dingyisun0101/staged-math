//! Checked resident numerical kernels for libraries built on mathematical objects.
//!
//! Kernel authors declare reads, coupled destinations and binding relationships.
//! Math retains numerical ownership, alias validation, admission and persistence.
//! Ordinary applications continue to use the owning library's mathematical or
//! physical API.
#![doc = include_str!("../docs/RESIDENT-KERNELS.md")]
mod binding;
pub(crate) mod definition;
mod execution;
/// Fixed storage formats accepted by library kernel arguments and results.
pub use crate::object::Storage;
pub use binding::{KernelArgument, KernelBinding};
pub use definition::{KernelObject, KernelPort, KernelUpdate};
pub(crate) use execution::KernelRun;
pub use execution::{KernelInputs, KernelOutputs, KernelValues, PreparedKernel};
/// Execution primitives for admitted workspace and shared-pool native work.
pub use staged_compute::{HostAllocation, KernelContext};

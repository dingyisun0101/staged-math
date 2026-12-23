//! Read-only bound metadata; private compiler descriptors never become a public protocol.
use super::{KernelPort, definition::wrong_port};
use crate::{
    Result,
    domain::Axis,
    preparation::value::ObjectMetadata,
    scalar::{IntegerBounds, Representation},
};
use std::sync::Arc;

/// One fixed mathematical argument, available before numerical initialization.
#[derive(Clone, Debug)]
pub struct KernelArgument {
    pub(crate) metadata: ObjectMetadata,
}
impl KernelArgument {
    /// Ordered mathematical axes; an empty slice denotes a scalar.
    pub fn axes(&self) -> &[Axis] {
        &self.metadata.axes
    }
    /// Fixed native representation; this query performs no conversion.
    pub fn representation_name(&self) -> &'static str {
        self.metadata.representation
    }
    /// Checks an implementation ABI once during preparation.
    pub fn has_representation<R: Representation>(&self) -> bool {
        self.metadata.representation == std::any::type_name::<R>()
    }
    /// Fixed source/destination format, independently of execution placement.
    pub fn storage(&self) -> crate::object::Storage {
        self.metadata.storage
    }
    /// Permanent integer limits, including future updates.
    pub fn integer_bounds(&self) -> Option<&IntegerBounds> {
        self.metadata.integer_bounds.as_ref()
    }
}

/// Complete jointly bound signature of one numerical kernel.
/// Binding contains metadata only, with no observation or resident storage access.
pub struct KernelBinding {
    pub(crate) signature: Arc<()>,
    pub(crate) inputs: Vec<KernelArgument>,
    pub(crate) outputs: Vec<KernelArgument>,
}
impl KernelBinding {
    /// Reads a declared port's immutable metadata; foreign ports report an error.
    pub fn argument(&self, port: &KernelPort) -> Result<&KernelArgument> {
        if !Arc::ptr_eq(&self.signature, &port.signature) {
            return Err(wrong_port());
        }
        (if port.output {
            &self.outputs
        } else {
            &self.inputs
        })
        .get(port.index)
        .ok_or_else(wrong_port)
    }
}

//! Object identity stays closed; only declared numerical dependencies cross this port.
use crate::{
    Error, ErrorKind, Result,
    execution::{MathematicalObject, Update, UpdateKind},
    preparation::CapturedObject,
};
use std::sync::Arc;

/// Plain numerical roles that admit checked kernel reads and writes.
/// Implemented by Scalar, Tensor, Vector, Matrix and Field. Certified structures
/// such as metrics and factors deliberately require their own invariant-preserving
/// operations rather than raw kernel writes. MathematicalObject keeps identities sealed.
pub trait KernelObject: MathematicalObject {}

/// An unforgeable argument identity, independent of numerical representation.
/// Retain the returned port under a meaningful variable name; no ordinal is authored.
#[derive(Clone, Debug)]
pub struct KernelPort {
    pub(crate) signature: Arc<()>,
    pub(crate) index: usize,
    pub(crate) output: bool,
}

/// Declaration of one coupled numerical update, without filling or reading data.
/// The implementation is trusted scientific code; checked ownership cannot prove
/// its equations or that hidden external state is scientifically reproducible.
pub struct KernelUpdate {
    pub(crate) signature: Arc<()>,
    pub(crate) name: String,
    pub(crate) inputs: Vec<CapturedObject>,
    pub(crate) outputs: Vec<CapturedObject>,
    pub(crate) equalities: Vec<(CapturedObject, CapturedObject)>,
}

/// Immutable declaration retained by an ordinary UpdatePlan.
#[derive(Clone)]
pub(crate) struct KernelDefinition {
    pub(crate) signature: Arc<()>,
    pub(crate) name: String,
    pub(crate) inputs: Vec<CapturedObject>,
    pub(crate) outputs: Vec<CapturedObject>,
    pub(crate) equalities: Vec<(CapturedObject, CapturedObject)>,
    pub(crate) prepare: Arc<PrepareKernel>,
}
/// An implementation is selected once after joint representation binding.
type PrepareKernel = dyn Fn(&super::KernelBinding) -> Result<super::PreparedKernel> + Send + Sync;

impl KernelUpdate {
    /// Declares a diagnostic operation name; this executes no numerical callback.
    pub fn declare(name: impl Into<String>) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(Error::new(
                ErrorKind::Domain,
                "a numerical kernel requires a nonempty operation name",
            ));
        }
        Ok(Self {
            signature: Arc::new(()),
            name,
            inputs: Vec::new(),
            outputs: Vec::new(),
            equalities: Vec::new(),
        })
    }
    /// Declares a read dependency. Views retain their mathematical ordering.
    /// A destination can also be an input; all reads precede this kernel's writes.
    pub fn read<O: KernelObject + ?Sized>(&mut self, object: &O) -> KernelPort {
        let port = KernelPort {
            signature: self.signature.clone(),
            index: self.inputs.len(),
            output: false,
        };
        self.inputs.push(object.capture());
        port
    }
    /// Declares one result destination, retaining its existing dtype and storage.
    /// Overlapping outputs are rejected during preparation, including ordered plans.
    pub fn write_result_to<O: KernelObject + ?Sized>(&mut self, object: &mut O) -> KernelPort {
        let port = KernelPort {
            signature: self.signature.clone(),
            index: self.outputs.len(),
            output: true,
        };
        self.outputs.push(object.capture());
        port
    }
    /// Joins two arguments' first-binding requirements without casting either.
    /// Independent ports otherwise retain independent domains and native widths.
    pub fn require_same_representation(
        &mut self,
        left: &KernelPort,
        right: &KernelPort,
    ) -> Result<()> {
        self.equalities
            .push((self.object(left)?.clone(), self.object(right)?.clone()));
        Ok(())
    }
    /// Attaches metadata-only lowering and returns an ordinary retained update.
    /// Preparation may choose native specializations, but must not fill numbers,
    /// start workers or retain authoritative mutable numerical state.
    pub fn with_implementation(
        self,
        prepare: impl Fn(&super::KernelBinding) -> Result<super::PreparedKernel> + Send + Sync + 'static,
    ) -> Result<Update> {
        if self.outputs.is_empty() {
            return Err(Error::new(
                ErrorKind::Domain,
                "a numerical update requires at least one result destination",
            ));
        }
        Ok(Update {
            kind: UpdateKind::Kernel(KernelDefinition {
                signature: self.signature,
                name: self.name,
                inputs: self.inputs,
                outputs: self.outputs,
                equalities: self.equalities,
                prepare: Arc::new(prepare),
            }),
        })
    }
    fn object(&self, port: &KernelPort) -> Result<&CapturedObject> {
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

/// A port from another declaration cannot accidentally address a matching slot.
pub(super) fn wrong_port() -> Error {
    Error::new(
        ErrorKind::Domain,
        "kernel argument belongs to a different declaration or access direction",
    )
}

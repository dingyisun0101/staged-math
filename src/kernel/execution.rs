//! Native borrows and private validated results; no mutable resident alias escapes.
use super::{KernelArgument, KernelBinding, KernelPort, definition::wrong_port};
use crate::{
    Error, ErrorKind, Result,
    preparation::{runtime::ReadValues, value::ResidentValue},
    scalar::Representation,
};
use std::sync::Arc;

/// One instance-local compiled operation. Derived workspaces may be retained here;
/// clocks, RNG coordinates and other authoritative state must be declared objects.
pub(crate) type KernelRun =
    Box<dyn FnMut(&KernelInputs<'_>, &mut KernelOutputs<'_>) -> Result<()> + Send>;
/// Creates a fresh kernel and its derived caches for every launch or restoration.
type KernelFactory = dyn Fn(&KernelInputs<'_>) -> Result<KernelRun> + Send + Sync;

/// Native CPU implementation selected after all argument representations agree.
/// Mixed execution restores inputs automatically; this Rust callback does not
/// become a GPU kernel. Composed built-in operations keep their normal placement.
#[derive(Clone)]
pub struct PreparedKernel {
    pub(crate) initialize: Arc<KernelFactory>,
}
impl PreparedKernel {
    /// Retains an initialization factory; neither factory nor kernel runs now.
    /// The factory sees initialized inputs and builds independent derived caches.
    /// Allocate retained numerical payload through `KernelInputs::context`.
    pub fn new<F, K>(initialize: F) -> Self
    where
        F: Fn(&KernelInputs<'_>) -> Result<K> + Send + Sync + 'static,
        K: FnMut(&KernelInputs<'_>, &mut KernelOutputs<'_>) -> Result<()> + Send + 'static,
    {
        Self {
            initialize: Arc::new(move |inputs| Ok(Box::new(initialize(inputs)?))),
        }
    }
}

/// Read-only arguments during cache construction or one complete kernel call.
pub struct KernelInputs<'scope> {
    pub(crate) binding: &'scope KernelBinding,
    pub(crate) context: &'scope staged_compute::KernelContext<'scope>,
    pub(crate) values: &'scope [ResidentValue],
}
impl KernelInputs<'_> {
    /// Borrows current represented values. Dense CPU inputs borrow their allocation;
    /// strided/sparse inputs retain logical addressing and GPU mirrors restore automatically.
    pub fn read<R: Representation>(&self, port: &KernelPort) -> Result<KernelValues<'_, R>> {
        if port.output || !Arc::ptr_eq(&self.binding.signature, &port.signature) {
            return Err(wrong_port());
        }
        let value = self.values.get(port.index).ok_or_else(wrong_port)?;
        if value.metadata.representation != std::any::type_name::<R>() {
            return Err(Error::new(
                ErrorKind::Representation,
                "kernel input has a different fixed native representation; reads never cast",
            ));
        }
        Ok(KernelValues {
            values: value
                .storage
                .read(self.context)
                .map_err(crate::preparation::execution_error)?,
        })
    }
    /// Supplies admitted workspace allocation and the existing scoped CPU pool.
    /// Provider authors must declare payload bytes accurately and complete all work
    /// before returning. They must not recursively enter mathematical execution.
    pub fn context(&self) -> &staged_compute::KernelContext<'_> {
        self.context
    }
}

/// A scoped native read in mathematical logical order, with one ABI check per borrow.
pub struct KernelValues<'scope, R: Representation> {
    values: ReadValues<'scope, R>,
}
impl<R: Representation> KernelValues<'_, R> {
    /// Logical number of entries, including implicit sparse/compact zeros.
    pub fn len(&self) -> usize {
        self.values.len()
    }
    /// Whether the logical index set is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Reads a checked zero-based native ordinal; mathematical labels remain in the binding.
    pub fn get(&self, ordinal: usize) -> Result<R> {
        if ordinal >= self.len() {
            return Err(Error::new(
                ErrorKind::Indices,
                "kernel native ordinal is outside its logical input",
            ));
        }
        Ok(self.values.get(ordinal))
    }
    /// Iterates native values in declared logical order, without a dense expansion.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = R> + '_ {
        self.values.iter()
    }
    /// Borrows a native slice when the input is contiguous dense storage.
    /// Other layouts return None rather than silently allocating a packed copy.
    pub fn contiguous_values(&self) -> Option<&[R]> {
        self.values.contiguous()
    }
}

/// Private results of one coupled update. No destination changes while filling.
pub struct KernelOutputs<'scope> {
    pub(crate) binding: &'scope KernelBinding,
    pub(crate) context: &'scope staged_compute::KernelContext<'scope>,
    pub(crate) values: Vec<Option<ResidentValue>>,
}
impl KernelOutputs<'_> {
    /// Fills one complete private result through a statically typed native slice.
    /// The dense working result is admitted before the callback. Non-dense outputs
    /// are converted to their fixed format and checked before any coupled commit.
    /// Repeated writes, wrong ABI, nonfinite results and lifetime violations error.
    pub fn write<R: Representation>(
        &mut self,
        port: &KernelPort,
        fill: impl FnOnce(&mut [R]) -> Result<()>,
    ) -> Result<()> {
        if !port.output || !Arc::ptr_eq(&self.binding.signature, &port.signature) {
            return Err(wrong_port());
        }
        let argument = self
            .binding
            .outputs
            .get(port.index)
            .ok_or_else(wrong_port)?;
        if self.values[port.index].is_some() {
            return Err(Error::new(
                ErrorKind::Domain,
                "kernel result destination was filled more than once",
            ));
        }
        if !argument.has_representation::<R>() {
            return Err(Error::new(
                ErrorKind::Representation,
                "kernel result has a different fixed native representation; writes never cast",
            ));
        }
        let storage = crate::preparation::custom::produce(self.context, argument, fill)?;
        self.values[port.index] = Some(ResidentValue {
            metadata: argument.metadata.clone(),
            storage,
        });
        Ok(())
    }
    /// Exposes only output metadata, never a mutable authoritative destination.
    pub fn argument(&self, port: &KernelPort) -> Result<&KernelArgument> {
        if !port.output {
            return Err(wrong_port());
        }
        self.binding.argument(port)
    }
}

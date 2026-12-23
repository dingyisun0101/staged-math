//! Adapts the public library-kernel contract to private resident ownership.
use super::{
    general::{GeneralPlan, GeneralSelection},
    value::{ObjectMetadata, ResidentValue},
};
use crate::{
    Result,
    kernel::{
        KernelArgument, KernelBinding, KernelInputs, KernelOutputs, KernelRun, PreparedKernel,
        definition::KernelDefinition,
    },
};
use std::sync::Mutex;

/// One bound coupled call; it owns metadata and immutable lowering, never live caches.
pub(super) struct BoundKernel {
    pub(super) selection: GeneralSelection,
    pub(super) input_count: usize,
    pub(super) binding: KernelBinding,
    pub(super) prepared: PreparedKernel,
    pub(super) name: String,
    /// First destination identifies this effect in the ordinary binding report.
    pub(super) report_object: usize,
}
impl BoundKernel {
    /// Runs metadata-only implementation selection after the shared binder.
    pub(super) fn prepare(
        definition: &KernelDefinition,
        selection: GeneralSelection,
        inputs: Vec<ObjectMetadata>,
        outputs: Vec<ObjectMetadata>,
    ) -> Result<Self> {
        let binding = KernelBinding {
            signature: definition.signature.clone(),
            inputs: inputs
                .into_iter()
                .map(|metadata| KernelArgument { metadata })
                .collect(),
            outputs: outputs
                .into_iter()
                .map(|metadata| KernelArgument { metadata })
                .collect(),
        };
        let prepared =
            (definition.prepare)(&binding).map_err(|error| annotated(&definition.name, error))?;
        Ok(Self {
            input_count: definition.inputs.len(),
            selection,
            binding,
            prepared,
            name: definition.name.clone(),
            report_object: 0,
        })
    }
    /// Reconstructs derived caches from this run's already initialized/restored inputs.
    pub(super) fn initialize(
        &self,
        plan: &GeneralPlan,
        context: &staged_compute::KernelContext<'_>,
        live: &[ResidentValue],
    ) -> staged_compute::Result<Mutex<KernelRun>> {
        let values = self.selection.evaluate(plan, context, live)?;
        let inputs = KernelInputs {
            binding: &self.binding,
            context,
            values: &values[..self.input_count],
        };
        (self.prepared.initialize)(&inputs)
            .map(Mutex::new)
            .map_err(|error| super::general::failure(annotated(&self.name, error)))
    }
    /// Executes once and returns private results together with original destinations.
    pub(super) fn evaluate(
        &self,
        plan: &GeneralPlan,
        context: &staged_compute::KernelContext<'_>,
        live: &[ResidentValue],
        run: &Mutex<KernelRun>,
        scratch: &mut super::general::EvaluationScratch,
    ) -> staged_compute::Result<Vec<(ResidentValue, ResidentValue)>> {
        let mut values = self
            .selection
            .evaluate_reusing(plan, context, live, scratch)?;
        let destinations = values.split_off(self.input_count);
        let inputs = KernelInputs {
            binding: &self.binding,
            context,
            values: &values,
        };
        let mut outputs = KernelOutputs {
            binding: &self.binding,
            context,
            values: (0..self.binding.outputs.len()).map(|_| None).collect(),
        };
        let mut execute = run.lock().map_err(|_| {
            super::general::failure(crate::Error::new(
                crate::ErrorKind::Domain,
                "kernel execution cache lock was poisoned",
            ))
        })?;
        execute(&inputs, &mut outputs)
            .map_err(|error| super::general::failure(annotated(&self.name, error)))?;
        destinations
            .into_iter()
            .zip(outputs.values)
            .enumerate()
            .map(|(ordinal, (destination, value))| {
                value.map(|value| (destination, value)).ok_or_else(|| {
                    super::general::failure(annotated(
                        &self.name,
                        crate::Error::new(
                            crate::ErrorKind::Domain,
                            format!("result destination {} was not filled", ordinal + 1),
                        ),
                    ))
                })
            })
            .collect()
    }
}
/// Numerical diagnostics retain both operation identity and underlying problem.
fn annotated(name: &str, error: crate::Error) -> crate::Error {
    crate::Error::new(error.kind(), format!("numerical kernel {name}: {error}"))
}

/// Admits a private native result, validates it, and constructs its fixed storage.
#[cfg(feature = "cpu")]
pub(crate) fn produce<R: crate::scalar::Representation>(
    context: &staged_compute::KernelContext<'_>,
    argument: &KernelArgument,
    fill: impl FnOnce(&mut [R]) -> Result<()>,
) -> Result<super::runtime::ResidentStorage> {
    #[cfg(feature = "tensor")]
    use crate::object::Primitive;
    let metadata = &argument.metadata;
    let length = crate::domain::validate_axes(&metadata.axes)?;
    let storage = super::runtime::ResidentStorage::generated(context, &metadata.axes, |values| {
        values.resize(length, super::zeroed::value::<R>()?);
        fill(values).map_err(super::general::failure)?;
        for (entry, value) in values.iter().copied().enumerate() {
            value.validate().map_err(|error| {
                super::general::failure(super::diagnostic::at_local_entry::<R>(
                    error,
                    "library kernel result",
                    entry,
                    &metadata.axes,
                ))
            })?;
        }
        Ok(())
    })
    .map_err(super::execution_error)?;
    if let Some(bounds) = metadata.integer_bounds {
        super::general::validate_bounds(context, &storage, metadata, bounds)
            .map_err(super::execution_error)?;
    }
    #[cfg(not(feature = "tensor"))]
    {
        Ok(storage)
    }
    #[cfg(feature = "tensor")]
    {
        if metadata.storage == crate::object::Storage::Dense {
            return Ok(storage);
        }
        let mut dense = metadata.clone();
        dense.storage = crate::object::Storage::Dense;
        let source = ResidentValue {
            metadata: dense.clone(),
            storage,
        };
        let copy = super::StorageCopyPrimitive(metadata.storage).prepare(metadata, &[dense])?;
        copy(context, &[&source]).map_err(super::execution_error)
    }
}
/// Definition-only consumers retain the port without an implicit execution backend.
#[cfg(not(feature = "cpu"))]
pub(crate) fn produce<R: crate::scalar::Representation>(
    _: &staged_compute::KernelContext<'_>,
    _: &KernelArgument,
    _: impl FnOnce(&mut [R]) -> Result<()>,
) -> Result<super::runtime::ResidentStorage> {
    Err(crate::Error::new(
        crate::ErrorKind::Unsupported,
        "native numerical kernels require the CPU feature",
    ))
}

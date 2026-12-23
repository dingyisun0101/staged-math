//! Read-only kernels bind against manifested input frontiers, not old initializers.
use super::{
    CollectionBindings, ResidentObjects,
    general::{GeneralPlan, GeneralSelection},
    value::{NativeObservation, ObjectMetadata},
};
use crate::{
    Result,
    execution::{ObservationDefinition, PreparedObservation, UpdateKind},
    kernel::{
        KernelArgument, KernelBinding, KernelInputs, KernelOutputs, KernelRun, PreparedKernel,
    },
};
use staged_compute::Value;

impl staged_compute::Observation<ResidentObjects> for crate::execution::ObservationRequest<'_> {
    type Output = NativeObservation;
    fn input_buffers(
        &self,
        state: &ResidentObjects,
    ) -> staged_compute::Result<Vec<staged_compute::Buffer>> {
        match self {
            Self::Root(slot) => Ok(state.values[*slot].storage.buffers()),
            Self::Read(plan) => plan.input_buffers(state),
        }
    }
    fn observe(
        &self,
        context: &staged_compute::KernelContext<'_>,
        state: &ResidentObjects,
    ) -> staged_compute::Result<NativeObservation> {
        match self {
            Self::Root(slot) => state.values[*slot].observe(context),
            Self::Read(plan) => plan.observe(context, state),
        }
    }
}
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

/// Instance-local derived state; the retained identity prevents address reuse.
pub(super) type ObservationCaches = Mutex<HashMap<usize, ObservationCache>>;

/// Immutable measurement parameters and an optional lazily initialized provider.
/// These values are derived, admitted and rebuilt independently on restoration.
pub(super) struct ObservationCache {
    _identity: Arc<()>,
    constants: Vec<super::value::ResidentValue>,
    kernel: Option<KernelRun>,
}

/// A live frontier can be lowered but never independently initialized.
#[derive(Debug)]
pub(super) struct LiveInput;
impl crate::object::Primitive for LiveInput {
    fn name(&self) -> &'static str {
        "manifested observation input"
    }
    fn binding(&self) -> crate::object::BindingRelation {
        crate::object::BindingRelation::Independent
    }
    fn lower(
        &self,
        _: &ObjectMetadata,
        _: &[ObjectMetadata],
    ) -> Result<crate::object::PreparedPrimitive> {
        Ok(Box::new(|_, _| {
            Err(staged_compute::Error::new(
                staged_compute::Phase::Execution,
                "a read-only input must resolve to its existing live state",
            ))
        }))
    }
}

/// Immutable lowered expression or native kernel. It owns no authoritative state.
pub(crate) struct ReadPlan {
    identity: Arc<()>,
    plan: GeneralPlan,
    constants: GeneralSelection,
    selection: GeneralSelection,
    /// Prepared addresses avoid scanning unrelated retained roots during admission.
    live_inputs: Vec<usize>,
    kernel: Option<(KernelBinding, PreparedKernel)>,
}

/// Uses fixed live metadata as constraints, so observation cannot rebind source types.
pub(crate) fn prepare_observation<T>(
    observation: ObservationDefinition<T>,
    bindings: &Arc<CollectionBindings>,
) -> Result<PreparedObservation<T>> {
    let live = bindings
        .slots
        .iter()
        .map(|(key, slot)| (*key, bindings.metadata[*slot].clone()))
        .collect::<Vec<_>>();
    let live_slots = bindings
        .slots
        .iter()
        .map(|(key, slot)| (*key, *slot))
        .collect::<HashMap<_, _>>();
    let (roots, equalities, representations, kernel) = match observation.update.kind {
        UpdateKind::Assignment {
            destination,
            values,
        } => (
            vec![values.clone(), destination.clone()],
            vec![(destination, values)],
            Vec::new(),
            None,
        ),
        UpdateKind::Kernel(kernel) => {
            let roots = kernel
                .inputs
                .iter()
                .chain(&kernel.outputs)
                .cloned()
                .collect();
            (roots, Vec::new(), kernel.equalities.clone(), Some(kernel))
        }
    };
    let graph =
        super::graph::bind_with_live_inputs(&roots, &equalities, &representations, true, &live)?;
    let metadata = &graph
        .general
        .as_ref()
        .expect("observation uses the general binder")
        .1;
    let plan = GeneralPlan::compile(&graph)?;
    let mut frontiers = live_slots
        .iter()
        .map(|(key, slot)| (graph.indices[key], *slot))
        .collect::<Vec<_>>();
    let (selected_roots, kernel) = if let Some(kernel) = kernel {
        let inputs = kernel
            .inputs
            .iter()
            .map(|input| {
                let node = graph.indices[&input.identity.key];
                (node, metadata[node].clone())
            })
            .collect::<Vec<_>>();
        let binding = KernelBinding {
            signature: kernel.signature.clone(),
            inputs: inputs
                .iter()
                .map(|(_, metadata)| KernelArgument {
                    metadata: metadata.clone(),
                })
                .collect(),
            outputs: kernel
                .outputs
                .iter()
                .map(|output| KernelArgument {
                    metadata: metadata[graph.indices[&output.identity.key]].clone(),
                })
                .collect(),
        };
        let prepared = (kernel.prepare)(&binding)?;
        (
            inputs.into_iter().map(|(node, _)| node).collect(),
            Some((binding, prepared)),
        )
    } else {
        (vec![graph.indices[&roots[0].identity.key]], None)
    };
    let constant_roots = plan.static_frontiers(&selected_roots, &frontiers);
    let constants = plan.select(constant_roots.clone(), &[]);
    frontiers.extend(
        constant_roots
            .iter()
            .enumerate()
            .map(|(index, &node)| (node, bindings.metadata.len() + index)),
    );
    let selection = plan.select(selected_roots, &frontiers);
    let mut live_inputs = selection
        .live_slots()
        .filter(|&slot| slot < bindings.metadata.len())
        .collect::<Vec<_>>();
    live_inputs.sort_unstable();
    live_inputs.dedup();
    Ok(PreparedObservation {
        plan: Arc::new(ReadPlan {
            identity: Arc::new(()),
            plan,
            constants,
            selection,
            live_inputs,
            kernel,
        }),
        bindings: bindings.clone(),
        convert: observation.convert,
    })
}

impl ReadPlan {
    /// Covers only actual live dependencies and already initialized derived inputs.
    /// New constants are admitted inside the first observation's existing scope.
    fn input_buffers(
        &self,
        state: &ResidentObjects,
    ) -> staged_compute::Result<Vec<staged_compute::Buffer>> {
        let mut buffers = self
            .live_inputs
            .iter()
            .flat_map(|&slot| state.values[slot].storage.buffers())
            .collect::<Vec<_>>();
        let caches = state.observations.lock().map_err(|_| {
            super::general::failure(crate::Error::new(
                crate::ErrorKind::Execution,
                "observation provider cache was poisoned",
            ))
        })?;
        if let Some(cache) = caches.get(&(Arc::as_ptr(&self.identity) as usize)) {
            buffers.extend(
                cache
                    .constants
                    .iter()
                    .flat_map(|value| value.storage.buffers()),
            );
        }
        Ok(buffers)
    }
    /// Evaluates only at a requested observation; no result is published into state.
    pub(crate) fn observe(
        &self,
        context: &staged_compute::KernelContext<'_>,
        state: &ResidentObjects,
    ) -> staged_compute::Result<NativeObservation> {
        let mut caches = state.observations.lock().map_err(|_| {
            super::general::failure(crate::Error::new(
                crate::ErrorKind::Execution,
                "observation provider cache was poisoned",
            ))
        })?;
        let key = Arc::as_ptr(&self.identity) as usize;
        if let std::collections::hash_map::Entry::Vacant(entry) = caches.entry(key) {
            let constants = self.constants.evaluate(&self.plan, context, &[])?;
            entry.insert(ObservationCache {
                _identity: self.identity.clone(),
                constants,
                kernel: None,
            });
        }
        let cache = caches
            .get_mut(&key)
            .expect("initialized observation constants");
        let mut values = {
            let mut scratch = state.scratch.lock().map_err(|_| {
                super::general::failure(crate::Error::new(
                    crate::ErrorKind::Execution,
                    "observation evaluation scratch was poisoned",
                ))
            })?;
            self.selection.evaluate_frontiers(
                &self.plan,
                context,
                |slot| {
                    if slot < state.values.len() {
                        &state.values[slot]
                    } else {
                        &cache.constants[slot - state.values.len()]
                    }
                },
                &mut scratch,
            )?
        };
        if let Some((binding, prepared)) = &self.kernel {
            let inputs = KernelInputs {
                binding,
                context,
                values: &values,
            };
            if cache.kernel.is_none() {
                cache.kernel =
                    Some((prepared.initialize)(&inputs).map_err(super::general::failure)?);
            }
            let mut outputs = KernelOutputs {
                binding,
                context,
                values: (0..binding.outputs.len()).map(|_| None).collect(),
            };
            (cache
                .kernel
                .as_mut()
                .expect("initialized observation provider"))(&inputs, &mut outputs)
            .map_err(super::general::failure)?;
            values = outputs
                .values
                .into_iter()
                .map(|value| {
                    value.ok_or_else(|| {
                        super::general::failure(crate::Error::new(
                            crate::ErrorKind::Domain,
                            "observation result was not filled",
                        ))
                    })
                })
                .collect::<staged_compute::Result<Vec<_>>>()?;
        }
        values.remove(0).observe(context)
    }
}

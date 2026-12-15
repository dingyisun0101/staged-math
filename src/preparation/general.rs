//! Typed object DAGs separate numerical dependencies from representation equality.
use super::{
    compiled::Program,
    diagnostic::ObjectDiagnostic,
    element::Element,
    graph::BoundGraph,
    instruction::{Instruction, InstructionKind},
    runtime::{self, ResidentStorage},
    value::{ObjectMetadata, ResidentValue},
};
use crate::{Error, ErrorKind, Result, object::PreparedPrimitive, scalar::ComplexValue};

/// Prepared callbacks dispatch once per object, never once per scalar entry.
pub(super) struct GeneralPlan {
    kernels: Vec<PreparedPrimitive>,
    #[cfg(all(feature = "cuda", feature = "tensor"))]
    fusion: super::cuda::fusion::FusionPlan,
    /// Report identity is attached at graph boundaries, never invented in local kernels.
    diagnostics: Vec<ObjectDiagnostic>,
    dependencies: Vec<Vec<usize>>,
    metadata: Vec<ObjectMetadata>,
    release_after: Vec<Vec<usize>>,
    roots: Vec<usize>,
}
impl GeneralPlan {
    /// Reconstructs an immutable dependency from its own saved canonical input.
    #[cfg(any(feature = "algorithms", feature = "structures"))]
    pub(super) fn restore_snapshot(
        &self,
        context: &staged_compute::KernelContext<'_>,
        node: usize,
        source: &ResidentValue,
    ) -> staged_compute::Result<ResidentStorage> {
        self.kernels[node](context, &[source])
            .map_err(|error| self.diagnostics[node].execution_failure(error))
    }
    /// Lowers all supported nodes without invoking source decoders or numerical work.
    pub(super) fn compile(graph: &BoundGraph) -> Result<Self> {
        let (instructions, metadata) = graph.general.as_ref().ok_or_else(|| {
            Error::new(
                ErrorKind::Execution,
                "heterogeneous graph metadata is missing",
            )
        })?;
        let roots = graph.report.outputs.clone();
        let mut kernels = Vec::new();
        let mut diagnostics = Vec::new();
        let mut dependencies = Vec::new();
        let mut last_use = vec![None; instructions.len()];
        for (index, instruction) in instructions.iter().enumerate() {
            let sources: Vec<_> = instruction
                .kind
                .dependencies()
                .into_iter()
                .flatten()
                .collect();
            let inputs = sources
                .iter()
                .map(|source| metadata[*source].clone())
                .collect::<Vec<_>>();
            let operation = match &instruction.kind {
                InstructionKind::Constant(_) => "constant initialization",
                InstructionKind::Native(_) => "native input initialization",
                InstructionKind::Primitive(operation, _) => operation.name(),
                InstructionKind::Addition(..) => "addition",
                InstructionKind::Broadcast(_) => "constant broadcast",
                #[cfg(feature = "tensor")]
                InstructionKind::Sum(_) => "summation",
                #[cfg(feature = "tensor")]
                InstructionKind::View(..) => "selected view",
            };
            let diagnostic = ObjectDiagnostic::new(instruction.object, operation);
            let kernel = match &instruction.kind {
                InstructionKind::Primitive(operation, _) => {
                    operation.prepare(&metadata[index], &inputs)
                }
                _ => lower_builtin(instruction, &metadata[index], &inputs),
            }
            .map_err(|error| diagnostic.preparation_failure(error))?;
            for source in &sources {
                last_use[*source] = Some(index);
            }
            kernels.push(kernel);
            diagnostics.push(diagnostic);
            dependencies.push(sources);
        }
        let mut release_after = vec![Vec::new(); instructions.len()];
        for (source, last) in last_use.into_iter().enumerate() {
            if let Some(last) = last
                && !roots.contains(&source)
            {
                release_after[last].push(source);
            }
        }
        #[cfg(all(feature = "cuda", feature = "tensor"))]
        let fusion = super::cuda::fusion::FusionPlan::compile(instructions, metadata, &roots)?;
        Ok(Self {
            kernels,
            #[cfg(all(feature = "cuda", feature = "tensor"))]
            fusion,
            diagnostics,
            dependencies,
            metadata: metadata.clone(),
            release_after,
            roots,
        })
    }
    /// Finds immutable dependency frontiers to initialize once for a read-only plan.
    /// Live owners and every expression depending on them remain dynamic. The
    /// returned roots retain only the static boundary, not all intermediates.
    pub(super) fn static_frontiers(&self, roots: &[usize], live: &[(usize, usize)]) -> Vec<usize> {
        let mut is_live = vec![false; self.kernels.len()];
        for &(node, _) in live {
            is_live[node] = true;
        }
        let mut changes = is_live.clone();
        for node in 0..self.kernels.len() {
            let dynamic = changes[node]
                || self.dependencies[node]
                    .iter()
                    .any(|&source| changes[source]);
            changes[node] = dynamic;
        }
        let mut pending = roots.to_vec();
        let mut visited = vec![false; self.kernels.len()];
        let mut frontiers = Vec::new();
        while let Some(node) = pending.pop() {
            if visited[node] || is_live[node] {
                continue;
            }
            visited[node] = true;
            if changes[node] {
                pending.extend(self.dependencies[node].iter().copied());
            } else {
                frontiers.push(node);
            }
        }
        frontiers.sort_unstable();
        frontiers
    }
    /// Prunes one executable region and stops traversal at fixed live-state inputs.
    pub(super) fn select(&self, roots: Vec<usize>, live: &[(usize, usize)]) -> GeneralSelection {
        let mut needed = vec![false; self.kernels.len()];
        let mut live_slots = vec![None; self.kernels.len()];
        for (node, slot) in live {
            live_slots[*node] = Some(*slot);
        }
        for root in &roots {
            needed[*root] = true;
        }
        let mut last_use = vec![None; self.kernels.len()];
        for node in (0..self.kernels.len()).rev() {
            if needed[node] && live_slots[node].is_none() {
                for dependency in &self.dependencies[node] {
                    needed[*dependency] = true;
                }
            }
        }
        let mut active = Vec::new();
        let mut inputs = Vec::new();
        for node in 0..self.kernels.len() {
            if needed[node] {
                if let Some(slot) = live_slots[node] {
                    inputs.push((node, slot));
                } else {
                    active.push(node);
                    for dependency in &self.dependencies[node] {
                        last_use[*dependency] = Some(node);
                    }
                }
            }
        }
        let mut release_after = vec![Vec::new(); self.kernels.len()];
        for (source, last) in last_use.into_iter().enumerate() {
            if let Some(last) = last
                && !roots.contains(&source)
            {
                release_after[last].push(source);
            }
        }
        let direct_roots = active.is_empty().then(|| {
            roots
                .iter()
                .map(|root| live_slots[*root].expect("an inactive selection root is live"))
                .collect()
        });
        let mut slots = vec![usize::MAX; self.kernels.len()];
        let mut count = 0;
        for (node, needed) in needed.iter().copied().enumerate() {
            if needed {
                slots[node] = count;
                count += 1;
            }
        }
        #[cfg(all(feature = "cuda", feature = "tensor"))]
        let fusion = self.fusion.select(&active, &roots, &slots, count);
        let steps = active
            .into_iter()
            .map(|node| SelectionStep {
                node,
                slot: slots[node],
                dependencies: self.dependencies[node]
                    .iter()
                    .map(|&source| slots[source])
                    .collect(),
            })
            .collect();
        let mut compact_release = (0..count).map(|_| Vec::new()).collect::<Vec<_>>();
        for (node, sources) in release_after.into_iter().enumerate() {
            if needed[node] {
                compact_release[slots[node]] =
                    sources.into_iter().map(|source| slots[source]).collect();
            }
        }
        GeneralSelection {
            direct_roots,
            steps,
            inputs: inputs
                .into_iter()
                .map(|(node, live)| (slots[node], live))
                .collect(),
            release_after: compact_release,
            roots: roots.into_iter().map(|node| slots[node]).collect(),
            slot_count: count,
            #[cfg(all(feature = "cuda", feature = "tensor"))]
            fusion,
        }
    }
    /// Evaluates dependencies in logical construction order and releases dead owners.
    pub(super) fn instantiate(
        &self,
        context: &staged_compute::KernelContext<'_>,
    ) -> staged_compute::Result<Vec<ResidentValue>> {
        #[cfg(not(all(feature = "cuda", feature = "tensor")))]
        let mut values: Vec<Option<ResidentValue>> = Vec::with_capacity(self.kernels.len());
        #[cfg(all(feature = "cuda", feature = "tensor"))]
        let mut values: Vec<Option<ResidentValue>> =
            (0..self.kernels.len()).map(|_| None).collect();
        #[cfg(all(feature = "cuda", feature = "tensor"))]
        let active = if self.fusion.is_empty() {
            Vec::new()
        } else {
            vec![true; self.kernels.len()]
        };
        #[cfg(all(feature = "cuda", feature = "tensor"))]
        let mut bypassed = vec![false; active.len()];
        for (index, kernel) in self.kernels.iter().enumerate() {
            #[cfg(all(feature = "cuda", feature = "tensor"))]
            if !active.is_empty()
                && (bypassed[index]
                    || self.fusion.execute(
                        index,
                        &active,
                        &self.roots,
                        context,
                        &mut values,
                        &mut bypassed,
                    )?)
            {
                for source in &self.release_after[index] {
                    values[*source] = None;
                }
                continue;
            }
            let inputs = self.dependencies[index]
                .iter()
                .map(|source| {
                    values[*source]
                        .as_ref()
                        .expect("prepared dependency is live")
                })
                .collect::<Vec<_>>();
            let storage = kernel(context, &inputs)
                .map_err(|error| self.diagnostics[index].execution_failure(error))?;
            if let Some(bounds) = self.metadata[index].integer_bounds {
                validate_bounds(context, &storage, &self.metadata[index], bounds)
                    .map_err(|error| self.diagnostics[index].execution_failure(error))?;
            }
            let value = Some(ResidentValue {
                metadata: self.metadata[index].clone(),
                storage,
            });
            #[cfg(not(all(feature = "cuda", feature = "tensor")))]
            values.push(value);
            #[cfg(all(feature = "cuda", feature = "tensor"))]
            {
                values[index] = value;
            }
            for source in &self.release_after[index] {
                values[*source] = None;
            }
        }
        self.roots
            .iter()
            .map(|root| {
                values[*root].take().ok_or_else(|| {
                    staged_compute::Error::new(
                        staged_compute::Phase::Initialization,
                        "missing retained mathematical root",
                    )
                })
            })
            .collect()
    }
}

/// One prepared reachable subgraph, with live input slots and last-use releases fixed.
pub(super) struct GeneralSelection {
    /// Live-only selections require neither an executable scratch graph nor alias reconstruction.
    direct_roots: Option<Vec<usize>>,
    steps: Vec<SelectionStep>,
    inputs: Vec<(usize, usize)>,
    release_after: Vec<Vec<usize>>,
    roots: Vec<usize>,
    slot_count: usize,
    #[cfg(all(feature = "cuda", feature = "tensor"))]
    fusion: super::cuda::fusion::SelectedFusionPlan,
}
/// Global provider identity with selection-local input/output addressing.
struct SelectionStep {
    node: usize,
    slot: usize,
    dependencies: Vec<usize>,
}
/// Per-run descriptor scratch, shared sequentially by its prepared selections.
#[derive(Default)]
pub(super) struct EvaluationScratch {
    /// Capacity follows the largest selection. Later small selections touch only
    /// their prefix; clearing/truncating an unrelated old descriptor tail is avoided.
    values: Vec<Option<ResidentValue>>,
    #[cfg(all(feature = "cuda", feature = "tensor"))]
    bypassed: Vec<bool>,
}
/// Clear aliases on success, error and unwind; scratch never retains numerical owners.
struct ClearValues<'a>(&'a mut [Option<ResidentValue>]);
impl Drop for ClearValues<'_> {
    fn drop(&mut self) {
        for value in self.0.iter_mut() {
            *value = None;
        }
    }
}
impl GeneralSelection {
    /// Referenced external slots only, including a live-only selection's roots.
    pub(super) fn live_slots(&self) -> impl Iterator<Item = usize> + '_ {
        self.inputs.iter().map(|&(_, slot)| slot)
    }
    /// Evaluates only this selected region; live values are never initialized again.
    pub(super) fn evaluate(
        &self,
        plan: &GeneralPlan,
        context: &staged_compute::KernelContext<'_>,
        live: &[ResidentValue],
    ) -> staged_compute::Result<Vec<ResidentValue>> {
        self.evaluate_reusing(plan, context, live, &mut EvaluationScratch::default())
    }
    /// All scratch work is proportional to this selection, independently of graph size.
    pub(super) fn evaluate_reusing(
        &self,
        plan: &GeneralPlan,
        context: &staged_compute::KernelContext<'_>,
        live: &[ResidentValue],
        scratch: &mut EvaluationScratch,
    ) -> staged_compute::Result<Vec<ResidentValue>> {
        self.evaluate_frontiers(plan, context, |slot| &live[slot], scratch)
    }
    /// Borrows state and derived immutable inputs without concatenating their
    /// owners or scanning the complete retained state on each observation.
    pub(super) fn evaluate_frontiers<'a>(
        &self,
        plan: &GeneralPlan,
        context: &staged_compute::KernelContext<'_>,
        live: impl Fn(usize) -> &'a ResidentValue,
        scratch: &mut EvaluationScratch,
    ) -> staged_compute::Result<Vec<ResidentValue>> {
        if let Some(slots) = &self.direct_roots {
            return Ok(slots
                .iter()
                .map(|&slot| ResidentValue {
                    metadata: live(slot).metadata.clone(),
                    storage: live(slot).storage.alias(),
                })
                .collect());
        }
        if scratch.values.len() < self.slot_count {
            scratch.values.resize_with(self.slot_count, || None);
        }
        let clear = ClearValues(&mut scratch.values[..self.slot_count]);
        let values = &mut *clear.0;
        for (node, slot) in &self.inputs {
            values[*node] = Some(ResidentValue {
                metadata: live(*slot).metadata.clone(),
                storage: live(*slot).storage.alias(),
            });
        }
        #[cfg(all(feature = "cuda", feature = "tensor"))]
        let bypassed = {
            let length = if self.fusion.is_empty() {
                0
            } else {
                self.slot_count
            };
            if scratch.bypassed.len() < length {
                scratch.bypassed.resize(length, false);
            }
            let bypassed = &mut scratch.bypassed[..length];
            bypassed.fill(false);
            bypassed
        };
        for step in &self.steps {
            let node = step.node;
            let slot = step.slot;
            #[cfg(all(feature = "cuda", feature = "tensor"))]
            if !bypassed.is_empty()
                && (bypassed[slot]
                    || self
                        .fusion
                        .execute(&plan.fusion, slot, context, values, bypassed)?)
            {
                for source in &self.release_after[slot] {
                    values[*source] = None;
                }
                continue;
            }
            let input = |source: usize| {
                values[source]
                    .as_ref()
                    .expect("prepared dependency is live")
            };
            let storage = match step.dependencies.as_slice() {
                [] => plan.kernels[node](context, &[]),
                [first] => plan.kernels[node](context, &[input(*first)]),
                [first, second] => plan.kernels[node](context, &[input(*first), input(*second)]),
                sources => plan.kernels[node](
                    context,
                    &sources
                        .iter()
                        .map(|&source| input(source))
                        .collect::<Vec<_>>(),
                ),
            }
            .map_err(|error| plan.diagnostics[node].execution_failure(error))?;
            if let Some(bounds) = plan.metadata[node].integer_bounds {
                validate_bounds(context, &storage, &plan.metadata[node], bounds)
                    .map_err(|error| plan.diagnostics[node].execution_failure(error))?;
            }
            values[slot] = Some(ResidentValue {
                metadata: plan.metadata[node].clone(),
                storage,
            });
            for source in &self.release_after[slot] {
                values[*source] = None;
            }
        }
        self.roots
            .iter()
            .map(|root| {
                values[*root]
                    .as_ref()
                    .map(|value| ResidentValue {
                        metadata: value.metadata.clone(),
                        storage: value.storage.alias(),
                    })
                    .ok_or_else(|| {
                        staged_compute::Error::new(
                            staged_compute::Phase::Execution,
                            "missing retained program output",
                        )
                    })
            })
            .collect()
    }
}

/// Selects a concrete representation once before constructing a native callback.
fn lower_builtin(
    instruction: &Instruction,
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<PreparedPrimitive> {
    #[cfg(feature = "cuda")]
    {
        let gpu = cuda_builtin(instruction, output, inputs)?;
        if let Some(gpu) = gpu {
            return Ok(super::cuda_select(
                output,
                gpu,
                lower_native_builtin(instruction, output)?,
            ));
        }
    }
    #[cfg(not(feature = "cuda"))]
    let _ = inputs;
    lower_native_builtin(instruction, output)
}
/// The unchanged CPU builtin remains available to mixed and CPU-only plans.
fn lower_native_builtin(
    instruction: &Instruction,
    output: &ObjectMetadata,
) -> Result<PreparedPrimitive> {
    macro_rules! dispatch { ($($kind:ty),*)=>{$(if output.representation==std::any::type_name::<$kind>() { return builtin::<$kind>(instruction,output); })*}; }
    dispatch!(
        i8,
        i16,
        i32,
        i64,
        i128,
        isize,
        u8,
        u16,
        u32,
        u64,
        u128,
        usize,
        f32,
        f64,
        ComplexValue<f32>,
        ComplexValue<f64>,
        bool
    );
    Err(Error::new(
        ErrorKind::Representation,
        "unregistered primitive representation",
    ))
}
fn builtin<R: Element>(
    instruction: &Instruction,
    output: &ObjectMetadata,
) -> Result<PreparedPrimitive> {
    if matches!(
        instruction.kind,
        InstructionKind::Constant(_) | InstructionKind::Native(_)
    ) {
        let program = Program::<R>::compile(std::slice::from_ref(instruction))?;
        let storage = output.storage;
        return Ok(Box::new(move |context, _| {
            runtime::evaluate_source(context, &program, storage)
        }));
    }
    let kind = instruction.kind.clone();
    let axes = output.axes.clone();
    let storage = output.storage;
    Ok(Box::new(move |context, inputs| match &kind {
        InstructionKind::Addition(_, _) => {
            let left = inputs[0].storage.read::<R>(context)?;
            let right = inputs[1].storage.read::<R>(context)?;
            produce_native!(R, context, storage, &axes, |values| {
                if let (Some(left), Some(right)) = (left.contiguous(), right.contiguous()) {
                    for (entry, (left, right)) in left.iter().zip(right).enumerate() {
                        values.push_checked(left.checked_addition(*right).map_err(|error| {
                            failure(super::diagnostic::at_local_entry::<R>(
                                error, "addition", entry, &axes,
                            ))
                        })?)?;
                    }
                } else {
                    for entry in 0..left.len() {
                        values.push_checked(
                            left.get(entry).checked_addition(right.get(entry)).map_err(
                                |error| {
                                    failure(super::diagnostic::at_local_entry::<R>(
                                        error, "addition", entry, &axes,
                                    ))
                                },
                            )?,
                        )?;
                    }
                }
                Ok(())
            })
        }
        InstructionKind::Broadcast(_) => {
            let source = inputs[0].storage.read::<R>(context)?;
            if source.len() != 1 {
                return Err(failure(Error::new(
                    ErrorKind::Indices,
                    "scalar broadcast source must have one value",
                )));
            }
            let value = source.get(0);
            let length = crate::domain::validate_axes(&axes).map_err(failure)?;
            produce_native!(R, context, storage, &axes, |values| {
                values.resize_checked(length, value)?;
                Ok(())
            })
        }
        #[cfg(feature = "tensor")]
        InstructionKind::View(_, selection) => Ok(inputs[0]
            .storage
            .selected(&inputs[0].metadata.axes, selection)),
        #[cfg(feature = "tensor")]
        InstructionKind::Sum(_) => {
            let source = inputs[0].storage.read::<R>(context)?;
            let sum = super::fold::summation(&source, &inputs[0].metadata.axes)?;
            produce_native!(R, context, storage, &axes, |values| {
                values.push_checked(sum)?;
                Ok(())
            })
        }
        _ => Err(failure(Error::new(
            ErrorKind::Execution,
            "unexpected builtin primitive lowering",
        ))),
    }))
}

/// Preserves native numerical categories through compute's initialization boundary.
pub(crate) fn failure(error: Error) -> staged_compute::Error {
    staged_compute::Error::caused_by(staged_compute::Phase::Initialization, error)
}

/// Result bounds remain enforceable across explicit conversions and mixed domains.
pub(super) fn validate_bounds(
    context: &staged_compute::KernelContext<'_>,
    storage: &ResidentStorage,
    metadata: &ObjectMetadata,
    bounds: crate::scalar::IntegerBounds,
) -> staged_compute::Result<()> {
    #[cfg(feature = "cuda")]
    if let Some(result) = super::cuda::validate_integer_bounds(context, storage, metadata, bounds) {
        return result;
    }
    fn typed<R: Element>(
        context: &staged_compute::KernelContext<'_>,
        storage: &ResidentStorage,
        metadata: &ObjectMetadata,
        bounds: crate::scalar::IntegerBounds,
    ) -> staged_compute::Result<()> {
        let values = storage.read::<R>(context)?;
        if let Some(native) = values.contiguous() {
            let Some((&first, remaining)) = native.split_first() else {
                return Ok(());
            };
            // Compute an enclosing range from the current locked native slice.
            // Reuse the existing exact integer proof once, without per-entry
            // layout dispatch or conversion to the requirement's wide bounds.
            let mut facts = R::singleton(first);
            for &value in remaining {
                R::include(&mut facts, value);
            }
            if R::within_integer_bounds(facts, &bounds) {
                return Ok(());
            }
            // A failed proof still follows the original logical traversal so
            // diagnostics identify the first offending mathematical coordinate.
        }
        #[cfg(all(feature = "tensor", feature = "cpu"))]
        if let Some((support, canonical)) = values.canonical_full() {
            // Every omitted entry has the identical canonical positive-zero value.
            // Keep the first invalid logical coordinate even when that zero is invalid.
            let zero = R::storage_default();
            let mut invalid = support
                .first_background()
                .filter(|_| !zero.satisfies(&bounds))
                .map(|entry| (entry, zero));
            for (entry, value) in support.positions().zip(canonical.iter().copied()) {
                if invalid.is_some_and(|(first, _)| entry >= first) {
                    break;
                }
                if !value.satisfies(&bounds) {
                    invalid = Some((entry, value));
                    break;
                }
            }
            return match invalid {
                Some((entry, value)) => Err(failure(super::diagnostic::at_local_entry::<R>(
                    Error::new(
                        ErrorKind::Domain,
                        format!("value {value:?} violates fixed lifetime bounds {bounds:?}"),
                    ),
                    "integer lifetime bounds validation",
                    entry,
                    &metadata.axes,
                ))),
                None => Ok(()),
            };
        }
        for entry in 0..values.len() {
            let value = values.get(entry);
            if !value.satisfies(&bounds) {
                return Err(failure(super::diagnostic::at_local_entry::<R>(
                    Error::new(
                        ErrorKind::Domain,
                        format!("value {value:?} violates fixed lifetime bounds {bounds:?}"),
                    ),
                    "integer lifetime bounds validation",
                    entry,
                    &metadata.axes,
                )));
            }
        }
        Ok(())
    }
    macro_rules! dispatch { ($($kind:ty),*)=>{$(if metadata.representation==std::any::type_name::<$kind>() { return typed::<$kind>(context,storage,metadata,bounds); })*}; }
    dispatch!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    Err(failure(Error::new(
        ErrorKind::Domain,
        "integer lifetime bounds applied to a noninteger result",
    )))
}

/// CUDA alternatives for builtins share preparation and diagnostic reporting.
#[cfg(feature = "cuda")]
pub(super) fn cuda_builtin(
    instruction: &Instruction,
    output: &ObjectMetadata,
    inputs: &[ObjectMetadata],
) -> Result<Option<super::PreparedCudaPrimitive>> {
    Ok(match &instruction.kind {
        InstructionKind::Addition(..) => super::cuda::binary(
            crate::object::BinaryArithmetic::Addition,
            false,
            output,
            inputs,
        )?,
        InstructionKind::Broadcast(_) => super::cuda::broadcast(output, inputs)?,
        #[cfg(feature = "tensor")]
        InstructionKind::Sum(_) => super::cuda::algebra::reduction(
            output,
            inputs,
            &[],
            &(0..inputs[0].axes.len()).collect::<Vec<_>>(),
            crate::domain::validate_axes(&inputs[0].axes)?,
        )?,
        _ => None,
    })
}

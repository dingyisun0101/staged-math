//! Joint binding and execution of explicit updates over one exclusively owned state.
use super::instruction::InstructionKind;
use super::{
    collection::{CollectionBindings, ResidentObjects},
    collector::CapturedObject,
    general::{GeneralPlan, GeneralSelection, failure},
    graph,
    layout::Layout,
    runtime::ResultValidation,
    value::{ObjectMetadata, ResidentValue},
};
use crate::{
    Error, ErrorKind, Result,
    execution::{UpdateKind, UpdatePlan},
    object::Primitive,
};
use staged_compute::{
    Definition, Input, KernelContext, PreparedState, PreparedTransition, Transition,
};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

/// One original owner and a regular alias's exact rectangular coordinate region.
struct Region {
    owner: usize,
    layout: Layout,
    parent: Option<usize>,
}
/// Bound lifetime constraint over a possibly overlapping retained alias.
struct BoundCheck {
    bounds: crate::scalar::IntegerBounds,
    region: Layout,
}
/// One future assignment; its read subgraph and output-copy kernel are already specialized.
struct Assignment {
    selection: GeneralSelection,
    copy: crate::object::PreparedPrimitive,
    destination: ObjectMetadata,
    layout: Layout,
    checks: Vec<BoundCheck>,
    /// Only closed library outputs may reuse their already validated binding.
    validation: ResultValidation,
}
/// One effect boundary; a coupled kernel validates all results before its first write.
enum RetainedStep {
    Assignment(usize),
    Kernel {
        kernel: usize,
        assignments: Vec<usize>,
    },
}
/// Shared immutable program; it owns no mutable numerical state or worker pool.
pub(super) struct RetainedProgram {
    pub(super) plan: GeneralPlan,
    initial: GeneralSelection,
    assignments: Vec<Assignment>,
    /// Explicit effect order, including coupled multi-result calls.
    steps: Vec<RetainedStep>,
    /// Immutable factories; mutable caches live only in ResidentObjects.
    kernels: Vec<super::custom::BoundKernel>,
    pub(super) metadata: Vec<ObjectMetadata>,
    simultaneous: bool,
    /// Reconstructs aliases from supplied canonical owners, pruning every original initializer.
    pub(super) restoration: GeneralSelection,
    /// Canonical snapshot owners are rebuilt from their saved source, never current operators.
    #[cfg(any(feature = "algorithms", feature = "structures"))]
    pub(super) snapshots: Vec<(usize, usize)>,
}
/// Reusable compute preparation plus the public included-object lookup contract.
pub(crate) struct PreparedRetained {
    pub(super) compute: PreparedState<ResidentObjects>,
    pub(crate) bindings: Arc<CollectionBindings>,
    /// Live owner positions in the state, in stable retained-root order.
    pub(crate) owner_slots: Arc<[usize]>,
    pub(super) program: Arc<RetainedProgram>,
}
impl PreparedRetained {
    pub(crate) fn instantiate(&self) -> Result<staged_compute::StatefulInstance<ResidentObjects>> {
        self.compute.initialize().map_err(super::execution_error)
    }
}

/// Validates region membership, bindings and simultaneous exclusion before any filling.
pub(crate) fn prepare_retained(
    roots: &[CapturedObject],
    updates: &UpdatePlan,
    context: &staged_compute::ExecutionContext,
) -> Result<PreparedRetained> {
    if updates.updates.is_empty() {
        return Err(Error::new(
            ErrorKind::Domain,
            "a retained transition requires at least one explicit update",
        ));
    }
    let mut equalities = Vec::new();
    let mut representations = Vec::new();
    let mut graph_roots = roots.to_vec();
    for update in &updates.updates {
        match &update.kind {
            UpdateKind::Assignment {
                destination,
                values,
            } => equalities.push((destination.clone(), values.clone())),
            UpdateKind::Kernel(kernel) => {
                representations.extend(kernel.equalities.iter().cloned());
                graph_roots.extend(kernel.inputs.iter().cloned());
                graph_roots.extend(kernel.outputs.iter().cloned());
            }
        }
    }
    let mut graph =
        graph::bind_with_constraints(&graph_roots, &equalities, &representations, true)?;
    let (instructions, metadata) = graph
        .general
        .as_ref()
        .expect("retained graphs use the general compiler");
    let mut regions: Vec<Region> = Vec::with_capacity(instructions.len());
    for (node, instruction) in instructions.iter().enumerate() {
        #[cfg(feature = "tensor")]
        let alias = match &instruction.kind {
            InstructionKind::View(source, selection) => Some(Region {
                owner: regions[*source].owner,
                layout: regions[*source]
                    .layout
                    .selected(&metadata[*source].axes, selection),
                parent: Some(*source),
            }),
            InstructionKind::Primitive(operation, inputs) => {
                operation.permutation_alias().map(|order| Region {
                    owner: regions[inputs[0]].owner,
                    layout: regions[inputs[0]].layout.permuted(order),
                    parent: Some(inputs[0]),
                })
            }
            _ => None,
        };
        let region = Region {
            owner: node,
            layout: Layout::dense(&instruction.axes),
            parent: None,
        };
        #[cfg(feature = "tensor")]
        let region = alias.unwrap_or(region);
        regions.push(region);
    }
    let mut retained = Vec::new();
    let mut slots = HashMap::new();
    let mut identities = Vec::new();
    for root in roots {
        if let std::collections::hash_map::Entry::Vacant(entry) = slots.entry(root.identity.key) {
            entry.insert(retained.len());
            retained.push(graph.indices[&root.identity.key]);
            identities.push(root.identity.clone());
        }
    }
    // Preserve the original deduplicated public root set before adding private
    // kernel-source frontiers. Those caches must not become extra public outputs.
    let included = retained.clone();
    // Preserve immutable source frontiers once per run, while recomputing any
    // custom read expression that depends on a writable owner at every call.
    let written_owners = updates
        .updates
        .iter()
        .flat_map(|update| match &update.kind {
            UpdateKind::Assignment { destination, .. } => {
                vec![regions[graph.indices[&destination.identity.key]].owner]
            }
            UpdateKind::Kernel(kernel) => kernel
                .outputs
                .iter()
                .map(|output| regions[graph.indices[&output.identity.key]].owner)
                .collect(),
        })
        .collect::<HashSet<_>>();
    let mut changes = vec![false; instructions.len()];
    for (node, instruction) in instructions.iter().enumerate() {
        changes[node] = written_owners.contains(&regions[node].owner)
            || instruction
                .kind
                .dependencies()
                .into_iter()
                .flatten()
                .any(|source| changes[source]);
    }
    for update in &updates.updates {
        if let UpdateKind::Kernel(kernel) = &update.kind {
            let mut pending = kernel
                .inputs
                .iter()
                .map(|input| graph.indices[&input.identity.key])
                .collect::<Vec<_>>();
            while let Some(node) = pending.pop() {
                if retained.contains(&node) {
                    continue;
                }
                if !changes[node] || written_owners.contains(&node) {
                    retained.push(node);
                } else {
                    pending.extend(instructions[node].kind.dependencies().into_iter().flatten());
                }
            }
        }
    }
    let mut constrained = HashSet::new();
    for root in &retained.clone() {
        let owner = regions[*root].owner;
        if !retained.contains(&owner) {
            retained.push(owner);
        }
        add_lineage(*root, &regions, &mut constrained);
    }
    for update in &updates.updates {
        if let UpdateKind::Kernel(kernel) = &update.kind {
            for input in &kernel.inputs {
                add_lineage(
                    graph.indices[&input.identity.key],
                    &regions,
                    &mut constrained,
                );
            }
        }
    }
    #[cfg(any(feature = "algorithms", feature = "structures"))]
    let snapshots = instructions
        .iter()
        .enumerate()
        .filter_map(|(node, instruction)| {
            if let InstructionKind::Primitive(operation, _) = &instruction.kind
                && operation.is_run_snapshot()
            {
                let slot = retained
                    .iter()
                    .position(|retained| *retained == node)
                    .unwrap_or_else(|| {
                        retained.push(node);
                        retained.len() - 1
                    });
                Some((slot, node))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    let live: Vec<_> = retained
        .iter()
        .enumerate()
        .map(|(slot, node)| (*node, slot))
        .collect();
    let plan = GeneralPlan::compile(&graph)?;
    graph.report.operations = super::placement::operations(&graph, context)?;
    let initial = plan.select(retained.clone(), &[]);
    let owner_slots: Arc<[usize]> = retained
        .iter()
        .enumerate()
        .filter_map(|(slot, node)| (regions[*node].owner == *node).then_some(slot))
        .collect::<Vec<_>>()
        .into();
    let owner_inputs = owner_slots
        .iter()
        .enumerate()
        .map(|(slot, position)| (retained[*position], slot))
        .collect::<Vec<_>>();
    let restoration = plan.select(retained.clone(), &owner_inputs);
    let mut assignments = Vec::new();
    let mut destinations = Vec::new();
    let mut steps = Vec::new();
    let mut kernels = Vec::new();
    for update in &updates.updates {
        let group_start = destinations.len();
        let mut group_assignments = Vec::new();
        let pairs = match &update.kind {
            UpdateKind::Assignment {
                destination,
                values,
            } => vec![(destination, values)],
            UpdateKind::Kernel(kernel) => kernel
                .outputs
                .iter()
                .map(|destination| (destination, destination))
                .collect(),
        };
        for (destination_object, values_object) in pairs {
            let kernel_output = matches!(&update.kind, UpdateKind::Kernel(_));
            let destination = graph.indices[&destination_object.identity.key];
            let values = graph.indices[&values_object.identity.key];
            let region = &regions[destination];
            if !included.iter().any(|root| {
                regions[*root].owner == region.owner
                    && regions[*root].layout.contains(&region.layout)
            }) {
                return Err(Error::new(
                    ErrorKind::Aliasing,
                    "update destination is outside every explicitly included state object; include the owner or a containing region",
                ));
            }
            if destinations
                .iter()
                .enumerate()
                .filter(|(position, _)| updates.simultaneous || *position >= group_start)
                .map(|(_, destination)| destination)
                .any(|earlier: &usize| {
                    regions[*earlier].owner == region.owner
                        && regions[*earlier].layout.overlaps(&region.layout)
                })
            {
                return Err(Error::new(
                    ErrorKind::Aliasing,
                    "simultaneous or coupled kernel destinations overlap; use disjoint regions or separate ordered operations",
                ));
            }
            destinations.push(destination);
            let mut constraints = constrained.clone();
            add_lineage(destination, &regions, &mut constraints);
            let checks = constraints
                .into_iter()
                .filter(|node| {
                    let constraint = &regions[*node];
                    constraint.owner == region.owner && constraint.layout.overlaps(&region.layout)
                })
                .filter_map(|node| {
                    let bounds = metadata[node].integer_bounds?;
                    // KernelOutputs already checked every logical result entry
                    // against its exact destination bound. Different overlapping
                    // alias constraints still require their original region check.
                    if kernel_output && Some(bounds) == metadata[destination].integer_bounds {
                        None
                    } else {
                        Some(BoundCheck {
                            bounds,
                            region: regions[node].layout.clone(),
                        })
                    }
                })
                .collect();
            group_assignments.push(assignments.len());
            assignments.push(Assignment {
                selection: plan.select(vec![destination, values], &live),
                copy: super::CopyPrimitive
                    .prepare(&metadata[values], std::slice::from_ref(&metadata[values]))?,
                destination: metadata[destination].clone(),
                layout: region.layout.clone(),
                checks,
                validation: if kernel_output {
                    ResultValidation::KernelChecked
                } else {
                    ResultValidation::Required
                },
            });
        }
        match &update.kind {
            UpdateKind::Assignment { .. } => {
                steps.push(RetainedStep::Assignment(group_assignments[0]))
            }
            UpdateKind::Kernel(kernel) => {
                let inputs = kernel
                    .inputs
                    .iter()
                    .map(|object| graph.indices[&object.identity.key])
                    .collect::<Vec<_>>();
                let outputs = kernel
                    .outputs
                    .iter()
                    .map(|object| graph.indices[&object.identity.key])
                    .collect::<Vec<_>>();
                let mut selected = inputs.clone();
                selected.extend(&outputs);
                let bound = super::custom::BoundKernel::prepare(
                    kernel,
                    plan.select(selected, &live),
                    inputs.iter().map(|node| metadata[*node].clone()).collect(),
                    outputs.iter().map(|node| metadata[*node].clone()).collect(),
                )?;
                let mut bound = bound;
                bound.report_object = instructions[outputs[0]].object;
                let index = kernels.len();
                kernels.push(bound);
                steps.push(RetainedStep::Kernel {
                    kernel: index,
                    assignments: group_assignments,
                });
            }
        }
    }
    let state_metadata = retained
        .iter()
        .map(|node| metadata[*node].clone())
        .collect::<Vec<_>>();
    for kernel in &kernels {
        graph.report.operations.push(super::OperationPlacement {
            object: kernel.report_object,
            operation: "coupled native library kernel",
            gpu_implementation: false,
            gpu_available: false,
            reason: format!("{}: checked native CPU kernel; managed reads restore coherent host values; arbitrary Rust code is not CUDA lowering",kernel.name),
        });
    }
    graph.report.outputs = included;
    graph.report.placements = graph
        .components
        .iter()
        .map(|_| context.placement_for(staged_compute::ExecutionProfile::Control))
        .collect();
    let bindings = Arc::new(CollectionBindings {
        report: graph.report,
        metadata: state_metadata.clone(),
        slots,
        _identities: identities,
    });
    let program = Arc::new(RetainedProgram {
        plan,
        initial,
        assignments,
        steps,
        kernels,
        metadata: state_metadata.clone(),
        simultaneous: updates.simultaneous,
        restoration,
        #[cfg(any(feature = "algorithms", feature = "structures"))]
        snapshots,
    });
    let initial_program = Arc::clone(&program);
    let input = Input::deferred(state_metadata, move |context| {
        let values = initial_program
            .initial
            .evaluate(&initial_program.plan, context, &[])?;
        let kernels = initial_program.initialize_kernels(context, &values)?;
        Ok(ResidentObjects {
            values,
            kernels,
            observations: Default::default(),
            scratch: Default::default(),
        })
    });
    let compute = Definition::input(input)
        .with_transition(RetainedTransition(Arc::clone(&program)))
        .prepare(context)
        .map_err(super::execution_error)?;
    Ok(PreparedRetained {
        compute,
        bindings,
        owner_slots,
        program,
    })
}
/// Includes only alias ancestors; numerical expression inputs are independent values.
fn add_lineage(mut node: usize, regions: &[Region], output: &mut HashSet<usize>) {
    loop {
        output.insert(node);
        if let Some(parent) = regions[node].parent {
            node = parent;
        } else {
            break;
        }
    }
}

/// Compute-facing transition factory; math has already resolved its contracts.
struct RetainedTransition(Arc<RetainedProgram>);
impl Transition<ResidentObjects> for RetainedTransition {
    fn name(&self) -> &str {
        if self.0.simultaneous {
            "simultaneous mathematical updates"
        } else {
            "ordered mathematical updates"
        }
    }
    fn prepare(
        &self,
        _: &staged_compute::PrepareContext<'_>,
        metadata: &Vec<ObjectMetadata>,
    ) -> staged_compute::Result<PreparedTransition<ResidentObjects>> {
        if *metadata != self.0.metadata {
            return Err(staged_compute::Error::new(
                staged_compute::Phase::Preparation,
                "retained initialization metadata differs from its transition",
            ));
        }
        let program = Arc::clone(&self.0);
        Ok(PreparedTransition::new(
            move |context, state: &mut ResidentObjects| {
                let mut scratch = state.scratch.lock().map_err(|_| {
                    failure(Error::new(
                        ErrorKind::Execution,
                        "retained evaluation scratch was poisoned",
                    ))
                })?;
                // Preserve the established assignment-only execution path. The
                // coupled extension adds no new allocation inside ordinary updates.
                if program.kernels.is_empty() {
                    if program.simultaneous {
                        let frozen = program
                            .assignments
                            .iter()
                            .map(|assignment| {
                                assignment.evaluate(
                                    &program.plan,
                                    context,
                                    &state.values,
                                    &mut scratch,
                                )
                            })
                            .collect::<staged_compute::Result<Vec<_>>>()?;
                        for (assignment, (destination, values)) in
                            program.assignments.iter().zip(frozen)
                        {
                            assignment.commit(context, &destination, values)?;
                        }
                    } else {
                        for assignment in &program.assignments {
                            let (destination, values) = assignment.evaluate(
                                &program.plan,
                                context,
                                &state.values,
                                &mut scratch,
                            )?;
                            assignment.commit(context, &destination, values)?;
                        }
                    }
                    return Ok(());
                }
                if program.simultaneous {
                    let frozen = (0..program.steps.len())
                        .map(|step| program.evaluate_step(step, context, state, &mut scratch))
                        .collect::<staged_compute::Result<Vec<_>>>()?;
                    for group in frozen {
                        for (assignment, destination, values) in group {
                            program.assignments[assignment].commit(
                                context,
                                &destination,
                                values,
                            )?;
                        }
                    }
                } else {
                    for step in 0..program.steps.len() {
                        for (assignment, destination, values) in
                            program.evaluate_step(step, context, state, &mut scratch)?
                        {
                            program.assignments[assignment].commit(
                                context,
                                &destination,
                                values,
                            )?;
                        }
                    }
                }
                Ok(())
            },
        ))
    }
}
impl Assignment {
    /// Freezes a complete new value before any write, including a direct alias RHS.
    fn evaluate(
        &self,
        plan: &GeneralPlan,
        context: &KernelContext<'_>,
        live: &[ResidentValue],
        scratch: &mut super::general::EvaluationScratch,
    ) -> staged_compute::Result<(ResidentValue, ResidentValue)> {
        let mut outputs = self
            .selection
            .evaluate_reusing(plan, context, live, scratch)?;
        let values = outputs.pop().expect("prepared assignment has a value");
        let destination = outputs
            .pop()
            .expect("prepared assignment has a destination");
        let values = if values.storage.is_independent() {
            // The sole native owner cannot be modified by another retained
            // destination; its completed result already supplies the frozen RHS.
            values
        } else {
            ResidentValue {
                storage: (self.copy)(context, &[&values])?,
                metadata: values.metadata,
            }
        };
        check_bounds(context, &values, &self.layout, &self.checks)?;
        Ok((destination, values))
    }
    #[cfg(feature = "cpu")]
    fn commit(
        &self,
        context: &KernelContext<'_>,
        destination: &ResidentValue,
        values: ResidentValue,
    ) -> staged_compute::Result<()> {
        values.storage.publish(
            context,
            &destination.storage,
            &self.destination,
            self.validation,
        )
    }
    #[cfg(not(feature = "cpu"))]
    fn commit(
        &self,
        _: &KernelContext<'_>,
        _: &ResidentValue,
        _: ResidentValue,
    ) -> staged_compute::Result<()> {
        let _ = &self.destination;
        let _ = self.validation;
        Err(staged_compute::Error::new(
            staged_compute::Phase::Execution,
            "retained numerical writes require an enabled CPU backend",
        ))
    }
}
/// Checks every permanent overlapping alias constraint, without a conversion hub.
fn check_bounds(
    context: &KernelContext<'_>,
    value: &ResidentValue,
    layout: &Layout,
    checks: &[BoundCheck],
) -> staged_compute::Result<()> {
    if checks.is_empty() {
        return Ok(());
    }
    fn typed<R: super::element::Element>(
        context: &KernelContext<'_>,
        value: &ResidentValue,
        layout: &Layout,
        checks: &[BoundCheck],
    ) -> staged_compute::Result<()> {
        let values = value.storage.read::<R>(context)?;
        for check in checks {
            for entry in 0..values.len() {
                if layout.entry_is_within(entry, &check.region)
                    && !values.get(entry).satisfies(&check.bounds)
                {
                    return Err(failure(Error::new(
                        ErrorKind::Domain,
                        format!(
                            "update violates a retained alias's integer lifetime bounds at logical ordinal {}",
                            entry + 1
                        ),
                    )));
                }
            }
        }
        Ok(())
    }
    macro_rules! dispatch { ($($kind:ty),*) => { $(if value.metadata.representation == std::any::type_name::<$kind>() { return typed::<$kind>(context,value,layout,checks); })* }; }
    dispatch!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    Err(failure(Error::new(
        ErrorKind::Domain,
        "integer alias constraint has a noninteger representation",
    )))
}

impl RetainedProgram {
    /// Every independently launched/restored state receives fresh derived cache owners.
    pub(super) fn initialize_kernels(
        &self,
        context: &KernelContext<'_>,
        values: &[ResidentValue],
    ) -> staged_compute::Result<Vec<std::sync::Mutex<crate::kernel::KernelRun>>> {
        self.kernels
            .iter()
            .map(|kernel| kernel.initialize(&self.plan, context, values))
            .collect()
    }
    /// Evaluates one complete effect without publishing any of its destinations.
    fn evaluate_step(
        &self,
        step: usize,
        context: &KernelContext<'_>,
        state: &ResidentObjects,
        scratch: &mut super::general::EvaluationScratch,
    ) -> staged_compute::Result<Vec<(usize, ResidentValue, ResidentValue)>> {
        match &self.steps[step] {
            RetainedStep::Assignment(index) => {
                let (destination, value) = self.assignments[*index].evaluate(
                    &self.plan,
                    context,
                    &state.values,
                    scratch,
                )?;
                Ok(vec![(*index, destination, value)])
            }
            RetainedStep::Kernel {
                kernel,
                assignments,
            } => {
                let results = self.kernels[*kernel].evaluate(
                    &self.plan,
                    context,
                    &state.values,
                    &state.kernels[*kernel],
                    scratch,
                )?;
                results
                    .into_iter()
                    .zip(assignments)
                    .map(|((destination, value), index)| {
                        let assignment = &self.assignments[*index];
                        check_bounds(context, &value, &assignment.layout, &assignment.checks)?;
                        Ok((*index, destination, value))
                    })
                    .collect()
            }
        }
    }
}

# Resident kernels for mathematical and physical libraries

`kernel` is the checked extension boundary for library authors. It requires
`deferred`; native execution requires `cpu`. Physics owns state schemas,
equations, update order, boundaries and observables. Math owns values, binding,
storage, aliases, validation and canonical encoding. Ordinary applications keep
using the physical library's API, with no backend imports or kernel adapters.

Compose existing operations when adequate. Use `KernelUpdate` for a complete
native algorithm over several objects: ordered categorical events, coupled
particle updates, a real predicate producing Boolean flags, or mutable topology
caches. One kernel is one effect boundary, not one graph node per event.

## Declare, bind and run

1. `KernelUpdate::declare` supplies a meaningful diagnostic name.
2. `read` and `write_result_to` register mathematical objects and return
   `KernelPort` values. Retain ports under meaningful variable names; never author
   argument ordinals. A destination may also be an input.
3. `require_same_representation` joins first-binding constraints where required.
   Other arguments keep independent domains and widths: real positions, Boolean
   flags, compact labels, wider exact counts and integer clocks can coexist.
4. `with_implementation` supplies metadata-only lowering. Its `KernelBinding`
   exposes each port's `KernelArgument`: axes, storage, representation and integer
   lifetime bounds. Select the concrete implementation here, once per preparation.
5. `PreparedKernel::new` retains a factory. Every launch or restoration calls it
   on initialized inputs to create that run's kernel and derived workspaces.
   Read-only prepared observations defer that factory until first observation.
6. Include the resulting `Update` in an ordinary ordered or simultaneous
   `UpdatePlan`. Existing model startup, late initializers, observation and
   checkpoint methods continue to apply.

This library implementation writes Boolean results directly from real inputs:

```rust
# #[cfg(all(feature="cpu",feature="tensor"))] {
use staged_math::{prelude::*, kernel::{KernelInputs, KernelOutputs,
    KernelUpdate, PreparedKernel}};

let node_axis = Axis::with_labels(["left", "center", "right"])?;
let mut influence = Vector::declare(node_axis.clone())?;
influence.with_initializer(real!([0.25, 0.5, 0.75]))?;
let mut excited = Vector::declare(node_axis)?;
excited.with_initializer(vec![false; 3])?;

let mut kernel = KernelUpdate::declare("strict activation threshold")?;
let influence_argument = kernel.read(&influence);
let excited_result = kernel.write_result_to(&mut excited);
let update = kernel.with_implementation(move |binding| {
    // A general library selects f32/f64 here after joint binding. This small
    // example supplies only f32 and explicitly rejects other representations.
    if !binding.argument(&influence_argument)?.has_representation::<f32>() {
        return Err(Error::new(ErrorKind::Unsupported,
            "this threshold implementation requires f32 influence"));
    }
    let influence_argument = influence_argument.clone();
    let excited_result = excited_result.clone();
    Ok(PreparedKernel::new(move |_initial_inputs| {
        let influence_argument = influence_argument.clone();
        let excited_result = excited_result.clone();
        Ok(move |inputs: &KernelInputs<'_>, results: &mut KernelOutputs<'_>| {
            let influence = inputs.read::<f32>(&influence_argument)?;
            results.write(&excited_result, |flags: &mut [bool]| {
                for (flag, value) in flags.iter_mut().zip(influence.iter()) {
                    *flag = value > 0.5;
                }
                Ok(())
            })
        })
    }))
})?;

let execution_context = ExecutionContext::cpu()?;
let mut program = UpdatePlan::simultaneous((update,));
program.materialize(&execution_context)?;
program.execute()?;
assert_eq!(excited.observe()?.native_values::<bool>()?, &[false, false, true]);
# }
# Ok::<(), staged_math::Error>(())
```

The owning physical library wraps this declaration and lowering in a meaningful
physical operation. Project users configure the model rather than implementing
these callbacks or choosing native types. Physical equations, parameters and
scientific acceptance conditions remain with their owners.

## Numerical ownership and coupled writes

`KernelInputs::read::<R>` checks the ABI once. `KernelValues::iter` traverses
logical order without sparse expansion; `get` checks a zero-based native ordinal.
Mathematical labels remain in the argument axes. `contiguous_values` borrows a
slice only for contiguous dense storage, otherwise returning None. Ordinary dense
CPU reads borrow resident data without constructing an authoritative host mirror.

`KernelObject` limits this interface to Scalar, Tensor, Vector, Matrix and Field.
Certified metrics, bases and factorizations cannot receive raw writes that bypass
their stronger invariants. In-place materialization also reserves kernel read
dependencies and rejects an identity already owned by another live run, before
calling a numerical initializer. Explicit prepared `instantiate` factories keep
their ordinary independent-run semantics.

`KernelOutputs::write::<R>` admits a private dense working result before calling
its producer with a fixed-length native slice initialized to canonical positive
zero or false. Requesting that slice explicitly
chooses dense workspace; a provider must reject inappropriate huge sparse cases
rather than promise sparse efficiency. Results are checked for exact ABI,
finiteness, integer bounds and fixed storage invariants. Non-dense results are
constructed in the destination's format before commitment. Workspace and
format-conversion payloads are accounted through compute.

Every result must be filled exactly once. No destination changes during filling.
All coupled results and permanent alias bounds are validated before the first
commit. Overlapping result regions are rejected even in ordered plans; separate
ordered operations may intentionally overlap. Disjoint regular views retain
their labels and preserve unselected entries.

Kernel reads see the same starting state. Ordered plans let later operations see
earlier writes, including freshly evaluated derived expressions. Simultaneous
plans evaluate all operations against the same starting state. Immutable read
frontiers initialize once; expressions depending on writable owners are
reevaluated at the appropriate effect boundary.

Execution failure poisons the run and increments no successful-transition count.
Numerical validation precedes coupled publication; backend failures during commit
and external callback effects do not acquire a general rollback guarantee.
Provider diagnostics include the kernel name and underlying numerical problem;
standard binding and alias diagnostics retain their own object/coordinate context. Trusted
provider code remains responsible for equations, checked integer intermediates,
index validity, accurate payload declarations and external effects.

## Derived caches and changing topology

Use the per-run factory for reconstructible workspaces: native plans, spatial
cells, weighted indices and reusable buffers. `KernelInputs::context` provides
our `KernelContext` and `HostAllocation` services. Allocate the full retained
payload through `allocate_host`, including retained capacities, and access it
through `host`/`host_mut`. Scoped CPU jobs use the existing backend pool and must
finish before return. Under a bounded native grant, nested same-grant CPU work
runs inline; recursive full-backend, GPU or cross-grant execution is rejected.

Rebuild or validate caches against declared authoritative inputs whenever those
can change. A particle kernel can rebuild `NativeSpatialIndex` from its current
position read. Changing springs can use mathematical endpoint arrays, an active
edge count and law-parameter objects, updated together with particle state.
Fixed-capacity arrays plus explicit active counts need no dtype/shape rebinding.
Capacity exhaustion must error; arbitrary runtime shape changes are not implied.

Caches must not hide authoritative particle data, clocks, RNG coordinates,
topology or scientific flags. Declare those as mathematical objects.
Checkpoints encode canonical owners and the completed-step counter. Restoration
loads them without rerunning their initializers, then creates fresh caches from
restored inputs. The physical/application program revision identifies kernel code,
laws, parameters and update order. Closures and external mutable state are not
serialized. Physical persistence policy stays above math.

## Backend scope

This port executes native CPU kernels, including in mixed mode. Reads restore
stale GPU mirrors automatically; committed writes invalidate obsolete replicas
through existing ownership. Ordinary applications never transport arrays.
Arbitrary Rust callbacks do not become CUDA kernels. Built-in operations composed
around them retain their normal GPU eligibility. Custom device lowering is not
exposed by this native port and is not counted as GPU coverage. Resource admission
remain compute responsibilities; Workflow retains task scheduling. A native-only
adapter can inject one bounded context backed by its retained Workflow admission.

## Read-only reductions

Compose the same single-result kernel with
`ObservationDefinition::declare(update, &result)` and call
`prepared_state.prepare_observation(definition)`. The temporary destination
defines result metadata and conversion, without becoming authoritative state.
Inputs bind to the prepared state's exact live frontiers; previous input recipes
are neither replayed nor retained by the measurement. `run.observe(&measurement)`
evaluates on demand and returns independent ownership without publishing the
update. Factories and derived caches belong to each run and initialize lazily.
Measurement-only immutable input frontiers initialize once on that first request;
expressions depending on retained state still reevaluate against current values.
Restoration starts with fresh derived caches, never replaying state initialization.
Multi-result kernels are rejected until an explicit result-selection contract is
available. The mathematical validator still checks every produced value.

The implementation may publish a private, already checked complete dense result
by replacing the existing owner's buffer. The mathematical owner, representation
and all aliases remain the same. Results are consumed at publication; independent
host observations keep their earlier values. Selected views, sparse/compact
formats and shared results retain logical copy semantics. Every result still
passes the closed output validator, structural rules and stricter overlapping
alias bounds before the first coupled numerical write. Ordinary expression
assignments retain their existing destination checks. This is internal machinery;
kernel authors use the same output and state APIs.

Ordinary assignments may also consume a sole native intermediate as their frozen
right-hand side. A value sharing an owner with a retained object still requires an
independent snapshot; an explicit alias must never become a live simultaneous
read. This changes no validation or numerical ordering. Graph row parallelism
likewise retains each node's original edge subsequence and reports any failure
before publishing the private result.

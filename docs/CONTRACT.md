# Mathematical operations

## Domains and storage

`Integer` supports i32, i64, u32 and u64. `Real` supports f32 and f64. `Complex` uses a `ComplexValue` with two f32 or two f64 components. The default widths are i64, f64 and two f64 components. The native [arithmetic](../src/domain.rs) and [conversions](../src/conversion.rs) do not require compute. All operations check overflow and reject non-finite results. Integer division requires an exact quotient.

With `deferred`, the executor selects a whole group before allocating scalars or tensors. Use `Slots::from(fields)` inside `specialize!`, or use the slots supplied by the real planner. Use `integers(manifest, I64)` for exact data. To request mixed widths enumerate the complete set of allowed assignments. A field keeps its representation for its lifetime.

```rust
let slots = Slots::from(fields);
let n = integers(fields.manifest(), I64).scalar()?;
let x = slots.scalar()?;
let y = (&n)
    .result_in(NewObject)
    .into_domain::<Real>()
    .into_representation::<Component>()
    .scalar_addition(&x)
    .finish()?;
```

In this snippet `Component` names the type introduced by `specialize!`.
Integer inclusion first targets f64. Both conversion steps must be exact. A value of 42 passes and 16,777,217 fails at the f32 conversion. Real to complex preserves component width. The reverse requires zero imaginary part. Real to integer requires a whole value in i64 range. No lossy conversion is enabled. The [scalar tests](../tests/scalars.rs) exercise failures and inspect the logical operations through the prepared plan.

Use `real!(1)` or `integer!(1)` for a literal in an arithmetic chain. Its first representation follows the typed operand. Unsuffixed decimal real literals parse directly at that width. Arithmetic methods never promote a typed operand. A declaration error is returned at `finish()`. Value-dependent errors occur at instantiation for an initial result, observation for a live result or execution for a state write.

```rust
let y = (&x).result_in(NewObject).scalar_addition(&real!(1)).finish()?;
let initial = y.at_initialization();
let step = fields.ordered(&mut x, |mut state| {
    (&mut state).result_in(ThisObject)
        .scalar_addition(&real!(3))
        .scalar_multiplication(&real!(2))
        .finish()
})?;
```

Retain the initial definition in the program. Each run captures its own baseline. A checkpoint restores that original result. A scoped update keeps the source identity and cannot change its type. The current scalar chains use the host executor. The concrete field type fixes one width. Preparation can choose among explicitly offered specializations as described below.

## Choosing a first representation

An [unbound real](../src/binding/policy.rs) admits **f64 only** by default. Omitting the selection and passing `Automatic` have identical effects. A faster implementation, available device or smaller memory grant cannot extend the eligible set. If only f32 would fit, preparation fails with the f64 storage requirement.

| Declaration on `Real::unbound()` | Widths admitted for preparation |
| --- | --- |
| Omitted or `.select_representation(Automatic)` | f64 |
| `.allow_representation(F32)` | f64 and f32, with selection by projected recurring cost |
| `.select_representation(Preferred(F32.key()))` | f32 when feasible, otherwise f64 with a reported fallback |
| `.select_representation(Required(F32.key()))` | f32 only |
| `.select_representation(Preferred(F64.key()))` | f64 only unless f32 is also explicitly allowed |

Naming a width explicitly authorizes it. Every requirement remains binding, including after another selection. Conflicting required widths fail before cost evaluation. Use separate policies for independent preparations. For groups sharing one plan, declare complete combinations.

Write the formula once as a [`RealProgram<R>`](../src/binding/program.rs). Its `Handles` type contains the typed fields and measurements needed by the caller. Validate shared model constraints before declaration. The [representation example](../examples/representation.rs) declares a scalar and a tensor on one site axis, both using the same `R`. The library builds each permitted specialization once and keeps its handles with the corresponding program.

```rust
let declaration = Real::unbound()
    .allow_representation(F32)
    .select_representation(Preferred(F64.key()))
    .declare(&model)?;

let selected = declaration.prepare(&context, estimate_recurring_ps)?;
match selected {
    PreparedReal::F32(plan) => {
        let values: Vec<f32> = evaluate(&plan, 2.0, [1., 2., 3.])?;
        assert_eq!(values, [7., 11., 15.]);
    }
    PreparedReal::F64(plan) => {
        let values: Vec<f64> = evaluate(&plan, 2.0, [1., 2., 3.])?;
        assert_eq!(values, [7., 11., 15.]);
    }
}
```

Inside either branch, `plan.handles()` supplies the original declarations. Bind inputs and call `plan.instantiate(inputs)?` or `plan.instantiate(&inputs)?`. The run uses ordinary typed observations. The prepared result can outlive the declaration. Repreparing the same declaration at the same width keeps its field identities and permits reuse of bindings. A local checkpoint belongs to one preparation. For restart, register the same [portable schema](#portable-checkpoints) on both preparations. Matching widths alone cannot establish compatibility. Callers using a fixed representation can keep their existing scalar and tensor declarations.

Each `Representation<D>` key identifies one exact Rust storage type within a domain. This distinguishes signed and unsigned integers even at the same width. The keys are local to a process. No value is converted when the owner obtains one. The [compute planner](https://github.com/dingyisun0101/staged-compute/blob/1ae2ead787db4bc28dc2aacd6d0c9ab509d57bcf/docs/CONTRACT.md#choosing-among-explicit-alternatives) checks placement and workspace constraints. It compares projected recurring costs only among eligible choices. Keep setup estimates separate from recurring work. If all preferences and costs tie, f64 wins. Use `resolution()` to inspect the plan, costs and exclusions before or after matching. For example, `real!(16_777_217)` cannot bind exactly to f32. That candidate fails before costing. A preference for f32 can then fall back to f64, while a requirement for f32 returns the literal error.

In the example, one scalar and two three-element tensor buffers need 56 bytes at f64 and 28 bytes at f32. The preferred f64 plan wins at 56 bytes. At 28 bytes, the default binding fails and the policy above can select the expressly admitted f32 option. Requiring f64 instead produces an error. Bind the chosen program through its own handles. A later value error cannot change that choice or select a different plan during execution.

The [precision tests](../tests/representations.rs) show why eligibility is a scientific input. Both widths represent 16,777,216 and 1 exactly. Their sum is 16,777,216 at f32 and 16,777,217 at f64. No cast is involved. General host arithmetic has no built-in cross-width timing table. The owner can supply projections or enable bounded calibration for a representative workload.

## Combining independent real groups

An error budget can permit either field to use f32 individually while ruling out f32 for both. When a plan has several groups, list **complete assignments** with [`Real::combinations()`](../src/binding/combinations.rs). It starts empty. List the all-f64 case too if it is acceptable. The library never constructs a combination by taking entries from different assignments.

Implement `RealProgram<(A, B)>` once for the formula. Each tuple position refers to the same group in every variant. Several operands that share one width can belong to a single group. The [combination example](../examples/combinations.rs) uses one group for each of two independently updated scalars.

```rust
enum Precision {
    Full(RealPlan<Pair, (f64, f64)>),
    NarrowX(RealPlan<Pair, (f32, f64)>),
    NarrowY(RealPlan<Pair, (f64, f32)>),
}

let declaration = Real::combinations()
    .allow_combination(Precision::Full)
    .allow_combination(Precision::NarrowX)
    .allow_combination(Precision::NarrowY)
    .select_representation(Preferred([F64.key(), F64.key()]))
    .declare(&Pair)?;

let selected = declaration.prepare(&context, estimate_recurring_ps)?;
```

Match `selected` once. Each variant supplies a `RealPlan` with the original typed handles, ordinary input binding and a `resolution()` report. The [tuple types](../src/binding/widths.rs) supply the ordered keys for selection and reporting. The API supports 2 through 12 groups. Rust checks the group count, real domains and branch input types. The model author is responsible for implementing the same computation and group ordering across variants.

- `Required` filters the list before any declarations. A missing required combination or an empty list returns `NoAlternative`. Duplicates and conflicting requirements also fail before any declarations.
- `Preferred` honors an available listed combination. A missing or infeasible preference appears in the report. Neither policy can authorize another combination.
- Omission and `Automatic` preserve earlier restrictions. Compute compares eligible complete plans under one grant, using recurring cost and then list order to break a tie. Shared setup work and dispatch to the selected variant happen outside the numerical loop.

The [tests](../tests/combinations.rs) start both fields at 16,777,216 and add one to each. After explicit widening of any f32 observations, the all-f64 sum is 33,554,434. Either mixed assignment loses one unit. With only 16 bytes, both fields would have to use f32, losing two units. The policy above fails under that grant. The application decides acceptable combinations before declaration. No numerical error bound is inferred from the inputs.

### Calibrating competing plans

Both real preparation interfaces accept a projected recurring cost in picoseconds per step, or `None` for a missing estimate. The [combination example](../examples/combinations.rs) attaches a lazy `Fixture` when declaring each typed program. It generates private inputs in the branch's original types and reads both fields at the end of each batch.

```rust
let budget = Calibration::new("host-example-v1", 1, 8, std::time::Duration::from_secs(2))?;
let context = ExecutionContext::declare()
    .memory_limit(24)
    .with_calibration(budget);
let selected = declaration.prepare(&context, |_, _| None)?;
```

With 24 bytes the two allowed mixed assignments fit. Each runs one warmup step and three measured steps, including observations. With 32 bytes the preferred all-f64 plan wins without trials. At 16 bytes no approved assignment fits and preparation fails before running any fixture. This small example checks the selection mechanism only.

When a comparison lacks complete estimates, [compute](https://github.com/dingyisun0101/staged-compute/blob/1ae2ead787db4bc28dc2aacd6d0c9ab509d57bcf/docs/CONTRACT.md#bounded-calibration-at-setup) measures all remaining contenders on the same basis or returns an error if the comparison cannot be completed. Inspect `plan.resolution().calibration` for the setup work and `assessments` for sample sources. The same declarations and configured context can reuse readings from the last successful comparison. Use a fresh calibration configuration after an external environment change.

### Freezing precision for an experiment

Independent calls to `declare(...).prepare(...)` can choose different assignments. Even the same sum can hide different rounding in individual fields. For a single workload or an open-ended experiment, call `prepare_for` on a `RealBinding` or `RealCombinations` policy. For a [declared sweep](#selecting-precision-across-a-sweep), pass the complete set of cases before freezing. The first successful preparation fixes all the widths together. A failed initial attempt leaves the choice open.

```rust
// The application supplies a stable experiment ID, model revision and group order.
let mut experiment = ExperimentPrecision::new("demo-42", "pair-v1", ["x", "y"])?;
let selected = policy().prepare_for(&mut experiment, &Pair, &context, |_, _| None)?;
let record = experiment.record()?;
// Save this record with the experiment before using selected.

// On another launch, read that same record and check the expected identifiers.
let mut restored = ExperimentPrecision::restore("demo-42", "pair-v1", ["x", "y"], &record)?;
let replay = policy().prepare_for(&mut restored, &Pair, &new_context, |_, _| None)?;
```

For a single group, pass a one-element array such as `["state"]`. Keep one owner for initial selection. The application or Workflow persists the [precision record](../src/binding/experiment.rs) and distributes it to workers. Use a new model revision when the formula or the meaning of a group changes. The caller supplies the mapping from names to group positions. Math cannot infer this mapping from the Rust types.

The UTF-8 record starts with `staged-math/real-precision/v1`, then the experiment ID, model revision and one ordered `name=f32` or `name=f64` line per group. Each line ends with LF. Labels must be nonempty and free of surrounding whitespace and control characters. Group names must be unique and cannot contain `=`. Restoration rejects mismatched identities or group order, unknown versions or widths, and missing or extra lines. Treat a missing record on replay as an error.

Every subsequent `prepare_for` checks the frozen assignment against current permissions and requirements before declaring it. Compute rechecks resources and placement. If any check fails, the choice stays fixed and preparation fails. A preference for a different width is reported as unmet. The estimator and calibration are skipped. Each launch gets fresh typed handles. Reuse the returned plan within a launch.

The record covers only real widths. Checkpoints still belong to one preparation. Bitwise replay also depends on the inputs, executable, hardware, providers, execution plan, resources, numerical environment and any stochastic specification.

Run the [example](../examples/combinations.rs) in two processes. The initial 24-byte grant requires a mixed assignment. Replay has 32 bytes and could fit two f64 fields. Both launches must print the same ordered field values, and only the first prints setup steps.

```sh
python3 tools/limited_run.py --record target/start.json -- cargo run --locked --features deferred --example combinations -- start target/pair.precision
python3 tools/limited_run.py --record target/replay.json -- cargo run --locked --features deferred --example combinations -- replay target/pair.precision
```

Choose a fresh path for a new experiment. The example refuses to overwrite the existing file.

### Selecting precision across a sweep

When the workloads are known, call `prepare_sweep_for` on a single-width or combination policy. Supply a nonempty slice of `SweepCase` values. Each carries a reference to its model, the case's execution context and a positive expected total step count including repeats. Use the same model type, group order and permission list across the experiment. Model parameters, shapes and grants can vary.

```rust
let mut experiment = ExperimentPrecision::new("sweep-42", "pair-v1", ["x", "y"])?;
let cases = [
    SweepCase::new(&Pair, &roomy, 10),
    SweepCase::new(&Pair, &tight, 100),
];
let sweep = policy().prepare_sweep_for(&mut experiment, &cases, |_, _, _| None)?;
let record = experiment.record()?;
// Persist the record before executing sweep.cases in the chosen schedule.
```

The [compute planner](https://github.com/dingyisun0101/staged-compute/blob/1ae2ead787db4bc28dc2aacd6d0c9ab509d57bcf/docs/CONTRACT.md#one-choice-for-a-declared-sweep) excludes a width assignment everywhere if even one case cannot declare or prepare it. A preference applies among common feasible choices. The estimator receives the zero-based case index, width key and actual plan. Return comparable picoseconds per step, or `None` for missing projections. Cases still requiring comparison need their own representative fixtures and calibration budgets. The planner minimizes the sum of each case's recurring cost times its step count, preserving the policy's tie order. Preparation and calibration time stay outside that total.

`sweep.choice` gives the shared key. `sweep.total_ps` gives the projected total when available. Each entry in `sweep.cases` carries the corresponding model's typed handles and resolution report in input order. Expected steps only weight planning. The application controls execution. The [single-width tests](../tests/representations.rs) cover incompatible literal and memory constraints. The [combination tests](../tests/combinations.rs) reverse case order and check each plan's own arithmetic.

The first successful sweep freezes its choice. An empty intersection, conflicting preferences or failed comparison leaves the experiment unresolved. On replay, restore the record and call `prepare_sweep_for` again. Every case must admit the frozen choice. Failure leaves the record unchanged. The application keeps the case definitions, grants and step counts in its experiment manifest. The precision record contains the ordered widths and their identifiers only.

Run the [two-case example](../examples/combinations.rs) across launches. Initial grants of 32 and 24 bytes exclude the preferred all-f64 assignment. The second process has 32 bytes in both cases and reproduces the same mixed assignment without trials.

```sh
python3 tools/limited_run.py --record target/sweep-start.json -- cargo run --locked --features deferred --example combinations -- sweep start target/sweep.precision
python3 tools/limited_run.py --record target/sweep-replay.json -- cargo run --locked --features deferred --example combinations -- sweep replay target/sweep.precision
```

## Randomness

Simulation inputs and stochastic steps use [indexed randomness](RANDOM.md) exclusively. The next draw follows from the declared event coordinates. Preserve the model's accepted state and logical coordinates for continuation. Replay rejects unsupported generator identities and versions. Keep case and replicate IDs stable across sweep order, worker placement and retries. Each stream assignment is explicit. A shared numerical representation across cases creates no shared randomness. Save the stream record alongside the precision record. Use separate disposable inputs for calibration.

Paired comparisons require identical final sample bits. Register a typed sampler per purpose, bind it before preparation and apply its placement rule to the operation that generates the sample. The selected provider must use the checked host sampler or CUDA function. Paired normal draws fix one native transform and numerical environment. An operation consuming already sampled values can run elsewhere. Independent streams, portable indexed samplers and standalone direct seeds retain their placement freedom.

## Portable checkpoints

Use the [compute checkpoint interface](https://github.com/dingyisun0101/staged-compute/blob/1ae2ead787db4bc28dc2aacd6d0c9ab509d57bcf/docs/CONTRACT.md#portable-checkpoints) on a prepared plan. For a typed real plan, access the selected compute plan through `plan.resolution().plan`. Register each scalar or tensor through its `field()` handle. Register retained initial results separately. Use stable names for roles and preserve ordered axes, domain meaning, model parameters, sampler and environmental compatibility in the model revision. Restore the experiment's precision choice before preparing the destination. No representation conversion is allowed.

The [indexed walk](../examples/checkpoint.rs) checkpoints 17 positions, the next step, a resolved seed and the initial origin. A fresh process resumes after step 19 and advances to step 64. The final archives include the completed count and all saved values. Compare them byte for byte using a fresh path.

```sh
python3 tools/limited_run.py --record target/walk-build.json -- cargo build --locked --features deferred --example checkpoint
target/debug/examples/checkpoint reference > target/walk-reference.bin
target/debug/examples/checkpoint save target/walk-saved.bin
target/debug/examples/checkpoint resume target/walk-saved.bin > target/walk-resumed.bin
cmp target/walk-reference.bin target/walk-resumed.bin
```

For an explicit provider change, use [verified migration](https://github.com/dingyisun0101/staged-compute/blob/1ae2ead787db4bc28dc2aacd6d0c9ab509d57bcf/docs/CONTRACT.md#verified-migration-between-providers) on both preparations. Use the [indexed migration contract](RANDOM.md#verified-migration) if the resumed model generates random samples. The v1 checkpoint and local restore keep their existing restrictions.

## Tensor arithmetic

A [tensor](../src/tensor.rs) has one compute field. Its ordered axes determine its rank and extents. `slots.tensor([&rows, &columns])?` uses the resolved width. Bind a flat array with the last axis varying fastest. For a source carrying its own shape, use `inputs.bind_shaped(tensor.field(), shape, values)?` to check every extent.

The [tensor example](../examples/tensor.rs) computes the average of two measurements in different site orders. Entry i of the permutation gives the source index for output site i.

```rust
let average = (&y)
    .result_in(NewObject)
    .align_axis(0, &sites, [2, 0, 1])
    .tensor_addition(&x)
    .scalar_division(&real!(2))
    .finish()?;
```

The four `tensor_*` arithmetic methods work element by element. Each corresponding axis must have the same identity, including in a scoped update. Reuse the declaration or clone its handle. Equal lengths are insufficient. A new result can explicitly align one axis with a bijection over its full extent. The plan records the operation and the kernel uses the permutation directly. A `scalar_*` method applies one scalar across all entries. There is no implicit broadcasting between tensors.

Inspect the ordered axes with `chain.axes()` before finishing. A completed new result is a compute measurement that returns an independent row-major vector. An update through `ThisObject` keeps its axes and numerical type. All elements must succeed for the step to publish. The [tensor tests](../tests/tensors.rs) cover ownership, permutation, exactness, failed writes and checkpoint replay.

Use `tensor.check_alignment(other)?` to check all ordered axis identities once at declaration. A custom operation owner can consume an authorized `TensorState` with `into_compute()` inside a transition. This preserves the original identity, element type, placement policy and write scope. The owner must check axis relationships before lowering, enforce domain and law constraints in the kernel and reject failures before publication. The conversion gives no additional authority over an immutable tensor or borrowed view. Ordinary mathematical expressions retain their existing checks.

## Vector and matrix roles

Use `Vector::from_tensor` or `Matrix::from_tensor` to move a tensor into an owning role. Use `tensor.as_vector()?` or `tensor.as_matrix()?` for a checked read-only view. Vector roles require rank one and matrix roles require rank two. Both preserve the original field and share one input binding with it.

```rust
let product = left.as_matrix()?
    .result_in(NewObject)
    .matrix_multiplication(&right.as_matrix()?)
    .finish()?;
```

Matrix multiplication requires a shared identity for the left column and right row axes. The result takes its rows from the left and columns from the right. The host implementation accumulates each dot product from its first term in increasing inner index order, using the declared width. It evaluates the left expression on demand, so nested products may repeat work. These general operations have no device provider or sustained timing qualification yet.

## Open and periodic space

The native [Cartesian geometry](../src/geometry.rs) needs no compute or physics dependency. `CartesianSpace<D>` takes binary64 points in component order. Use one consistent unit and a positive dimension. Open space has no bounds. A periodic box repeats along all D Cartesian axes, each with its own finite, positive period.

```rust
let open = CartesianSpace::<2>::open()?;
let cell = CartesianSpace::periodic([10.0, 12.0])?;
let (a, b) = ([9.0, 1.0], [2.0, 9.0]);
assert_eq!(open.displacement(a, b)?, [-7.0, 8.0]);
assert_eq!(cell.displacement(a, b)?, [3.0, -4.0]);
assert_eq!(cell.distance(a, b)?, 5.0);
```

The displacement points from the first argument to the second. For each periodic component with length $L$, reduce each coordinate to $(-L/2,L/2]$ and choose the nearest image of the second point. At a half-period tie, keep the sign of the difference between those representatives. This preserves opposite directions when swapping distinct endpoints. Coincident periodic images yield positive zero. Coordinates may span many periods. The operation leaves the input positions unchanged.

The implementation checks finite inputs and returns an error if the requested result overflows. It retains the subtraction residual when choosing between close images. Distance follows the [versioned binary64 rule](#cartesian-distance-v1) in axis order. Neither operation allocates a neighbor list or tracks an image across calls. The caller chooses the physical cutoff and any history-dependent displacement rule.

Providers can read the validated side lengths through `space.periods()`. With the `cuda` feature, [`GEOMETRY_CUDA`](../src/geometry.cu) supplies `staged_geometry_v1::displacement<D>(from, to, periods, out)`. Pass a null period pointer for open space. Check finite coordinates at the owning boundary. The function returns false for an overflowing open difference, which is outside any finite radius. For geometric neighbors apply `DISTANCE_CUDA` to a complete displacement. The device nearest-image operation preserves the sign of a half-period tie and the low part of a rounded subtraction.

The [geometry tests](../tests/geometry.rs) compare ordered pairs against integer image enumeration for periods 1 through 13. They cover exact ties, both sides of a rounded tie, tiny gaps, translations, extreme magnitudes and invalid inputs.

### Cartesian distance v1

`CartesianSpace::distance`, direct pair traversal and indexed pair traversal use [the same implementation](../src/distance.rs). Start at positive zero and evaluate $r_{j+1}=\operatorname{RN}_{64}(\sqrt{r_j^2+d_j^2})$ for each displacement component $d_j$ in axis order. Each pair of squares and its square root define one real result rounded to nearest binary64 with ties to even. Keep the rounded length for the next component. Consequently a three-component result can differ from a single rounding of the full norm. A non-finite length raises `GeometryError::Overflow` in the distance query and lies outside any finite search radius. Membership includes equality with the rounded distance.

```rust
use staged_math::{CartesianSpace, DISTANCE_VERSION, PairMode};
let open = CartesianSpace::<2>::open()?;
let points = [[0.0, 0.0], [1.0, 5.0]];
let r = f64::from_bits(0x4014_6565_5f12_2ff6);
assert_eq!(DISTANCE_VERSION, "cartesian-distance-v1");
assert_eq!(open.distance(points[0], points[1])?, r);
assert_eq!(open.neighbors(&points, r)?.pairs(PairMode::Unordered).count(), 1);
assert_eq!(open.neighbors(&points, r.next_down())?.pairs(PairMode::Unordered).count(), 0);
```

**Rounding** · For each pair, take the larger magnitude $x$ and the smaller $y$. Use the spacing $u$ at $x$, with the minimum normal spacing for subnormals. Write $x=Xu$ and $y=Yu/2^g$ with integer significands and nonnegative exponent gap $g$. At $g\ge 27$, $(Y/2^g)^2<2^{52}\le X$. The length is below the midpoint $X+1/2$ in these units. Return $x$.

For smaller gaps use a scaled square root to estimate the grid position. Compare the exact squared length in half units, $4X^2+4Y^2/2^{2g}$, with the squared midpoints on either side. These boundaries are integers even where the spacing doubles. The integer part takes at most 109 bits. A single bit records any discarded fraction so a value just above a midpoint cannot appear tied. Adjust the estimate until it lies in the correct rounding interval. The [host tests](../tests/distance.rs) include both tie directions, subnormals, exponent transitions, overflow and the three-axis order.

**Providers** · With the `cuda` feature, `DISTANCE_CUDA` supplies the [device function](../src/distance.cu) `staged_distance_v1::length<D>(delta)` for a positive component count and a finite displacement. Keep subnormal handling enabled. Check for overflow before returning a public length. Providers must preserve displacement and component order as well as the radius comparison.

**Replay** · Record `DISTANCE_VERSION` in the numerical identity of each model using distances or neighbor selection. The previous platform library fold could give different bits at an inclusive cutoff. Use a new checkpoint identity for this change. To reproduce the historical fold, use the recorded revision and environment of the original run.

### Following a particular image

The nearest image can change when a separation passes half the box length. To follow a particular image, call `nearest_image(from, to)` once at the initial positions. Its signed integer vector $n$ translates the second point relative to the first. The operation `displacement_in_image(from, to, n)` evaluates $b - a + n L$ component by component, with the supplied positions $a,b$ and periods $L$.

For unwrapped motion keep $n$ fixed. If coordinates wrap, supply signed counts $c_a,c_b$ of the periods removed from the two positions since the previous state. The operation `image_after_crossings(n, c_a, c_b)` returns $n+c_b-c_a$. Counts can span multiple boxes. No position difference alone can determine these counts. Use one convention consistently to avoid counting a crossing twice.

```rust
let cell = CartesianSpace::periodic([10.0])?;
let image = cell.nearest_image([9.0], [1.0])?;
let unwrapped = cell.displacement_in_image([9.0], [12.0], image)?;
let wrapped_image = cell.image_after_crossings(image, [0], [1])?;
assert_eq!(cell.displacement_in_image([9.0], [2.0], wrapped_image)?, unwrapped);
```

Image selection checks the whole turns of each input and the relative offset against the signed 64-bit range. Evaluation and updates require the relative offset to convert exactly to binary64. The update combines the signed counts in a wider integer before testing the result. Open space accepts zero images and zero crossings. These operations return values without modifying the input state.

## Unordered and directed neighbors

The [native neighborhood](../src/neighbors.rs) borrows positions in logical point order. The inclusive radius must be finite and nonnegative. Distinct points can coincide. A point never pairs with itself. Each pair uses the selected Cartesian geometry, including the nearest image in a periodic box.

For independent force rows, `Neighborhood::incident(i)` yields the unordered neighbors of point `i` in ascending partner order without scratch. It returns `None` for an invalid point and an empty iterator for a valid isolated point. Each row retains the canonical displacement even when the point is the second endpoint. Visiting every row computes each unordered contact twice and permits disjoint writes without changing the order of additions at either endpoint. The [row checks](../tests/neighbors.rs) cover periodic ties, signed zeros and overflowing open-space differences.

```rust
use staged_math::{CartesianSpace, PairMode, PairWorkspace};

let cell = CartesianSpace::periodic([10.0])?;
let points = [[0.5], [9.5], [4.0]];
let view = cell.neighbors(&points, 1.0)?;
let mut work = PairWorkspace::new(points.len())?;
for hit in view.indexed_pairs(PairMode::Directed, &mut work)? {
    let [source, target] = hit.pair.endpoints();
    // Apply the law independently for each source and target.
}
```

| Mode | Output for logical indices 3 and 7 | Key behavior |
| --- | --- | --- |
| `PairMode::Unordered` | One record, 3 then 7 | Swapping the indices gives the same key. |
| `PairMode::Directed` | 3 to 7, then 7 to 3 | Reversing the indices gives a different key. |

The mode is part of key equality. `mode.pair(i, j)` constructs a key without searching and returns `None` for equal endpoints. The key identifies endpoints within the supplied point set. Connection IDs and physical eligibility belong to the caller. Each directed match uses one distance evaluation for both orientations. The displacement points from the source to the target.

The direct iterator `view.pairs(mode)` visits all pairs with constant scratch. The indexed iterator rebuilds a sorted first-axis projection and finds the direct interval plus disjoint wrapped intervals. Each candidate row is sorted by logical partner index. Both paths visit increasing index pairs with the smaller index first, followed immediately by the reverse orientation in directed mode. The iterator borrows the current positions and emits matches without storing a complete pair list.

Use `PairWorkspace::storage_bytes(points)` to budget the sorted projection and a row of at most `points.saturating_sub(1)` indices. Create the workspace once per concurrent indexed traversal. Its projection and row buffers use linear storage. Reuse them for the same point count after motion and changes to the radius or geometry. Crowding along the first axis can still require checking every pair. The [native checks](../tests/neighbors.rs) compare both modes with integer all-pairs enumeration, including moving points, cutoff ties, periodic coincidences and radii larger than a period.

## Ranked pair matching

The [native matcher](../src/matching.rs) consumes a ranked slice of pair occurrences, most preferred first. Supply one `DegreeLimits` per logical vertex. Each occurrence takes one incident site at each endpoint. A directed occurrence also takes one outgoing site at its source and one incoming site at its target. Repeated keys represent distinct occurrences. The result has one flag per input in the same order.

```rust
use staged_math::{DegreeLimits, MatchingRule, PairMatcher, PairMode};

let edge = |a, b| PairMode::Unordered.pair(a, b).unwrap();
let ranked = [edge(1, 2), edge(0, 1), edge(2, 3)];
let limits = [DegreeLimits::incident(1); 4];
let mut matcher = PairMatcher::default();
assert_eq!(matcher.select(MatchingRule::Priority, &limits, &ranked)?,
           &[true, false, false]);
assert_eq!(matcher.select(MatchingRule::MaximumCardinality, &limits, &ranked)?,
           &[false, true, true]);
```

`Priority` accepts each occurrence that fits when visited. `MaximumCardinality` first maximizes the number accepted. Among sets of that size, the first differing rank wins by inclusion. In both cases the caller supplies the complete ranking, including any tie rule. Changing the ranking can change the answer.

Priority takes linear time in the number of vertices and occurrences. Both paths reuse linear storage. Only the exact path can require [general graph matching](../src/blossom.rs). Each candidate starts as two internally matched sides. Each endpoint offers at most as many slots as its degree. Source sides can use a prefix of these slots and target sides a suffix. For any feasible assignment, sources can occupy the first slots, targets the last and unordered sides the remainder. Augmenting paths keep every side matched, so each pair either occupies both endpoints or stays internal. Each augmentation increases the number of selected pairs by one.

If the greedy set has optimal size it already wins every tie. Otherwise, keep a maximum solution and visit the ranks in order. When the solution omits an available occurrence, try fixing it and solve the remaining suffix up to the required count. This may require several matching searches per call. Reusing buffers saves allocation work while the searches remain a recurring cost. The [subset checks](../tests/matching.rs) independently verify both the count and the full ranked mask.

### Fixed matching storage

For a fixed grant, query `PairMatcher::storage_bytes(rule, vertices, pairs)` and construct `PairMatcher::bounded(rule, vertices, pairs)` once per run. The byte count covers the numerical tables at their declared maxima. Count occurrences, including repetitions. The priority path reserves one degree table and the result mask. Maximum cardinality also needs a trial mask, vertex buckets, two sides per occurrence, at most two slots per occurrence and graph scratch for at most four nodes per occurrence. Exact selection can use the priority rule without additional storage.

The bounded matcher rejects an unsupported rule or oversized input before changing its buffers. A rejected call leaves it usable. The default matcher retains on-demand growth. Both constructors work without compute. A deferred operation can include the checked byte count in its [host workspace](https://github.com/dingyisun0101/staged-compute/blob/412a5f840ddf23ce06754442507a48bc7d9c8270/docs/CONTRACT.md#per-run-host-workspaces).

## Paired integration

For a pair of vectors x and v the first method supports x′ = v and v′ = f([x_left, x, x_right], p), with one scalar parameter p per run. Every intermediate stage uses its own current values. A missing neighbor repeats the endpoint at that stage. Reconstructing the intermediate triples needs at most five input sites. The implementation computes the two final values together in one paired dispatch and checks them for finiteness before publication. The acceleration function must be pure. Time-dependent and velocity-dependent acceleration require other methods.

`sum_sites` receives the same local triple, the second vector's site value and the scalar parameter. It uses `sum_tree` to reduce groups of 256 with zero padding and fixed strides from 128 down to 1. It repeats that rule over the partial sums. A stack traversal avoids an array of all per-site contributions. A live measurement observes the current state. Use `at_initialization()` and retain that measurement in the program for an independent initial value.

The paired RK4 method uses binary64. See the [target design](https://github.com/dingyisun0101/staged-compute/blob/e3b0be26b6d0375f9cf4ab8f80b196b8d83853a9/docs/MATH-DESIGN.md).

The CUDA feature also exposes [`REDUCE_CUDA`](../src/reduce.cu) for another operation owner to use the same 256-lane tree as `sum_tree`. Supply zero in unused lanes, reduce adjacent groups and repeat with their partial sums. The RK4 and BAOAB sources already include this helper.

The optional `parallel` feature enables the compute pool for paired writes. Each tile sees the full immutable fields and writes only its own output interval. The finite check runs inside that loop. The optional `cuda` feature exposes [the device arithmetic](../src/rk4.cu) for operation owners to assemble with their own force and site term. The owner supplies a checked provider with a fixed kernel ABI. Both paths preserve the endpoint rule and the 256-lane reduction order. The CUDA source adapts the independent [W01 kernel](https://github.com/dingyisun0101/staged-physics/blob/26231f6d46fe476a4199a36c82d028496d4bf8b3/verification/w01/src/spring.cu). The CPU tile structure follows its [CPU counterpart](https://github.com/dingyisun0101/staged-physics/blob/26231f6d46fe476a4199a36c82d028496d4bf8b3/verification/w01/src/cpu.rs). A device implementation must check its failure flag after every submitted block.

For one pure paired transition, the compute pool can assign up to 4,096 outputs and eight steps per tile. Each step extends the dependency radius by two. The worker reads overlapping input windows, shrinks its active interval by the consumed halo and writes only its assigned outputs. It uses two pairs of stack arrays with capacity for 4,128 doubles each. Serial runs directly traverse the whole domain one step at a time. Both paths share intermediate derivatives for groups of 128 adjacent outputs within each step.

The CUDA step launches 256 threads for **254** outputs. The first and last lane supply a neighboring middle stage. All lanes reach the shared-memory barrier before any exits. Launch enough blocks to cover the full output interval using this stride. The reduction still uses 256 terms per block. Neither path changes the order of additions for an individual output.

## BAOAB splitting

The [native method](../src/baoab.rs) accepts a pure nearest-neighbor acceleration and a full-interval bath map. Call `Baoab.prepare(dt)?` once for a finite positive binary64 interval with a representable positive half. The [BAOAB order](https://docs.lammps.org/stable/fix_baoab.html) is a half velocity kick, half position drift, full bath, half position drift and final half velocity kick. Missing neighbors repeat the current endpoint. The final kick waits for all new positions. The two drift additions stay separate, including when the bath is the identity.

Use `advance` with independent input and output slices. The bath receives a global site index and the incoming velocity. Supply its output as `Some(value)` or reject that stage with `None`. The two passes use the output slices as workspace. Discard both outputs on failure. The mathematical layer assigns no masses, energies, relaxation rates or units.

With `tensor`, call `transition` on the prepared method with two aligned vectors, a read-only scalar parameter, an [indexed event sequence](RANDOM.md#indexed-vector-transitions), an acceleration law and a bath callback. The callback receives the incoming velocity and one registered binary64 standard normal. The transition uses component zero. All sites read the same old event number, each at its own index. Each successful invocation advances that number once. An exhausted counter or failed stage prevents publication of the whole step.

The [tests](../tests/baoab.rs) check new endpoint forces, shape and time errors, sampler admission, large integer event coordinates and rollback. The host callback remains available without CUDA. With the CUDA feature, `BAOAB_CUDA` supplies [two device passes](../src/baoab.cu) and [fixed-order sums](../src/sums.cu). The operation owner provides the acceleration, bath and site energy functions, plus a checked binary64 normal in sampler slot zero. Supply an exact u64 seed and a device pointer to the next event. Check counter exhaustion before dispatch. Launch both passes in order on one stream. Only the last kick increments the counter. A nonzero error flag invalidates the complete batch.

## Typed scalar laws

A [law](../src/law.rs) describes a pure scalar function of one sample. Its argument is either an unsigned 64-bit word or a binary64 real. The output is binary64. The standalone API needs no compute backend. Use an exact bit test or a same-type comparison to select a real branch. No arithmetic operator converts a word to a real.

```rust
use staged_math::law::Law;
let word = Law::<u64>::input();
let sign = word.bit::<63>().select(1.0, -1.0).finish().unwrap();
assert_eq!(sign.evaluate(1 << 63), Some(1.0));
let x = Law::<f64>::input();
let centered = x.scalar_multiplication(2.0).scalar_subtraction(1.0);
assert_eq!(centered.finish().unwrap().evaluate(0.75), Some(0.5));
```

The four scalar arithmetic methods use the same checked numerical operations as field expressions. An operand can be a binary64 constant or a real expression over the same argument. Reusing the argument reads the same sample. Finish rejects non-finite constants in both branches. Execution checks the input and each evaluated intermediate. Only the selected branch executes. A later comparison cannot hide an earlier overflow.

Rust specializes the expression type into native arithmetic. With the CUDA feature, a provider calls `cuda_source()` on the finished law during preparation. The emitted function takes the exact sample type and a sticky error flag. It uses the same expression order, branches and binary64 constant bits. Compile with contraction disabled, precise division and preserved subnormals. Check the flag at completion and discard a failed batch. [Native checks](../tests/laws.rs) cover exact high and low bits, branch evaluation and error handling.

## Spectral and linear solves

Use `conjugate_gradient` for a fixed symmetric positive-definite operator.
The callback overwrites the entire output. Starting from zero, the solver
tracks the recursive residual and tests the final iterate independently with
`||b - Ax||₂ <= max(atol, rtol * ||b||₂)`. Inspect `converged` even after a
successful call. A nonpositive curvature or invalid arithmetic returns an error.
With `linear-algebra`, `linear::symmetric_eigenpairs` takes a finite, exactly
symmetric f64 matrix in row-major order. Check residuals and subspaces for
repeated eigenvalues. Either sign of a unit eigenvector is valid.

With `fourier`, call `resolve(fields, n, normalization)` to create a `fourier::FourierPlan` or `RealFourierPlan` per
working lane and reuse the scratch. The forward sign is negative and the
forward scale is one. Choose `Normalization::Inverse` for a unit round trip
or `Unnormalized` for a gain of N. Real transforms use N/2 + 1 complex bins
with integer division. They can overwrite input. Discard working buffers
after errors. The optional `fourier::transform` builds one host transition
on a rank-one complex field with private run scratch and transactional output.

## Discrete models

Enable `discrete` for integer labels and independently typed counts. Establish
the histogram once with `label_counts` or `validate_label_counts`, then use
`replace_label` for checked individual edits. A repeated assignment is a no-op.
`WeightedIndex` maps an integer rank in [0, total) to an ordinal in logarithmic
time. The optional excluded ordinal keeps its stored mass. Event sampling
requires the remaining mass to fit u64. Zero remaining mass yields no selection.
Rebuild derived scratch from authoritative counts on each retry or restart.

`NeighborGraph` accepts simple undirected edges and sums selected contributions
in input order. `DegreeMean` divides by all incident edges, including inactive
neighbors. Isolates yield zero. `SpatialIndex` bins open-domain points for
candidate enumeration. Apply the model's distance and eligibility tests
separately. Use `CartesianSpace` for periodic boundary geometry.

The [consumer tests](../tests/consumers.rs) compare results with direct sums,
expanded integer populations, brute-force pairs and analytic spectra.

## Ordered field programs

A periodic three-site operator reads an immutable input with shape [sites] or [sites, columns]. It applies the supplied map to the left neighbor, center and right neighbor in each independent column. The site axis wraps. The pointwise form reads only the current cell.

For several components, `site_model!` generates a `stencil::Rule` and named records in a `real_module!`. The [transport example](../examples/transport.rs) shows the complete call. Every site reads the old left, center and right records in one column and returns the whole replacement record. The boundary is `Periodic` for wrapping or `Clamp` to repeat an endpoint. A single site supplies all three records. Initialize one vector per component with offset `site * columns + column`. Supply the manifest binding and `[sites, columns]` together. A snapshot borrows named planes from one observation.

Use pure arithmetic with addition, subtraction, multiplication, division and negation. The executor can evaluate the rule on native values for every site or trace it once on symbolic values for a CUDA block. The rule must give the same arithmetic for both representations. Side effects, random draws, access to global state and branching on site values are outside this contract. The CUDA provider preserves coefficient bits and disables fused multiply-add contraction. It keeps two buffers on the device between observations. Nonfinite initial values and named coefficients fail preparation. A nonfinite output fails the current host step or invalidates the resident run at the next block check.

One spectral step executes a nonempty list of operations on a rank-one complex double field. Multiply acts elementwise using an immutable same-length factor. Forward uses the unscaled negative-exponent DFT. Inverse uses the positive exponent and scales by the reciprocal length. The order, including normalization before subsequent products, is part of the declaration. Nonfinite results fail the step. An optional CUDA implementation keeps the signal and immutable factors on the first visible GPU. It uses CUDA 12 NVRTC, double-precision cuFFT and a check after each block. A failed device batch invalidates the run. Select placement with the execution context, then inspect the confirmed steps.

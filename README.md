# staged-math

The default build provides standalone mathematical operations and controls arithmetic order. The consumer supplies its equations. Enable `deferred` for typed expressions and `tensor` for axis-aware fields.

```toml
[dependencies]
staged-math = "0.6.2"
```

Compose pointwise complex multipliers and forward or inverse Fourier transforms with `spectral::program`. Ordered CPU transitions and an optional CUDA block share the same operation list. Use `stencil` for a pointwise field update or a periodic three-site operator. The `cuda` feature also exposes driver discovery and library probes. Deferred models use staged-compute 0.5.1.

With `deferred`, declare inputs once using `parameters!`. A call to `input.resolve(fields)?` rounds all `Real` values for the workflow precision and preserves exact counts and choices. Check physical constraints in the model. A conversion error identifies the offending field.

```rust
staged_math::parameters! {
    #[derive(Clone)]
    struct Settings { step: Real, steps: usize, method: String }
}
```

For a nearest-neighbor update use `site_model!` inside a `real_module!`. Write the equation once on named records. At simulation time supply the binding, grid dimensions and edge policy. The [transport example](examples/transport.rs) advances two columns on the CPU or on CUDA.

```sh
cargo run --locked --features deferred --example transport
cargo run --locked --features cuda --example transport -- --single --gpu
```

See the [field and transform example](examples/spectral.rs) and [numerical contract](docs/CONTRACT.md#ordered-field-programs).

Upgrading from 0.3.0 requires changes to the API and feature selection. See the [release notes](CHANGELOG.md).

| Feature | Available operations |
| --- | --- |
| Default | Checked arithmetic and exact conversions, [open and periodic geometry](docs/CONTRACT.md#open-and-periodic-space), [unordered and directed neighbors](docs/CONTRACT.md#unordered-and-directed-neighbors), [ranked pair matching](docs/CONTRACT.md#ranked-pair-matching), indexed random draws, matrix-free conjugate gradients, native RK4, [BAOAB](docs/CONTRACT.md#baoab-splitting) and fixed-order reduction without a runtime dependency |
| `fourier` | [Reusable real and complex transforms](docs/CONTRACT.md#spectral-and-linear-solves), including complex field updates with `deferred` |
| `linear-algebra` | Symmetric eigenpairs in ascending order |
| `discrete` | [Exact histograms and weighted draws](docs/CONTRACT.md#discrete-models), sparse cells and weighted neighbor reductions |
| `deferred` | Typed scalars, live and initial expressions and scoped updates |
| `tensor` | Axis alignment, tensor arithmetic, vector and matrix roles, matrix products, paired RK4 updates, indexed BAOAB steps and reductions |
| `parallel` | Tiled execution through a granted compute pool |
| `cuda` | Resident site stencils, complex spectral programs with `fourier`, device arithmetic for registered paired implementations, [Cartesian distance](docs/CONTRACT.md#cartesian-distance-v1) and indexed random sampling source |

All simulation randomness is [indexed by logical event](docs/RANDOM.md). The same seed and event coordinates reproduce the same draw directly, regardless of call order. Independent cases choose their own placement. Paired cases share bitwise-identical final samples for matching logical events under the recorded sampling contract and a fixed numerical environment. The [standalone example](examples/random.rs) saves and replays a paired normal sampler across launches.

A managed model gets all its field types in one step. The host selects precision from the study before the model allocates anything.

```rust
use staged_math::{Slots, Axis, Result, compute::{Executor, specialize}};

fn prepare(ctx: &dyn Executor, axis: &Axis) -> Result<usize> {
    specialize!(ctx.manifest(), |fields, Component| {
        let slots = Slots::from(fields);
        let scale = slots.scalar()?;
        let signal = slots.vector(axis)?;
        Ok((1 + signal.axis().length()) * size_of::<Component>())
    })
}
```

See the [tensor](examples/tensor.rs) and [spectral](examples/spectral.rs) examples. Set `PRECISION=f32` to run either with single precision. `CoordinateSpace` and `PairBuffer` accept the same component type for geometry. Binary64 retains its versioned distance algorithm. Binary32 uses a native hypot fold.

An unbound `Real` uses f64 unless another width is explicitly allowed. For a formula with multiple permitted widths, declare it once and match on `PreparedReal` after preparation. The [representation example](examples/representation.rs) binds and observes concrete types in each branch and checks that a tight memory grant cannot weaken the default. For multiple groups in one plan, [list complete precision combinations](examples/combinations.rs). A preference, memory limit or projected speedup cannot authorize an unlisted combination. If projections are missing, [bounded calibration](docs/CONTRACT.md#calibrating-competing-plans) can compare eligible combinations once using separate representative inputs.

For a [declared parameter sweep](docs/CONTRACT.md#selecting-precision-across-a-sweep), call `prepare_sweep_for` with all case models, resource grants and expected step counts. The selected widths must fit every case. Each case gets its own typed plan.

Use [`ExperimentPrecision`](docs/CONTRACT.md#freezing-precision-for-an-experiment) to keep one ordered choice of real widths across launches. Save the record before running the experiment. Replay checks that the choice is still permitted and feasible, and fails if it cannot be used.

The [portable checkpoint example](docs/CONTRACT.md#portable-checkpoints) compares an uninterrupted indexed walk with one resumed after a process restart. Both paths preserve the original measurement, random coordinates and exact field bits.

The [tensor example](examples/tensor.rs), [scalar tests](tests/scalars.rs) and [paired integrator tests](tests/paired.rs) show both destinations. Use `NewObject` for a read-only definition and `ThisObject` within a transition to advance its receiver. Each chain ends with one `finish()`. Every conversion between mathematical domains or numerical representations must be explicit. General arithmetic runs on the host. The paired RK4 integrator additionally supports parallel and CUDA implementations.

See the [mathematical contract](docs/CONTRACT.md). The [previous workspace](legacy/README.md) remains available for reference and is excluded from this build. The new crate has no physics or Workflow dependency.

Run checks from this directory with the pinned Rust toolchain.

```sh
python3 tools/limited_run.py --record target/native.json -- cargo test --locked
python3 tools/limited_run.py --record target/deferred.json -- cargo test --locked --features deferred
python3 tools/limited_run.py --record target/tensor.json -- cargo test --locked --all-features
python3 tools/limited_run.py --record target/alignment.json -- cargo run --locked --features tensor --example tensor
python3 tools/limited_run.py --record target/width.json -- cargo run --locked --features tensor --example representation
python3 tools/limited_run.py --record target/combinations.json -- cargo run --locked --features deferred --example combinations
python3 tools/check_docs.py
```

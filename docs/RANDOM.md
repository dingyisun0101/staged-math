# Indexed randomness for experiments

The default build supports standalone IndexedSplitMix64 v1. An experiment assigns each declared case and replicate a seed once. The seed and the logical event determine each sample. Kernels need no mutable global generator or worker-local stream.

## Declare the relationship between cases

```rust
use staged_math::random::{ExperimentRng, Purpose, Stream};

let experiment = ExperimentRng::splitmix64_v1(17, [
    Stream::paired("control", 0, "comparison"),
    Stream::paired("variant", 0, "comparison"),
    Stream::independent("reference", 0),
], [Purpose::named("chain.force.v1")])?;

let saved = experiment.record();
let noise = experiment.purpose("chain.force.v1")?;
let rng = experiment.stream("variant", 0)?;
let step = rng.at(12, noise);
let sample = step.event(42, 0).standard_normal_f64();
```

- **Independent** uses the case identifier and replicate. Reordering or adding unrelated cases preserves the original seeds. Choose stable identifiers that survive changes to dispatch and partitioning.
- **Paired** uses the comparison group and replicate. Control and variant share corresponding random words. They may produce different trajectories. Keep the meaning of each event aligned across cases. A different replicate receives a separate stream.
- **Direct replay** uses `IndexedRng::splitmix64_v1(seed)` with an existing resolved seed. This operation bypasses experiment derivation. The caller owns any intentional reuse of direct seeds.

Every case keeps one sharing policy across its replicates. An [experiment](../src/random/experiment.rs) rejects duplicates, inconsistent pairing, conflicting stream identities and unintended seed collisions. Use `Purpose::fixed(name, number)` for known numeric domains and include all reserved application and physics purposes in the registry. Named purposes use the PiP FNV-1a-64 mapping over exact UTF-8 bytes. Names are case-sensitive, nonempty and free of surrounding whitespace and control characters. Repeated names or numbers fail. Low-level direct callers can supply numeric domains and must maintain the same separation themselves.

## Replay and versioning

The application saves the [canonical record](../src/random/record.rs) with the experiment before running. Restore it with `ExperimentRng::restore(&saved)?`. The record contains the mapping version, generator name and version, seed encoding, root seed, counts, purposes, case labels, replicate IDs, pairing groups and resolved seeds. Restoration checks canonical order, validates the declared set and recomputes the seeds and named purpose numbers. Unknown versions, incomplete records or inconsistent seeds fail. The application checks that the record belongs to the intended experiment and preserves the model, expected cases, distribution parameters, bounds, event mapping, precision and execution configuration alongside it.

The v1 derivation uses the direct indexed word function. With the experiment seed as the input seed, the five coordinates are as follows.

| Coordinate | Stream derivation | Simulation draw |
| --- | --- | --- |
| Step | 0 | Logical simulation step |
| Purpose | `domain("staged_math.experiment.stream.v1")`, reserved | Registered purpose number |
| Item | 0 for independent, 1 for paired | Global item ID |
| Component | `domain(case)` or `domain(group)` | Logical component |
| Draw | Replicate ID | Sampler draw index |

Use the derived word as the simulation seed. Changing the case label in a paired comparison leaves the shared stream unchanged. Changing the group, replicate or root changes the stream identity. Reusing a root and logical identity across experiments deliberately reproduces the same stream.

Resolve names and seeds outside the step loop. `at` prepares the shared step and purpose. `event` selects the global item and component. Use distinct purposes or components for different samplers. The uniform methods use the high 24 or 53 bits of a selected word directly at the requested width. Each standard normal uses draws zero and one at its own width. `uniform_index(upper)` returns a value below an exclusive u64 bound, or `None` for zero. Rejection consumes successive words of this event only. Counter exhaustion fails before wraparound. A change to the mapping or any sampler that changes output needs a new version.

## CUDA provider source

With the `cuda` feature, `staged_math::random::INDEXED_CUDA` contains [CUDA C++ device functions](../src/random/indexed.cu) for the same indexed mapping. Resolve stream seeds and purpose numbers on the host. Supply the exact u64 values to `staged_random_v1::at(seed, step, purpose).event(item, component)`. Use logical coordinates that survive changes to launch shape. Check the `IndexStatus` returned by `uniform_index(upper, index)` before reading the output. Empty ranges and counter exhaustion have distinct statuses.

Compile with precise division, contraction disabled and subnormal handling preserved. The application or provider owns compilation and dispatch. Raw words, uniform bits and bounded selections must match the host for the same coordinates. The normal transforms use native transcendental functions on each device. Matching indexed words alone cannot guarantee matching normal bits across devices. For bitwise replay keep the transform implementation and numerical environment fixed.

## Checks

Run the [standalone example](../examples/random.rs) twice from the crate root, choosing a fresh record path for a new experiment.

```sh
python3 tools/limited_run.py --record target/random-start.json -- cargo run --locked --example random -- start target/random.txt
python3 tools/limited_run.py --record target/random-replay.json -- cargo run --locked --example random -- replay target/random.txt
```

[Assignment and replay tests](../tests/random.rs) cover direct seeds, pairing, independent replicates, invalid identities, rejected records, worker counts 1, 2 and 4, and reversed evaluation over 1,027 events. The [deferred walk](../tests/indexed_run.rs) compares 64 individual updates to one batch, with repeated observations and a checkpoint restored into a different replicate's run. Two late failures at coordinate exhaustion leave the accepted field and step unchanged.

### Pinned Physics in Parallel comparison

The [word and sampler code](../src/random/indexed.rs) adapts the [legacy indexed mapping](https://github.com/dingyisun0101/staged-math/blob/bee204c9946d732e0f8b1ce9cdf5b8a8020ad08a/src/algorithm/random/identity.rs) and [bounded sampling](https://github.com/dingyisun0101/staged-math/blob/bee204c9946d732e0f8b1ce9cdf5b8a8020ad08a/src/algorithm/random/range.rs) to preserve existing sequences. The [comparison probe](../verification/indexed.rs) checks raw words against the [independent scalar reference](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/correctness/random.rs) and samples directly against [PiP](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/rng.rs). The optional [runner](../tools/check_indexed.sh) builds the pinned PiP source from a local Git repository using separate lockfiles. It requires cached dependencies for both projects.

```sh
python3 tools/limited_run.py --record target/random-reference.json -- bash tools/check_indexed.sh /path/to/Physics-in-Parallel
```

On x86-64 Linux with Rust 1.100.1, development and optimized builds each matched 30,840 raw words, 77,100 uniform and normal results by bits, and 46,260 bounded selections. Inputs included direct seeds 0, 17 and u64::MAX plus one paired and one independent derived seed. Both trace files had SHA-256 `7fd75f2311fd1c8dd602087ff88940f49c4409fd023ca380c42f4f524c23ecb5`. Floating transforms require separate evidence on other platforms. These checks cover indexed replay only. They do not establish statistical independence, statistical quality, sustained performance or compatibility with historical stateful generators.

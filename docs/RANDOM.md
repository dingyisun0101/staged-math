# Indexed randomness for experiments

Every build uses indexed randomness. The current generator is IndexedSplitMix64 v1, available in standalone math. An experiment assigns each declared case and replicate a seed once. A stream identifies a set of addressable draws. Reading a draw has no effect on any later read. Each draw is a function of the resolved seed, step, purpose, global item, component and draw index. Each sampler fixes how it uses those words.

## Declare the relationship between cases

```rust
use staged_math::random::{ExperimentRng, NormalTransform, Purpose, Stream};

let noise = Purpose::named("chain.force.v1").standard_normal_f64(NormalTransform::Host);
let experiment = ExperimentRng::splitmix64_v1(17, [
    Stream::paired("control", 0, "comparison"),
    Stream::paired("variant", 0, "comparison"),
    Stream::independent("reference", 0),
], [noise.purpose()])?;

let saved = experiment.record();
let control = experiment.bind("control", 0, noise)?.host()?;
let replay = ExperimentRng::restore(&saved)?;
let variant = replay.bind("variant", 0, noise)?.host()?;
let a = control.at(12).sample(42, 0);
let b = variant.at(12).sample(42, 0);
assert_eq!(a.to_bits(), b.to_bits());
```

- **Independent** uses the case identifier and replicate. Reordering or adding unrelated cases preserves the original seeds. Choose stable identifiers that survive changes to dispatch and partitioning.
- **Paired** uses the comparison group and replicate. Control and variant receive bitwise-identical final samples at matching logical events in a fixed numerical environment. They may produce different trajectories. Keep the meaning of each event aligned across cases. A different replicate receives a separate stream.
- **Direct replay** uses `IndexedRng::splitmix64_v1(seed)` with an existing resolved seed. This operation bypasses experiment derivation and carries no pairing guarantee. The caller owns any intentional reuse of direct seeds.

Call `experiment.pairing_group(case, replicate)?` at setup to choose the event coordinates required by the model. It returns `Some(group)` for paired cases and `None` for independent cases. An undeclared case or replicate fails. The group identifies which cases share a stream. The model still needs a common key for each corresponding event.

Every case keeps one sharing policy across its replicates. An [experiment](../src/random/experiment.rs) rejects duplicates, inconsistent pairing, conflicting stream identities and unintended seed collisions. Use `Purpose::fixed(name, number)` for known numeric domains and include all reserved application and physics purposes in the registry. Named purposes use the PiP FNV-1a-64 mapping over exact UTF-8 bytes. Names are case-sensitive, nonempty and free of surrounding whitespace and control characters. Repeated names or numbers fail. Low-level direct callers can supply numeric domains and must maintain the same separation themselves.

## Choose a sampler before placement

Declare one [typed sampler](../src/random/sampling.rs) for each sampled purpose in the experiment. Register its `purpose()` once. Other names can reserve domains. Binding a case checks the exact purpose name, number and recipe against the record. Use a different purpose for a different sampling law. The experiment can include independent and paired cases.

| Purpose method | Parameter fixed at registration | Paired placement |
| --- | --- | --- |
| `word`, `unit_f32`, `unit_f64` | Draw index | Either compatible provider |
| `uniform_index` | Exclusive upper bound | Either compatible provider |
| `standard_normal_f32`, `standard_normal_f64` | `NormalTransform::Host` or `NormalTransform::Cuda` | Only the recorded transform |

Use `experiment.bind(case, replicate, noise)?` before entering a step loop. Calling `host()?` on the bound sampler checks host eligibility once. Prepare a prefix with `at(step)` and call `sample(item, component)` inside the loop. The host kernel has no per-item name lookup, allocation or runtime selection of the distribution. A bounded sample returns `Result<Option<u64>, RandomError>`. Sampling and any transfer of the results remain recurring work.

With `deferred`, pass `bound.placement()?` to `select_device` on the generating operation before preparation or calibration. Use the checked implementation for that provider. A paired host normal requires CPU, and a paired CUDA normal requires GPU with CUDA support. A conflicting requirement fails. A preference can fall back with a recorded reason. Portable and independent samplers return `Automatic`, leaving other constraints in effect. A simulation that consumes materialized samples can run on either device if it preserves their representation. In particular, a GPU can read host-generated normal values without regenerating them.

Independent cases can also use `stream(case, replicate)?` for unrestricted sampling. Paired cases return `PairedSamplerRequired` on that path. The declared sample is the comparison boundary. For example, registering a word only pairs that word. If a model needs a shared normal input, register the normal itself. Subsequent model operations and custom transformations are outside this guarantee.

## Replay and versioning

The application saves the [canonical record](../src/random/record.rs) with the experiment before running. Restore it with `ExperimentRng::restore(&saved)?`. The record contains the mapping version, generator name and version, seed encoding, root seed, counts, purposes, case labels, replicate IDs, pairing groups and resolved seeds. Restoration checks canonical order, validates the declared set and recomputes the seeds and named purpose numbers. Unknown versions, incomplete records or inconsistent seeds fail. The application checks that the record belongs to the intended experiment and preserves the model, expected cases, distribution parameters, bounds, event mapping, precision and execution configuration alongside it.

Records with typed samplers use `staged-math/experiment-rng/v2`. Each sampled purpose includes a versioned method, output width where applicable and the draw, bound or paired transform. A changed width, bound, draw or implementation fails binding against the original declaration. Untyped records keep the exact v1 format and still restore their seed mappings through `resolved_seed`. A v1 record contains no sampler identity, so it cannot establish a paired sampling contract. Declare a new experiment with typed purposes for that use.

The v1 derivation uses the direct indexed word function. With the experiment seed as the input seed, the five coordinates are as follows.

| Coordinate | Stream derivation | Simulation draw |
| --- | --- | --- |
| Step | 0 | Logical simulation step |
| Purpose | `domain("staged_math.experiment.stream.v1")`, reserved | Registered purpose number |
| Item | 0 for independent, 1 for paired | Global item ID |
| Component | `domain(case)` or `domain(group)` | Logical component |
| Draw | Replicate ID | Sampler draw index |

Use the derived word as the simulation seed. Changing the case label in a paired comparison leaves the shared stream unchanged. Changing the group, replicate or root changes the stream identity. Reusing a root and logical identity across experiments deliberately reproduces the same stream.

For unrestricted streams, resolve names and seeds outside the step loop. `at` prepares the shared step and purpose. `event` selects the global item and component. Use distinct purposes or components for different samplers. The uniform methods use the high 24 or 53 bits of a selected word directly at the requested width. Each standard normal uses draws zero and one at its own width. `uniform_index(upper)` returns a value below an exclusive u64 bound, or `None` for zero. Rejection consumes successive words of this event only. Counter exhaustion fails before wraparound. A change to the mapping or any sampler that changes output needs a new version.

### Continuation and historical runs

An experiment record describes the assignment of draws. To resume a simulation, also restore the accepted model state and its next logical coordinates. For a simple fixed-step walk this includes the next step number. A method that retains pending noise or subdivides a time interval must also preserve the data needed to resume that rule. There is no generator cursor, worker position or history of previous calls to restore. Reading an event again returns the same value within the sampling contract.

The [record reader](../src/random/record.rs) rejects unsupported generator identities or versions with `RandomError::UnsupportedVersion`. This includes the six stateful methods `pcg64`, `pcg64_mcg`, `small_rng`, `chacha8`, `chacha12` and `chacha20`. Passing their seed to `IndexedRng::splitmix64_v1` would start a different sequence. For historical runs use the original library revision, lockfile, lane layout, distribution calls and numerical environment. The [legacy implementation](../legacy/src/algorithm/random/stream.rs) remains outside the active build. A mid-run restart also requires sufficient continuation information from the original method.

## Indexed vector transitions

With the `tensor` feature a [typed event sequence](../src/random/events.rs) updates a vector and its next event number together. Declare one sequence per sampling purpose. Prepare once, then bind the stream and first coordinate for each run.

```rust
let sign = Purpose::named("walk.sign.v1").word(0);
let experiment = ExperimentRng::splitmix64_v1(
    17, [Stream::independent("walk", 0)], [sign.purpose()],
)?;
let mut events = sign.events(fields.manifest())?;
let mut x = Slots::from(fields).vector(&Axis::with_length(3)?)?;
let step = events.transition(&mut x, "walk", |v, word| {
    Ok(v + if word >> 63 == 0 { -1.0 } else { 1.0 })
})?;
let plan = fields.program().transition(step).prepare(&ExecutionContext::declare())?;
let mut data = Inputs::new();
x.bind(&mut data, [0.0; 3])?;
events.bind(&mut data, &experiment, "walk", 0, 0)?;
let mut run = plan.instantiate(data)?;
run.execute_steps(12)?;
assert_eq!(run.observe(events.next_event())?, [12]);
```

The host transition evaluates one typed draw per global vector index at component zero. The map must be pure. Lookup of the experiment, case, replicate and transform takes place during binding. Each transition invocation prepares the step prefix once, then computes each sample directly. A rejected step leaves the vector and event number unchanged. Reusing a sequence twice in program order consumes consecutive coordinates. Use distinct purposes for different mechanisms.

Use `sample.events_for(fields.manifest(), &experiment, case, replicate)?` when a provider can implement the operation on a GPU. This resolves the sampler rule before planning. An independent stream permits automatic placement. A paired native normal requires its registered device. Binding checks the rule again so a new case cannot silently impose a stricter constraint on an already prepared plan. The plain `events()` form retains host sampling. Neither form translates arbitrary Rust callbacks into CUDA.

With the CUDA feature, a provider can request `events.cuda(slot)`. For eligible sequences the returned sampler exposes the same typed function through `source()` as the bound sampler. Use `sampler.register(&mut fields, read_next)?` to register the immutable seed and the authoritative event coordinate together. Each uses its own rank-zero u64 field. The compiled code contains no replicate seed. The provider must preserve the event coordinate through observation and restart.

For restart, register `events.checkpoint(&mut schema, "seed", "next-event")?` alongside the vector and save the matching experiment record. The [event tests](../tests/events.rs) exercise paired and independent runs, exhaustion, rejection of a late invalid result and restoration above $2^{54}$. A required GPU plan cannot use this host transition.

## Verified migration

A model drawing indexed samples during continuation registers the active purposes with [`ExperimentRng::migration_schema`](../src/random/migration.rs). Start from a complete checkpoint schema. The last argument lists exactly the purposes sampled by the migrating operation after restart.

```rust
let migration = experiment.migration_schema(
    &schema, "walk-f64-v1", "control", 0, [noise.purpose()],
)?;
let saved = migration.export(&run.checkpoint()?)?;
```

The contract records the canonical experiment, case, replicate, resolved seed and sorted active sampler names. The model owner supplies the numerical identity and is responsible for declaring the exact active set and binding the correct seed. Keep the seed in a read-only field and the next event coordinates in the accepted state. Qualification rejects a different seed, sampler, stream, active set or incompatible provider. Reordering active names has no effect. Rebuilding a destination requires a fresh [reference replay](https://github.com/dingyisun0101/staged-compute/blob/1ae2ead787db4bc28dc2aacd6d0c9ab509d57bcf/docs/CONTRACT.md#verified-migration-between-providers).

For bitwise continuation, native normal sampling stays on its registered transform, including for independent streams. The ordinary placement rules for independent runs remain unchanged. A host normal generated inline prevents moving that generator to CUDA. An operation using already materialized values can move separately. For deterministic continuation after random initialization use `MigrationSampling::Deterministic` and preserve the initialization record with the experiment.

## CUDA provider source

With the `cuda` feature, `staged_math::random::INDEXED_CUDA` contains [CUDA C++ device functions](../src/random/indexed.cu) for the same indexed mapping. For paired sampling, call `bound.cuda(slot)?` at setup. It rejects a paired host normal before compilation. Append the [generated function](../src/random/cuda.rs) returned by `source()` after `INDEXED_CUDA`, with a distinct numeric slot per sampler. For slot zero call `staged_random_v1::sample_0(seed, step, item, component)`, passing the returned `seed()` at launch. For bounded selections pass a fifth u64 output reference and check the returned status. The source fixes the purpose, width, method and parameters. A provider can compile it once and reuse the code across replicates.

For direct or independent sampling, supply the exact u64 seed and purpose to `staged_random_v1::at(seed, step, purpose).event(item, component)`. Use logical coordinates that survive changes to launch shape. Check the `IndexStatus` returned by `uniform_index(upper, index)` before reading the output. Empty ranges and counter exhaustion have distinct statuses.

Compile with precise division, contraction disabled and subnormal handling preserved. The application or provider owns compilation and dispatch. Raw words, uniform bits and bounded selections must match the host for the same coordinates. The normal transforms use native transcendental functions on each device. Matching indexed words alone cannot guarantee matching normal bits across devices. For paired normal values and bitwise replay keep the transform implementation and numerical environment fixed, including the device, compiler, math library and flags. The application records these conditions. A sampler record alone cannot validate another machine.

## Checks

Run the [standalone example](../examples/random.rs) twice from the crate root, choosing a fresh record path for a new experiment.

```sh
python3 tools/limited_run.py --record target/random-start.json -- cargo run --locked --example random -- start target/random.txt
python3 tools/limited_run.py --record target/random-replay.json -- cargo run --locked --example random -- replay target/random.txt
```

[Assignment and replay tests](../tests/random.rs) cover direct seeds, pairing, independent replicates, invalid identities, rejected records, worker counts 1, 2 and 4, and reversed evaluation over 1,027 events. Both record formats reject all six legacy method identifiers. A paired replay starts at the maximum step, item and component, skips events and repeats reads in a different order while checking every selected value. The [deferred checks](../tests/indexed_run.rs) verify placement rejection and preference fallback for paired host noise. An independent walk compares 64 individual updates to one batch, with repeated observations and a checkpoint restored into a different replicate's run. Two late failures at coordinate exhaustion leave the accepted field and step unchanged.

### Pinned Physics in Parallel comparison

The [word and sampler code](../src/random/indexed.rs) adapts the [legacy indexed mapping](https://github.com/dingyisun0101/staged-math/blob/bee204c9946d732e0f8b1ce9cdf5b8a8020ad08a/src/algorithm/random/identity.rs) and [bounded sampling](https://github.com/dingyisun0101/staged-math/blob/bee204c9946d732e0f8b1ce9cdf5b8a8020ad08a/src/algorithm/random/range.rs) to preserve existing sequences. The [comparison probe](../verification/indexed.rs) checks raw words against the [independent scalar reference](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/correctness/random.rs) and samples directly against [PiP](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/rng.rs). The optional [runner](../tools/check_indexed.sh) builds the pinned PiP source from a local Git repository using separate lockfiles. It requires cached dependencies for both projects.

```sh
python3 tools/limited_run.py --record target/random-reference.json -- bash tools/check_indexed.sh /path/to/Physics-in-Parallel
```

On x86-64 Linux with Rust 1.100.1, development and optimized builds each matched 30,840 raw words, 77,100 uniform and normal results by bits, and 46,260 bounded selections. Inputs included direct seeds 0, 17 and u64::MAX plus one paired and one independent derived seed. Both trace files had SHA-256 `7fd75f2311fd1c8dd602087ff88940f49c4409fd023ca380c42f4f524c23ecb5`. Floating transforms require separate evidence on other platforms. These checks cover indexed replay only. They do not establish statistical independence, statistical quality, sustained performance or compatibility with historical stateful generators.

### Indexed host partitions

The vector transition uses the prepared compute pool, when granted. Each region adds its start to the local site before sampling. The global event advances once per logical step. BAOAB joins all new positions before evaluating its final kicks. Every failure discards the candidates and both clocks remain at the previous published step. The [uneven partition test](../tests/events.rs) compares the exact fields across serial and parallel plans and exhausts a second stream after the bath.

A single binary64 `finite_transition` can reuse global site coordinates for up to 16 consecutive steps. It validates every intermediate result. The executor retries a failed group step by step from the last publication, including at event exhaustion. Composed plans still execute operations in the declared order on each step. The [batch test](../tests/events.rs) checks high event numbers, worker boundaries, a partial tile and a rejection inside the second group.

# staged-math

The refactor starts with the [spring-chain workload](https://github.com/dingyisun0101/staged-compute/blob/e3b0be26b6d0375f9cf4ab8f80b196b8d83853a9/docs/IMPLEMENTATION-PLAN.md#first-cross-library-workload). This unpublished crate owns mathematical structure and arithmetic order. The consumer supplies its equations.

| Feature | Available operations |
| --- | --- |
| Default | Native binary64 RK4 weighted sum and fixed-order reduction with no runtime dependencies |
| `deferred` | Typed scalar declarations and exact input bindings through the pinned compute library |
| `tensor` | Ordered axes, tensors, vectors, paired updates and reductions |
| `parallel` | Tiled execution through a granted compute pool |
| `cuda` | Device arithmetic for registered paired implementations |

The [public consumer tests](tests/paired.rs) show the two destinations. Shared vector references can produce a `NewObject` measurement. Only a pair inside `simultaneous_with` can select `ThisObject`. Both chains end with `finish()`. The time step is part of the declaration. Each instantiation supplies the scalar parameter and both initial fields. No implicit numerical conversions are permitted.

See the [mathematical contract](docs/CONTRACT.md). The [previous workspace](legacy/README.md) remains available for reference and is excluded from this build. The new crate has no physics or Workflow dependency.

Run checks from this directory with the pinned Rust toolchain.

```sh
python3 tools/limited_run.py --record target/native.json -- cargo test --locked
python3 tools/limited_run.py --record target/deferred.json -- cargo test --locked --features deferred
python3 tools/limited_run.py --record target/tensor.json -- cargo test --locked --all-features
python3 tools/check_docs.py
```

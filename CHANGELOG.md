# Release notes

## 0.7.0 · 2026-12-26

Use `compute::parameters!` and `stencil!` with the shared compute record layout.
Use `PairUpdate::overwrite` for generic tiled updates. Chain integration, BAOAB
and their CUDA sources move to staged-physics. RK4 combinations support either
real width. The linear algebra feature adds pivoted dense solves and reusable
tridiagonal factors for real or complex data.

## 0.6.2 · 2026-12-26

Use `site_model!` for named, simultaneous updates of one or more components. The same local rule drives native execution and optional resident CUDA execution. Choose periodic or clamped edges, independent columns and precision at preparation. The existing pointwise and periodic maps remain available.

## 0.6.1 · 2026-12-26

Resolve whole input records with `parameters!` using the binding supplied by staged-compute 0.5.1. Report nonfinite inputs, overflow and underflow to zero by field name.

## 0.6.0 · 2026-12-26

Model preparation now issues `Slots` for whole groups. Direct scalar, tensor, vector, matrix and Fourier plan constructors have been removed. Indexed events require a manifest. The Fourier feature includes deferred compute. Spectral CPU and CUDA kernels, conjugate gradients, symmetric eigenpairs, indexed draws and periodic neighbor searches support both real widths.

## 0.5.0 · 2026-12-26

Compose pointwise complex multipliers and forward or inverse Fourier transforms with `spectral::program`. Ordered CPU transitions and an optional CUDA block share the same operation list. Use `stencil` for a pointwise field update or a periodic three-site operator. The `cuda` feature also exposes driver discovery and library probes. Deferred models use staged-compute 0.4.0.

## 0.4.2 · 2026-12-24

Adds matrix-free conjugate gradients and three independent feature flags for
Fourier plans, dense real symmetric eigenpairs and discrete models. Enable
`deferred` with `fourier` to compose a complex transform with field updates.
The default dependency set and the staged-compute pin stay unchanged.

## 0.4.1 · 2026-12-24

Deferred operations now use staged-compute 0.3.1 so a program and its Workflow
runner share one execution context type. The numerical implementation is unchanged.

## 0.4.0 · 2026-12-24

This breaking release replaces the previous mathematical interface. Native operations run independently of the executor. The optional deferred implementation uses `staged-compute 0.3.0`.

- Choose `result_in(NewObject)` for an independent result or `result_in(ThisObject)` for a scoped update. End each chain with `finish()`. Domain and representation changes are explicit.
- Enable `tensor` for aligned axes, vector and matrix roles and paired integrators. Enable `parallel` for executor partitions. The `cuda` feature provides source for registered implementations.
- Indexed draws use logical events for replay. Review sampling specifications before continuing a previous experiment.
- The old feature set, including `sparse`, `structures`, `algorithms` and `serde`, is outside this release.

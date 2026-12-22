# Changelog

## 0.3.0

Pin repository development to stable Rust 1.100.1 and check the retained Rust 1.97
minimum explicitly. Dependency boundaries use the selected development compiler.
Use fixed-size slice chunks in the norm accumulator and CUDA diagnostic decoder
to satisfy current Clippy; chunk order, remainder handling and arithmetic are
unchanged.

Use staged-compute 0.2.0 from crates.io. Add native matrix-free conjugate gradients
and unique periodic cell-list pairs with minimum-image displacements.

## 0.2.1

Resident execution reuses checked private results without replacing canonical
owner identities. Live aliases, selected destinations, stricter overlapping
lifetime bounds and independent observations keep their existing semantics.
GPU/native publication invalidates replicas through the existing guarded-write
protocol. Dense integer validation proves the current enclosing range, retaining
coordinate-specific diagnostics when that proof fails.

Selections containing only live owners avoid rebuilding an expression scratch
graph. Independent graph rows use the existing admitted CPU scope, preserving
each row's original edge addition order. These are internal changes; public
mathematical signatures, initialization and representation selection are unchanged.

Native indexed random mappings expose their small precision adapters to ordinary
cross-crate inlining. The formulas and indexed coordinates are unchanged. Bounded
mapping comparisons retain exact bits in both precisions; ordinary release builds
without LTO avoid the previous adapter call overhead.

## 0.2.0

The optional canonical persistence dependency is pinned to unyanked Serde 1.0.230
so new consumers can resolve it without a pre-existing lockfile. Numerical
algorithms and canonical object schemas are unchanged by this dependency update.

Retained graph programs now include the graph's immutable weights among their
checkpoint owners. This changes the prepared program schema; older graph-program
checkpoints require their original definition or an explicit application migration.
The library rejects incompatible owner schemas instead of silently reconstructing
weights from a possibly changed initializer. The pre-1.0 minor version marks this
persistence boundary; ordinary declaration and execution signatures are preserved.

Deferred neighborhood expressions now share one immutable graph cache per launch.
Retained execution and checkpoint restoration use the same snapshot machinery as
weighted distributions; graph sources remain independent between runs. No public
mathematical signature changes. The API audit also recognizes registry backend
re-exports when rustdoc omits their local source links.

Added a checked resident-kernel boundary for numerical and physical libraries:
multi-object native reads and coupled results, first-binding constraints,
per-run derived workspaces, alias validation and checkpoint reconstruction.
The interface uses ordinary UpdatePlan/model initialization and does not change
resource admission, workflow scheduling or existing mathematical algorithms.

## 0.1.0

Initial MIT release of checked native scalar capabilities, deferred mathematical
objects, fixed representation binding, dense/sparse/compact containers, linear
algebra, canonical persistence, random tools, geometry and Fourier transforms.
Execution uses the staged-compute 0.1.0 registry release. Public interfaces,
numerical algorithms, reduction order and initializer semantics are preserved.

# Changelog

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

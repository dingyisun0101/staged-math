# Changelog

## Unreleased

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

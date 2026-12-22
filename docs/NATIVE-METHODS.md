# Native numerical methods

With `algorithms`, `algorithm::iterative::conjugate_gradient` solves a real symmetric positive definite system from a caller-supplied linear action. It starts at zero, uses no preconditioner, and checks the Euclidean norm of the true residual against the larger of absolute and relative tolerances. On exhaustion inspect the convergence flag and residual history. Nonpositive curvature fails. The caller supplies the SPD guarantee.

With `structures`, `structure::periodic::pairs` groups finite Cartesian coordinates by occupied cells in a cubic periodic box. Each candidate pair is tested once using the nearest image. The cutoff is strict and smaller than half the side. Returned displacements point from the second particle to the first. Rebuild after positions change. The two-cell case deduplicates wrapped neighbors.

These native f64 functions run on the calling thread. They allocate host vectors and have no hidden thread pool or CUDA dispatch.

# Mathematical operations for W01

Each `Tensor<D>` has one typed compute field and an ordered list of axes. Rank is the number of axes. A `Vector<D>` wraps a rank-one tensor. Moving a tensor into its vector role preserves identity. Use a common axis declaration or clone its handle when two quantities describe the same sites. Equal lengths alone cannot establish correspondence. Explicit remapping is outside the initial workload.

For a pair of vectors x and v the first method supports x′ = v and v′ = f([x_left, x, x_right], p), with one scalar parameter p per run. Every intermediate stage uses its own current values. A missing neighbor repeats the endpoint at that stage. Reconstructing the intermediate triples needs at most five input sites. The implementation computes the two final values together in a single host dispatch and checks them for finiteness before publication. The acceleration function must be pure. Time-dependent and velocity-dependent acceleration require other methods.

`sum_sites` receives the same local triple, the second vector's site value and the scalar parameter. It uses `sum_tree` to reduce groups of 256 with zero padding and fixed strides from 128 down to 1. It repeats that rule over the partial sums. A stack traversal avoids an array of all per-site contributions. A live measurement observes the current state. Use `at_initialization()` and retain that measurement in the program for an independent initial value.

The current real representation is binary64. Other representations, conversions, matrix operations and additional integration methods remain outside the initial operation set. See the [target design](https://github.com/dingyisun0101/staged-compute/blob/e3b0be26b6d0375f9cf4ab8f80b196b8d83853a9/docs/MATH-DESIGN.md).

# Origin and retained evidence

This repository is an independent extraction from the reviewed staged stack at
[source revision c6f27b3](https://github.com/dingyisun0101/Physics-in-Parallel/tree/c6f27b3317da59293af43906269c56dc1ac2ed66). The original MIT license is retained.
There is no runtime, build or development dependency on that original package.

The extraction keeps current implementations, public-contract consumer tests,
executable documentation and tutorials. Superseded proposals, manual API-review
transcripts, intermediate phase reports, generated build products and historical
benchmark archives are excluded from this repository. They remain identifiable
in the original revision rather than becoming competing current documentation.

The original [connected API qualification](https://github.com/dingyisun0101/Physics-in-Parallel/tree/c6f27b3317da59293af43906269c56dc1ac2ed66/crates/staged-math/docs/qualification/connected-review/20261208T202406642292Z)
and [36 stored downstream comparisons](https://github.com/dingyisun0101/Physics-in-Parallel/tree/c6f27b3317da59293af43906269c56dc1ac2ed66/crates/staged-math/docs/qualification/downstream/20261208T201532472190Z)
record earlier source/environment-specific checks. Frozen numerical baseline
assets remain in [the original migration archive](https://github.com/dingyisun0101/Physics-in-Parallel/tree/c6f27b3317da59293af43906269c56dc1ac2ed66/tests/migration/baselines).
They were not regenerated during extraction. Historical results are not fresh
performance measurements or GPU qualification of this repository.

Current verification and its limits belong in [verification](VERIFICATION.md).

The native spatial cell traversal and version-1 random-stream lane partitioning
originate in the earlier mathematical implementation at the revision above.
`ContiguousLanesVersion1` replaces its former project-specific variant name;
the 32-lane partition, draw order, arithmetic and seed mapping are unchanged.
Six direct comparison tests that imported the old package remain in its archive.
Their independent non-comparison stream/spatial invariants are retained here.
No self-generated expectation replaces an independent numerical oracle.

The optional real Fourier packing adaptation retains its attribution in source;
its original MIT license and algorithm notes remain with that implementation.

# Mathematical layers and ownership

The execution engine is maintained in its independent repository. This development
branch pins its coordinated Git revision; the last registry release remains a
separate reproducible artifact.
It owns allocation, resource admission, preparation mechanics, completion and
coherent transfers. This crate owns mathematical domains, indexing, numerical
algorithms, initialization meaning and canonical mathematical persistence.
Neither crate owns physical laws or experiment scheduling.

| Layer | Responsibility | Independence |
| --- | --- | --- |
| `domain`, native `scalar` capabilities | Mathematical value sets, checked native arithmetic and explicit conversion | Default build; no execution runtime, tensors or serialization |
| Shared deferred contracts | Object identity, domain/representation constraints, recipes, inputs, preparation, state and persistence | `deferred` can declare scalar objects without tensors or a device backend |
| `tensor` | Ordered mathematical indices, Vector/Matrix/Tensor roles, layouts, views, storage and elementary algebra | Adds no execution backend by itself; sparse is an optional storage capability |
| `matrix-products` provider feature | Internal optimized dense matrix contractions | Independent of higher scientific algorithms and randomness; no public provider types |
| `structure` | Topology, coordinate spaces, graphs and spatial cell indices | Requires tensors; does not require dense factorization or physical laws |
| `algorithm` | Linear algebra, linear maps/bases/metrics, exact weighted tools, randomness and Fourier transforms | Providers and algorithms stay private; specific families are feature gated |
| `formulation` | Fields combining topology and one authoritative tensor identity | Requires structures; introduces no evolution equation or experiment scheduler |
| `prelude` | Common application-facing names from enabled layers | Imports enable no feature or runtime; implementation modules do not import this facade |

The shared deferred contracts have public homes in `initialization`, `input`,
`execution` and optional `serialization`. `object`, `preparation`, `destination`
and numerical lowering remain private implementation owners. A facade may
selectively re-export an intentional contract without exposing its module.
`ResultWriter` and completion routing are internal; users describe an operation
and complete its typed pending expression through `MathematicalOperations`.

Scalar-only execution and tensors share this compiler support. Shared support
must not import tensor, structure, algorithm or formulation layers. Higher layers
compose lower ones and never make an upward dependency necessary for scalar
consumption. CPU/CUDA enable implementations for existing mathematical contracts;
they do not change the mathematical role or authorize a cast.

Algorithms may use private numerical providers but expose our types and errors.
Native interoperability tools are explicit ABI boundaries: native widths are
known immediately there. Ordinary mathematical handles defer that binding and
use the common declaration/initializer grammar. Provider handles, workspaces and
backend pointers do not become ordinary mathematical inputs.

Public ownership/effect rules are defined in [effects](EFFECTS.md), numerical
rules in [the numerical contract](NUMERICAL-CONTRACT.md), and initializer identity
in [declaration](DECLARATION.md). Private Rust interfaces use the narrowest scope;
`pub(crate)` is the ceiling for cross-module internals. Files beside same-named
module directories are thin organizational layers. The
[boundary audit](../tools/check_boundaries.py) checks actual source imports and
selected Cargo dependency graphs across independent features.

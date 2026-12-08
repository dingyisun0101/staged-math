# Design philosophy: intention-revealing interfaces

Prefer clarity and one precise meaning over brevity. Names, examples, errors and
documentation use the same mathematical vocabulary. Use descriptive application
variables; conventional short symbols remain useful in equations and kernels.
The public interface explains mathematical intent and observable effects without
requiring users to know the execution backend.

## One grammar through composition

Ordinary mathematical roots begin with `declare`. Attach numerical sources only
through `with_initializer`, in place, whenever those sources become available.
Literal macros already produce initializers. An explicit native width is a
separate follow-up `with_representation` requirement. Labels are optional;
meaningful labels are encouraged. Specialized native interoperability plans are
explicit ABI boundaries rather than alternative mathematical-root constructors.

Do not add a convenience API when composition expresses the same capability.
Distinct methods need a distinct mathematical operation, effect or invariant.
The [declaration contract](DECLARATION.md) specifies the exact lifecycle.

## Mathematical meaning and numerical execution

Domain, codomain, representation, storage and device placement are separate.
Mathematical handles have no manual scalar-domain type parameter. Connected
constraints resolve together before allocation; each numerical owner binds once.
Real defaults to f32 when no stronger requirement applies. Integer lifetime
bounds choose a sufficient width. Raw native source metadata validates that
choice; canonical saved data preserves its already recorded binding.

No numerical cast is silent, including lossless widening. Conflicts error;
explicit conversion methods state whether they consume an owner or create an
independent converted copy. Backend transfers preserve the bound representation.
The [numerical contract](NUMERICAL-CONTRACT.md) owns these rules.

## Explicit effects and ownership

Describe the mathematical operation first, then consciously complete it with
`write_result_to`. `NewObject` creates an independent result, `ThisObject`
modifies an exclusively borrowed receiver, and a supplied destination receives
the result. Consuming operations transfer ownership explicitly. Codomain changes
are explicit mathematical requests rather than side effects of placement.

Deferred expressions describe future work. `materialize` initializes the
existing identity in place. A prepared plan's `instantiate` creates another
independent run. A view shares authority; an observation is an independent
snapshot. In-place operations may return meaningful receipts without returning
a replacement owner. See [effects](EFFECTS.md) and [minimal API](MINIMAL-API.md).

## Mathematical and physical conventions

Use rigorous method names such as `scalar_addition`, `tensor_product` and
`hermitian_transpose`. Document conjugation, index order and numerical conditions
where terminology alone is insufficient. Mathematical element labels default
to one; declared signed or categorical alternatives are valid. Matrix arguments
are rows then columns. Logical labels, physical coordinates and storage offsets
remain distinct. See [indexing](INDEXING.md) and [linear geometry](LINEAR-GEOMETRY.md).

Numerical loops specialize on concrete representations after binding. Metadata,
placement and ownership checks belong outside element loops where possible.
Correctness and specific errors take priority over accepting an unsupported
combination. Performance claims require measurements of complete use cases.

## Layer independence

Native scalar capabilities work without deferred execution. Definitions can be
used without a device backend. Tensor, structures, algorithms and formulations
add progressively richer mathematical meaning, importing only lower layers.
The prelude composes enabled public APIs for applications; implementation layers
import their owning modules directly. Execution, mathematics, physical laws and
experiment orchestration have separate owners. Neither backend handles nor
manual transport belong in ordinary mathematical programs.

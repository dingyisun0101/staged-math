# Minimal API through composition

The API rule is a small set of orthogonal public primitives. A convenience method is justified only by a distinct capability or a correctness invariant; abbreviations belong in examples.

Numerical roots declare their mathematical structure. Only `with_representation::<R>()` imposes an explicit initial representation requirement, and only `with_initializer(recipe)` attaches a numerical source. Recipes may be composed, reused and attached far from declaration. Real defaults remain f32; integer lifetime bounds may supply the established minimal-width policy. Source encoding and callback ABI metadata validate the selected width and never choose it. Mismatches report errors before numerical publication.

`materialize` changes the declared object in place. Independent runs compose `prepare` with the prepared plan's `instantiate`; model runs compose `prepare_from` with that same factory. Mathematical operations retain explicit destinations and their existing numerical rules.

## Category audit

1. Declaration: one entry/representation/attachment grammar, independent of attachment time.
2. Scalar operations: public native owner removed; mathematical operations keep explicit destinations. Raw checked traits are a runtime-free kernel boundary.
3. Deferred operations: construction describes work; initialization and update execution remain separate effects.
4. Conversion: lossy/exact and borrowed/consuming requests have distinct failure/ownership contracts.
5. Indices: keep mathematical labels and one-based defaults; named/progression/length index sets have distinct storage and validation needs.
6. Views: preserve shared identity and checked exclusive/disjoint capabilities.
7. Initializers: compose mathematical recipes; typed ABI/encoding facts validate independently selected representations.
8. Extensions: one InitializerRecipe protocol; callback return values are ordinary Rust values checked before publication.
9. Batch inputs: associate sources only through with_initializer; preserve whole-batch completeness and alias checks.
10. Preparation: one factory on prepared plans; no duplicated direct object factory.
11. Retained updates: preserve ordered versus simultaneous reads and transactional writes.
12. Observation: snapshots and stored/logical traversal have distinct effects and cardinality.
13. Persistence: retain canonical structural restoration and explicit external-I/O effects; loaded definitions still require ordinary binding/materialization.
14. Storage: keep dense/sparse/compact mathematical capabilities and explicit workspace requirements.
15. Algebra: retain distinct mathematical methods, rank/axis validation and explicit destinations.
16. Factors: preserve reusable factors, failure diagnostics and solver conditions.
17. Fourier: preserve sign, normalization and workspace/borrow semantics.
18. Randomness: preserve explicit seed/method/counters and retained stream state.
19. Categorical/weighted tools: preserve exact histogram/transfer invariants and distinct change receipts.
20. Graphs/spatial tools: new numerical roots use declare + initializer; plans and mutable cache interfaces retain distinct workspace, rebuild and counter contracts. They are algorithm capabilities rather than numerical-root declaration shortcuts.
21. Fields: preserve topology and one authoritative tensor identity, including borrowed role adapters.
22. Coordinates: new maps/bases declare spaces and attach coefficients through recipes.
23. Models: complete input preparation plus prepared-plan instantiation.
24. Environment: keep hardware discovery, resource admission and CPU/mixed placement separate from mathematical value initialization.

## Describe the operation, then select its destination

Import `MathematicalOperations`. Borrow a source for an independent/supplied
result, borrow it exclusively for `ThisObject`, or pass ownership for a consuming
operation. Finish every operation with `write_result_to(destination)`:

```rust
# #[cfg(feature="cpu")] {
use staged_math::{MathematicalOperations,NewObject,real,scalar::Scalar,execution::ExecutionContext};
let mut temperature=Scalar::declare()?;
temperature.with_initializer(real!(273.15))?;
let mut heated_temperature=(&temperature)
    .scalar_addition(real!(2))
    .write_result_to(NewObject)?;
heated_temperature.materialize(&ExecutionContext::cpu()?)?;
assert_eq!(heated_temperature.observe()?.native_value::<f32>()?,275.15_f32);
# }
# Ok::<(),staged_math::Error>(())
```

The operation creates a typed `PendingOperation`. It owns only its source access
and arguments; it performs no numerical work, binding or allocation. It cannot
be initialized, observed or executed. Destination selection completes validation,
including a requested codomain, and returns the existing deferred expression,
owned update command or checked ready result. The old destination-first adapter
is private implementation machinery and has no public constructor or trait.
Completing ready operations retains their transactional failure rules. These
adapters use static dispatch; they add no per-entry type or destination branch.

## Infer operands where the mathematical signature is determined

Deferred operations accept an existing object or initializer recipe where the
receiver and explicit arguments determine the complete operand index signature.
This covers pointwise tensor/vector/matrix arithmetic and inner products, graph
neighborhood values, per-vector scalar multiplication, matrix-vector application, coordinate
maps and field values. Existing objects keep their identity; custom recipes use
`InitializerRecipe` and normally need no operand-specific implementation. Fields
also validate existing operands' topology and periodicity; fresh recipes inherit
the receiver's topology. For `axis_scalar_multiplication`, the scalar recipe
has all indices remaining after removing the selected vector-component axis;
it supplies one scalar per vector, rather than one weight per component. Ready operations retain explicit initialized operands.

`real!([1,2])`, `integer!([1,2])` and rectangular nested forms are exact-token
recipes. They never select a native dtype. Entries follow declared index order;
rows are the first argument of a matrix. Reject ragged arrays, changed index
lengths and scalar-to-array broadcasting. Use `constant(...)` for an intentional
fill. Empty arrays have exactly their written shape. Matrix products and tensor
contractions still require explicitly declared operands when free indices cannot
be determined unambiguously. Explicit domain embedding and representation
conversion remain separate mathematical operations.

## Explicit linear geometry

[Linear geometry](LINEAR-GEOMETRY.md) assigns distinct roles to CoordinateSpace,
Basis, LinearMap and MetricTensor. Metrics are chosen explicitly; no space has a
hidden default geometry. Basis transformations, map composition and adjoints use
the same operation-first grammar and common manifestation machinery.

Current checks and their scope: [verification](VERIFICATION.md).

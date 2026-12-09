# Verification

The external `tests/consumer` package exercises the public mathematical facade.
Library unit tests cover private numerical kernels and invariants. Documentation
tests include the tutorial, supporting guides and README examples.

## Reproduce

```sh
python3 tools/qualify.py
```

The sequential runner checks formatting, combined CPU library/consumer tests,
scalar-only tests, executable documentation, independent feature builds, strict
all-feature Clippy/rustdoc, local links, the public API/effect inventories and
layer/operation-route boundaries. Logs and `commands.json` go beneath
`target/verification` (override with `STAGED_VERIFICATION_DIR`). No historical
producer or expected numerical output is regenerated.

Execution is pinned to the `staged-compute` 0.1.0 registry release.
Cargo fetches its maintained `staged-cubecl-cpu` backend automatically. No sibling
checkout, original package, workspace Cargo patch or extra numerical worker pool
is needed. Rust 1.97 and the CPU backend's native compiler/LLVM prerequisites
must be available. Default scalar-only consumption needs no execution backend.

## Resource limits

On Linux with a user systemd manager and cgroup v2:

```sh
python3 tools/limited_run.py --record /tmp/staged-math-limits.json -- python3 tools/qualify.py
```

The wrapper verifies at most 30% visible CPU and physical RAM, at most 8 GiB,
fixed CPU affinity and one Cargo job; it refuses an uncapped fallback. This is
verification tooling, separate from mathematical payload budgets.

## Scope

The current runner validates CPU numerics and CUDA compilation. Real-GPU tests
in `tests/consumer/tests/gpu.rs` are explicitly ignored unless selected on an
admitted device. Compilation or CPU fallback is not counted as GPU numerical
validation. No new performance or stress campaign is part of the repository
split. [Origin](ORIGIN.md) preserves earlier performance, real-device and
stored downstream comparisons at their actual source/environment revisions.

## Initial split results

On 8 December 2026, all 21 qualification commands passed against execution commit
`fecbdb074161f1658d5b9c65b6be106eb361aab5`:

- 490 combined CPU library/consumer tests and 103 combined documentation tests.
- 20 scalar-only tests, 43 default documentation tests and six scalar-only
  execution-fixture tests; these counts overlap the combined cases.
- Ten independent feature builds, strict all-feature/CUDA Clippy and rustdoc.
- Public API/effect inventories: 212 exports, 2,640 own signatures and 2,659
  classified effect items; all 1,835 prior typed completion routes preserved.
- Layer, dependency and local-link checks; one active maintained CPU runtime
  fetched from the independent execution repository.

Peak charged memory was 7.00 GiB under the nine-CPU-equivalent/8 GiB cap, with no
out-of-memory kills. The [compact receipt](verification/initial.json) retains the
exact commands and extraction differences. Of 392 mathematical Rust source files,
387 are byte-for-byte unchanged; the other five contain documentation, an
included-guide path and the descriptive lane-layout rename, with numerical
formulas, draw order and reduction order preserved.

Real-device execution and performance measurements were not repeated. Six old
comparison cases that imported the original package remain historical evidence;
independent stream and spatial invariants are retained here. No expected values
were regenerated from the extracted implementation.

## Registry release qualification

The 0.1.0 release reran all 21 qualification commands against the published
`staged-compute` 0.1.0 registry package and its MIT `staged-cubecl-cpu` 0.1.0
backend. All passed: 490 CPU library/consumer tests, 103 combined doctests,
scalar-only coverage, ten independent feature builds, strict all-feature/CUDA
Clippy/rustdoc, layer boundaries and unchanged API/effect inventories. No
mathematical Rust source changed during release preparation. The transitive
lock entry for yanked `pin-project-lite` 0.2.18 moves to 0.2.19; pinned numerical
providers remain unchanged.

The [release receipt](verification/registry-release.json) records exact commands,
registry checksums and enforced limits. All source, included Rustdoc guides and
RealFFT's MIT notice were checked in the package inventory. See
[releasing](RELEASING.md) for archive verification and publication order.

## Resident-library-kernel boundary

The physics–math boundary adds sixteen public-consumer contracts for coupled
updates, all seventeen native representations, late joint binding, ordered and
simultaneous reads, compact labels/wider counts, strict Real-to-Boolean decisions,
moving spatial caches, sparse/reversed/compact storage, permanent alias bounds,
ABI/write-once checks, lifecycle exclusion, allocation failure and independent
checkpoint restoration. These are small correctness fixtures using project
operation patterns; they are not a full project migration or scientific campaign.

All twenty-one qualification commands passed on the final source: 506 combined
CPU tests, 104 combined doctests, scalar-only checks, all ten feature builds,
strict all-feature/CUDA Clippy and rustdoc, and the complete public API/effect,
operation-route, layer/dependency and local-link audits. The inventories contain
224 exports, 2,694 own signatures and 2,713 classified effect items; all 1,835
previous typed completion routes remain. All nineteen frozen baseline assets
still match their checksums. No historical producer or expectation was regenerated.

The [compact receipt](verification/resident-kernel-boundary.json) records source
and consumer-fixture hashes, exact commands and enforced 30% CPU/RAM limits.
Peak charged memory was approximately 7.00 GiB under the nine-CPU-equivalent/8 GiB
cap. Scheduling and admission were not changed. The native port uses existing
mixed-mode coherence; custom CUDA lowering, real-device execution, performance
measurements and complete physics/project migration remain outside this qualification.

## 0.2.0 dependency and packaging qualification

All 21 qualification commands pass with the optional Serde pin moved from yanked
1.0.229 to unyanked 1.0.230. Only Serde, serde_core and serde_derive changed in the
external lock graph. The numerical Rust sources are identical to the checked
resident-kernel/retained-graph revision. Workspace CPU tests and doctests, isolated
features, scalar-only use, strict all-target Clippy, all-feature rustdoc and every
public-API/effect/boundary/documentation audit pass. The API inventory is unchanged.
See [the receipt](verification/release-0.2.0.json) for commands, source hashes,
registry metadata and the verified 30% resource ceiling.

The minor version marks the retained graph checkpoint owner-schema change described
in [checkpoints](CHECKPOINTS.md); canonical object/header formats are unchanged.
These checks do not establish new custom CUDA execution or production Workflow
cutover. The archive and registry consumer are verified by the release procedure.

The published 0.2.0 artifact matches the archive checksum verified before upload.
Fresh registry-only consumers pass native scalar overflow checks and resident
CPU/graph/checkpoint execution. The scalar consumer has four dependencies and no
execution crate. [Sources, locks and receipt](verification/registry-0.2.0/receipt.json)
retain the actual fresh resolution independently of the release's locked tests.

## 0.2.1 resident execution and native adapters

All 21 qualification commands pass with the checked result publication, live-only
selection and admitted graph-row changes. Public inventories remain at 224 exports
and 2,694 own signatures. New regressions preserve canonical owner aliases,
selected destinations, independent observations, stricter overlapping bounds and
the first invalid mathematical coordinate. No public entry point was added.

The admitted GPU coherence regression passes in f32/f64 with six actual launches,
208 uploaded bytes and 104 downloaded bytes; no resident payload remains afterward.
This proves the exercised GPU/native publication sequence, not physical GPU
throughput. [Commands, hashes and limits](verification/release-0.2.1.json) identify
the tested source and enforced 30% CPU/RAM ceiling.

The [native RNG comparison](verification/native-rng-adapters.json) tests the same
formulas and indexed coordinates through both precision adapters. All sampled bit
comparisons pass. Its median candidate/reference ratio is about 1.00 with fat LTO
and 0.67 in ordinary release builds without LTO. This is a bounded stateless mapping
experiment against published 0.2.0; no frozen project producer was rerun. Complete
downstream workload costs remain separate evidence owned by staged-physics.

The 0.2.1 upload is confirmed: registry checksum
`527ad6843b78086f6850a59ed619b86c899915c1ff82529a1f855ad140002135`
matches the verified MIT archive and tag `v0.2.1`. Fresh registry-only scalar and
resident consumers pass overflow, coupled update, graph and checkpoint checks.
The scalar consumer still has four dependencies and no execution backend.
[Sources, locks and publication receipt](verification/registry-0.2.1/receipt.json)
record the actual resolution. The resident program passed on its first execution;
only its locked metadata audit needed an online retry for an uncached non-host
dependency. No numerical expectation or program was changed to complete that audit.

# Registry releases

`staged-math` is MIT licensed and uses the exactly versioned `staged-compute`
registry release. Its optional numerical providers remain pinned as documented
in Cargo.toml. Keep RealFFT's original MIT notice and source attribution beside
its private packing implementation. Public mathematical APIs do not expose
provider handles or change with registry packaging.

Publish the required execution version first. Follow its
[release procedure](https://github.com/dingyisun0101/staged-compute/blob/main/docs/RELEASING.md)
for the maintained CPU support dependency. No production dependency may require
a Git checkout, consumer Cargo patch or unpublished local package.

Run `python3 tools/qualify.py` before release. Build the actual archive with
`cargo publish --dry-run --features cpu,sparse,serde,structures,algorithms,formulations,transforms,random-streams`.
Check MIT metadata, all registry dependency versions, every Rustdoc include and
the RealFFT notice in the archive. CUDA compilation and hardware execution remain
separate qualifications. Upload from a clean committed tree and tag the confirmed
release as `v0.1.0`. Verify the published artifact in a fresh registry-only
application using our public prelude, initialization and execution APIs.

Default features remain empty: scalar-only consumers do not activate execution.
Commit application lockfiles to reproduce the selected dependency versions.
See [verification](VERIFICATION.md) for tests and resource-limit tooling.

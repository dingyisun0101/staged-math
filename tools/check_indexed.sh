#!/usr/bin/env bash
# Optional external replay reference. Run from the staged-math root in limited_run.py.
set -euo pipefail
pip_repo=${1:?Supply the path of a Physics-in-Parallel Git repository}
revision=fae0eb8f5161e800924a5bd03590b85c18ebd2d4
mkdir -p target
dest=$(mktemp -d "$PWD/target/indexed-reference.XXXXXXXX")
echo "Artifacts in $dest"
mkdir "$dest/source"
git -C "$pip_repo" archive "$revision" -- Cargo.toml Cargo.lock README.md LICENSE src docs vendor \
    tests benches examples crates/staged-compute/Cargo.toml crates/staged-compute/src \
    crates/staged-math/Cargo.toml crates/staged-math/src | tar -x -C "$dest/source"

# Separate lockfiles keep the reference independent of the library under test.
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
CARGO_HOME="${PIP_CARGO_HOME:-$HOME/.cargo}" cargo build --locked --offline --lib \
    --manifest-path "$dest/source/Cargo.toml" -p physics_in_parallel --target-dir "$dest/pip"
cargo build --locked --offline --lib --target-dir "$dest/math"
cargo build --locked --offline --lib --release --target-dir "$dest/math"

# Pass each dependency directory as its own argument, even with spaces in paths.
paths=()
while IFS= read -r directory; do
    paths+=("-Ldependency=$directory")
done < <(find "$dest/pip/debug" -type f \( -name '*.rlib' -o -name '*.so' \) -printf '%h\n' | sort -u)
for profile in debug release; do
    flags=()
    if [[ "$profile" == release ]]; then flags+=(-O); fi
    rustc --edition 2024 "${flags[@]}" verification/indexed.rs "${paths[@]}" \
        --extern physics_in_parallel="$dest/pip/debug/libphysics_in_parallel.rlib" \
        --extern staged_math="$dest/math/$profile/libstaged_math.rlib" -o "$dest/$profile"
    "$dest/$profile" "$dest/$profile.bin"
done
cmp "$dest/debug.bin" "$dest/release.bin"
sha256sum "$dest/debug.bin" "$dest/release.bin"

#!/usr/bin/env bash
# Run the test suite on this machine's GPU and make sure it really ran there.
# The GPU tests pass without testing anything when wgpu finds no adapter, so
# this script fails if the wrong device is picked or a GPU test is skipped.
#
# Usage: scripts/ci-gpu-test.sh <regex>
#   <regex> must match the device line printed by the cantilever example, e.g.
#   scripts/ci-gpu-test.sh 'nvidia.*f64 supported: true'
#
# WGPU_BACKEND selects the backend, CARGO_BUILD_TARGET cross-compiles (see
# scripts/android-runner.sh).
set -euo pipefail

expected="${1:?usage: $0 <regex matching the device line>}"
cd "$(dirname "$0")/.."
log="$(mktemp)"
trap 'rm -f "$log"' EXIT

# Assemble and solve on the device. Fails if there is no adapter.
cargo run --release --example cantilever -- --cells 20 3 3 --gpu-solve 2>&1 | tee "$log"
if ! grep '^device' "$log" | grep -Eiq "$expected"; then
  echo "error: the device line does not match '$expected'" >&2
  exit 1
fi

status=0
cargo test --release --tests --no-fail-fast -- --nocapture 2>&1 | tee "$log" || status=$?
if grep -Eq 'skipping (the )?GPU' "$log"; then
  echo "error: GPU tests were skipped, see 'skipping' in the output" >&2
  exit 1
fi
exit "$status"

#!/usr/bin/env bash
# Cross-compile an example for Android, push it to a USB-connected phone and
# run it there. Output prints in this terminal; result files stay on the phone
# in /data/local/tmp/prisma/output/<example> (fetch with `adb pull`).
#
# Needs: Android NDK (ANDROID_NDK_HOME set), `cargo install cargo-ndk`,
# `rustup target add aarch64-linux-android`, adb with USB debugging enabled.
#
# Usage: scripts/android-run.sh <example> [args...]
#   scripts/android-run.sh cantilever --gpu-solve
#   scripts/android-run.sh solver_bench --cells 80 8 8
set -euo pipefail

example="${1:?usage: $0 <example> [args...]}"
shift
abi="${ANDROID_ABI:-arm64-v8a}"
triple="${ANDROID_TRIPLE:-aarch64-linux-android}"
dir=/data/local/tmp/prisma

cd "$(dirname "$0")/.."
cargo ndk -t "$abi" build --release --example "$example"

adb shell mkdir -p "$dir"
adb push "target/$triple/release/examples/$example" "$dir/" >/dev/null
adb shell chmod 755 "$dir/$example"

# Quote each argument for the device shell.
quoted=""
for a in "$@"; do quoted+=" '${a//\'/\'\\\'\'}'"; done
adb shell "cd $dir && ./$example$quoted"

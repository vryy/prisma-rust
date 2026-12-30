#!/usr/bin/env bash
# Cross-compile the benchmark (benches/cpu_vs_gpu.rs), run it on a
# USB-connected Android phone and print its tables in this terminal.
#
# Needs: Android NDK (ANDROID_NDK_HOME set), `cargo install cargo-ndk`,
# `rustup target add aarch64-linux-android`, adb with USB debugging enabled.
#
# Usage: scripts/android-bench.sh [group ...] [options]
#   scripts/android-bench.sh --quick                  # small meshes
#   scripts/android-bench.sh assembly solver
#   scripts/android-bench.sh --threads 1,4,8 --csv phone.csv
#
# Takes the arguments of `cargo bench`, listed by `cargo bench -- --help`.
# The file of --csv is written on this computer, not on the phone.
#
# With several devices, set ANDROID_SERIAL to one listed by `adb devices`.
# For 32-bit devices, set ANDROID_ABI=armeabi-v7a and
# ANDROID_TRIPLE=armv7-linux-androideabi.
#
# The phone lowers its clocks when it gets hot: let it cool down between runs,
# and repeat them before comparing times.
set -euo pipefail

abi="${ANDROID_ABI:-arm64-v8a}"
triple="${ANDROID_TRIPLE:-aarch64-linux-android}"
dir=/data/local/tmp/prisma
remote_csv="$dir/bench.csv"

# Let the phone write the CSV file to its own folder; it is fetched at the end.
csv=""
args=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h | --help)
      sed -n '2,/^set /{/^#/s/^# \{0,1\}//p;}' "$0"
      exit 0
      ;;
    --csv)
      csv="${2:?--csv needs a file name}"
      shift
      ;;
    --csv=*)
      csv="${1#--csv=}"
      : "${csv:?--csv needs a file name}"
      ;;
    *) args+=("$1") ;;
  esac
  shift
done
if [ -n "$csv" ]; then
  case "$csv" in /*) ;; *) csv="$PWD/$csv" ;; esac
  if [ ! -d "$(dirname "$csv")" ]; then
    echo "error: --csv: no folder $(dirname "$csv")" >&2
    exit 2
  fi
  args+=(--csv "$remote_csv")
fi

cd "$(dirname "$0")/.."

# Before the build, which takes minutes. adb says what is wrong.
adb get-state >/dev/null
if [ -n "$csv" ]; then
  adb shell rm -f "$remote_csv" </dev/null # of an earlier run
fi

# cargo-ndk sets a runner of its own in the environment; --config overrides it.
# ${args[@]+...}: bash 3.2 of macOS rejects an empty array under `set -u`.
status=0
cargo ndk -t "$abi" bench --bench cpu_vs_gpu \
  --config "target.$triple.runner = ['$PWD/scripts/android-runner.sh']" \
  -- ${args[@]+"${args[@]}"} || status=$?

# Also after a failure: the benchmark writes the file, then reports deviations.
if [ -n "$csv" ] && adb shell "test -f $remote_csv" </dev/null; then
  adb pull "$remote_csv" "$csv" >/dev/null
  adb shell rm -f "$remote_csv" </dev/null
  echo "Copied to $csv"
fi
exit "$status"

#!/usr/bin/env bash
# Cargo runner: pushes a cross-compiled test or example to the Android device
# or emulator connected over adb, runs it there and returns its exit code.
#
# Usage: export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUNNER=$PWD/scripts/android-runner.sh
#        export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=<NDK>/.../aarch64-linux-android30-clang
#        cargo test --release --tests --target aarch64-linux-android
set -euo pipefail

bin="$1"
shift
name="$(basename "$bin")"
dir=/data/local/tmp/prisma

# These read and write files under the build machine's source tree.
case "$name" in
  inp_*|example_*) echo "$name: needs files of the build machine, not run on Android"; exit 0 ;;
esac

adb shell mkdir -p "$dir" </dev/null
adb push "$bin" "$dir/$name" >/dev/null
adb shell chmod 755 "$dir/$name" </dev/null

# Quote each argument for the device shell.
quoted=""
for a in "$@"; do quoted+=" '${a//\'/\'\\\'\'}'"; done
status=0
adb shell "cd $dir && RUST_BACKTRACE=1 ./$name$quoted" </dev/null || status=$?
adb shell rm -f "$dir/$name" </dev/null
exit "$status"

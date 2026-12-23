#!/usr/bin/env bash
# Build the prisma program and install it with the shared libraries it needs.
# Linux and macOS; on Windows use `cargo install --path . --root <folder>`.
#
# Usage: scripts/install.sh [--prefix <folder>]     (default: ~/.local)
#
# Installs
#   <folder>/bin/prisma      the program
#   <folder>/lib/prisma/     libprisma, the Rust standard library and the
#                            Vulkan loader
#
# The program finds its libraries relative to itself, so the folder can be
# moved or copied to another machine of the same kind. That machine must
# provide the C library (on Linux: glibc, no older than on the build machine)
# and a GPU driver; without a driver prisma runs on the CPU.
set -euo pipefail

usage() { echo "usage: $0 [--prefix <folder>]"; }
fail() { echo "error: $*" >&2; exit 1; }

prefix="${HOME:-}/.local"
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) [ -n "${2:-}" ] || { usage >&2; exit 2; }; prefix="$2"; shift 2 ;;
    --prefix=?*) prefix="${1#--prefix=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
mkdir -p "$prefix"
prefix="$(cd "$prefix" && pwd)" # before changing the folder
cd "$(dirname "$0")/.."

case "$(uname -s)" in
  Linux)  ext=so;    origin='$ORIGIN' ;;
  Darwin) ext=dylib; origin='@loader_path' ;;
  *) fail "not supported on $(uname -s), use: cargo install --path . --root <folder>" ;;
esac

# The library is built as a Rust dylib that shares the standard library with
# the program. This is not the crate's default, as other builds do not need it,
# so the program is linked by hand.
build="$PWD/target/shared"
unset CARGO_BUILD_TARGET CARGO_ENCODED_RUSTFLAGS
RUSTFLAGS="-C prefer-dynamic -C link-arg=-Wl,-rpath,$origin" \
  cargo rustc --release --lib --crate-type dylib --target-dir "$build"
version="$(cargo pkgid)"
CARGO_PKG_VERSION="${version##*[#@]}" rustc --edition 2024 --crate-name prisma_cli \
  -C opt-level=3 -C prefer-dynamic -C "link-arg=-Wl,-rpath,$origin/../lib/prisma" \
  --extern "prisma=$build/release/libprisma.$ext" -L "dependency=$build/release/deps" \
  -o "$build/prisma" src/main.rs

# The loader is opened at run time, so the linker does not know about it. It
# finds the GPU drivers of the machine. macOS uses Metal instead.
vulkan=""
if [ "$ext" = so ]; then
  vulkan="$( (PATH="$PATH:/sbin:/usr/sbin"; ldconfig -p) |
    awk -v arch="$(uname -m | tr _ -)" \
      '$1 == "libvulkan.so.1" && (arch != "x86-64" || /x86-64/) && !p { p = $NF } END { print p }')"
fi

lib="$prefix/lib/prisma"
mkdir -p "$prefix/bin" "$lib"
rm -f "$lib"/libstd-* # of an earlier compiler
install -m 755 "$build/prisma" "$prefix/bin/prisma"
install -m 644 "$build/release/libprisma.$ext" "$lib/"
install -m 644 "$(rustc --print target-libdir)"/libstd-*."$ext" "$lib/"
if [ -n "$vulkan" ]; then
  install -m 644 "$vulkan" "$lib/libvulkan.so.1"
elif [ "$ext" = so ]; then
  echo "warning: libvulkan.so.1 not found on this machine and not installed;" >&2
  echo "         install it (Debian: libvulkan1) and run this script again" >&2
fi

"$prefix/bin/prisma" --version >/dev/null || fail "the installed program does not start"
echo "installed:"
(cd "$prefix" && ls -1 bin/prisma lib/prisma/*)
echo "run: $prefix/bin/prisma -i job.inp -o result"

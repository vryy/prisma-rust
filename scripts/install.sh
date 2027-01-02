#!/usr/bin/env bash
# Build the prisma program and install it with the shared libraries it needs.
# Linux and macOS; on Windows use `cargo install --path . --root <folder>`.
#
# Usage: scripts/install.sh [--prefix <folder>]     (default: ~/.local)
#
# Installs
#   <folder>/bin/prisma      the program
#   <folder>/bin/examples/   example programs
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
# the program. Other builds do not need this, so it is not in Cargo.toml but in
# a copy of it.
build="$PWD/target/shared"
package="$build/package"
rm -rf "$package"
mkdir -p "$package"
awk '{ print } /^\[lib\]/ { print "crate-type = [\"dylib\"]"; n++ } END { exit n != 1 }' \
  Cargo.toml > "$package/Cargo.toml" || fail "Cargo.toml must have one [lib] section"
printf '\n[workspace]\n' >> "$package/Cargo.toml"
[ ! -f Cargo.lock ] || cp Cargo.lock "$package/"
ln -s "$PWD/src" "$PWD/examples" "$PWD/benches" "$package/" # Cargo.toml names a benchmark
# Examples are one directory deeper than bin/prisma.
cat > "$package/build.rs" <<EOF
fn main() {
    println!("cargo:rustc-link-arg-examples=-Wl,-rpath,$origin/../../lib/prisma");
}
EOF
unset CARGO_BUILD_TARGET CARGO_ENCODED_RUSTFLAGS
# search paths: between the libraries, and from the program to them
RUSTFLAGS="-C prefer-dynamic -C link-arg=-Wl,-rpath,$origin -C link-arg=-Wl,-rpath,$origin/../lib/prisma" \
  cargo build --release --bin prisma --examples --message-format=json-render-diagnostics \
    --manifest-path "$package/Cargo.toml" --target-dir "$build" | python3 -c '
import json, sys
for artifact in map(json.loads, sys.stdin):
    if artifact.get("executable") and "example" in artifact["target"]["kind"]:
        print(artifact["executable"])
' > "$build/examples.list"

# The loader is opened at run time, so the linker does not know about it. It
# finds the GPU drivers of the machine. macOS uses Metal instead.
vulkan=""
if [ "$ext" = so ]; then
  vulkan="$( (PATH="$PATH:/sbin:/usr/sbin"; ldconfig -p) |
    awk -v arch="$(uname -m | tr _ -)" \
      '$1 == "libvulkan.so.1" && (arch != "x86-64" || /x86-64/) && !p { p = $NF } END { print p }')"
fi

lib="$prefix/lib/prisma"
mkdir -p "$prefix/bin/examples" "$lib"
rm -f "$lib"/libstd-* # of an earlier compiler
install -m 755 "$build/release/prisma" "$prefix/bin/prisma"
programs=("$prefix/bin/prisma")
while IFS= read -r example; do
  install -m 755 "$example" "$prefix/bin/examples/"
  programs+=("$prefix/bin/examples/${example##*/}")
done < "$build/examples.list"
install -m 644 "$build/release/libprisma.$ext" "$lib/"
install -m 644 "$(rustc --print target-libdir)"/libstd-*."$ext" "$lib/"
if [ -n "$vulkan" ]; then
  install -m 644 "$vulkan" "$lib/libvulkan.so.1"
elif [ "$ext" = so ]; then
  echo "warning: libvulkan.so.1 not found on this machine and not installed;" >&2
  echo "         install it (Debian: libvulkan1) and run this script again" >&2
fi

if [ "$ext" = dylib ]; then
  # macOS records the path of the build folder; make it relative and sign again
  id="$(otool -D "$lib/libprisma.dylib" | tail -n 1)"
  install_name_tool -id @rpath/libprisma.dylib "$lib/libprisma.dylib"
  for program in "${programs[@]}"; do
    install_name_tool -change "$id" @rpath/libprisma.dylib "$program"
  done
  codesign --force --sign - "$lib/libprisma.dylib" "${programs[@]}"
fi

"$prefix/bin/prisma" --version >/dev/null || fail "the installed program does not start"
echo "installed:"
(cd "$prefix" && ls -1 bin/prisma bin/examples/* lib/prisma/*)
echo "run: $prefix/bin/prisma --i job.inp --o result"

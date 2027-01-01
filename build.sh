#!/usr/bin/env bash
# Builds a Blood program that uses Coldblood on Linux and puts the CUDA kernels and NVRTC beside it.
#   ./build.sh [package] [out]                      build (defaults: examples/lake bin)
#   ./build.sh [package] [out] -- [program options]  build, then render with these options
# The compiler and NVRTC go to ~/.cache, pinned by version and checksum. ENTRY overrides the entry point.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)

package=$root/examples/lake
out=$root/bin
if [ $# -gt 0 ] && [ "$1" != -- ]; then package=$1; shift; fi
if [ $# -gt 0 ] && [ "$1" != -- ]; then out=$1; shift; fi
run=0
if [ $# -gt 0 ]; then
  [ "$1" = -- ] || { echo 'Usage: ./build.sh [package] [out] [-- program options]' >&2; exit 2; }
  run=1
  shift
fi

[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || { echo "build.sh builds on Linux x86_64, not on $(uname -sm)." >&2; exit 1; }
for tool in curl unzip git; do
  command -v "$tool" >/dev/null || { echo "build.sh needs $tool." >&2; exit 1; }
done

version=0.0.30
sum=634709a5df3dcea0b6922ad6d48c426cfe92987f1457c4a13e678ab4915cf1ab
toolchain=$HOME/.cache/blood/toolchain-$version
if [ ! -x "$toolchain/blood" ]; then
  mkdir -p "$HOME/.cache/blood"
  fresh=$(mktemp -d "$HOME/.cache/blood/download-XXXXXX")
  trap 'rm -rf "$fresh"' EXIT
  curl -fsSL -o "$fresh/blood.tar.gz" \
    "https://github.com/anomalyco/blood/releases/download/v$version/blood-$version-linux-x86_64.tar.gz"
  echo "$sum  $fresh/blood.tar.gz" | sha256sum -c --quiet
  mkdir "$fresh/toolchain"
  tar xzf "$fresh/blood.tar.gz" -C "$fresh/toolchain"
  mv -T "$fresh/toolchain" "$toolchain" 2>/dev/null || [ -x "$toolchain/blood" ]
fi

# NVRTC, NVIDIA's runtime compiler, from NVIDIA's own package.
nvrtc=$HOME/.cache/coldblood/nvrtc-12.4.127
if [ ! -f "$nvrtc/libnvrtc.so.12" ]; then
  mkdir -p "$nvrtc"
  wheel=$nvrtc/nvrtc.whl
  curl -fsSL -o "$wheel" \
    https://files.pythonhosted.org/packages/2c/14/91ae57cd4db3f9ef7aa99f4019cfa8d54cb4caa7e00975df6467e9725a9f/nvidia_cuda_nvrtc_cu12-12.4.127-py3-none-manylinux2014_x86_64.whl
  echo "a178759ebb095827bd30ef56598ec182b85547f1508941a3d560eb7ea1fbf338  $wheel" | sha256sum -c --quiet
  unzip -oqj "$wheel" 'nvidia/cuda_nvrtc/lib/*' -d "$nvrtc"
  rm "$wheel"
fi

if [ -z "${BLOOD_CC:-}" ]; then
  for cc in clang clang-20 clang-19 clang-18 clang-17 clang-16; do
    if command -v "$cc" >/dev/null; then export BLOOD_CC=$cc; break; fi
  done
fi
[ -n "${BLOOD_CC:-}" ] || { echo 'Clang 16 or newer is required.' >&2; exit 1; }
export BLOOD_TOOLCHAIN=local

package=$(cd "$package" && pwd)
entry=${ENTRY:-$(basename "$package" | tr - _).main}
name=${entry%%.*}
mkdir -p "$out/kernels"
out=$(cd "$out" && pwd)
(cd "$package" && "$toolchain/blood" build "$entry" -o "$out/$name")
cp "$root"/kernels/*.cu "$out/kernels/"
cp "$nvrtc"/libnvrtc*.so* "$out/"
echo "$out/$name"
if [ "$run" = 1 ]; then exec "$out/$name" "$@"; fi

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
for tool in curl unzip git flock; do
  command -v "$tool" >/dev/null || { echo "build.sh needs $tool." >&2; exit 1; }
done

# Downloads URL, checks it and unpacks it beside FOLDER, which then takes its place whole.
# An incomplete FOLDER from before is set aside.
fetch() { # folder url sha256 unpack-command
  archive=$1.download
  fresh=$(mktemp -d "$1.XXXXXX")
  # A failure leaves nothing behind, so a full disk is free again: only the folder made above is emptied.
  trap 'rm -f "$archive"; if [ -d "$fresh" ]; then find "$fresh" -delete; fi' EXIT
  curl -fsSL -o "$archive" "$2"
  echo "$3  $archive" | sha256sum -c --quiet
  "$4" "$archive" "$fresh"
  rm "$archive"
  if [ -e "$1" ]; then mv -T "$1" "$fresh.incomplete"; fi
  mv -T "$fresh" "$1"
  trap - EXIT
}
untar() { tar xzf "$1" -C "$2"; }
unwheel() { unzip -qj "$1" 'nvidia/cuda_nvrtc/lib/*' -d "$2"; }

version=0.0.30
toolchain=$HOME/.cache/blood/toolchain-$version
# NVRTC, NVIDIA's runtime compiler, from NVIDIA's own package.
nvrtc=$HOME/.cache/coldblood/nvrtc-12.4.127
mkdir -p "$HOME/.cache/blood" "$HOME/.cache/coldblood"
# One build at a time installs: two with an empty cache would write the same files.
exec 9>"$HOME/.cache/coldblood/install.lock"
flock 9
if [ ! -x "$toolchain/blood" ]; then
  fetch "$toolchain" "https://github.com/anomalyco/blood/releases/download/v$version/blood-$version-linux-x86_64.tar.gz" \
    634709a5df3dcea0b6922ad6d48c426cfe92987f1457c4a13e678ab4915cf1ab untar
fi
if [ ! -f "$nvrtc/libnvrtc.so.12" ] || [ ! -f "$nvrtc/libnvrtc-builtins.so.12.4" ]; then
  fetch "$nvrtc" https://files.pythonhosted.org/packages/2c/14/91ae57cd4db3f9ef7aa99f4019cfa8d54cb4caa7e00975df6467e9725a9f/nvidia_cuda_nvrtc_cu12-12.4.127-py3-none-manylinux2014_x86_64.whl \
    a178759ebb095827bd30ef56598ec182b85547f1508941a3d560eb7ea1fbf338 unwheel
fi
exec 9>&-

# BLOOD_CC is taken as given; otherwise the first Clang that is new enough.
if [ -z "${BLOOD_CC:-}" ]; then
  for cc in clang clang-20 clang-19 clang-18 clang-17 clang-16; do
    command -v "$cc" >/dev/null || continue
    if [ "$("$cc" -dumpversion | cut -d. -f1)" -ge 16 ]; then export BLOOD_CC=$cc; break; fi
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
# A program may be starting from this folder: each file takes its place whole, by a rename.
publish() { # folder file...
  dir=$1; shift
  for file; do
    cp "$file" "$dir/.${file##*/}.$$"
    mv -f "$dir/.${file##*/}.$$" "$dir/${file##*/}"
  done
}
publish "$out/kernels" "$root"/kernels/*.cu
publish "$out" "$nvrtc"/libnvrtc*.so*
echo "$out/$name"
if [ "$run" = 1 ]; then exec "$out/$name" "$@"; fi

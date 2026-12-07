#!/usr/bin/env bash
# Repackages an official whisper.cpp build (the release engine.lock pins,
# ENGINE_RELEASE) into the runtime layout the plugin runs, with no compiling:
#
#   scripts/fetch-official-runtime.sh <cpu-linux|cpu-windows|cuda-windows>
#
# The asset is verified against the SHA-256 digest GitHub publishes for it
# (an asset without one is refused), unpacked, and written as
# dist-release/whisper-runtime-<backend>-<platform>.tar.gz holding one
# runtime/ folder: bin/server[.exe] with the libraries beside it (the Linux
# server finds its .so through RUNPATH $ORIGIN, Windows its DLLs by folder)
# and RUNTIME.json. Linux CUDA has no official build: scripts/build-runtime.sh.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck disable=SC1091
source "$root/engine.lock"
die() { printf 'fetch-official-runtime: %s\n' "$1" >&2; exit 2; }
[[ -n "${ENGINE_RELEASE:-}" ]] || die 'engine.lock names no ENGINE_RELEASE'
repo="${ENGINE_UPSTREAM#https://github.com/}"

case "${1:-}" in
  cpu-linux)    asset=whisper-bin-ubuntu-x64.tar.gz;       backend=cpu;  platform=linux-x86_64;   exe="" ;;
  cpu-windows)  asset=whisper-bin-x64.zip;                 backend=cpu;  platform=windows-x86_64; exe=".exe" ;;
  cuda-windows) asset=whisper-bin-win-cuda-12.4.0-x64.zip; backend=cuda; platform=windows-x86_64; exe=".exe" ;;
  *) die 'usage: fetch-official-runtime.sh <cpu-linux|cpu-windows|cuda-windows>' ;;
esac

work="$root/build/official-$1"
rm -rf "$work" && mkdir -p "$work/download" "$work/unpacked" "$work/archive/runtime/bin"
digest="$(gh api "repos/$repo/releases/tags/$ENGINE_RELEASE" \
  --jq ".assets[] | select(.name == \"$asset\") | .digest // empty")"
[[ "$digest" == sha256:* ]] || die "$ENGINE_RELEASE has no $asset with a SHA-256 digest"
gh release download "$ENGINE_RELEASE" --repo "$repo" --pattern "$asset" --dir "$work/download"
actual="$(sha256sum "$work/download/$asset" | cut -d' ' -f1)"
[[ "sha256:$actual" == "$digest" ]] || die "$asset does not match its published digest"

case "$asset" in
  *.tar.gz) tar -xzf "$work/download/$asset" -C "$work/unpacked" ;;
  *.zip) unzip -q "$work/download/$asset" -d "$work/unpacked" ;;
esac
server="$(find "$work/unpacked" -type f -name "whisper-server$exe" | head -1)"
[[ -n "$server" ]] || die "$asset has no whisper-server$exe"
from="$(dirname "$server")"
cp "$server" "$work/archive/runtime/bin/server$exe"
# the libraries the server loads, kept beside it
find "$from" -maxdepth 1 \( -name '*.so*' -o -name '*.dll' \) -exec cp -P {} "$work/archive/runtime/bin/" \;
chmod +x "$work/archive/runtime/bin/server$exe"
printf '{"version": "%s", "engine_commit": "%s", "platform": "%s", "backend": "%s", "source": "%s"}\n' \
  "$ENGINE_RELEASE" "$ENGINE_COMMIT" "$platform" "$backend" "$asset" > "$work/archive/runtime/RUNTIME.json"
mkdir -p "$root/dist-release"
out="$root/dist-release/whisper-runtime-${backend}-${platform}.tar.gz"
tar -C "$work/archive" -czf "$out" runtime
printf 'archive=%s\n' "$out"

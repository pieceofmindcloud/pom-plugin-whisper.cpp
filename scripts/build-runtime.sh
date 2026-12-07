#!/usr/bin/env bash
# Builds the Whisper engine runtime into build/runtime from the commit that
# engine.lock pins. The runtime is never committed nor embedded in the library:
# a release attaches it (pinned URL, size and SHA-256), a development node reads
# build/runtime from the mounted source (src/launch.rs, find_runtime).
#
#   scripts/build-runtime.sh [--source <engine checkout>] [--archive]
#
# --archive also writes dist-release/whisper-runtime-<backend>-<platform>.tar.gz
# (one runtime/ folder), the asset a release pins (scripts/package.sh) and the
# node downloads and verifies (src/runtime.rs).
#
# Layout the plugin expects (src/launch.rs, is_runtime):
#   build/runtime/bin/server     the engine's OpenAI-compatible server
#   build/runtime/lib/           shared libraries the server needs, if any
#   build/runtime/RUNTIME.json   {"version", "engine_commit", "platform"}
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck disable=SC1091
source "$root/engine.lock"
source_dir="$root/build/runtime-src"
archive=false
while (($# > 0)); do
  case "$1" in
    --source) source_dir="$(cd "$2" && pwd -P)"; shift 2 ;;
    --archive) archive=true; shift ;;
    *) printf 'build-runtime: unknown argument %s\n' "$1" >&2; exit 2 ;;
  esac
done

if [[ "$source_dir" == "$root/build/runtime-src" ]]; then
  if [[ ! -d "$source_dir/.git" ]]; then
    git clone --filter=blob:none "$ENGINE_REPOSITORY" "$source_dir"
  fi
  git -C "$source_dir" fetch --quiet origin "$ENGINE_BRANCH" "$ENGINE_COMMIT"
  git -C "$source_dir" checkout --quiet --detach "$ENGINE_COMMIT"
fi
commit="$(git -C "$source_dir" rev-parse HEAD)"
version="${ENGINE_RELEASE:-$(git -C "$source_dir" describe --tags --exact-match 2>/dev/null || printf %s "${commit:0:12}")}"

out="$root/build/runtime"
staging="$root/build/runtime.new"
rm -rf "$staging"
mkdir -p "$staging/bin" "$staging/lib"

# --- whisper.cpp: whisper-server, statically linked ------------------------
# WHISPER_BACKEND = cuda | hip | vulkan | metal | cpu (default: cuda when nvcc
# is on PATH or in /usr/local/cuda, metal on macOS, else cpu).
# CUDA_ARCHITECTURES narrows the CUDA build for development (e.g. 120).
backend="${WHISPER_BACKEND:-}"
if [[ -z "$backend" ]]; then
  if [[ "$(uname -s)" == Darwin ]]; then backend=metal
  elif command -v nvcc >/dev/null || [[ -x /usr/local/cuda/bin/nvcc ]] || [[ -n "${CUDA_PATH:-}" ]]; then backend=cuda
  else backend=cpu; fi
fi
flags=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DWHISPER_BUILD_SERVER=ON
  -DWHISPER_BUILD_EXAMPLES=ON -DWHISPER_BUILD_TESTS=OFF -DWHISPER_SDL2=OFF -DGGML_NATIVE=OFF)
case "$backend" in
  cuda)
    [[ -x /usr/local/cuda/bin/nvcc ]] && export PATH="/usr/local/cuda/bin:$PATH"
    flags+=(-DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF -DGGML_STATIC=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-75;80;86;89;90;120}") ;;
  hip) flags+=(-DGGML_HIP=ON ${AMDGPU_TARGETS:+-DAMDGPU_TARGETS="$AMDGPU_TARGETS"}) ;;
  vulkan) flags+=(-DGGML_VULKAN=ON) ;;
  metal) flags+=(-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON) ;;
  cpu) ;;
  *) printf 'build-runtime: unknown WHISPER_BACKEND %s\n' "$backend" >&2; exit 2 ;;
esac
exe=""
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) exe=".exe"; flags+=(-G Ninja) ;; esac
build_dir="$root/build/runtime-build-$backend"
cmake -S "$source_dir" -B "$build_dir" "${flags[@]}"
cmake --build "$build_dir" --target whisper-server -j "${BUILD_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}"
cp "$build_dir/bin/whisper-server$exe" "$staging/bin/server$exe"
if [[ -n "$exe" && "$backend" == cuda ]]; then
  # cuBLAS and the CUDA runtime are DLLs on Windows: they travel beside the server.
  for dll in "$CUDA_PATH"/bin/cudart64_*.dll "$CUDA_PATH"/bin/cublas64_*.dll "$CUDA_PATH"/bin/cublasLt64_*.dll; do
    [[ -f "$dll" ]] && cp "$dll" "$staging/bin/"
  done
fi
if [[ "$backend" == hip ]]; then
  # ROCm libraries the node image lacks travel with the server.
  ldd "$staging/bin/server" | awk '/=> \/opt\/rocm/ {print $3}' | xargs -r -I{} cp -L {} "$staging/lib/"
fi
# ---------------------------------------------------------------------------

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) platform=linux-x86_64 ;;
  Linux-aarch64) platform=linux-aarch64 ;;
  Darwin-arm64) platform=macos-aarch64 ;;
  MINGW*-x86_64|MSYS*-x86_64|CYGWIN*-x86_64) platform=windows-x86_64 ;;
  *) platform="$(uname -s)-$(uname -m)" ;;
esac
printf '{"version": "%s", "engine_commit": "%s", "platform": "%s", "backend": "%s"}\n' \
  "$version" "$commit" "$platform" "$backend" > "$staging/RUNTIME.json"
rm -rf "$out"
mv "$staging" "$out"
printf 'build-runtime: %s at %s\n' "$out" "${commit:0:12}"

if [[ "$archive" == true ]]; then
  mkdir -p "$root/dist-release" "$root/build/archive"
  rm -rf "$root/build/archive/runtime"
  cp -R "$out" "$root/build/archive/runtime"
  asset="$root/dist-release/whisper-runtime-${backend}-${platform}.tar.gz"
  tar -C "$root/build/archive" -czf "$asset" runtime
  printf 'archive=%s\n' "$asset"
fi

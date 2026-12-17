#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
platform=""
version=""
output="${root}/dist-release"
repository="${WHISPER_PLUGIN_REPOSITORY:-pieceofmindcloud/pom-plugin-whisper.cpp}"
# WHISPER_RUNTIME_ARCHIVE (GPU), WHISPER_RUNTIME_CPU_ARCHIVE (CPU) and
# WHISPER_RUNTIME_HIP_ARCHIVE (AMD cards, Linux; optional): runtime
# archives built beforehand (scripts/build-runtime.sh --archive). Each is pinned
# into the library by size and SHA-256, at the URL it gets in the release
# v<version> of the repository, where it goes beside the library. Without them
# the library pins no runtime (a node then needs one built by hand).

usage() {
  printf '%s\n' \
    'Usage: scripts/package.sh --platform <linux-x86_64|macos-aarch64|windows-x86_64> --version <semver> [options]' \
    '  --output <dir>   package directory (default: dist-release)' \
    '  --repository <owner/name>  where the release and its runtime assets live'
}

die() {
  printf 'package: %s\n' "$1" >&2
  exit 2
}

while (($# > 0)); do
  case "$1" in
    --platform) (($# >= 2)) || die '--platform requires a value'; platform="$2"; shift 2 ;;
    --version) (($# >= 2)) || die '--version requires a value'; version="$2"; shift 2 ;;
    --output) (($# >= 2)) || die '--output requires a value'; output="$2"; shift 2 ;;
    --repository) (($# >= 2)) || die '--repository requires a value'; repository="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

[[ -n "$platform" ]] || die '--platform is required'
[[ -n "$version" ]] || die '--version is required'
command -v jq >/dev/null 2>&1 || die 'jq is required'

plugin_code="$(jq -er '.plugin_code | strings' "$root/ui/manifest.json")" || die 'manifest has no plugin code'
release_code="$(jq -er '.plugin_code | strings' "$root/release/manifest.json")" || die 'release manifest has no plugin code'
[[ "$plugin_code" =~ ^[a-z][a-z0-9_]{1,63}$ ]] || die 'manifest plugin code is invalid'
[[ "$plugin_code" == "$release_code" ]] || die 'release manifest plugin code does not match the UI manifest'
[[ "$(jq -er '.schema | numbers' "$root/release/manifest.json")" == 1 ]] || die 'release manifest schema is unsupported'

case "$platform" in
  linux-x86_64) os="linux"; arch="x86_64" ;;
  macos-aarch64) os="macos"; arch="aarch64" ;;
  windows-x86_64) os="windows"; arch="x86_64" ;;
  *) die "unsupported platform: $platform" ;;
esac

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}
runtime_assets=()
pin_runtime() { # <prefix> <archive>
  local prefix="$1" archive="$2"
  [[ -n "$archive" ]] || return 0
  [[ -f "$archive" ]] || die "no runtime archive at $archive"
  export "${prefix}_SHA256=$(sha256_of "$archive")"
  export "${prefix}_SIZE=$(wc -c < "$archive" | tr -d ' ')"
  export "${prefix}_URL=https://github.com/${repository}/releases/download/v${version}/$(basename "$archive")"
  runtime_assets+=("$archive")
}
pin_runtime WHISPER_RUNTIME "${WHISPER_RUNTIME_ARCHIVE:-}"
pin_runtime WHISPER_RUNTIME_CPU "${WHISPER_RUNTIME_CPU_ARCHIVE:-}"
pin_runtime WHISPER_RUNTIME_HIP "${WHISPER_RUNTIME_HIP_ARCHIVE:-}"

build_output="$("$root/scripts/build.sh" --platform "$platform" --output "$output")"
artifact="$(printf '%s\n' "$build_output" | sed -n 's/^artifact=//p')"
sha256="$(printf '%s\n' "$build_output" | sed -n 's/^sha256=//p')"
size="$(printf '%s\n' "$build_output" | sed -n 's/^size=//p')"
target="$(printf '%s\n' "$build_output" | sed -n 's/^target=//p')"

metadata="${output}/pom-plugin-whisper.cpp-${platform}.metadata.json"
public_manifest="${output}/pom-plugin-${platform}.json"
preferences="$(jq -c '.preferences' "$root/release/manifest.json")" || die 'release manifest preferences are invalid'
feature_set="$(jq -c '.feature_set' "$root/release/manifest.json")" || die 'release manifest feature set is invalid'
# null for a legacy plugin, which runs without a sandbox.
sandbox="$(jq -c '.sandbox' "$root/release/manifest.json")" || die 'release manifest sandbox is invalid'
cat > "$metadata" <<JSON
{
  "plugin_code": "${plugin_code}",
  "version": "${version}",
  "platform": "${platform}",
  "target": "${target}",
  "plugin_abi": 1,
  "sha256": "${sha256}",
  "size": ${size},
  "artifact": "$(basename "$artifact")",
  "feature_set": ${feature_set},
  "preferences": ${preferences},
  "sandbox": ${sandbox}
}
JSON
jq -n \
  --slurpfile contract "$root/release/manifest.json" \
  --arg release_id "v${version}" \
  --arg version "$version" \
  --arg os "$os" \
  --arg arch "$arch" \
  --arg asset "$(basename "$artifact")" \
  --arg sha256 "$sha256" \
  --argjson size "$size" \
  '($contract[0]) + {
    release_id: $release_id,
    version: $version,
    os: $os,
    arch: $arch,
    asset: $asset,
    sha256: $sha256,
    size: $size
  }' > "$public_manifest" || die 'could not generate the GitHub release manifest'

for asset in ${runtime_assets[@]+"${runtime_assets[@]}"}; do
  [[ "$(cd "$(dirname "$asset")" && pwd -P)" == "$(cd "$output" && pwd -P)" ]] || cp -f "$asset" "$output/"
  printf 'runtime_asset=%s\n' "$output/$(basename "$asset")"
done
printf 'artifact=%s\nmetadata=%s\npublic_manifest=%s\nsha256=%s\nsize=%s\nversion=%s\nplatform=%s\n' \
  "$artifact" "$metadata" "$public_manifest" "$sha256" "$size" "$version" "$platform"

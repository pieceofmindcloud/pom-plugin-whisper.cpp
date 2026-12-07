# pom-plugin-whisper.cpp

Speech to text for the POM with [whisper.cpp](https://github.com/ggml-org/whisper.cpp)
(`plugin_code: whisper`, service `kind: "audio"`). A native `cdylib` loaded by
`pom-plugin-host`; it supervises one loopback `whisper-server` per audio
deployment and exposes a token-protected bridge to the node. MIT licensed.

- Plan: `docs/PLAN.md`. Implementation and the `audio.*` contract:
  `docs/IMPLEMENTATION.md`.
- whisper.cpp is the official repository, pinned in `engine.lock` at one of its
  numbered builds (`ENGINE_RELEASE`, a `b####` release, which carries binaries).

## The runtime (`whisper-server`)

A release library pins its runtimes by URL, size and SHA-256 (`build.rs`,
`src/runtime.rs`) and the node downloads and verifies the one it needs on first
use: the GPU one where an NVIDIA driver is present, else the CPU one. Linux and
Windows today; macOS later.

| Runtime | Source |
|---|---|
| Linux CPU, Windows CPU, Windows CUDA (12.4) | the official whisper.cpp binaries of `ENGINE_RELEASE`, verified by GitHub's digest and repackaged (`scripts/fetch-official-runtime.sh`) |
| Linux CUDA | no official binary: built from `ENGINE_COMMIT` (`scripts/build-runtime.sh --archive`, NVIDIA's devel image, Turing to Blackwell) |

Workflows: `engine-update.yml` (daily) opens a pull request when whisper.cpp
publishes a newer numbered build; merging it runs `runtime.yml`, which
publishes the four runtimes to the rolling release `whisper-runtime`;
`publish-release.yml` packages the plugin pinned to them and attaches them to
the release. A development node keeps reading `build/runtime` of the mounted
source (or `POM_WHISPER_RUNTIME_DIR`) and downloads nothing.

## Layout

| Path | What it is |
|---|---|
| `src/abi.rs` | C ABI v1 boundary |
| `src/lib.rs` | entry `pom_whisper_plugin_v1`, dispatch of `host.*`, `ui.*`, `rpc.*`, `audio.*` |
| `src/audio.rs` | the audio deployments: one supervised `whisper-server` each, `served.json`, service and status |
| `src/bridge.rs` | loopback `POST /pom/transcribe` (audio body, NDJSON segments) |
| `src/launch.rs` | runtime lookup and the `whisper-server` command line, GPU pinning |
| `src/settings.rs` | deployment settings (threads, flash attention, beam size, GPU) |
| `src/http.rs` | minimal loopback HTTP/1.1 |
| `src/runtime.rs` | the pinned runtime of a release: download, SHA-256 check, unpack, GPU or CPU flavor |
| `scripts/build-runtime.sh` | builds `whisper-server` into `build/runtime` (`WHISPER_BACKEND=cuda|hip|vulkan|metal|cpu`), `--archive` for a release asset |
| `scripts/fetch-official-runtime.sh` | repackages an official whisper.cpp binary as a runtime asset |
| `scripts/verify-audio-plugin.py` | drives the built library through the real `pom-plugin-host`: serve a real model, transcribe, refusals, release |
| `ui/`, `i18n/` | the status screen |

## Build and verify

```bash
scripts/build-ui.sh
POM_UI_REQUIRE_DIST=1 cargo test --locked
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
tests/test_ci_plan.sh
CUDA_ARCHITECTURES=120 scripts/build-runtime.sh     # development: one CUDA arch
cargo build --release --locked
scripts/verify-audio-plugin.py --host <pom-plugin-host> --lib target/release/libpom_plugin_whisper_cpp.so \
  --model /path/ggml-base.bin --audio build/runtime-src/samples/jfk.wav --expect "ask not"
```

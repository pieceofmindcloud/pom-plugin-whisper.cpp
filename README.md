# pom-plugin-whisper.cpp

Speech to text for the POM with [whisper.cpp](https://github.com/ggml-org/whisper.cpp)
(`plugin_code: whisper`, service `kind: "audio"`). A native `cdylib` loaded by
`pom-plugin-host`; it supervises one loopback `whisper-server` per audio
deployment and exposes a token-protected bridge to the node. MIT licensed.

- Plan: `docs/PLAN.md`. Implementation and the `audio.*` contract:
  `docs/IMPLEMENTATION.md`.
- whisper.cpp is the official repository, pinned in `engine.lock` at one of its
  numbered builds (`ENGINE_RELEASE`, a `b####` release, which carries binaries).

## Voice commands

The screen's "Voice commands" panel listens on the browser's microphone. While
someone speaks it transcribes ~2.5 s windows on a Whisper deployment of the
network and looks for a wake word (any word or phrase, `ui/src/voice/wake.ts`:
normalized, with a small edit distance set by the sensitivity). Once heard it
records the command until a silence, transcribes it and sends the text to:

- the POM Chat, as a turn or into the message box, optionally addressed to a
  plugin (`@harness ...`), through the host SDK's `chat.send`;
- another plugin as an event, `plugin.message` of type `whisper.transcript`
  with `{text, wake_word, language, duration, at}` (`host_api` `/message`);
- another plugin's MCP tool, with the text in the argument chosen
  (`host_api` `/tools/call`).

"Record my wake word" enrolls the speaker: three takes of the first wake word,
each transcribed, and the spellings Whisper produced for that voice become
accepted variants. No audio is kept anywhere; the settings live in
`<plugin dir>/voice.json` (`src/voice.rs`). Needs POM host SDK version 11
(`audio`, `chat`) and an audio deployment; the microphone needs HTTPS or
localhost.

## The runtime (`whisper-server`)

A release library pins its runtimes by URL, size and SHA-256 (`build.rs`,
`src/runtime.rs`) and the node downloads and verifies the one it needs on first
use: the GPU one where an NVIDIA driver is present, else the CPU one. Linux and
Windows today; macOS later.

| Runtime | Source |
|---|---|
| Linux CPU, Windows CPU, Windows CUDA (12.4) | the official whisper.cpp binaries of `ENGINE_RELEASE`, verified by GitHub's digest and repackaged (`scripts/fetch-official-runtime.sh`) |
| Linux CUDA | no official binary: built from `ENGINE_COMMIT` (`scripts/build-runtime.sh --archive`, NVIDIA's devel image, Turing to Blackwell) |
| Linux HIP (AMD cards) | built from `ENGINE_COMMIT` in ROCm's image (`scripts/build-runtime.sh --hip --archive`, RDNA3 and RDNA4: `gfx1100;gfx1101;gfx1102;gfx1201`), with the ROCm libraries the node lacks in its `lib/`; optional in a release |

Workflows: `engine-update.yml` (daily) opens a pull request when whisper.cpp
publishes a newer numbered build; merging it runs `runtime.yml`, which
publishes the four runtimes to the rolling release `whisper-runtime`;
`publish-release.yml` packages the plugin pinned to them and attaches them to
the release. A development node keeps reading `build/runtime` of the mounted
source (or `POM_WHISPER_RUNTIME_DIR`), and `build/runtime-hip` (or
`POM_WHISPER_RUNTIME_HIP_DIR`) for a deployment on an AMD card, and downloads
nothing. A deployment on an AMD card always takes the HIP runtime, pinned with
`HIP_VISIBLE_DEVICES`: without one it fails and says so, never falling back to
the CUDA runtime (which would load on the default NVIDIA card).

## Layout

| Path | What it is |
|---|---|
| `src/abi.rs` | C ABI v1 boundary |
| `src/lib.rs` | entry `pom_whisper_plugin_v1`, dispatch of `host.*`, `ui.*`, `rpc.*`, `audio.*` |
| `src/audio.rs` | the audio deployments: one supervised `whisper-server` each, `served.json`, service and status |
| `src/bridge.rs` | loopback `POST /pom/transcribe` (audio body, NDJSON segments) |
| `src/launch.rs` | runtime lookup and the `whisper-server` command line, GPU pinning |
| `src/voice.rs` | voice commands: settings (`voice.json`), targets (plugins and their MCP tools), delivery over `host_api` |
| `ui/src/voice/` | microphone capture and WAV (`audio.ts`), wake word matching (`wake.ts`), the listening loop and enrollment takes (`listener.ts`) |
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

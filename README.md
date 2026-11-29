# pom-plugin-whisper.cpp

Speech to text for the POM with [whisper.cpp](https://github.com/ggml-org/whisper.cpp)
(`plugin_code: whisper`, service `kind: "audio"`). A native `cdylib` loaded by
`pom-plugin-host`; it supervises one loopback `whisper-server` per audio
deployment and exposes a token-protected bridge to the node. MIT licensed.

- Plan: `docs/PLAN.md`. Implementation and the `audio.*` contract:
  `docs/IMPLEMENTATION.md`.
- whisper.cpp is the official repository, pinned in `engine.lock`.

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
| `scripts/build-runtime.sh` | builds `whisper-server` into `build/runtime` (`WHISPER_BACKEND=cuda|hip|vulkan|metal|cpu`) |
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

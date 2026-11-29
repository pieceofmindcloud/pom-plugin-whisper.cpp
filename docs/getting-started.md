# Whisper

Whisper turns speech into text on this machine with
[whisper.cpp](https://github.com/ggml-org/whisper.cpp). The POM serves a
Whisper model here as an **audio deployment**; the plugin starts one
`whisper-server` per deployment and the POM sends it audio files.

## What the screen shows

- **Runtime**: the whisper.cpp version and backend (CUDA, ROCm, Vulkan,
  Metal or CPU) installed on this machine.
- **Audio models served**: each deployment, its model file, GPU, the
  transcriptions running now and its state.
- **Whisper log**: the servers' own output (administrators only). It never
  holds audio or transcribed text.

## Audio formats

WAV, MP3, FLAC and Ogg Vorbis, up to 64 MiB. Opus, WebM and M4A are refused
with a clear message.

## Models

Whisper models are `ggml-*.bin` files, such as `ggml-large-v3-turbo.bin`
or `ggml-base.bin` from
[ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp).

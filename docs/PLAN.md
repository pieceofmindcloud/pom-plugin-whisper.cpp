# Plano: pom-plugin-whisper.cpp

Transcrição de áudio (ASR) no POM com whisper.cpp. Rascunho, 2026-11-29.

## 1. O que foi identificado

### Skills do pom-jair
- `creating-pom-plugins`: todo plugin é um `cdylib` carregado pelo
  `pom-plugin-host` (processo separado do `pom`), criado por
  `scripts/new-plugin.sh` a partir de `template/` (ABI C v1, UI, release,
  testes de contrato).
- `pom-inference-engine`: engine = **fork** (branch `pom`, branches neutras
  `feature/*`) + plugin que **supervisiona o servidor do engine como processo
  filho** em loopback e fala o contrato `engine.*` (`engine.load`, `status`,
  `upstream`, `unload`; geração `POST /pom/generate` em NDJSON).

### Consequência para o ggml
O plugin roda fora do processo do POM e o whisper.cpp roda como filho do
plugin (`whisper-server`). Não há link com o llama.cpp in-process, então **não
há conflito de símbolos ggml**: cada runtime tem o seu. Isso corrige a
preocupação anterior (que supunha crate in-process como o
`pom-plugin-llama.cpp`, que é a exceção).

### Por que o contrato `engine.*` não serve como está
`engine.*` é de LLM: `architectures` de GGUF, `/pom/generate` com prompt,
tokens, sessões, stages, `n_ctx`. Whisper recebe áudio e devolve segmentos
com timestamps. Forçar isso em `kind: "inference"` faria o deploy oferecer o
whisper para chat e o gateway planejar como LLM.

O modelo mais próximo é o de **imagem** (`kind: "image"`,
`pom-plugin-imagestudio`): deployments próprios (`image_deployments`),
`component.serve/release/upstream`, `in_flight` por réplica, rota OpenAI
própria (`/v1/images/generations` em `chat_tools.rs`), mídia guardada pelo
nó (`chat_image.rs`, que já reconhece wav/mp3/flac/ogg).

### Modelos
Whisper usa `ggml-*.bin` (magic `ggml` + hparams), não GGUF. Hoje o catálogo
LLM (`models/catalog.rs`) só vê `.gguf` e o de imagem
(`models/image_catalog.rs`) exclui `.bin` de propósito. Precisa de um
catálogo de áudio.

## 2. Proposta de arquitetura

```
cliente ──/v1/audio/transcriptions──▶ gateway POM (qualquer nó)
            escolhe réplica (menos in_flight) ── assinado ──▶ nó dono
            /api/internal/plugins/whisper/audio/transcribe
                         │ loopback + token
                         ▼
              pom-plugin-whisper (cdylib no plugin-host)
                         │ supervisiona
                         ▼
              whisper-server 127.0.0.1:<porta> (runtime pinado)
```

Novo tipo de serviço `kind: "audio"`, paralelo ao `image`, com um contrato
pequeno `audio.*`.

## 3. Mudanças no POM (pom-jair, branch `jair`)

1. **Contrato e serviço** (`plugin_services.rs`): aceitar `kind: "audio"`
   com `models` (arquivos servidos), `tasks` (`transcribe`, `translate`),
   `languages`, `in_flight`, `logs`. Documentar em
   `docs/subsystems/plugins-ui.md` e num novo `docs/subsystems/audio.md`.
2. **Catálogo de áudio** (`models/audio_catalog.rs`): achar `ggml-*.bin` /
   `.gguf` de whisper pelo magic e hparams (n_audio_state, n_text_layer,
   multilíngue vs `.en`), nunca pelo nome; expor em `host_api`
   `GET /catalog/audio` e na UI de modelos. Download pelo plugin
   hugging-face (`ggerganov/whisper.cpp`).
3. **Deployments de áudio** (`audio_records.rs`, a partir de
   `image_records.rs`): `audio_deployments` com nome, arquivo
   (`FileIdentity`), máquinas, opções (threads, `flash_attn`, VAD). Atribuição
   por nó → `audio.serve` / `audio.release` no plugin (como
   `components.rs`). Plano simples: uma réplica por máquina, sem stages.
4. **GPU** (`gpu_arbiter.rs`): o whisper divide a placa com LLMs; tratar como
   o ComfyUI (yield/descarregar ociosos ou reservar VRAM do modelo).
5. **Gateway** (novo `audio_routes.rs`):
   - `POST /v1/audio/transcriptions` e `/v1/audio/translations`
     (multipart OpenAI: `file`, `model`, `language`, `prompt`,
     `response_format` json|text|srt|vtt|verbose_json, `temperature`,
     `timestamp_granularities`).
   - `model` = nome do deployment de áudio; `GET /v1/models` lista com tipo.
   - Escolha da réplica por `in_flight`; encaminhamento assinado à rota
     interna do nó dono.
   - Limite de tamanho (25 MiB como a OpenAI, configurável) e escopo
     `AnyMember` em `routes/mod.rs`.
6. **Quota e métricas** (`backend/quota.rs`, metering): cobrar por segundo
   de áudio; registrar no log de requisições.
7. **Chat** (frontend + `chat_tools.rs`): anexar/gravar áudio no chat →
   transcrever no deployment escolhido → texto vai para o LLM. Opcional
   numa segunda fase: ferramenta `transcribe` para o modelo.
8. **UI de deploy**: aba "Áudio" ao lado de "Imagem" (escolher arquivo,
   máquinas, opções).
9. **pom-cluster-config**: adicionar o repositório em
   `scripts/clone-repos.sh` (`scripts/` é autorizado).

## 4. O plugin (pom-plugin-whisper.cpp, `main`)

Scaffold com `new-plugin.sh --code whisper --name "Whisper"`, depois as
partes de engine do overlay de `pom-inference-engine` adaptadas:

| Arquivo | Papel |
|---|---|
| `engine.lock` | commit do whisper.cpp (oficial ou fork `pom`) + versão |
| `scripts/build-runtime.sh` | compila `whisper-server` em `build/runtime` por backend: CUDA (estático), HIP/ROCm (libs em `lib/`), Vulkan, Metal (+ Core ML opcional), CPU; `RUNTIME.json` |
| download verificado | release pinada por plataforma/backend, sha256 (receita "verified runtime download") |
| `src/launch.rs` | `whisper-server --host 127.0.0.1 --port <p> -m <modelo> -t <threads> [-fa] [--vad ...]`, `CUDA_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES` a partir de `gpu_devices`, sem logar prompts |
| `src/audio.rs` | `audio.serve`, `audio.release`, `audio.status`, `audio.upstream`; um filho por modelo servido; estado em `<dir do plugin>/served.json` |
| `src/bridge.rs` | rota loopback `POST /pom/transcribe` (token): recebe áudio + opções, converte para WAV 16 kHz mono se preciso, chama o `/inference` do whisper-server, devolve NDJSON (`{"seg": {start,end,text}}`, `{"p": [...]}`, `{"done": {language, duration_s, timings}}`, `{"error"}`) |
| `host.services` | `kind: "audio"`, `status`, `version`, `models`, `in_flight`, `logs: true` |
| `rpc.logs` + tela | log do whisper-server pelo terminal do POM (`hostTerminal()`) |
| `ui/manifest.json` | `lifecycle: resident` + `surface: "service"` (serviço sempre ativo, sem ícone no dock; janela de configurações via engrenagem), uma entrada de menu "Whisper" (`/main`: status, deployments e comandos de voz) |
| testes | contrato, servidor mock (`mock-openai-server.py` adaptado), `verify-engine-plugin.py` adaptado para `audio.*` |

**Decodificação de áudio:** o whisper-server aceita WAV e, com `--convert`,
chama o `ffmpeg`. Evitar dependência de `ffmpeg` no sistema: converter no
bridge em Rust (`symphonia` para mp3/flac/ogg/m4a + reamostragem para
16 kHz mono).

## 5. Fork do whisper.cpp

Para L0 (rodar e transcrever), o whisper.cpp oficial basta: o servidor já
existe. Fork `pieceofmindcloud/whisper.cpp` com branch `pom` só quando
surgir uma necessidade real (por exemplo, streaming de segmentos no
`/inference`, cancelamento ao desconectar, health que espera o load), sempre
em `feature/*` neutras a partir de `upstream/master`.

## 6. Fases

| Fase | Entrega | Verificação |
|---|---|---|
| F0 | scaffold, `build-runtime.sh` CUDA+CPU, supervisor, `rpc.logs` | o plugin sobe o whisper-server com um modelo fixo; log na tela Logs |
| F1 | contrato `audio.*` no plugin + bridge `/pom/transcribe` com conversão de formatos | teste com mock e com `ggml-large-v3-turbo` real: wav/mp3/flac |
| F2 | POM: `kind: audio`, catálogo, deployments, `audio.serve` | deploy pela UI numa máquina do Ksia |
| F3 | POM: `/v1/audio/transcriptions` e `translations`, escolha de réplica, quota | cliente OpenAI (`openai.audio.transcriptions.create`) contra o gateway, de outra máquina |
| F4 | áudio no chat (anexo/gravação → texto) | conversa com nota de voz |
| F5 | HIP/ROCm, Vulkan, Metal (+Core ML), pacotes por plataforma, release no license server | build e transcrição em AMD e macOS |
| F6 (opcional) | streaming/tempo real (microfone, `stream`), diarização, VAD | — |

### Estado (2026-12-07)

| Fase | Estado |
|---|---|
| F0, F1 | feitas (plugin) |
| F2 | feita no POM: `kind: "audio"` (`plugin_services::AudioModel`), catálogo por cabeçalho, `audio_deployments`, `audio.serve/release`, aba "Modelo de áudio" no Deploy e linhas na tela de implantações |
| F3 | feita no POM: `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/audio/models`, escolha de réplica por `in_flight`, rota interna assinada. Quota por segundo de áudio ainda **não** (só log) |
| F4 | parcial: anexo de áudio no Chat vira texto. Falta a ferramenta de transcrição para o LLM e a gravação pelo microfone (WebM/Opus) |
| F5 | pendente: builds HIP/Vulkan/Metal e release no license server exigem as máquinas e as credenciais |

O contrato do lado do POM está em `docs/subsystems/audio.md` do repositório do POM.

## 7. Decisões (2026-11-29)

1. whisper.cpp oficial pinado; fork só quando houver necessidade.
2. Tipo de serviço `audio`.
3. Licença MIT.
4. Chat: ferramenta de transcrição para o LLM e anexo de áudio transcrito.

Implementação do plugin (F0-F1): `IMPLEMENTATION.md`. Nota: o whisper-server
decodifica WAV/MP3/FLAC/Ogg Vorbis sozinho (miniaudio), então a conversão em
Rust com `symphonia` da seção 4 não é necessária.

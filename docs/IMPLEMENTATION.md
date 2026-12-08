# Plano de implementação: pom-plugin-whisper.cpp

Escopo deste documento: o **plugin** (fases F0 e F1 de `PLAN.md`). As fases
F2 a F5 (POM: tipo `audio`, catálogo, deployments, `/v1/audio/*`, chat,
plataformas) ficam para depois e usam o contrato definido aqui.

Decisões (2026-11-29):

- whisper.cpp **oficial pinado** (`engine.lock`: `ggml-org/whisper.cpp`
  v1.9.6, `96ec4d9`); fork só quando houver necessidade real.
- Tipo de serviço **`audio`**.
- Licença **MIT**.
- No chat: **ferramenta** de transcrição para o LLM e **anexo de áudio
  transcrito** automaticamente (F4).

## 1. Forma do plugin

`cdylib` no `pom-plugin-host`, criado com `new-engine-plugin.sh` (skill
`pom-inference-engine`) e adaptado: o contrato `engine.*` (LLM) é trocado por
`audio.*`. O plugin supervisiona **um `whisper-server` por deployment**
(processo filho, loopback, porta própria) e expõe **uma** ponte loopback com
token para o nó.

```
nó POM ──audio.*──▶ plugin (src/audio.rs, thread gerente)
                       ├─ whisper-server deploy A  127.0.0.1:pA
                       └─ whisper-server deploy B  127.0.0.1:pB
nó POM ──POST /pom/transcribe?deploy_id=A (Bearer)──▶ ponte (src/bridge.rs)
                       └─ multipart /inference ──▶ pA
```

Sem ggml no processo do plugin: nenhum conflito com o llama.cpp do POM.

## 2. Contrato `audio.*` (o POM implementa na F2)

Só o nó local chama, pelo plugin host.

| Operação | Pedido | Resposta |
|---|---|---|
| `audio.serve` | no nível da requisição, ao lado de `operation` (`params` ainda aceito): `deploy_id` (`[A-Za-z0-9_.-]{1,64}`), `name`, `model_path` (absoluto), `gpus`, `gpu_devices` (`{index, vendor, ordinal, ...}`), `settings` | `{"status": "accepted"}` na hora (o load roda na thread do plugin) ou `{"status": "refused", "error"}` (mesma forma do imagestudio) |
| `audio.release` | `deploy_id` no nível da requisição | `{"status": "accepted"}`; para o servidor e libera GPU/RAM |
| `audio.status` | - | `{runtime: {ready, version}, in_flight, deployments: [{deploy_id, name, state: loading|ready|error, detail, model_path, in_flight, seconds_in_state}]}` |
| `audio.upstream` | `deploy_id` opcional no nível da requisição | sem id: `{status: "ready", port, token}` da ponte; com id: o mesmo só se aquele deployment estiver `ready`, senão `{status: "starting"}` ou `{status: "error", error}` |

Os deployments servidos ficam em `<dir do plugin>/served.json` e voltam
sozinhos quando o plugin host reinicia.

### Serviço (`host.services`)

```json
{"id": "whisper", "kind": "audio", "name": "Whisper", "status": "ready|waiting|starting|error",
 "version": "<runtime>", "detail": "...", "tasks": ["transcribe", "translate"],
 "formats": ["wav", "mp3", "flac", "ogg"], "models": [{"deploy_id", "name", "file", "state", "in_flight"}],
 "in_flight": 0, "settings": [...], "logs": true}
```

### Ponte: `POST /pom/transcribe`

`Authorization: Bearer <token>`. Corpo: **os bytes do arquivo de áudio**
(até 64 MiB). Query: `deploy_id` (obrigatório), `task`
(`transcribe`|`translate`), `language` (ISO ou `auto`), `prompt`,
`temperature`, `timestamps` (`segment`|`word`).

Resposta NDJSON:

| Linha | Significado |
|---|---|
| `{"seg": {"id", "start", "end", "text", "words"?}}` | um segmento, em ordem (segundos) |
| `{"done": {"task", "language", "duration", "text", "timings": {"total_ms"}}}` | fim; `duration` em segundos de áudio (para quota e métricas) |
| `{"error": "..."}` | falhou; nada depois |

Também `GET /pom/status` → `{deployments: {<id>: bool}, in_flight}`.

O whisper-server v1.9.6 não transmite segmentos aos poucos: as linhas `seg`
chegam todas ao fim. O contrato já é em linhas para permitir streaming quando
o engine tiver (motivo possível para um fork no futuro).

### Formatos de áudio

O whisper-server decodifica na memória com miniaudio + stb_vorbis: **WAV,
MP3, FLAC e Ogg Vorbis**, reamostrando para 16 kHz. Não precisa de `ffmpeg`
nem de decodificação em Rust. A ponte reconhece o formato pelos bytes
iniciais e recusa os outros (Opus, WebM, M4A/AAC) com erro legível. Áudio
gravado no navegador (WebM/Opus) é problema da F4: a UI grava em WAV, ou
entra um decodificador Opus depois.

## 3. Arquivos

| Arquivo | Conteúdo |
|---|---|
| `engine.lock` | repositório oficial, branch `master`, commit v1.9.6 |
| `scripts/build-runtime.sh` | cmake `-DWHISPER_BUILD_SERVER=ON -DBUILD_SHARED_LIBS=OFF`, backend por `WHISPER_BACKEND`=`cuda|hip|vulkan|metal|cpu` (padrão: cuda se houver `nvcc`, metal no macOS, senão cpu), CUDA estático; copia `whisper-server` para `build/runtime/bin/server` e grava `RUNTIME.json` com o backend |
| `src/launch.rs` | linha de comando: `--host 127.0.0.1 --port P -m <modelo> -t <threads> -fa|-nfa [-bs N] [-ng]`; GPU: primeira de `gpu_devices`/`gpus` → `CUDA_VISIBLE_DEVICES` (nvidia) ou `HIP_VISIBLE_DEVICES` (amd); health = `GET /` (o servidor só escuta depois de carregar o modelo) |
| `src/settings.rs` | `threads` (1..64, padrão 4), `flash_attn` (padrão sim), `beam_size` (1..8), `use_gpu` (padrão sim) |
| `src/audio.rs` (era `engine.rs`) | `ServeRequest`, thread gerente com `HashMap<deploy_id, Instância>`, grupos de processo, PID por deployment (`run/<id>.pid`), log comum `run/engine.log`, `served.json`, serviço e status |
| `src/bridge.rs` | `/pom/transcribe`: valida, reconhece o formato, monta o multipart, chama `/inference` com `response_format=verbose_json`, `no_language_probabilities=true` e `suppress_nst=true`, converte em NDJSON sem as legendas de não-fala (`without_captions`: `[MÚSICA DE FUNDO]`, `(risos)`, `♪`; um segmento só de legenda some); `in_flight` total e por deployment |
| `src/http.rs` | `MAX_BODY` 64 MiB; resto igual |
| `src/lib.rs` | `audio.*`, `host.services`, `rpc.status`, `rpc.logs` |
| `ui/src/screens/Main.tsx` | runtime + tabela de deployments + log no terminal do POM |
| `README.md`, `AGENTS.md`, `LICENSE` (MIT), `release/manifest.json` | documentação e licença |

## 4. Testes

- Unidade: leitura do `audio.serve` (padrões, caminhos relativos e ids
  inválidos recusados), linha de comando (loopback, GPU por fabricante, sem
  segredo), reconhecimento de formato, montagem do multipart, conversão de
  `verbose_json` para NDJSON, serviço sem segredo.
- Integração no `cargo test`: um whisper-server falso numa thread
  (`TcpListener`) que confere o multipart e responde `verbose_json`; a ponte
  de verdade na frente dele.
- Manual (F1): `scripts/build-runtime.sh` (CUDA) e um modelo real
  (`ggml-base.bin`/`ggml-large-v3-turbo-q5_0.bin`) com
  `scripts/verify-audio-plugin.py`, que carrega a biblioteca pelo
  `pom-plugin-host` real, chama `audio.serve`, espera `ready`, transcreve,
  confere as recusas e libera.
- Sempre: `scripts/build-ui.sh && POM_UI_REQUIRE_DIST=1 cargo test --locked`,
  `cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings`,
  `tests/test_ci_plan.sh`.

## 5. Ordem

1. F0: lock, `build-runtime.sh`, `launch.rs`, `settings.rs`, `audio.rs`
   (supervisão de vários servidores), `lib.rs`, serviço `audio`, `rpc.logs`,
   tela.
2. F1: ponte `/pom/transcribe`, formatos, testes com o servidor falso,
   runtime real e teste manual.
3. Commit e push em `main`; adicionar o repositório em
   `pom-cluster-config/scripts/clone-repos.sh` só junto da F2 (quando o POM
   souber usar o serviço).

## 6. F2+ no POM (2026-12-07)

Entregue no POM (`crates/node/src/audio.rs`, `docs/subsystems/audio.md`): o
serviço `audio`, o catálogo `ggml-*.bin` pelo cabeçalho, `audio_deployments`,
`audio.serve/release` com restauração, a rota interna assinada até a ponte,
`/v1/audio/transcriptions|translations|models` e o anexo de áudio no Chat.
Ainda pendente:

- quota por `done.duration` e registro no log de requisições;
- árbitro de GPU;
- ferramenta de transcrição para o LLM e gravação no navegador;

Notas originais:

- POM: aceitar `kind: "audio"` em `plugin_services.rs`, catálogo
  `ggml-*.bin`, `audio_deployments`, chamar `audio.serve/release`, rota
  interna assinada até a ponte, `/v1/audio/transcriptions|translations`,
  quota por `done.duration`, árbitro de GPU (o whisper-server não descarrega
  sozinho; liberar = `audio.release`).
- VAD (`--vad -vm <silero>`) quando o catálogo souber achar o modelo VAD.
- Release por plataforma (CUDA/HIP/Vulkan/Metal) no license server.

# API & Model Catalog — kilo-swarm

Tanggal snapshot: 2026-12-16T01:37:00.168222Z

## Ringkasan Kredensial & Provider
- **NVIDIA direct keys aktif**: 5 (rotasi idle-first + LRU/EWMA)
- **OpenRouter keys aktif**: 1 (BYOK/preset; model `:free` DILARANG default)
- **Router lokal (swarm)**: 1 key (Bearer token di `SWARM_ROUTER_KEY`)
- **Opsional 3D API** (tidak terkonfigurasi): Tripo, 3DAI Studio, Meshy — env `SWARM_TRIPO_KEY`, `SWARM_3DAISTUDIO_KEY`, `SWARM_MESHY_KEY`
- **TRELLIS di NVIDIA NIM** (v6, UTAMA): endpoint `https://ai.api.nvidia.com/v1/genai/microsoft/trellis` — pakai `SWARM_NV_KEY_1..5` yang sama; gratis (rate-limit ~40 req/menit per key); input text atau image, output GLB (base64). Dipakai `nai_3d.py` backend `nv_trellis`.
- **HF Spaces gratis** (v6): `microsoft/TRELLIS.2` (TRELLIS.2-4B, PBR, `/generate_glb`) dan `tencent/Hunyuan3D-2.1` (`/generation_all`) via gradio_client — kuota ZeroGPU anonim terbatas (cooldown otomatis di `models/backend_state.json`); `SWARM_HF_TOKEN` menambah kuota (PRO = penuh).
- **TripoSR lokal CPU** (v6): neural image-to-3D offline tanpa kunci/GPU — `./setup_triposr.sh` lalu `SWARM_TRIPOSR_DIR`
- **Lokal/Others**: Ollama (vision evaluator), Context7 (remote MCP), Pollinations (image gen), DuckDuckGo/Bing (websearch)

## Katalog Model Live (router `/status`)
- **NVIDIA**: 23 model  • live=True
- **OpenRouter**: 91 model  • live=True
- **Total**: 114 model

### NVIDIA (23 model)
| Model ID | Context Length | Max Output Tokens |
|---|---:|---:|
| `bigcode/starcoder2-15b` | — | — |
| `fastino/gliner2-pii` | — | — |
| `google/gemma-3-12b-it` | — | — |
| `google/gemma-3-4b-it` | — | — |
| `minimaxai/minimax-m3.1-flash` | — | — |
| `moonshotai/kimi-k3.1-pro` | 524288 | 8192 |
| `nvidia/cosmos-reason2-8b` | — | — |
| `nvidia/ising-calibration-1.5-31b` | — | — |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | 262144 | 8192 |
| `nvidia/nemotron-3-ultra-550b-a55b` | 524288 | 16384 |
| `nvidia/nemotron-3.5-bolt-e4b` | — | — |
| `nvidia/nemotron-3.5-decision-8b` | — | — |
| `nvidia/nemotron-3.5-lightning-30b-a3b` | 524288 | 8192 |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | 524288 | 8192 |
| `nvidia/nvclip` | — | — |
| `nvidia/riva-translate-4b-instruct-v2` | — | — |
| `perplexity-ai/pplx-decider-v1.3` | — | — |
| `poolside/laguna-xs-2.1` | — | — |
| `qwen/qwen4-35b-a3b` | 1048576 | — |
| `stepfun-ai/step-5-preview` | — | — |
| `thinkingmachines/inkling-2-mini` | — | — |
| `thinkingmachines/inkling-2-small` | — | — |
| `z-ai/glm-5.3-flash` | — | — |

### OPENROUTER (91 model)
| Model ID | Context Length | Max Output Tokens |
|---|---:|---:|
| `@preset/swarm-architect` | 1000000 | 65536 |
| `@preset/swarm-endurance` | 1000000 | 131072 |
| `@preset/swarm-engineer-2` | 1048576 | 943718 |
| `@preset/swarm-qa-2` | 262144 | 209715 |
| `@preset/swarm-worker-2` | 1000000 | 65536 |
| `deepseek/deepseek-v4.1-flash-1017` | 1048576 | 943718 |
| `deepseek/deepseek-v4.1-flash-1214` | 1048576 | 943718 |
| `google/gemini-2.5-flash-lite` | 1048576 | 65535 |
| `google/gemini-3-flash-preview` | 1048576 | 65536 |
| `google/gemini-3.1-flash-lite` | 1048576 | 65536 |
| `google/gemini-3.1-flash-lite-preview` | 1048576 | 65536 |
| `google/gemini-3.1-pro-preview` | 1048576 | 65536 |
| `google/gemini-3.1-pro-preview-customtools` | 1048576 | 65536 |
| `google/gemini-3.5-flash` | 1048576 | 65536 |
| `google/gemini-3.5-flash-lite` | 1048576 | 65536 |
| `google/gemini-3.6-flash` | 1048576 | 65536 |
| `google/gemini-3.7-flash` | 1048576 | 65536 |
| `google/gemini-3.8-flash` | 1048576 | 65536 |
| `google/gemini-4-carbon` | 1048576 | 32768 |
| `google/gemini-4-hydrogen` | 1048576 | 65536 |
| `google/gemini-4-neon` | 1048576 | 65536 |
| `google/gemini-nano-banana-2.1` | 65536 | 58982 |
| `google/gemini-nano-banana-2.1:batch` | 65536 | 58982 |
| `google/gemini-nano-banana-3` | 131072 | 65536 |
| `google/gemini-omni-1.1-flash` | 131072 | 65536 |
| `google/gemini-omni-1.2-flash` | 131072 | 65536 |
| `google/gemma-4-26b-a4b-it` | 256000 | 230400 |
| `google/gemma-4-26b-a4b-it:free` | 262144 | 32768 |
| `google/gemma-4-31b-it:free` | 262144 | 32768 |
| `google/lyria-3-clip-preview` | 1048576 | 65536 |
| `google/lyria-3-pro-preview` | 1048576 | 65536 |
| `google/lyria-4` | 1048576 | 65536 |
| `meta-llama/llama-3.1-8b-instruct` | 131072 | 117964 |
| `meta-llama/llama-3.3-70b-instruct` | 131072 | 32768 |
| `minimax/minimax-m2.7` | 196608 | 131072 |
| `mistralai/codestral-2508` | 256000 | 204800 |
| `mistralai/codestral-2508:batch` | 256000 | 204800 |
| `mistralai/ministral-14b-2512` | 262144 | 209715 |
| `mistralai/ministral-3b-2512` | 131072 | 104857 |
| `mistralai/ministral-8b-2512` | 262144 | 209715 |
| `mistralai/ministral-8b-2512:batch` | 262144 | 209715 |
| `mistralai/mistral-large-2512` | 262144 | 209715 |
| `mistralai/mistral-large-2512:batch` | 262144 | 209715 |
| `mistralai/mistral-large-4-0` | 1048576 | 262144 |
| `mistralai/mistral-medium-3-5` | 262144 | 209715 |
| `mistralai/mistral-medium-3-5:batch` | 262144 | 209715 |
| `mistralai/mistral-small-2603` | 262144 | 209715 |
| `mistralai/mistral-small-2603:batch` | 262144 | 209715 |
| `mistralai/mistral-small-3.1-24b-instruct` | 128000 | 102400 |
| `mistralai/voxtral-small-24b-2507` | 32768 | 26214 |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | 256000 | 65536 |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | 1000000 | 65536 |
| `nvidia/nemotron-3.5-lightning:free` | 1000000 | 65536 |
| `nvidia/nemotron-3.5-super-vl:free` | 1000000 | 131072 |
| `nvidia/switchyard` | 1000000 | — |
| `openai/gpt-oss-120b` | 131072 | 65536 |
| `openai/gpt-oss-20b` | 131072 | 65536 |
| `openrouter/auto` | 2000000 | 131072 |
| `openrouter/auto-beta` | 2000000 | 131072 |
| `openrouter/auto-code` | 2000000 | 131072 |
| `openrouter/free` | 200000 | — |
| `openrouter/pareto-code` | 2000000 | — |
| `qwen/qwen-2.5-coder-32b-instruct` | 32768 | 29491 |
| `qwen/qwen3.8-27b` | 262144 | 235929 |
| `thinkingmachines/inkling-2-small` | 1048576 | 943718 |
| `typesafe/jev-router` | 1000000 | 131072 |
| `z-ai/glm-4.5` | 131072 | 98304 |
| `z-ai/glm-4.5-air` | 131072 | 98304 |
| `z-ai/glm-4.5v` | 65536 | 16384 |
| `z-ai/glm-4.6` | 202752 | 131072 |
| `z-ai/glm-4.6v` | 131072 | 32768 |
| `z-ai/glm-4.7` | 202752 | 131072 |
| `z-ai/glm-4.7-flash` | 131072 | 117964 |
| `z-ai/glm-5` | 202752 | 131072 |
| `z-ai/glm-5-turbo` | 202752 | 131072 |
| `z-ai/glm-5.1` | 202752 | 131072 |
| `z-ai/glm-5.2` | 1048576 | 131072 |
| `z-ai/glm-5.3` | 1048576 | 943718 |
| `z-ai/glm-5.3-flash` | 1048576 | 131072 |
| `z-ai/glm-5.3-flashx` | 1048576 | 131072 |
| `z-ai/glm-5.3-flashx-legal` | 1048576 | 131072 |
| `z-ai/glm-5.4` | 1048576 | 131072 |
| `z-ai/glm-5v-turbo` | 202752 | 131072 |
| `~deepseek/deepseek-flash-latest` | 1048576 | 943718 |
| `~google/gemini-carbon-latest` | 1048576 | 32768 |
| `~google/gemini-flash-latest` | 1048576 | 65536 |
| `~google/gemini-hydrogen-latest` | 1048576 | 65536 |
| `~google/gemini-neon-latest` | 1048576 | 65536 |
| `~google/gemini-pro-latest` | 1048576 | 32768 |
| `~z-ai/glm-flash-latest` | 1048576 | 131072 |
| `~z-ai/glm-latest` | 1048576 | 131072 |

### OpenRouter — Kelompok Khusus
- **Preset swarm** (`@preset/`): 5 — `@preset/swarm-architect, @preset/swarm-endurance, @preset/swarm-engineer-2, @preset/swarm-qa-2, @preset/swarm-worker-2`
- **Varian `:free`**: 6 — `google/gemma-4-26b-a4b-it:free, google/gemma-4-31b-it:free, nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free, nvidia/nemotron-3-ultra-550b-a55b:free, nvidia/nemotron-3.5-lightning:free, nvidia/nemotron-3.5-super-vl:free`  *(tidak dipakai karena `SWARM_OR_ALLOW_FREE=0`)*
- **Varian `:batch`**: 6
- **Alias `~` (latest pointers)**: 8
- **Model biasa**: 66

## Kebijakan Router (Des 2026)
- **BYOK-first**: model `:free` OpenRouter digerbek (rewrite ke bare model → NVIDIA direct). Set `SWARM_OR_ALLOW_FREE=1` untuk membuka.
- **Quota scope NVIDIA**: default `key` (tiap key budget sendiri). Jika semua key satu akun → `SWARM_NV_QUOTA_SCOPE=provider`.
- **Failover chain**: `swarm:*` alias → rotasi 5 key NVIDIA → OpenRouter BYOK/preset.
- **Context window alias**: 524 288 (512k) untuk semua `swarm:*` (kecuali `swarm:reason` naik otomatis saat >262k).

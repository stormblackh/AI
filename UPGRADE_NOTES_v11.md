# UPGRADE NOTES v11 — "Rencana Upgrade" 300 Teknik (kilo-swarm)

**Tanggal:** 2026-12-20
**Cakupan:** Implementasi penuh `Rencana Upgrade.txt` — 10 teknik inti + 20 aspek × 15 teknik = **310 teknik, 100% tercakup**.
**Verifikasi:** `selftest_v11.py` → **771 PASS / 0 FAIL** (import + SMOKE 16 paket + 18 tool MCP + swarm_mcp penuh + detektor DEGRADED). Total tool MCP terdaftar: **68**.

---

## 1. FIX KRITIS — Error "DEGRADED function cannot be invoked"

### Gejala
Chat di Kilo gagal dengan:
```
Bad Request: {"status":400,"title":"Bad Request","detail":"Function id '948fe171-...': DEGRADED function cannot be invoked"}
```

### Akar masalah
Error 400 ini berasal dari **sisi penyedia API** (registry function-calling provider sedang rusak untuk kombinasi model/endpoint tertentu) — BUKAN bug payload klien. Router lama menganggap semua 400 sebagai error permanen dan langsung melemparnya ke klien, sehingga chat mati total.

### Perbaikan (`nvidia_key_router.py`)
1. **Deteksi khusus** `_degraded_function_error()` — mengenali pola `"DEGRADED function"` / `"cannot be invoked" + "function"` dari teks error upstream (variasi OpenAI maupun NVIDIA).
2. **Rotasi, bukan menyerah**: key di-exclude, model diberi cooldown pendek (`MODEL_TRANSIENT_COOLDOWN_S`), lalu coba key/model lain.
3. **Graceful degradation**: bila request membawa definisi `tools`/`functions`/`tool_choice` dan semua kandidat gagal dengan DEGRADED, request **diulang sekali tanpa definisi tools** (`_strip_tool_definitions`) supaya obrolan tetap berjalan sebagai chat murni. Respons ditandai header `X-Swarm-Tools-Stripped: 1` + `swarm_note`.
4. **Observabilitas**: counter baru di `/status` — `request_metrics.degraded_function` dan `tools_stripped_fallback`.

> Catatan: jika Kilo kamu memakai provider (mis. GLM/Z.ai) LANGSUNG tanpa lewat router, error ini masih bisa muncul karena kualitas registry function di sisi provider. Solusi di sisi klien: ganti model/provider di setting Kilo, atau arahkan Kilo ke `http://127.0.0.1:8100/v1` (router swarm) — router sekarang menangani kasus ini otomatis.

---

## 2. Paket Baru (16) — 224 teknik baru + 16 ter-gate 3D

| Paket | Aspek | Isi singkat | SMOKE |
|---|---|---|---|
| `av_intelligence/` | 7 — Audio-Video | Whisper diarized wrapper, EnergyVAD murni, prosodi, scene-change keyframe, kolase grid, sampling adaptif, video-OCR, alignment AV, bab, optical flow, ring buffer, lip-sync, embedding index, ffmpeg hwaccel | 26/26 |
| `creative_studio/` | 11 — Creative | ComfyUI client + ControlNet/IP-Adapter builder, prompt expander + aesthetic scorer, SVG/Manim, MIDI composer (stdlib), Piper/Kokoro TTS, Demucs/loudnorm, foley, RIFE, subtitle burn-in, outpaint/crop, style-guide, contact sheet, Real-ESRGAN, assembly | 19/19 |
| `live_assistant/` | 12 — Live Voice | Transport WS/WebRTC, barge-in state machine, sentence TTS chunking, SpeechMirror, SpeculativeFiller, screen-diff buffer, DND/fokus, OS watcher + trigger proaktif, turn-taking, clipboard intel, dual-brain fast/slow, meeting copilot, gaze overlay, AEC/noise gate, wake-word | 45/45 |
| `generative_ui/` | 14 — Generative UI | ArtifactCanvas hot-reload + versioning, export bundler, viewport switcher, binding dua arah + DOM inspector, diff/section revision, dashboard CSV/SQLite (Chart.js/Plotly), Mermaid/ERD/Three.js, Pyodide runner, form-from-schema, console error capture | 18/18 |
| `knowledge_twin/` | 13 — Knowledge Twin | Ingest multi-format → markdown, citation grounding paragraf, podcast 2-host + persona modes, CalDAV/IMAP/vault sync, decay + CRM graph + zettelkasten, flashcard SM-2 + quiz, kontradiksi & gap, vault terenkripsi, briefing harian, FS watcher index | 19/19 |
| `commerce_iot/` | 15 — Commerce/IoT | OpenAPI→tool synthesis, OAuth2+PKCE + credential vault, checkout escrow (pay-gated), MQTT mini client murni + Home Assistant, serial/CRC16, webhook/cron rule engine, session persist, price tracker, office pipeline, receipt hash-chain, GraphQL introspection, mDNS/UPnP, invoice parser, eskalasi notifikasi, polite crawler | 36/36 |
| `edge_cloud/` | 20 — Edge-Cloud | Offload router (privasi/latensi/kuota), Ollama/GGUF engine + speculative decoding, NPU/iGPU provider table + KV-cache advisor, hot-swap manager, batched embedding service, SQLite-VSS vector store, shared-memory IPC, thermal/battery governor, offline sync queue, process supervisor, codec biner Swire, endpoint prober (bug cooldown diperbaiki), env replicator | 49/49 |
| `game_design/` | 16 — Game | Godot/Unity CLI, WFC + L-system + BSP, Perlin terrain + voxel, behavior tree + NPC memory, dialogue graph, playtest bot + highlight, GLSL synth, spritesheet slicer + atlas packer, hitbox/ragdoll fit, adaptive difficulty + music stem, navmesh A* chokepoint, lokalasi, economy Monte Carlo | 22/22 |
| `formal_math/` | 17 — Matematika Formal | Lean 4/Coq wrapper (dry-run valid), SymPy facade + Poly murni, Z3 + brute-force, pi/e/sqrt N digit, simplex LP murni, knapsack, autoformalize NL→logika, counterexample + Miller-Rabin/CRT, geometri analitik + SVG, derivasi LaTeX + analisis dimensi, Monte Carlo, graf (Dijkstra/Edmonds-Karp/PageRank), symbolic regression GP, lemma cache, phase portrait | 91/91 |
| `research_ds/` | 9 — Riset & Data Science | Dekomposisi kueri rekursif, EDA otomatis, uji statistik murni (t/Mann-Whitney/chi2/power), chart SVG + critique, knowledge graph, out-of-core chunked, laporan eksekutif, snowballing arXiv/S2 (mode offline), AutoML (ridge/logistic/kNN), kredibilitas sumber, parser tabel finansial, entailment per klaim | 47/47 |
| `sci_discovery/` | 18 — Sains | SMILES parser + MW murni + RDKit facade, Biopython facade + NW alignment murni, PDB parser + contact map, PubMed/bioRxiv miner, AutoDock Vina wrapper, protokol lab + molaritas + SDS/GHS, SIR/SEIR RK4 + Lotka-Volterra, spektroskopi (NMR/MS/HPLC), DoE (faktorial/Taguchi/CCD), kristal + Bragg, meta-analisis 2x2 + forest, GO enrichment hypergeometrik, tournament peer-review, packager ipynb/Quarto | 95/95 |
| `adaptive_tutor/` | 19 — Tutor Adaptif | BKT + graf penguasaan + EM-lite, sokratik, ZPD Elo, miskonsepsi + drill, analogi + bridging, Feynman rubrik, exercise + auto-grader + hint bertingkat, FSRS-4, roleplay, kurikulum DAG + capstone, pacing cognitive load, skill tree mermaid/SVG | 87/87 |
| `cad_engineering/` | 6 — CAD/Rekayasa ⚠️ gate 3D OFF | Mesh murni (OBJ, volume, manifold), 6-view orthographic, OpenSCAD/CadQuery generator, DXF/SVG teknikal, PCB netlist + ERC, DRC loop + SPICE, FEA truss 2D murni + CalculiX/OpenFOAM wrapper, mesh analysis + cross-section, depth/normal map, parametric sweep + pareto, STEP/STL pipeline, slicer + overhang murni, BOM + sourcing, FK/IK + collision | 90/90 |
| `fast_context/` | 5 — Konteks Cepat | Speculative drafting + diff acceptance, race-to-first-token asyncio, LLMLingua-lite, delta-diff context builder, RAPTOR tree, streaming JSON parsial, sliding window anchor, BM25 needle (bug regex desimal diperbaiki) | 59/59 |
| `swe_lifecycle/` | 8 — SWE/DevOps | Git bisect (real + murni), impact radius AST, preview env compose, fuzzer boundary/unicode, mutation testing AST, profiler + flamegraph SVG, doc/OpenAPI sync, Dockerfile hardening generator + linter | 8/8 |
| `sec_ops/` | 10 — Keamanan | Egress allowlist + socket guard, secret injection ephemeral, integrity MANIFEST.sha256, failure taxonomy + rule patch, audit trail hash-chain + replay, offline fallback circuit breaker | 6/6 |

## 3. Modul Baru di Paket Lama (18) — aspek 1, 2, 3, 4

- `orchestration/auction_bidding.py` (1.12) — lelang tugas antar-agen (skill match + kuota + beban).
- `orchestration/dag_scheduler.py` (1.14) — DAG Kahn + eksekusi paralel level + retry + critical path.
- `reasoning/mcts.py` (2.5) — MCTS UCB1 generik; demo number-path & sliding puzzle 3×3 terpecahkan.
- `reasoning/case_based.py` (2.14) — penyimpanan kasus + similaritas + adaptasi + decay.
- `reasoning/complexity_router.py` (2.1) — skor kompleksitas prompt → level → model/budget/strategi.
- `reasoning/uncertainty.py` (2.15) — konfidensi per klaim + parser probabilitas verbal.
- `self_healing/watchdog.py` (3.8) — heartbeat + deteksi deadlock graf-antrean-lock + recovery bertingkat.
- `self_healing/goal_drift.py` (3.9) — audit drift tujuan + tracker hipotesis.
- `self_healing/backoff.py` (3.11) — exponential backoff full/equal/decorrelated jitter.
- `self_healing/gc_collector.py` (3.13) — GC file/log/cache dengan dry-run + trash safety.
- `self_healing/wake_up_briefing.py` (3.14) — briefing orientasi lintas sesi.
- `self_healing/experiment_matrix.py` (3.15) — sqlite experiment tracking + hash dedup + pareto.
- `os_control/accessibility_tree.py` (4.1) — AT-SPI/gdbus + xwininfo fallback + diff + finder.
- `os_control/frame_dedup.py` (4.5) — dhash 64-bit murni + hamming.
- `os_control/visual_verify.py` (4.6/4.15) — diff piksel + bbox + normalisasi 0-1000 + multi-monitor xrandr.
- `os_control/action_batching.py` (4.7/4.12) — macro batch + kebijakan shortcut-first (xdotool).
- `os_control/modal_dismissal.py` (4.13/4.14) — deteksi modal aman + replay trajectory terverifikasi.
- `os_control/virtual_display.py` (4.4) — Xvfb wrapper alokasi display terisolasi.

## 4. Tool MCP Baru (18) — `swarm_v11_tools.py`

`swarm_v11_status`, `swarm_reason`, `swarm_math`, `swarm_fast_context`, `swarm_research`, `swarm_knowledge`, `swarm_av`, `swarm_creative`, `swarm_voice`, `swarm_canvas`, `swarm_iot`, `swarm_edge`, `swarm_game`, `swarm_tutor`, `swarm_sci`, `swarm_swe`, `swarm_secops`, `swarm_cad` (gate 3D).

Setiap tool berbasis `action` (lihat `hint` saat aksi salah). Semua degradasi anggun: paket di-import lazy, error menyertakan `hint` pemasangan dependensi. Terdaftar otomatis di `swarm_mcp.py` (total 68 tool).

## 5. Perbaikan Bug Pre-Existing (arsip asli)

| File | Masalah | Perbaikan |
|---|---|---|
| `memory/__init__.py` | `NameError: Dict/Optional/Tuple` (typing diimpor setelah dipakai) | import typing dipindah ke atas |
| `autonomous/__init__.py` | `NameError: Optional/Callable` | idem |
| `workflows/__init__.py` | `NameError: Dict` | idem |
| `workflows/git_worktree_iso.py` | `Union` tak diimpor; `git` (GitPython) hard-import | +Union; git di-guard try/except |
| `workflows/email_calendar.py` | `nio` (matrix) hard-import | di-guard try/except |
| `workflows/db_migration.py` | `alembic` hard-import | di-guard try/except |
| `inference_security/__init__.py` | `NameError: Optional/Dict/Path` | import typing+pathlib ke atas |
| `edge_cloud/prober.py` | cooldown terpicu oleh HTTP 5xx (host hidup) → status salah DOWN | cooldown hanya untuk kegagalan koneksi level transport |
| `fast_context/speculative_draft.py` | regex `(.+?)\.` berhenti di titik desimal "0.02" | lookahead batas kalimat `(?=\.\s|$)` |

## 6. File Baru Lain

- `upgrade_v11_matrix.py` — generator coverage matrix (parse Rencana Upgrade.txt).
- `COVERAGE_MATRIX.md` + `coverage.json` — pemetaan 310 teknik → modul (BARU 224 / BARU* 16 / LAMA 67 / LAMA+ 3).
- `selftest_v11.py` — selftest terpadu (`--quick` untuk cepat).
- `.kilo/rules/swarm-v11-rencana-upgrade.md` — aturan Kilo v11.

## 7. Kebijakan 3D Tetap DIPATUHI

Semua tool 3D/CAD (termasuk `swarm_cad` dan paket `cad_engineering/`) **default OFF** mengikuti kebijakan pemilik (sedang cari ide 3D). Nyalakan via `swarm_features {action:'set', name:'3d', enabled:true}` atau `SWARM_DISABLE_3D=0`. Visual (swarm_web/swarm_vision/swarm_image_proc) tetap aktif.

## 8. Dependensi Opsional (tidak wajib — semua modul punya jalur murni)

`pip install` sesuai kebutuhan: `faster-whisper` (transkripsi), `librosa` (prosodi), `opencv-python` (optical flow), `paho-mqtt` (MQTT), `pyserial` (serial), `openpyxl python-docx python-pptx` (office), `cryptography` (vault/signature), `duckdb polars` (out-of-core), `sympy z3 mpmath networkx` (formal math), `scipy` (uji silang), `rdkit biopython pymatgen` (sains), `msgpack` (wire alternatif), `playwright` (browser), `GitPython alembic matrix-nio` (workflows — kini di-guard, opsional).

## 9. Cara Verifikasi di Mesin Kamu

```bash
cd AI-swarm
python3 selftest_v11.py          # full (±2-3 menit)
python3 selftest_v11.py --quick  # cepat (±20 detik)
python3 -m cad_engineering       # SMOKE paket tertentu (gate otomatis dibuka saat SMOKE)
./swarmctl.sh restart            # atau reload Kilo -> MCP memuat 18 tool baru
```

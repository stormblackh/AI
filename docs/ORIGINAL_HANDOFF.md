# Kilo-Swarm Handoff Package

Arsip ini berisi **seluruh kode sumber, konfigurasi, skill, dan dokumentasi** sistem **kilo-swarm** agar AI lain memahami arsitektur, memperbaiki, atau melanjutkan pengembangannya. Semua secret/runtime artifacts (`.env`, `.venv`, `__pycache__`, log, model output, cache) **dihapus**; hanya template dan struktur yang disertakan.

---

## 1. Ringkasan Sistem

| Komponen | Deskripsi |
|---|---|
| **Router Dinamis** (`nvidia_key_router.py`) | FastAPI server port 8100. Load-balance multi-key NVIDIA + fallback OpenRouter. Role alias `swarm:main|refine|code|heavy|visual|fast|reason|auto`. Quota scheduler sliding/calendar window, cooldown, observability `/status`. |
| **MCP Server** (`swarm_mcp.py` + `swarm_extra_tools.py`) | 19 tool MCP (15 inti + 4 extra 3D/image). stdio JSON-RPC. Tool: shell, file R/W/E, websearch, http, git, db query/schema, image gen, vision, deploy, cron, watch, status, mesh, blender, image_proc, 3d_gen. Guard path & shell berbahaya. |
| **Skill 3D Pipeline** (`.kilo/skill/ai-3d-pipeline/`) | Loop max 3 iterasi: Coder (LLM) → Blender headless → Contact Sheet 4-kamera → Evaluator (Ollama vision) → Delta Patch → Final Export (GLB/FBX/MP4/PNG). Template Blender modular 15+. |
| **7 Skill Teknis** (`skills/`) | `000-swarm-core` (policy), `devops-deploy`, `db-architect`, `test-automation`, `perf-optimizer`, `security-audit`, `doc-generator`. Masing-masing `SKILL.md` prosedur + tool. |
| **Orkestrasi & Installer** | `swarmctl.sh` (router lifecycle), `update_ai3d_skill.sh` (robust install self-heal), `swarm_upgrade_3d.sh` (patch extra tools), `patch_kilo_config.py` (generate `kilo.jsonc` skema baru), `quota_scheduler.py`, `selftest_mcp.py`. |
| **Konfigurasi** | `.env` (template di repo, isi secret di mesin), `model_limits.json` (override context/output per model), `kilo.jsonc` (dihasilkan `patch_kilo_config.py`). |

---

## 2. Struktur Arsip (Isi ZIP)

```
kilo-swarm/
├── HANDOFF.md                ← file ini
├── swarmctl.sh               # start/stop/status/test router
├── ai_3d_pipeline.py         # Python wrapper module AI 3D Pipeline
├── ai3d.py                   # symlink/alias ke orchestrator
├── nvidia_key_router.py      # router FastAPI (996 baris)
├── swarm_mcp.py              # MCP server inti 15 tool (1248+ baris)
├── swarm_extra_tools.py      # 4 tool 3D/image tambahan (688 baris)
├── patch_kilo_config.py      # generator kilo.jsonc (449 baris)
├── quota_scheduler.py        # sliding/calendar quota (334 baris)
├── selftest_mcp.py           # self-test 15+4 tool (210 baris)
├── update_ai3d_skill.sh      # installer robust AI 3D Pipeline (872 baris)
├── swarm_upgrade_3d.sh       # patch extra tools ke swarm_mcp.py (834 baris)
├── model_limits.json         # override limit model
├── .kilo/
│   ├── .gitignore
│   └── skill/ai-3d-pipeline/
│       ├── SKILL.md
│       ├── parameter_schema.json
│       ├── orchestrator.py
│       ├── update_skill.sh
│       ├── prompt_templates/{coder_prompt.md,evaluator_prompt.md}
│       ├── examples/{robot_lowpoly.yaml,anime_character.yaml,organic_creature.yaml}
│       ├── utils/{param_render.py,delta_patch.py,contact_sheet.py,vision_local.py}
│       └── templates/blender/**/*.j2   (15+ template)
├── skills/
│   ├── 000-swarm-core/SKILL.md
│   ├── devops-deploy/SKILL.md
│   ├── db-architect/SKILL.md
│   ├── test-automation/SKILL.md
│   ├── perf-optimizer/SKILL.md
│   ├── security-audit/SKILL.md
│   └── doc-generator/SKILL.md
└── (direktori runtime **TIDAK** ikut: .venv, __pycache__, logs/, images/, models/, backups/, mcp_run/, .png, router.pid, *.lock, Archive*.zip)
```

---

## 3. Entry Point & Alur Kerja Utama

1. **Setup awal (sekali per mesin)**
   ```bash
   cd kilo-swarm
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -q fastapi uvicorn httpx trimesh numpy scipy pillow opencv-python jinja2 requests pyyaml jsonschema manifold3d
   # Blender 4.2+ LTS di PATH atau set SWARM_BLENDER_BIN
   # Ollama + model vision: ollama pull qwen2.5-vl:3b
   ```

2. **Konfigurasi Kilo (VS Code / CLI)**
   ```bash
   python3 patch_kilo_config.py \
     --config ~/.config/kilo/kilo.jsonc \
     --swarm-dir $(pwd) \
     --venv-python $(pwd)/.venv/bin/python \
     --router-url http://127.0.0.1:8100 \
     --autoapprove 1 --context7 1
   export SWARM_ROUTER_KEY=$(grep SWARM_ROUTER_KEY .env | cut -d= -f2)
   ```

3. **Jalankan Router**
   ```bash
   ./swarmctl.sh start
   ./swarmctl.sh doctor   # verifikasi lengkap
   ./swarmctl.sh test     # 1 chat per alias + failover simulasi
   ```

4. **Gunakan Skill 3D**
   ```bash
   # via Kilo
   kilo skill load ai-3d-pipeline
   kilo run "buat robot low-poly proporsi 1:2:1, rigged, walk cycle"
   # atau langsung Python
   python -m ai_3d_pipeline.orchestrator --params .kilo/skill/ai-3d-pipeline/examples/robot_lowpoly.yaml
   ```

5. **Tool MCP (19 tool)**
   - `swarm_shell`, `swarm_write_file`, `swarm_edit_file`, `swarm_read_file`
   - `swarm_websearch`, `swarm_http`, `swarm_git`, `swarm_db_query`, `swarm_db_schema`
   - `swarm_image_gen`, `swarm_vision`, `swarm_deploy`, `swarm_cron`, `swarm_watch`, `swarm_status`
   - **Extra 3D:** `swarm_mesh`, `swarm_blender`, `swarm_image_proc`, `swarm_3d_gen`

---

## 4. Environment Variables (Template `.env`)

```ini
# WAJIB diisi di mesin target (jangan commit file .env asli)
SWARM_PORT=8100
SWARM_ROUTER_KEY=<generate random 32-char>
SWARM_NV_KEY_1=nvapi-xxxxxxxxxxxx
SWARM_NV_KEY_2=nvapi-xxxxxxxxxxxx
# ... sampai SWARM_NV_KEY_32 (optional; setup user Des 2026: 5 key direct)
SWARM_NV_QUOTA_SCOPE=key
# ^ "key" (default) = tiap key punya budget rate-limit sendiri — benar untuk
#   multi-key dari akun berbeda (kapasitas N x 40 RPM). Set "provider" jika
#   semua key berasal dari SATU akun (share limit akun).
SWARM_OR_KEY=sk-or-v1-xxxxxxxxxxxx
# ^ OpenRouter WAJIB mode BYOK/preset: daftarkan key NVIDIA di dashboard
#   OpenRouter (BYOK). Model ":free" bawaan OpenRouter DILARANG default
#   (SWARM_OR_ALLOW_FREE=0); request BYOK tidak menghitung kuota model gratis.
SWARM_NV_UPSTREAM=https://integrate.api.nvidia.com/v1
SWARM_OR_UPSTREAM=https://openrouter.ai/api/v1
SWARM_KEY_CAP=3
SWARM_TIMEOUT=300
SWARM_COOLDOWN=60
SWARM_REFRESH=600
SWARM_MAX_ATTEMPTS=8
SWARM_MODEL_ATTEMPT_BUDGET=2
SWARM_MODEL_TRANSIENT_COOLDOWN=15
SWARM_MODEL_INVALID_COOLDOWN=3600
SWARM_QUOTA_ENABLED=1
SWARM_QUOTA_MAX_WAIT=2
# Custom 3D AI — Otak Coder pipeline ai-3d-pipeline (rute otomatis:
# router swarm:code → NVIDIA direct rotasi key → OpenRouter BYOK non-:free)
# SWARM_AI3D_MODEL=moonshotai/kimi-k3.1-pro
# SWARM_AI3D_OR_MODEL=nvidia/nemotron-3-ultra-550b-a55b
# SWARM_AI3D_TIMEOUT=120
# SWARM_AI3D_MAX_TOKENS=8192
# SWARM_AI3D_TEMPERATURE=0.35
# Optional 3D API keys (upgrade-3d)
# SWARM_BLENDER_BIN=~/blender-4.2.3-linux-x64/blender
# SWARM_TRIPO_KEY=
# SWARM_3DAISTUDIO_KEY=
# SWARM_MESHY_KEY=
```

> **Catatan:** File `.env` **tidak** ikut di ZIP. Gunakan template di atas; isi di mesin target, set permission `chmod 600 .env`.

---

## 5. File & Direktori yang **DIKECUALIKAN** (Tidak ada di ZIP)

| Pola | Alasan |
|---|---|
| `.env` | Secret API key |
| `.venv/`, `__pycache__/` | Virtual env & bytecode |
| `logs/`, `images/`, `models/` | Output runtime & artefak besar |
| `backups/`, `mcp_run/` | State lokal mesin |
| `*.lock`, `router.pid`, `.png` | File lock/PID/temp |
| `Archive*.zip` | Arsip lama |
| `*.pyc` | Bytecode |

Jika perlu reproduce runtime, jalankan installer (`update_ai3d_skill.sh`, `swarm_upgrade_3d.sh`) di mesin baru.

---

## 6. Cara Memperbaiki / Melanjutkan (Panduan untuk AI Penerima)

1. **Baca `HANDOFF.md` & `skills/000-swarm-core/SKILL.md`** — paham kebijakan inti (subagent-first, no-refuse, evidence-based).
2. **Jalankan `./swarmctl.sh doctor`** — pastikan semua komponen sehat.
3. **Cek `nvidia_key_router.py`** untuk logika routing/quota/cooldown; perbaiki bug di situ.
4. **Cek `swarm_mcp.py` + `swarm_extra_tools.py`** untuk tool MCP; tambah tool baru ikut pola `TOOLS_EXTRA`.
5. **Skill 3D** — modifikasi `orchestrator.py`, template Blender di `templates/blender/`, prompt di `prompt_templates/`.
6. **Skill teknis** — setiap `skills/*/SKILL.md` adalah panduan prosedur; gunakan tool `swarm_*` sesuai skill.
7. **Testing** — `./swarmctl.sh selftest` (router + MCP), `python3 selftest_mcp.py` (MCP saja).
8. **Deploy config** — `patch_kilo_config.py` generate `kilo.jsonc`; jangan edit manual file JSONC.
9. **Dokumentasikan perubahan** — simpan catatan ke `notes/` via `swarm_write_file`, commit jika diminta user.

---

## 7. Verifikasi Integritas Arsip

Setelah ekstraksi, jalankan cepat:
```bash
unzip -l handoff_kilo-swarm.zip | head -40
# Pastikan tidak ada .env, .venv, logs/, images/, models/, backups/, *.lock, *.pid, Archive*.zip
# Pastikan ada: HANDOFF.md, *.py, *.sh, .kilo/, skills/, model_limits.json
```

---

## 8. Lisensi & Kredit

- Kode: internal project **kilo-swarm** (tidak untuk distribusi publik tanpa izin).
- Dependensi open-source: FastAPI, Uvicorn, httpx, trimesh, Pillow, OpenCV, Jinja2, PyYAML, jsonschema, manifold3d, dll.
- Model AI: NVIDIA Nemotron/Kimi via integrate.api.nvidia.com, OpenRouter (BYOK), Ollama local.

---

**Dibuat otomatis pada 2026-12-14** oleh sistem kilo-swarm.  
Untuk pertanyaan lanjut, rujuk `swarmctl.sh doctor` atau buka issue di repo asal.
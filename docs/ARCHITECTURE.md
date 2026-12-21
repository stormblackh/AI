# Arsitektur kilo-swarm

```
┌─────────────────────┐
│   Kilo CLI / VS Code │
│  (config: swarm/* )  │
└─────────┬───────────┘
          │ HTTP /v1
          ▼
┌───────────────────────────────────────┐
│  nvidia_key_router.py (FastAPI :8100) │
│  Role alias: swarm:main|refine|code|… │
│  Failover: 5×NVIDIA → OpenRouter BYOK │
│  Quota: sliding/calendar per-key      │
└───────┬─────────────────┬─────────────┘
        │                 │
        ▼                 ▼
  NVIDIA API         OpenRouter
  integrate.api.     api.openrouter
  nvidia.com/v1      .ai/v1 (BYOK)
```

### Komponen Utama
| File | Peran |
|---|---|
| `nvidia_key_router.py` | Router dinamis, 1022 baris, async, observability `/status` |
| `swarm_mcp.py` | MCP server stdio (16 tool inti + 4 extra) |
| `swarm_extra_tools.py` | 4 tool 3D/image: `swarm_mesh`, `swarm_blender`, `swarm_image_proc`, `swarm_3d_gen` |
| `.kilo/skill/ai-3d-pipeline/` | Pipeline 3D generatif (Coder LLM → Blender → Contact Sheet → Evaluator Ollama) |
| `skills/*/SKILL.md` | 7 skill teknis: swarm-core, devops-deploy, db-architect, test-automation, perf-optimizer, security-audit, doc-generator |
| `patch_kilo_config.py` | Generator `kilo.jsonc` skema baru Kilo CLI |
| `quota_scheduler.py` | Sliding-window + calendar UTC quota |
| `swarmctl.sh` | Lifecycle router (start/stop/status/test/doctor) |

### Alur Permintaan Model
1. Kilo mengirim `swarm/swarm:main` (alias) ke router lokal port 8100.
2. Router memecah alias → daftar kandidat model per `ROLE_PREFS` + `model_limits.json`.
3. Pilih key idle (LRU/EWMA) → cek quota → kirim ke NVIDIA direct.
4. Jika 429/5xx/cooldown → rotasi key berikutnya → setelah 5 key habis → fallback OpenRouter BYOK.
5. Response stream dikembalikan ke Kilo; SSE dibersihkan otomatis.

### Kilo Config (Aktif)
- Provider: `swarm` (@ai-sdk/openai-compatible, baseURL `http://127.0.0.1:8100/v1`, apiKey `{env:SWARM_ROUTER_KEY}`)
- 11 agent: `main`, `code`, `refiner`, `vision`, `researcher`, `engineer`, `heavy`, `qa`, `worker`, `3d`, `endurance`
- 2 MCP server: `swarm` (local stdio), `context7` (remote)
- Permission: `bash/edit` allow (deny list minimal), `swarm_*` allow
- Skills path: `/mnt/DATA/sendiri/Making-Ai/AI-swarm/skills` (di sanitasi jadi `{{SWARM_DIR}}/skills`)

### MCP Tool Terdaftar (20 tool)
| Tool | Kategori |
|---|---|
| `swarm_shell`, `swarm_write_file`, `swarm_edit_file`, `swarm_read_file` | File/Shell |
| `swarm_websearch`, `swarm_http`, `swarm_git` | Jaringan/Repo |
| `swarm_db_query`, `swarm_db_schema` | Database (sqlite/postgres/mysql/mongodb) |
| `swarm_image_gen`, `swarm_vision` | Gambar/Vision |
| `swarm_deploy`, `swarm_cron`, `swarm_watch`, `swarm_status` | Ops/Observability |
| **Extra 3D**: `swarm_mesh`, `swarm_blender`, `swarm_image_proc`, `swarm_3d_gen` | 3D/Image |
| **Pipeline**: `swarm_ai_3d_pipeline` | AI 3D generatif |
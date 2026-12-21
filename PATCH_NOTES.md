# PATCH NOTES — Des 2026 (context 512k + custom 3D AI + BYOK-first)

Patch ini menjawab 3 permintaan: (1) context window diturunkan dari 1M ke **512k**
(bukan 128k — kekecilan), (2) **custom 3D AI dari LLM NVIDIA** menggantikan stub
parametrik yang jadi akar hasil 3D "sangat jelek", (3) seluruh jalur model
**wajib lewat 5 key NVIDIA direct atau OpenRouter BYOK/preset** — model gratis
bawaan OpenRouter (`:free`) dilarang. Plus hitungan 12 jam/hari dari inventaris
key nyata.

---

## 1. Verifikasi kebijakan (web search segar, 15 Des 2026)

| Klaim | Status | Sumber |
|---|---|---|
| Batas 1000 kredit build.nvidia.com sudah dihapus | **BENAR** — moderator NVIDIA: "We no longer use a credit-based system for build.nvidia.com … replaced by rate limits" | forums.developer.nvidia.com/t/344567 |
| Penggantinya | Rate-limit, default **~40 request/menit per key**, bergantung model/use-case/beban; TIDAK ada jalur resmi menaikkan RPM di tier gratis | forums.developer.nvidia.com/t/374542 (dan 10+ thread serupa) |
| Batas harian resmi | **Tidak terdokumentasi** pasca-penghapusan kredit | forum NVIDIA + ringkasan pihak ketiga (ayautomate.com: "Credits ended in 2025") |
| Context 512k masih muat | Llama 4 Maverick: **1M context** (17B aktif/128 experts, "accepting 1M context length") — 512k berada di dalamnya; hasil ujung-ke-ujung: request mendekati 1M ditolak tier hosted gratis, 512k diterima | developer.nvidia.com/blog "NVIDIA Accelerates Inference on Meta Llama 4" |
| OpenRouter BYOK | Request yang dilayani penuh dengan key sendiri (BYOK) **dikecualikan** dari limit request berbayar maupun kuota model gratis; ~1 juta request BYOK gratis per bulan (mulai Okt 2025, laporan komunitas — cek dashboard untuk angka pasti) | openrouter.ai/docs/api_reference/limits, openrouter.ai/docs/guides/overview/auth/byok |

---

## 2. Context window: 1M → 512k (524288)

**File**: `patch_kilo_config.py`, `model_limits.json`

- `PROVIDER_MODELS` (kilo.jsonc): semua 8 alias `swarm:*` kini
  `context: 524288` (dulu 1048576; `swarm:reason` dulu 262144).
- `model_limits.json`: 4 model 1M (kimi-k3.1-pro, nemotron-3-ultra,
  nemotron-3.5-super-vl, nemotron-3.5-lightning) → `context_length: 524288`.
  `nemotron-3-nano-omni-reasoning` tetap 262144 (limit asli modelnya).
- Kenapa bukan 128k: kekecilan (permintaan user). Kenapa bukan 1M: tier hosted
  gratis NVIDIA menolaknya — deklarasi 1M hanya memicu 400/413 upstream.
- Router tetap memeriksa `required_tokens` vs `context_length` tiap kandidat:
  request >524288 langsung ditolak lokal (413 jelas, tanpa buang kuota upstream);
  request 262k–524k ke `swarm:reason` otomatis digeser dari nano-omni ke
  kandidat 512k (kimi/ultra).
- Terapkan ulang config: `python3 patch_kilo_config.py --config ~/.config/kilo/kilo.jsonc ...`

## 3. Custom 3D AI — Otak Coder via LLM NVIDIA (bukan stub)

**File**: `.kilo/skill/ai-3d-pipeline/orchestrator.py` + `ai3d.py` (sinkron identik)

`call_coder_llm` lama adalah TODO-stub: hanya load params default/contoh →
render template parametrik → itulah kenapa hasil 3D "sangat jelek" (bukan
generatif). Sekarang benar-benar memanggil LLM NVIDIA:

- **Kontrak**: system = `coder_prompt.md` + ringkasan schema otomatis (hemat
  token, tanpa dump schema penuh); user = JSON `{user_prompt, previous_params,
  critique, iteration}` (previous_params hanya dikirim saat revisi — hemat
  token). Output LLM diparse (tahan code fence/teks), **divalidasi terhadap
  `parameter_schema.json`** (jsonschema; fallback enum minimal), lalu
  deep-merge ke basis params. Output tidak valid → 1 kali retry dengan
  feedback error validator.
- **Rute otomatis (urutan)**:
  1. Router swarm `swarm:code` (`SWARM_ROUTER_URL`+`SWARM_ROUTER_KEY`) —
     pakai rotasi 5 key + failover penuh.
  2. NVIDIA direct — rotasi round-robin `SWARM_NV_KEY_1..32`
     (default model `SWARM_AI3D_MODEL=moonshotai/kimi-k3.1-pro`); 429/5xx →
     key berikutnya otomatis, `Retry-After` dihormati.
  3. OpenRouter **BYOK/preset** — `SWARM_OR_KEY` + `SWARM_AI3D_OR_MODEL`
     (default `nvidia/nemotron-3-ultra-550b-a55b`). Varian `:free` **DILARANG**:
     jika terdeteksi, rute dilewati + peringatan (sesuai kebijakan user).
- **Ketahanan**: semua rute gagal → fallback parametrik lama (pipeline tetap
  jalan offline). Script hasil LLM yang gagal dieksekusi Blender di-retry
  sekali dengan script template deterministik dari params yang sama.
- **Perilaku base params berubah**: contoh `robot_lowpoly.yaml` tidak lagi
  jadi base otomatis (menghindari bias robot di semua request); pakai
  `--params` untuk mulai dari contoh. Resume `output/params_0.json` tetap jalan.
- Env opsional: `SWARM_AI3D_TIMEOUT` (120s), `SWARM_AI3D_MAX_TOKENS` (8192),
  `SWARM_AI3D_TEMPERATURE` (0.35), `SWARM_AI3D_RETRIES` (2).

## 4. Router: BYOK-first + kuota per-key

**File**: `nvidia_key_router.py`

- **`:free` dilarang default**: fallback varian `model:free` di
  `_resolve_targets` kini digerbang `SWARM_OR_ALLOW_FREE` (default `0`).
  Lebih dari itu: permintaan `model:free` eksplisit **ditulis ulang ke model
  bare sebelum resolusi** (NVIDIA direct / BYOK), sehingga tidak pernah
  menyentuh kuota model gratis OpenRouter. Policy `openrouter-free-*`
  (free_only=True) otomatis tidak mengena karena tidak ada request `:free`.
- **Scope kuota NVIDIA default `key`** (dulu `provider`): tiap
  `SWARM_NV_KEY_n` punya budget sendiri — benar untuk 5 key dari akun
  berbeda. Jika semua key ternyata satu akun, set `SWARM_NV_QUOTA_SCOPE=provider`.
- Label sumber policy diperbarui sesuai verifikasi: `nvidia-minute`
  (40 RPM × safety 0.8) dan `nvidia-daily` (throttle konservatif, bukan angka
  resmi — naikkan via `SWARM_NV_DAILY` karena tidak ada cap harian resmi).
- 5 key direct tinggal diisi ke `.env`: `SWARM_NV_KEY_1..5` (lihat HANDOFF.md).
- Catatan: request yang lewat BYOK OpenRouter memakai key NVIDIA di dashboard
  OpenRouter — router tidak bisa menghitungkan RPM-nya ke budget key direct;
  biarkan router + BYOK sebagai dua jalur terpisah (memang begitu desainnya).

## 5. Hitungan 12 jam/hari (5 key direct + BYOK)

Asumsi: 40 RPM/key (default terverifikasi), safety router 32 RPM/key,
12 jam = 720 menit, `SWARM_NV_QUOTA_SCOPE=key`.

| Metrik | Nilai |
|---|---|
| Total RPM teoretis (5 × 40) | 200 RPM |
| Total RPM safety router (5 × 32) | 160 RPM |
| Kapasitas 12 jam — teoretis | 144.000 request/hari |
| Kapasitas 12 jam — safety router | 115.200 request/hari |
| Throttle harian konservatif router (5 × 8.000) | 40.000 request/hari |
| RPM rata-rata untuk habis throttle dalam 12 jam | 55,6 RPM |
| Beban realistis (100 run pipeline = 300 call coder + 2.000 turn chat) | ±2.300 request/hari ≈ **5,8%** dari throttle; 3,2 RPM rata-rata ≈ 2% dari safety |
| OpenRouter BYOK | ±1 juta request/bulan ≈ 33.000/hari (di luar kuota model gratis) |

**Kesimpulan**: 5 key direct saja sudah menutup 12 jam/hari dengan margin
>16× dari beban realistis; BYOK/preset jadi jalur tambahan saat semua key
direct kena 429 bersamaan. **Tidak perlu akun baru.**

**Reset window**:
- NVIDIA: rolling per-menit (60 detik); 429 menyertakan `Retry-After` →
  router cooldown + rotasi key otomatis. Tidak ada reset harian resmi.
- Throttle `nvidia-daily` router: kalender UTC 00:00 (hanya alat pengaman,
  bisa dilonggarkan `SWARM_NV_DAILY`).
- Kuota model gratis OpenRouter: 00:00 UTC — **tidak dipakai** (`:free` dilarang).
- BYOK 1 jt/bulan: kalender bulanan.

**Ketidakpastian yang perlu uji empiris di mesin** (tidak dikonfirmasi resmi):
apakah 40 RPM benar-benar per-key (bukan per-akun). Jalankan `./swarmctl.sh test`
+ amati `/status`: jika 5 key paralel justru saling 429 → semua key satu akun →
set `SWARM_NV_QUOTA_SCOPE=provider` (kapasitas turun ke 1×32 RPM safety, masih
23.040 request/12 jam — tetap >10× kebutuhan realistis).

## 6. Cara memverifikasi patch

```bash
python3 -m py_compile ai3d.py nvidia_key_router.py patch_kilo_config.py
python3 patch_kilo_config.py --config ~/.config/kilo/kilo.jsonc \
    --swarm-dir $(pwd) --venv-python $(pwd)/.venv/bin/python
# pastikan di kilo.jsonc: "limit": {"context": 524288, ...} untuk semua swarm:*
./swarmctl.sh doctor && ./swarmctl.sh test   # 1 chat per alias + failover
curl -s -H "Authorization: Bearer $SWARM_ROUTER_KEY" http://127.0.0.1:8100/status | jq .quota
# cek 3D generatif (butuh Blender + Ollama vision lokal):
python3 ai3d.py --prompt "robot low-poly proporsi 1:2:1, rigged, walk cycle"
# log harus menampilkan: "[CODER][LLM] OK via <rute> (<model>)"
```

## 7. File yang berubah

| File | Perubahan |
|---|---|
| `patch_kilo_config.py` | context 1048576 → 524288 (8 alias) + komentar verifikasi |
| `model_limits.json` | 4 model 1M → 524288; nano-omni tetap 262144 |
| `nvidia_key_router.py` | gating `:free` (`SWARM_OR_ALLOW_FREE=0` default), scope default `key`, label sumber terverifikasi, docstring BYOK |
| `.kilo/skill/ai-3d-pipeline/orchestrator.py` | `call_coder_llm` generatif (LLM NVIDIA) + helper + retry template |
| `ai3d.py` | sinkron identik dengan orchestrator |
| `.kilo/skill/ai-3d-pipeline/SKILL.md` | diagram + section "Otak Coder — Custom 3D AI" + env |
| `HANDOFF.md` | template `.env`: 5 key, `SWARM_NV_QUOTA_SCOPE`, BYOK, var AI3D |
| `PATCH_NOTES.md` | file ini |

---

# PATCH v5 — "N-AI" (16 Des 2026): N_ai + vision-aware + auto-continue + mesin 3D baru

Jawab 5 keluhan user: (1) gak bisa lihat gambar, (2) 3D jelek — ingin setara
Meshy/TRELLIS/Hunyuan3D tapi gratis, (3) watermark pollinations, (4) model di
picker mau digabung jadi SATU bernama N_ai, (5) kena output limit & kelihatan
bodoh. Detail lengkap: `docs/N_AI_UPGRADE.md`.

## Router v5 (`nvidia_key_router.py`)
- Alias `N_ai` (juga `nai`, `n-ai`, plus `nai:<role>`): routing PER-REQUEST —
  gambar→VLM; est. >256k token→heavy; selain itu main/auto.
- **Vision-aware semua rute**: request bergambar difilter ke model VLM saja
  (marker vl/vision/omni/…); literal model teks hanya fallback terakhir;
  respons vision kosong → cooldown pendek + next model (bug lama "jawab kosong/
  ngawur untuk gambar" selesai).
- **Auto-continue (anti output-limit)**: finish_reason=length disambung
  otomatis — non-stream digabung satu respons (nai_auto_continue), stream SSE
  di-splice chunk sintetis, DONE hanya setelah benar-benar selesai. Round
  dibatasi SWARM_AUTO_CONTINUE_ROUNDS(4)/MAX_TOKENS(32768); menunggu pacing
  kuota ≤SWARM_AUTO_CONTINUE_WAIT(3s). Tool-call tidak disambung.
- Default max_tokens bila klien tidak menyebut (SWARM_MAX_TOKENS_DEFAULT=16384,
  di-cap limit model). `/v1/models` menampilkan N_ai di urutan pertama.

## Mesin 3D baru (`nai_3d.py` — BARU)
- Concept-image-first: teks→gambar konsep (flux nologo, watermark di-crop)→
  image-to-3D — jalur kualitas tertinggi yang tetap gratis.
- Backends berurut: TRELLIS lokal → Hunyuan3D lokal → Tripo (free credit) →
  3DAIStudio → Meshy → parametrik trimesh (offline). GPU/API opsional.
- Post-process: fill holes, decimate (quadric/fast-simplification), smoothing
  Taubin, recenter+scale; laporan watertight/vertices/faces.
- Render hero + turntable: Blender PBR 3-point lighting, fallback matplotlib
  lambert (tetap tanpa watermark).

## MCP (`swarm_mcp.py`, `swarm_extra_tools.py`)
- `swarm_image_gen` v5: engine default `3d` = 3D→render→PNG TANPA watermark
  (permintaan user); pollinations hanya fallback eksplisit.
- Tool BARU: `swarm_nai_3d` (generate 3D kualitas tinggi), `swarm_render3d`
  (mesh→PNG). `swarm_3d_gen` provider `auto` (default) memakai mesin N-AI.
- `swarm_vision`: fallback Ollama lokal (SWARM_OLLAMA_URL) bila rute router
  gagal/kosong.
- Fix: `swarm_ai_3d_pipeline` tidak lagi hardcode path mesin lama
  (/mnt/DATA/...) — pakai $SWARM_DIR; Blender bin tidak menimpa env mesin.

## Config kilo (`patch_kilo_config.py`)
- Picker Kilo kini SATU model: **N_ai** (attachment=true, 512k, output 16384).
  Semua 10 agent memakai swarm/N_ai. Alias lama opsional via --legacy-aliases.
- Prompt agent diperbarui: tool baru, vision via lampiran chat, aturan
  "lanjut sendiri sampai tuntas" (auto-continue), self-refine, evidence-based.

## Verifikasi yang dijalankan (di mesin uji)
- py_compile semua file inti — OK.
- Unit router (20 cek): deteksi image part, klasifikasi VLM, resolusi N_ai
  (visual/heavy/auto), clamp vision 8192, continuation body, merge usage —
  20/20 PASS.
- Integrasi router↔mock upstream (13 cek): N_ai+gambar→VLM & konten vision;
  N_ai teks→model teks; swarm:main+gambar→VLM; literal+gambar→VLM dulu;
  auto-continue non-stream (gabung+stop+nai_auto_continue); auto-continue SSE
  (splice, length ditahan, stop+DONE); /v1/models memuat N_ai — 13/13 PASS.
- `nai_3d.py --selftest` offline: GLB watertight + hero render OK.
- `selftest_mcp.py`: 35/35 PASS (router dummy lokal).
- Generator config: model=swarm/N_ai; picker=['N_ai']; 10 agent N_ai.

## File berubah
`nai_3d.py` (BARU), `nvidia_key_router.py`, `swarm_mcp.py`,
`swarm_extra_tools.py`, `patch_kilo_config.py`, `selftest_mcp.py`,
`install_nai.sh` (BARU), `.env.example`, `requirements.txt`, `kilo/kilo.jsonc`,
`docs/N_AI_UPGRADE.md` (BARU).

---

# PATCH v6 — "TRELLIS NYATA" (16 Des 2026): akar masalah "masih bentuk dasar"

## Diagnosis (kenapa v5 tetap jelek)
Mesin v5 (nai_3d.py) SUDAH multi-backend — tapi semua backend neural-nya
butuh hal yang tidak ada di mesin user: `SWARM_TRELLIS_DIR`/`SWARM_HUNYUAN_DIR`
(repo lokal kelas riset + GPU), atau kunci komersial Tripo/3DAIStudio/Meshy.
Hasil: SELALU jatuh ke `backend_parametric` = kotak-bola-silinder diposisikan
— persis keluhan "masa cuma bentuk dasar di posisikan doang".
Yang TIDAK pernah dipakai: **TRELLIS yang di-hosting NVIDIA** — padahal bisa
diakses dengan 5 key build.nvidia.com yang user SUDAH punya, gratis.

## Perbaikan (nai_3d.py + 2 file baru)
Urutan backend baru (`BACKEND_ORDER`, bisa dioverride `SWARM_AI3D_BACKENDS`):
1. `nv_trellis` — **TRELLIS asli di NVIDIA NIM** (`ai.api.nvidia.com/v1/genai/
   microsoft/trellis`): rotasi `SWARM_NV_KEY_1..5` + limiter 36 rpm + cooldown
   401/403/429; payload coba image-data-URL → image-b64 → prompt; respons
   `artifacts[].base64` di-decode + validasi magic `glTF`.
2. `hf_trellis2` — Space **microsoft/TRELLIS.2** (4B, PBR 1536, `/generate_glb`)
   via gradio_client (SWARM_HF_TOKEN opsional; PRO untuk kuota penuh).
3. `hf_hunyuan` — Space **tencent/Hunyuan3D-2.1** (`/generation_all`).
   Kuota ZeroGPU habis → dibaca dari pesan error ("Try again in H:MM:SS" /
   "Subscribe to Hugging Face PRO") → cooldown otomatis di
   `models/backend_state.json` (backend tidak dicoba ulang sia-sia).
4. `trellis`/`hunyuan` lokal, `tripo`/`3daistudio`/`meshy` (kunci) — seperti v5.
5. `tripo_sr` (BARU, `tripo_sr_worker.py` + `setup_triposr.sh`): **TripoSR
   StabilityAI jalan lokal di CPU** — neural image-to-3D ASLI, offline,
   tanpa kunci/GPU. Compat: torchmcubes CUDA → marching cubes skimage
   (vertex order disesuaikan), rembg/imageio di-stub bila tak ada (prep
   threshold latar seragam), bobot dimuat `mmap=True` (RAM ±2 GB cukup),
   winding fix via volume. Diuji: CPU 2-core/4GB → 49k faces watertight
   dalam ±33 detik.
6. `parametric` — tetap sebagai fallback TERAKHIR offline-total.

Render fallback matplotlib kini memakai **vertex color asli mesh** (neural)
+ 2 lampu studio — render 3D->2D (image gen tanpa watermark) jadi representatif.
`_env_file_keys()` kini membaca `SWARM_NV_KEY_1..32`, `SWARM_HF_TOKEN`,
`SWARM_TRIPOSR_DIR`, `SWARM_AI3D_BACKENDS` dll dari `.env`.

## Verifikasi yang dijalankan (sandbox CPU, tanpa GPU/tanpa key NVIDIA)
- py_compile nai_3d.py + tripo_sr_worker.py — OK.
- E2E `--image concept.png`: rantai nv→hf(quota-blocked)→…→**tripo_sr** sukses:
  GLB 24.591 verts / 49.178 faces watertight, hero 1024px + turntable 4×640px,
  render 13.986 warna unik (mesh neural berwarna, bukan monokrom parametrik).
- Kuota anonim ZeroGPU: TRELLIS.2 = 360s GPU > batas anonim (butuh HF PRO);
  Hunyuan3D-2.1 = 90s vs ~60s kuota anonim → state cooldown otomatis bekerja.
- Pada mesin user: kunci `SWARM_NV_KEY_1..5` ada → `nv_trellis` jadi jalur
  pertama = TRELLIS asli, gratis (40 rpm/kunci), tanpa GPU lokal.

## File berubah
`nai_3d.py` (backends baru + state cooldown + render vertex-color),
`tripo_sr_worker.py` (BARU), `setup_triposr.sh` (BARU), `.env.example`,
`requirements.txt` (gradio_client), `docs/API_AND_MODELS.md`, PATCH_NOTES.md.

---

# PATCH v7 — "AKURASI + VISION-ENRICHED + TOOL-FIRST" (16 Des 2026)

Menjawab: hasil naga masih jelek, dan AI masih bikin 3D lewat `python3 .py`
CLI (bukan tool). Seluruh perbaikan GRATIS.

## Koreksi akurasi (diverifikasi ulang dari sumber resmi, 16 Des 2026)
1. **TRELLIS NIM hosted = TEXT-to-3D SAJA.** API reference resmi
   (build.nvidia.com/microsoft/trellis/apireference): parameter `image` HANYA
   menerima `data:image/png;example_id,0..3` (4 gambar contoh bawaan) —
   base64 gambar bebas DITOLAK 422. Ini yang membuat jalur image-to-3D v6
   selalu gagal 422 lalu jatuh ke prompt-only (dragon "draft").
   `backend_nv_trellis()` v7: TIDAK lagi mengirim gambar (percuma + 422),
   prompt otomatis dikompres ke <= 77 karakter (batas resmi).
2. **Tripo "gratis 200 kredit/bulan" hanya di Studio web UI** — kredit API
   Tripo dibeli terpisah (tripo3d.ai/help: "Studio credits ... cannot be
   used to call the Tripo API"). Label .env.example & label backend dikoreksi.
3. **ZeroGPU akun HF GRATIS ~5 menit GPU/hari** (docs HF + forum); anonim
   hampir selalu ditolak — maka `SWARM_HF_TOKEN` dari akun HF gratis kini
   jalur kualitas TERTINGGI yang gratis (TRELLIS.2 image-to-3D PBR).
4. Backend BARU `nim_local`: TRELLIS NIM self-host docker (nvcr.io/nim/
   microsoft/trellis; endpoint `/v1/infer`, image base64 OK — sesuai docs
   NIM visual-genai, BERBEDA dengan hosted). Aktif hanya bila
   `SWARM_NIM_LOCAL_URL` diisi; jalur masa-depan bila punya GPU.

## Peningkatan kualitas (gratis, di mesin user dengan 5 key NVIDIA + router)
1. **Vision-enriched prompt**: quality=high → konsep image (Pollinations)
   → router N_ai VISION mendeskripsikannya → prompt 3D Inggris <= 77 char →
   dipakai jalur text-only nv_trellis. Konsep image kini berguna WALAU
   backend hosted NVIDIA tidak menerima gambar.
2. **Best-of-N** (SWARM_AI3D_BESTOF default 2, maks 4): beberapa seed
   di-generate lewat nv_trellis → tiap kandidat di-postprocess + dirender
   → terbaik dipilih SKOR VISION ROUTER (fallback heuristik watertight/faces).
   Kandidat & hero-nya tersimpan (model_cand*.glb) buat perbandingan.
3. **Tangga TRELLIS.2**: kena batas durasi GPU → coba sekali lagi resolusi
   512 (lebih ringan) SEBELUM cooldown panjang; resolusi/tekstur via
   SWARM_AI3D_T2_RES / SWARM_AI3D_T2_TEX.
4. Urutan backend v7: `hf_trellis2, hf_hunyuan, nim_local, trellis, hunyuan,
   nv_trellis, tripo, 3daistudio, meshy, tripo_sr, parametric` — jalur
   image-to-3D gratis dicoba lebih dulu, nv_trellis (selalu tersedia di
   mesin user) sebagai jangkar, parametrik benar-benar terakhir.
5. Fix decimate: nama method trimesh `simplify_quadric_decimation` (v6
   menulis `simplify_quadtratic_decimation` — typo sehingga selalu no-op).

## Integrasi TOOL (akar keluhan "harus lewat .py")
- `patch_kilo_config.py`: aturan baru di MAIN_PROMPT — "3b. TUGAS 3D = TOOL,
  BUKAN CLI: WAJIB swarm_nai_3d {prompt, quality} — JANGAN python3 nai_3d.py".
- Subagent BARU **`threed`**: generate via tool swarm_nai_3d → evaluasi
  swarm_vision (skor 1-10) → regen maks 2 putaran bila skor < 6 → lapor
  path + skor tiap putaran. (11 agent sekarang.)
- SKILL.md ai-3d-pipeline: header TOOL-FIRST; CLI hanya debug manual.
- `swarm_nai_3d` (swarm_extra_tools.py): param baru `bestof`, deskripsi
  diarahkan ke tool MCP (bukan CLI), output path absolut.

## Verifikasi yang dijalankan (sandbox CPU, tanpa key)
- py_compile nai_3d.py / swarm_extra_tools.py / patch_kilo_config.py — OK.
- Unit: `_nim_prompt()` <= 77 char untuk prompt panjang; helpers
  vision/nim_local/best-of ada; BACKEND_ORDER baru terpasang.
- E2E jalur offline (tripo_sr) + uji _router_vision terhadap mock router
  OpenAI-compat (plumbing vision jalan; kunci tidak tercetak).
- Selftest v7: uji prompt<=77, uji nv_trellis text-only (tanpa base64),
  uji e2e offline.

## File berubah
`nai_3d.py` (besar: akurasi + vision + best-of + nim_local + tangga T2),
`swarm_extra_tools.py` (tool bestof + deskripsi), `patch_kilo_config.py`
(aturan 3b + subagent threed), `.env.example` (akurasi + env baru),
`requirements.txt` (turun kebutuhan matplotlib+gradio_client saja di venv),
`docs/N_AI_UPGRADE.md` (catatan akurasi), SKILL.md (tool-first),
PATCH_NOTES.md (file ini).

---

# PATCH v7.1 — "BACKGROUND 3D + POLLING" (16 Des 2026)

Menjawab: timeout 300s MCP saat generate 3D neural (butuh menit-menit).

## Diagnosis timeout (terverifikasi)
| Temuan | Bukti |
|---|---|
| Timeout **BUKAN dari NVIDIA**. Dari klien kilo: `kilo.jsonc` → `mcp.timeout.execution = 300000` = **5 menit** per tool call | `kilo/kilo.jsonc` di paket |
| Tool `swarm_nai_3d` v7 menjalankan SELURUH pipeline 3D **sinkron** di 1 tool call → pasti > 5 menit → dipotong tepat menit ke-5 | `swarm_extra_tools.py` v7 (`t_swarm_nai_3d` → `nai.generate()` langsung) |
| Jalur `swarm_shell` default **180 detik** | `swarm_mcp.py` (`timeout = min(timeout_s, 180→600)`) |
| LLM teks selesai hitungan **detik** — jauh di bawah limit. 3D neural = **menit-menit** (sampling 2 tahap × 25 step + best-of + render) — melewati limit. Bukan error, beda kelas durasi | API reference + arsitektur model |
| Endpoint TRELLIS NVIDIA **hidup & benar**: `ai.api.nvidia.com/v1/genai/microsoft/trellis` → HTTP 401 tanpa key; kontrak API cocok payload v7 (prompt ≤77 char; image hosted hanya 4 gambar contoh) | curl + docs.api.nvidia.com/nim/reference/microsoft-trellis-infer |
| Bertahan sampai terpotong = backend TRELLIS kemungkinan besar kerja dgn key | logika failover `nai_3d.py` |

## Perbaikan (3 file utama)

1. **`swarm_extra_tools.py`** — `swarm_nai_3d` jadi **MODE BACKGROUND**:
   - Memunculkan proses `nai_3d.py` TERPISAH (`subprocess.Popen`)
   - Tool call kembali **<1 detik** dengan `job_id`
   - Hasil di-poll lewat tool `swarm_3d_status`
   - Parameter `background: true` default; `background: false` = mode sinkron lama
   - Nama tool sama → prompt agent / subagent `threed` / kilo.jsonc **tidak perlu diubah**

2. **`swarm_mcp.py`** — tool baru:
   - `swarm_3d_make` (mulai job, ejaan lain untuk `swarm_nai_3d background=true`)
   - **`swarm_3d_status`** (poll: state `running/done/failed`, backend terpakai,
     stats mesh, path GLB + hero.png + turntable, catatan, + deskripsi vision
     otomatis saat done; tanpa job_id = daftar job; `latest: true` = terbaru)
   - Deskripsi `swarm_shell` mengarahkan job panjang ke `swarm_3d_make`

3. **`nai_3d.py`** — CLI menulis **`result.json`** ke out_dir (status
   terbaca-mesin; tak hilang saat proses di-poll/dibunuh). Sisanya sama dgn v7.

## Alur baru (anti-timeout)

```json
// 1. Mulai job (<1 detik)
swarm_3d_make {prompt: "Eastern dragon Blox Fruits East...", quality: "high"}
// → {job_id: "job_1797403491_1", out_dir: "models/nai_job_..."}

// 2. Poll tiap 30-60 detik
swarm_3d_status {job_id: "job_1797403491_1"}
// → {state: "running", elapsed_sec: 45} atau
// → {state: "done", glb: "...", hero: "...", turntable: [...], stats: {...}, backend: "nv_trellis", notes: [...], vision_desc: "..."}

// 3. Evaluasi visual (opsional)
swarm_vision {image: "<hero.png>", question: "skor 1-10 dan masalah utama"}

// 4. Regen bila skor < 6 (maks 2 putaran)
```

## Verifikasi (di mesin kamu, 5 menit)

**a) Key NVIDIA punya akses TRELLIS? (detik, tanpa bikin 3D):**
```bash
curl -sS -w "\nHTTP %{http_code} | %{time_total}s\n" --max-time 240 \
  -X POST https://ai.api.nvidia.com/v1/genai/microsoft/trellis \
  -H "Authorization: Bearer $SWARM_NV_KEY_1" \
  -H "Accept: application/json" -H "Content-Type: application/json" \
  -d '{"prompt":"a small green dragon","mode":"text","seed":0}'
```
- `HTTP 200` + JSON berisi `artifacts` = key valid & TRELLIS jalan
- `HTTP 401/403` = key ditolak utk model ini
- `HTTP 429` = rate-limit (tunggu ±1-2 menit)

**b) Alur tool baru (tanpa timeout lagi):**
AI memanggil `swarm_nai_3d` / `swarm_3d_make` → dalam <1 detik dapat `job_id` →
AI memanggil `swarm_3d_status` tiap ±30-60 detik → hasil: `model.glb` +
`hero.png` + `turntable/` di `models/nai_<id>/` + deskripsi vision otomatis.
Kalau AI-mu masih pakai `swarm_shell` untuk 3D, tegur: "3D pakai tool
swarm_nai_3d, bukan shell".

**c) Log transparan:** tiap job menulis `nai3d.log` + `result.json`
di foldernya sendiri — backend mana yang jalan/gagal dan alasannya kelihatan
tanpa menebak.

## File berubah
`swarm_extra_tools.py` (background mode + swarm_3d_make + swarm_3d_status),
`swarm_mcp.py` (deskripsi shell → 3d_make), `nai_3d.py` (result.json),
`PATCH_NOTES.md` (file ini), `.kilo/skill/ai-3d-pipeline/SKILL.md`
(alur baru: call → poll → vision-skor → regen).

# N-AI v5 — Upgrade kilo-swarm (Des 2026)

Upgrade ini menjawab keluhan inti user: (1) AI "masih gak bisa lihat gambar",
(2) hasil 3D "jelek banget" dan harusnya setara Meshy/TRELLIS/Hunyuan3D — tapi
gratis & custom, (3) image generation pollinations ber-watermark — ganti dengan
3D→2D render, (4) pilihan model di kilo terlalu tersebar — jadikan SATU model
gabungan bernama **N_ai**, (5) AI "masih bodoh, kena output limit" — perbaiki
dengan routing cerdas + auto-continue + prompt agent yang lebih tajam.

Semua file bisa dipasang di atas instalasi lama: jalankan `./install_nai.sh`.

---

## 1. SATU model: N_ai di picker Kilo

**File**: `patch_kilo_config.py`, `kilo/kilo.jsonc` (contoh).

- Provider `swarm` kini hanya menampilkan **satu** model: `N_ai`
  (`"N-AI (gabungan: chat + vision + 3D + image-gen — routing otomatis)"`),
  `attachment: true` (main agent boleh menerima gambar), context 512k,
  output 16384.
- Semua agent (main/code/refiner/vision/researcher/engineer/heavy/qa/worker/3d/
  endurance) memakai `swarm/N_ai` — router yang memilih model nyata
  **per-request**, bukan per-agent:
  - request memuat gambar → kandidat **VLM** (vision model);
  - estimasi konteks > 256k token → kandidat **heavy** (model paling kuat);
  - selain itu → kandidat **main/auto** (kimi/ultra/super…).
- Alias lama `swarm:main|refine|…` TIDAK ditampilkan lagi (bisa dibuka dengan
  `--legacy-aliases 1`). Router tetap menerima alias lama DAN sub-alias baru
  `nai:<role>` (mis. `nai:visual`).

## 2. Vision-aware routing — "gak bisa lihat gambar" SUDAH DIBERESKAN

**File**: `nvidia_key_router.py` (v5).

Akar masalah lama: request bergambar tetap dikirim ke model teks (kimi/ultra)
karena routing hanya melihat alias. Sekarang:

- **Setiap request diperiksa isinya** (`_has_image_content`): bila memuat bagian
  `image_url`/`input_image`/file gambar, kandidat difilter **hanya model yang
  mampu melihat gambar** (`_is_vision_model` — marker `vl/vision/omni/…`).
  Berlaku untuk alias APA PUN (N_ai, swarm:main, bahkan literal model teks —
  model literal hanya jadi fallback terakhir).
- **Respons kosong = dianggap buta gambar**: bila model menjawab kosong untuk
  request bergambar (`_vision_answered_empty`), model kena cooldown pendek dan
  router otomatis lanjut ke kandidat VLM berikutnya.
- **Clamp output utk request bergambar** ke kapasitas VLM supaya kandidat VLM
  tidak tergeser keluar oleh partisi limit.
- **Fallback vision LOKAL** di `swarm_mcp.py`: kalau seluruh rute router gagal,
  `swarm_vision` memanggil Ollama (`qwen2.5-vl:3b` default; env
  `SWARM_OLLAMA_URL`, `SWARM_OLLAMA_VISION`). Jadi "lihat gambar" tetap jalan
  walau semua API mati.

## 3. Anti output-limit: auto-continue

**File**: `nvidia_key_router.py`.

- `finish_reason == "length"` (jawaban terpotong) TIDAK diteruskan apa adanya:
  - **Non-stream**: router otomatis mengirim permintaan lanjutan
    ("Continue exactly from the last character…"), menggabungkan teks jadi
    SATU respons utuh, `finish_reason` menjadi `stop`, usage dijumlahkan.
    Ditandai `nai_auto_continue: <jumlah ronde>`.
  - **Stream (SSE)**: chunk `finish_reason=length` DITAHAN (tidak diteruskan ke
    klien), router mengirim permiresan lanjutan, lalu hasilnya di-splice ke
    stream yang sama sebagai chunk sintetis; `data: [DONE]` hanya diterbitkan
    setelah benar-benar selesai. Klien (AI SDK Kilo) melihat jawaban tersambung
    mulus tanpa "potong" di tengah.
- Batas: `SWARM_AUTO_CONTINUE_ROUNDS` (default 4) dan
  `SWARM_AUTO_CONTINUE_MAX_TOKENS` (default 32768). Matikan dengan
  `SWARM_AUTO_CONTINUE=0`.
- **Kuota tetap dihormati**: continuation menunggu slot pacing kuota sampai
  `SWARM_AUTO_CONTINUE_WAIT` detik (default 3s) — tidak membakar limit.
- Respons yang membawa **tool-call tidak disambung** (biar eksekusi tool
  berjalan normal, lalu ronde berikutnya menyambung sendiri).
- `SWARM_MAX_TOKENS_DEFAULT` (default 16384): bila klien tidak menyebut
  `max_tokens`, router menaruh nilai default besar (dibatasi limit per-model).

## 4. N-AI 3D Engine — "setara Meshy tapi gratis"

**File baru**: `nai_3d.py` (+ tool `swarm_nai_3d`, `swarm_render3d`, upgrade
`swarm_3d_gen` di `swarm_extra_tools.py`).

Strategi biar kualitas mengejar Meshy/TRELLIS/Hunyuan3D TANPA bayar:

1. **Concept-image-first** (default `quality=high`): teks → gambar konsep bersih
   (subyek tunggal, latar netral, via pollinations flux `nologo` — hanya
   INTERMEDIATE, bukan output user; pojok watermark di-crop sebelum dipakai)
   → **image-to-3D**. Model image-to-3D jauh lebih akurat daripada text-to-3D
   langsung; ini inti "akalin biar setara".
2. **Multi-backend failover** (urutan kualitas, semua otomatis):
   `trellis` (lokal) → `hunyuan` (lokal) → `tripo` (API, free kredit bulanan)
   → `3daistudio` → `meshy` → `parametric` (trimesh; offline, tanpa kunci).
3. **Post-process kualitas**: merge vertex, isi lubang, decimate ke budget face
   (`SWARM_AI3D_FACE_BUDGET`, default 60000), smoothing Taubin, recenter,
   skala normalisasi, lapor watertight/vertices/faces.
4. **Render 3D→2D**: hero shot + turntable 4 sudut. Blender (PBR, 3-point
   lighting, world env, kamera fit otomatis) bila ada; fallback matplotlib
   (lambert-shaded, tetap layak) bila tidak.
5. **Pembungkus LLM-friendly**: hasil menyertakan GLB, hero.png, turntable/,
   stats, backend yang terpakai, dan catatan keputusan.

CLI:
```bash
python3 nai_3d.py --selftest                    # uji offline tanpa kunci
python3 nai_3d.py --prompt "robot low-poly merah"          # high quality
python3 nai_3d.py --prompt "naga emas" --quality draft      # cepat
python3 nai_3d.py --image ref.png               # image-to-3D langsung
python3 nai_3d.py --render-image out.png --prompt "kapal kayu"  # image-gen 3D->2D
```

### Backend lokal kelas riset (GRATIS, opsional, butuh GPU ±8GB+ & disk)

Ingin kualitas setara TRELLIS/Hunyuan3D sepenuhnya offline-gratis? Pasang
reponya sekali, lalu isi `.env`:

```bash
# TRELLIS (image-to-3D, kelas riset):
git clone https://github.com/microsoft/TRELLIS.git ~/ai3d/TRELLIS
cd ~/ai3d/TRELLIS && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # ikuti instruksi repo utk CUDA/extensions
# .env: SWARM_TRELLIS_DIR=~/ai3d/TRELLIS
#       SWARM_TRELLIS_MODEL=JeffreyXiang/TRELLIS-image-large (unduh HF sekali)

# Hunyuan3D (Tencent):
git clone https://github.com/Tencent/Hunyuan3D-2.git ~/ai3d/Hunyuan3D-2.1
# .env: SWARM_HUNYUAN_DIR=~/ai3d/Hunyuan3D-2.1
#       SWARM_HUNYUAN_MODEL=tencent/Hunyuan3D-2
```

Engine mendeteksi env itu otomatis; rute `auto` memakai mereka lebih dulu
sebelum API/fallback parametrik. Keduanya menghasilkan mesh + tekstur; hasil
tetap melewati post-process + render agar konsisten. (Cek nama model/release
terbaru di repo masing-masing saat memasang.)

## 5. Image generation TANPA watermark

**File**: `swarm_mcp.py` (`t_swarm_image_gen` v5).

- Engine default **`3d`** (kebijakan user): prompt → model 3D (mesin N-AI) →
  render 2D → PNG. **Nol watermark** karena hasil render lokal.
- Engine `pollinations` tetap tersedia sebagai fallback eksplisit
  (`nologo=true&model=flux&seed=…`), dipakai otomatis hanya bila jalur 3D gagal.
- Tool baru `swarm_render3d` {mesh, out_path, resolution, azimuth} untuk
  me-render mesh apa pun → PNG.

## 6. Optimasi "AI teks biar gak bodoh"

Gabungan pendekatan yang sudah diteliti luas, diterapkan sepanjang jalur:

| Masalah | Perbaikan | Di mana |
|---|---|---|
| Jawaban terpotong (output limit) | auto-continue router (stream & non-stream) + `SWARM_MAX_TOKENS_DEFAULT` + output N_ai 16384 | `nvidia_key_router.py` |
| Model "bodoh" saat mode salah | routing per-request (gambar→VLM, berat→heavy) — mirip *mixture-of-routers* | `nvidia_key_router.py` |
| Konteks panjang terbuang | partisi kandidat per limit nyata (`model_limits.json`), request besar digeser ke model 512k | router (sudah v4, dipertahankan) |
| Halusinasi visual | aturan agent "VISUAL JANGAN DITEBAK" + vision auto-routing + fallback Ollama | `patch_kilo_config.py`, `swarm_mcp.py` |
| Kualitas jawaban | self-refine (draf → subagent refiner → laporan), subagent paralel, evidence-based (bukti = output test) | prompt agent |
| Kuota/API gagal | failover 5 key + BYOK + cooldown + quota pacing yang tetap dihormati oleh continuation | router + `quota_scheduler.py` |

## 7. Alur verifikasi

```bash
python3 -m py_compile nvidia_key_router.py swarm_mcp.py swarm_extra_tools.py \
    nai_3d.py patch_kilo_config.py selftest_mcp.py
python3 nai_3d.py --selftest                # offline: parametrik + render
./swarmctl.sh start && ./swarmctl.sh doctor
python3 selftest_mcp.py                      # 35 cek termasuk tool 3D baru
python3 patch_kilo_config.py --config ~/.config/kilo/kilo.jsonc \
    --swarm-dir $(pwd) --venv-python $(pwd)/.venv/bin/python
# cek log router: router_start version=v5-nai; uji N_ai:
curl -s -H "Authorization: Bearer $SWARM_ROUTER_KEY" \
  -d '{"model":"N_ai","messages":[{"role":"user","content":"halo"}]}' \
  http://127.0.0.1:8100/v1/chat/completions
```

## 8. Env baru (ringkas)

`SWARM_N_AI_ALIASES`, `SWARM_AUTO_CONTINUE(=1)`, `SWARM_AUTO_CONTINUE_ROUNDS(=4)`,
`SWARM_AUTO_CONTINUE_MAX_TOKENS(=32768)`, `SWARM_AUTO_CONTINUE_WAIT(=3)`,
`SWARM_MAX_TOKENS_DEFAULT(=16384)`, `SWARM_OLLAMA_URL`, `SWARM_OLLAMA_VISION`,
`SWARM_TRELLIS_DIR`, `SWARM_TRELLIS_MODEL`, `SWARM_HUNYUAN_DIR`,
`SWARM_HUNYUAN_MODEL`, `SWARM_TRIPO_KEY`, `SWARM_3DAISTUDIO_KEY`,
`SWARM_MESHY_KEY`, `SWARM_AI3D_CONCEPT(=1)`, `SWARM_AI3D_FACE_BUDGET(=60000)`,
`SWARM_AI3D_LOCAL_TIMEOUT(=900)`.

Semua default aman tanpa env tambahan: tanpa key 3D & tanpa GPU pun pipeline
tetap jalan (backend parametrik) dan vision tetap jalan lewat router VLM.

## 9. File yang berubah / baru

| File | Status |
|---|---|
| `nai_3d.py` | BARU — mesin 3D multi-backend + render |
| `nvidia_key_router.py` | v5: N_ai, vision-aware, auto-continue, default max_tokens |
| `swarm_extra_tools.py` | +`swarm_nai_3d`, +`swarm_render3d`, `swarm_3d_gen` pakai mesin N-AI |
| `swarm_mcp.py` | image_gen 3D->2D, vision + fallback Ollama, fix path skill 3D |
| `patch_kilo_config.py` | SATU model N_ai (+ opsi legacy alias) |
| `selftest_mcp.py` | +cek tool baru (total 35 cek) |
| `install_nai.sh` | BARU — installer upgrade |
| `.env.example`, `requirements.txt`, `kilo/kilo.jsonc` | diperbarui |

---

# Catatan AKURASI v7 (16 Des 2026) — diverifikasi ulang dari sumber resmi

Klaim-klaim ini sebelumnya KELIRU di v6 dan sudah dikoreksi di kode & env:

| Klaim lama (v6) | Fakta terverifikasi | Sumber |
|---|---|---|
| "nv_trellis mendukung image-to-3D" | SALAH — endpoint hosted `ai.api.nvidia.com/v1/genai/microsoft/trellis` hanya menerima `image` = `data:image/png;example_id,0..3` (4 gambar contoh bawaan); base64 gambar bebas ditolak **422**; prompt maksimal **77 karakter** | build.nvidia.com/microsoft/trellis/apireference |
| "Tripo API free credit bulanan" | SALAH untuk API — 200 kredit/bln hanya Tripo **Studio** (web); kredit API dibeli terpisah ("Studio credits cannot be used to call the Tripo API") | tripo3d.ai/help/api-plugins (halaman resmi) |
| "SWARM_HF_TOKEN butuh HF PRO" | TIDAK mutlak — akun HF **gratis** dapat token dan kuota ZeroGPU ±5 menit GPU/hari; anonim tanpa token hampir selalu ditolak (job TRELLIS.2 minta 360s > batas anonim); PRO membuka lebih besar | huggingface.co/docs/hub/spaces-zerogpu + discuss.huggingface.co/t/178610 |
| Image-to-3D TRELLIS dengan gambar sendiri | BISA via: (a) Space microsoft/TRELLIS.2 dgn token akun gratis (kuota harian kecil), (b) NIM self-host docker (base64 OK di /v1/infer, butuh GPU NVIDIA), (c) TripoSR lokal CPU (offline) | docs NVIDIA visual-genai + halaman deploy TRELLIS NIM |
| Rodin/Hyper3D | "Generate free, pay on download"; fal.ai $0.4/gen — bukan jalur gratis unlimited | hyper3d.ai, fal.ai |
| Meshy | API butuh plan berbayar (trial credit terbatas) | meshy.ai |

Jalur GRATIS nyata (urut kualitas):
1. **TRELLIS.2 HF Space** image-to-3D (PBR) — token akun HF gratis, ~5 mnt GPU/hari.
2. **nv_trellis** text-to-3D + texture — 5 key NVIDIA user, 40 rpm/key.
3. **TripoSR** lokal CPU — offline unlimited.
4. **NIM self-host** — butuh GPU NVIDIA lokal (paling leluasa, gratis).

Vision-enriched prompt & best-of-N (v7) memakai **router swarm N_ai** (VLM
NVIDIA gratis) — konsep image dideskripsikan jadi prompt <=77 char; kandidat
multi-seed dinilai vision, terbaik dipilih.

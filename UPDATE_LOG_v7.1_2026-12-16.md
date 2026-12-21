# UPDATE LOG — kilo-swarm-N-ai-v7.1-2026-12-16

**Tanggal**: 16 Des 2026
**Arsip sumber**: `kilo-swarm-N-ai-v7.1-2026-12-16.zip` (basis = v7 kamu, hanya 5 file berubah)
**Target direktori**: `/mnt/DATA/sendiri/Making-Ai/AI-swarm`
**PENTING**: router (`nvidia_key_router.py`) TETAP TIDAK disentuh.

---

## 1. Diagnosis "timeout 3D" kamu (semua terverifikasi, bukan tebakan)

| Temuan | Bukti |
|---|---|
| Timeout-mu **BUKAN dari NVIDIA**. Potongan datang dari klien kilo kamu: `kilo.jsonc` → `mcp.timeout.execution = 300000` = **5 menit** per tool call | file `kilo/kilo.jsonc` di paket yang kamu jalanin |
| Tool `swarm_nai_3d` v7 menjalankan SELURUH pipeline 3D **sinkron di dalam satu tool call** (generate TRELLIS + best-of + render) → pasti > 5 menit → dipotong tepat di menit ke-5 | `swarm_extra_tools.py` v7 (fungsi `t_swarm_nai_3d` memanggil `nai.generate(...)` langsung) |
| Jalur cadangan `swarm_shell` lebih cepat lagi: default **180 detik** | `swarm_mcp.py` (`timeout = min(timeout_s, 180→600)`) |
| Kenapa text NVIDIA-mu gak pernah timeout: LLM teks selesai hitungan **detik** — jauh di bawah limit. 3D neural = **menit-menit** (sampling 2 tahap × 25 step + best-of + render) — melewati limit. Bukan error, memang beda kelas durasi | API reference resmi + arsitektur model |
| Endpoint TRELLIS NVIDIA **hidup & benar**: `ai.api.nvidia.com/v1/genai/microsoft/trellis` → HTTP 401 tanpa key (= endpoint ada, minta auth); kontrak API resmi cocok dengan payload v7 (prompt ≤77 char; image hosted hanya 4 gambar contoh internal) | curl langsung + docs.api.nvidia.com/nim/reference/microsoft-trellis-infer |
| Waktu-mu **timeout itu justru kabar bagus**: kalau key kamu ditolak, error muncul dalam hitungan detik (gak sampai 5 menit). Bertahan sampai terpotong = backend TRELLIS kemungkinan besar lagi bekerja dgn key kamu | logika rantai failover di `nai_3d.py` |

## 2. Apa yang berubah di v7.1 (5 file)

1. **`swarm_extra_tools.py`** — `swarm_nai_3d` jadi **MODE BACKGROUND**:
   memunculkan proses `nai_3d.py` TERPISAH → tool call kembali **<1 detik**
   dengan `job_id`; hasil di-poll lewat tool `swarm_3d_status`. Nama tool tetap
   sama → prompt agent / subagent `threed` / kilo.jsonc **tidak perlu diubah**.
2. **`swarm_mcp.py`** — tool baru: `swarm_3d_make` (mulai job, ejaan lain) dan
   **`swarm_3d_status`** (poll: state running/done/failed, backend terpakai,
   stats mesh, path GLB + hero.png + turntable, catatan, + deskripsi vision
   otomatis saat done; tanpa job_id = daftar job; `latest` = terbaru).
   Deskripsi `swarm_shell` kini mengarahkan job panjang ke `swarm_3d_make`.
3. **`nai_3d.py`** — CLI menulis **`result.json`** ke out_dir (status
   terbaca-mesin; tak hilang saat proses di-poll/dibunuh). Sisanya sama dgn v7.
4. **`PATCH_NOTES.md`** — bagian v7.1 (diagnosis + perbaikan + verifikasi).
5. **`SKILL.md`** (ai-3d-pipeline) — alur baru: panggil → **poll →** vision-skor
   → regen.

Sudah diuji end-to-end di sandbox lewat JSON-RPC MCP: tools/list 24 tool,
job jalan background, polling RUNNING→DONE dgn stats+GLB+hero, job_id
nakal (`../../etc`) ditolak, describe vision gagal-toleran.

## 3. Cara pasang (di atas v7 kamu — backup dulu)

```bash
cd /mnt/DATA/sendiri/Making-Ai/AI-swarm
mkdir -p backups/pre-v7.1-2026-12-16
cp nai_3d.py swarm_mcp.py swarm_extra_tools.py PATCH_NOTES.md backups/pre-v7.1-2026-12-16/
cp .kilo/skill/ai-3d-pipeline/SKILL.md backups/pre-v7.1-2026-12-16/SKILL.md

unzip -o kilo-swarm-N-ai-v7.1-2026-12-16.zip -d /tmp/v71pkg
cp /tmp/v71pkg/kilo-swarm/nai_3d.py .
cp /tmp/v71pkg/kilo-swarm/swarm_mcp.py .
cp /tmp/v71pkg/kilo-swarm/swarm_extra_tools.py .
cp /tmp/v71pkg/kilo-swarm/PATCH_NOTES.md .
cp /tmp/v71pkg/kilo-swarm/.kilo/skill/ai-3d-pipeline/SKILL.md .kilo/skill/ai-3d-pipeline/SKILL.md

python3 -m py_compile nai_3d.py swarm_mcp.py swarm_extra_tools.py && echo COMPILE-OK
```

Lalu restart swarm (`swarmctl.sh restart` atau restart klien kilo) supaya
server MCP memuat tool baru.

## 4. Verifikasi di mesin kamu (5 menit)

**a) Key NVIDIA kamu punya akses TRELLIS? (detik, tanpa bikin 3D):**
```bash
curl -sS -w "\nHTTP %{http_code} | %{time_total}s\n" --max-time 240 \
  -X POST https://ai.api.nvidia.com/v1/genai/microsoft/trellis \
  -H "Authorization: Bearer $SWARM_NV_KEY_1" \
  -H "Accept: application/json" -H "Content-Type: application/json" \
  -d '{"prompt":"a small green dragon","mode":"text","seed":0}'
```
- `HTTP 200` + JSON berisi `artifacts` = key valid & TRELLIS jalan (lihat waktunya).
- `HTTP 401/403` = key ditolak utk model ini (swarm akan mencatat di log job).
- `HTTP 429` = rate-limit (tunggu ±1-2 menit).

**b) Alur tool baru (tanpa timeout lagi):** minta AI kamu bikin 3D apa pun →
AI memanggil `swarm_nai_3d` → dalam <1 detik dapat `job_id` → AI memanggil
`swarm_3d_status {job_id: ...}` tiap ±30-60 detik → hasil: `model.glb` +
`hero.png` + `turntable/` di `models/nai_<id>/` + deskripsi vision otomatis.
Kalau AI-mu masih pakai `swarm_shell` untuk 3D, tegur: "3D pakai tool
swarm_nai_3d, bukan shell".

**c) Log transparan sekarang:** tiap job menulis `nai3d.log` + `result.json`
di foldernya sendiri — backend mana yang jalan/gagal dan alasannya kelihatan
tanpa menebak.

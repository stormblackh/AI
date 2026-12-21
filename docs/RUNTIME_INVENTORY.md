# Inventaris Runtime & Eksklusi Paket

## Ukuran Direktori (sumber, tanpa `.venv`)
| Direktori | Ukuran | Catatan |
|---|---:|---|
| Root source | ~200 KB | 14 file `.py/.sh/.md/.json` |
| .kilo/skill/ai-3d-pipeline | ~980 KB | 15+ template Blender, utils, contoh, prompt |
| skills/ | ~12 KB | 7 file `SKILL.md` |
| **Total sumber** | **~1.2 MB** | zip ~300 KB |

## Eksklusi Wajib (tidak ikut ZIP)
| Pola | Alasan | Ukuran Asli |
|---|---|---:|
| `.env` (symlink) | Rahasia API key | — |
| `.venv/` | Virtual env Python 3.15.2 (regenerable) | 475 MB |
| `.venv-bpy/` | Virtual env Python 3.12.16 untuk `bpy` | 12 MB |
| `__pycache__/` | Bytecode | 344 KB |
| `logs/` | Log runtime router + MCP | 377 KB |
| `models/`, `images/` | Artefak output 3D/gambar | 214 KB |
| `test_output/` | Artefak tes | 771 KB |
| `backups/` | Backup file lama | 62 KB |
| `mcp_run/`, `*.lock`, `router.pid`, `*.png` | State ephimeral | — |

## Cara Reproduksi di Mesin Baru
```bash
unzip kilo-swarm-handoff-2026-12-16.zip
cd kilo-swarm
./install.sh          # buat .venv, .env (acak router key), install deps
# EDIT .env → isi SWARM_NV_KEY_1..5, SWARM_OR_KEY (wajib)
./swarmctl.sh start
./swarmctl.sh doctor  # verifikasi lengkap
./swarmctl.sh test    # 1 chat per alias + failover
```

## Catatan Portabilitas
- `update_ai3d_skill.sh` dan `swarm_upgrade_3d.sh` **hardcode path** `/mnt/DATA/sendiri/...` (baris 19–21, 20–21). Bacalah sebelum dijalankan; gunakan `install.sh` di atas untuk setup standar.
- `ai_3d_pipeline.py` baris 21 fallback path absolut — sesuaikan jika pemasangan beda lokasi.
- `patch_kilo_config.py` menghasilkan 10 agent, tetapi config aktif memiliki 11 agent (`3d` ditambah manual).
- Permission Kilo cukup permisif (`bash: allow`, `edit: allow`). Pertimbangkan `ask` untuk lingkungan shared.
- Python 3.15.2 dipakai saat ini; Blender butuh Python 3.11 (bundled). `bpy` hanya jalan di `.venv-bpy`.
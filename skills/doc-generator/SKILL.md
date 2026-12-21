---
name: doc-generator
description: Dokumentasi teknis: README, API doc, changelog
---
# Skill: doc-generator

**Kapan dipakai:** README, API docs, changelog, arsitektur, komentar referensi.

## Alat
- `swarm_read_file` / `swarm_git action=log,diff` (memahami kode yang didokumentasikan)
- `swarm_write_file` / `swarm_edit_file` (menulis hasil)
- `swarm_shell` (doc tools: help output, `--help`, doxygen/sphinx bila ada)
- `swarm_cron` (changelog otomatis mingguan dari log git)

## README minimum yang benar (urutan)
1. Nama + satu kalimat: untuk apa, untuk siapa.
2. **Quickstart 3 baris** yang benar-benar bisa ditempel: clone → install → run.
3. Prasyarat versi (python ≥3.10, node ≥18).
4. Contoh penggunaan nyata (input + output asli, bukan pseudo).
5. Konfigurasi/env var: tabel nama | wajib? | default | arti.
6. Struktur folder utama.
7. Lisensi.

## API docs per endpoint
- method + path, tujuan 1 kalimat
- parameter: nama/tipe/wajib/contoh
- contoh request `swarm_http` + contoh respons (status 200 dan 4xx penting)
- error code list

## Changelog dari git
```
swarm_shell {"command": "cd <repo> && git log --oneline --no-merges $(git describe --tags --abbrev=0)..HEAD"}
```
Kelompokkan: FITUR BARU / PERBAIKAN / PEUBAHAN BREAKING / INTERNAL.

## Aturan menulis
- Bahasa mengikuti user (default Indonesia); istilah teknis boleh Inggris
- Jangan menulis fitur yang belum ada di kode — verifikasi dulu lewat swarm_read_file
- Angka harus dari kode nyata (port default dari sumber, bukan tebakan)
- Simpan hasil ke dokumen target (README.md / docs/) — jangan hanya tampilkan di chat


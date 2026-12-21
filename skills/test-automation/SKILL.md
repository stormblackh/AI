---
name: test-automation
description: Otomasi test: unit/integrasi/e2e, coverage, CI
---
# Skill: test-automation

**Kapan dipakai:** membuat/menjalankan test (unit/integration/e2e), CI, verifikasi perubahan otomatis.

## Alat
- `swarm_shell` (pytest, unittest, jest/vitest, go test, cargo test, curl e2e, make test)
- `swarm_watch` (rerun test otomatis saat file berubah — TDD loop)
- `swarm_cron` (test malam hari / sebelum deploy)
- `swarm_git action=diff` (fokus test pada kode yang berubah)

## Prosedur menulis test
1. **Pilih level termurah dulu:** unit → integration → e2e. E2E hanya untuk jalur kritis.
2. **Test perilaku, bukan implementasi:** nama test = kalimat kebutuhan ("refund_kena_biaya_admin_safullday").
3. **AAA:** Arrange (data) / Act (panggil) / Assert (bandingkan). Satu perilaku = satu test.
4. **Fixture & cleanup:** data uji dibuat-dihapus tiap run; jangan bergantung urutan run.
5. **Edge case wajib:** input kosong, angka 0/negatif, unicode, timeout, dan error path.

## Menjalankan
```
swarm_shell {"command": "cd <repo> && pytest -x -q --tb=short"}
```
- Merah → perbaiki sampai hijau → baru refactor.
- Coverage (opsional): `pytest --cov` target jalur inti, bukan angka total.

## Loop otomatis saat mengedit
```
swarm_watch add name=tdd path=<folder> patterns=["*.py"] on_change="pytest -q <folder> 2>&1 | tail -5"
```
lalu `swarm_watch action=events` untuk melihat hasil run terakhir.

## Laporan run
- jumlah total / lulus / gagal / skip + durasi
- untuk tiap gagal: nama test, error terakhir (baris tumpukan relevan), file yang dicurigai
- simpan `pytest -q --junitxml=test/result.xml` bila butuh riwayat

## Anti-pattern
- Snapshot test besar yang tidak menjelaskan apa pun
- Test yang bergantung jam/tanggal/jaringan nyata tanpa mock
- Membiarkan suite merah "sementara"


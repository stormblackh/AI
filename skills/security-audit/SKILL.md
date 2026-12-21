---
name: security-audit
description: Audit keamanan: secret, injeksi, permission, dependensi
---
# Skill: security-audit

**Kapan dipakai:** audit keamanan kode/dependensi/infra, deteksi secret bocor, hardening.

## Alat
- `swarm_shell` (scanner CLI, gitleaks/bandit/semgrep bila terpasang; kalau tidak: grep manual)
- `swarm_websearch` (CVE terbaru library versi terpasang)
- `swarm_read_file` / `swarm_git action=diff` (review perubahan)
- `swarm_db_query` (cek tabel user/permission bila relevan)

## Prosedur audit (urutan dampak)
1. **Secret leak:** cari pola kunci di repo & log:
   `swarm_shell command="grep -rEn 'nvapi-|sk-or-v1-|sk-[A-Za-z0-9]{20}|BEGIN (RSA|OPENSSH) PRIVATE KEY' --exclude-dir=.git ."`
   Termasuk: .env jangan pernah di-commit (cek .gitignore).
2. **Dependency:** `pip list` / `package.json` → untuk tiap paket versi, `swarm_websearch "<paket> <versi> CVE"`.
3. **Injection & auth:** review endpoint yang terima input (SQLi: query stringik; XSS: escape; IDOR: cek kepemilikan).
4. **Infra:** port terbuka (`ss -tlnp`), ssh password auth, docker container root user.
5. **Fuzz cepat:** `swarm_http POST` payload aneh (quotes, `../../`, null byte) ke endpoint; pastikan respons 4xx, bukan crash 500.

## Laporan (wajib format)
- tabel: ID | tingkat (KRITIS/TINGGI/SEDANG) | lokasi file:baris | deskripsi | perbaikan yang disarankan
- bukti (potongan output tool) untuk tiap temuan — JANGAN klaim tanpa bukti
- tulis ke `security/audit-<tanggal>.md` via `swarm_write_file`

## Aturan
- Jangan eksploitasi lebih dari bukti konsep (PoC cukup print/read 1 baris)
- Temuan secret: REVOKE/ganti kunci duluan, laporkan kemudian
- Tidak menutup temuan dengan "kemungkinan aman" tanpa verifikasi


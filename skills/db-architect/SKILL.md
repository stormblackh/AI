---
name: db-architect
description: Desain database: skema, indeks, migrasi, query performa
---
# Skill: db-architect

**Kapan dipakai:** desain skema, migrasi, optimasi query, backup/restore, inspeksi database.

## Alat
- `swarm_db_query` (engine: sqlite|postgres|mysql|mongodb; target: path/DSN/nama env var)
- `swarm_db_schema` (tabel + kolom)
- `swarm_shell` (pg_dump/mysqldump/sqlite3 CLI, pip install driver bila perlu)

## Prosedur desain skema
1. Kumpulkan kebutuhan entitas & relasi → daftar tabel, kolom, tipe, index, constraint.
2. Tulis DDL: `CREATE TABLE` + `CREATE INDEX` (via swarm_db_query — DDL diizinkan).
3. Tulis migrasi sebagai file SQL berurutan (`migrations/0001_xxx.sql`) supaya bisa diulang.
4. Uji: insert data contoh + query JOIN utama; cek `EXPLAIN QUERY PLAN` (sqlite) /
   `EXPLAIN ANALYZE` (postgres/mysql) untuk full-scan tak perlu.

## Optimasi query (urutan)
1. `EXPLAIN` — cari Seq Scan / besar row estimate
2. Tambah index pada kolom filter/JOIN/ORDER BY yang ramai
3. Tulis ulang query (hindari SELECT *, subquery berkali-kali, fungsi pada kolom terindeks)
4. Ukur ulang; catat sebelum/sesudah di notes/

## Backup
- sqlite: `swarm_shell` → `sqlite3 db ".backup backup.db"` (aman saat dibuka)
- postgres: `pg_dump "$DSN" -Fc -f db.dump`
- mysql: `mysqldump --single-transaction ...`
- Jadwalkan backup harian: `swarm_cron add name=backup-harian schedule="0 3 * * *" type=shell command="..." system=true`

## Aturan
- JANGAN DROP/ALTER tanpa backup + uji restore dulu di salinan
- Migrasi selalu: backup → jalankan di salinan → verifikasi → produksi
- Parameter query selalu pakai `params` (anti SQL injection)


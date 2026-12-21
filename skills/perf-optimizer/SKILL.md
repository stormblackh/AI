---
name: perf-optimizer
description: Optimasi performa: profiling, hot path, caching, lazy load
---
# Skill: perf-optimizer

**Kapan dipakai:** aplikasi lambat, CPU/RAM tinggi, query lama, build besar, startup lama.

## Alat
- `swarm_shell` (time, htop/btop, py-spy, strace -c, hyperfine, ab/wrk/k6 bila ada)
- `swarm_db_query` + `EXPLAIN` (lihat skill db-architect)
- `swarm_status` (pastikan bukan router/API yang jadi bottleneck)
- `swarm_git action=diff` (korelasi regresi vs perubahan kode)

## Prosedur (ukur dulu, tebak belakangan)
1. **Reproduksi & baseline:** ukur waktu respons/eksekusi 3x, catat median. Simpan script benchmark ke `bench/`.
2. **Profil:** 
   - Python: `python -X importtime -c ...`, `py-spy top -- pid`
   - Node: `node --cpu-prof ...`, `clinic doctor`
   - Query: `EXPLAIN ANALYZE`
   - Bash pipeline: `strace -c -f bash x.sh 2>&1 | tail -20`
3. **Hypothesis top-1 (bukan top-many):** ubah SATU hal yang paling besar dampaknya.
4. **Re-ukur** dengan benchmark yang sama. Hanya simpan bila median membaik >10%.
5. **Ulangi** untuk bottleneck berikutnya; catat tiap iterasi (sebelum/sesudah) di `notes/perf.md`.

## Optimasi yang sering menang (urutan)
- query N+1 → JOIN/batch; index kolom filter
- cache hasil fungsi/HTTP mahal (memoize + TTL)
- I/O beruntun → paralel (asyncio gather / xargs -P)
- payload besar → paginasi/limit kolom (SELECT *)
- import berat saat startup → lazy import

## Anti-pattern
- Optimasi tanpa angka ("kayanya lebih cepat")
- Micro-opt saat bottleneck di jaringan/database
- Menyimpan perubahan yang membuat kode jauh lebih rumit demi <5%


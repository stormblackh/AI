"""
Titik masuk `python3 -m sci_discovery` — jalankan SMOKE seluruh modul.

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.1–18.15: mencetak baris "PASS|FAIL <nama> <detail>"
per uji dan ringkasan akhir "SMOKE: X/Y PASS".
"""

from __future__ import annotations

from . import SMOKE


def main() -> int:
    """Cetak laporan SMOKE; return kode keluar 0 bila semua lulus."""
    laporan = SMOKE()
    for nama, ok, det in laporan:
        print(("PASS" if ok else "FAIL"), nama, det)
    lulus = sum(1 for _n, ok, _d in laporan if ok)
    print(f"SMOKE: {lulus}/{len(laporan)} PASS")
    return 0 if lulus == len(laporan) else 1


if __name__ == "__main__":
    raise SystemExit(main())

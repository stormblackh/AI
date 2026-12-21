"""
Runner CLI uji asap ``creative_studio``.

Rencana Upgrade — Aspek 11 (Creative Studio: Image, Video & Audio Synthesis),
Teknik 11.1-11.15 — entry point ``python3 -m creative_studio``.

Memformat hasil ``creative_studio.SMOKE()`` menjadi baris
``PASS|FAIL <nama> <detail>`` dan ringkasan akhir ``SMOKE: X/Y PASS``.
Fitur CLI:
- ``--filter SUBSTR`` : jalankan hanya cek yang namanya memuat substring.
- ``--json``          : keluarkan array JSON mentah (name/pass/detail).
- ``--list``          : daftar nama cek tanpa mengeksekusi.
- ``--quiet``         : hanya cetak ringkasan akhir.
- ``--version``       : cetak versi paket dan rujukan Aspek.
- ``--summary``       : ringkasan per grup teknik (baris "grup n_cek").
"""
from __future__ import annotations

import argparse
import json as _json
import sys
from typing import List, Optional

from . import SMOKE, __all__ as _PKG_ALL, __aspek__, __version__


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parsing argumen CLI runner.

    Args:
        argv: list argumen (default ``sys.argv[1:]``).

    Returns:
        Namespace hasil parsing argparse.
    """
    parser = argparse.ArgumentParser(
        prog="python3 -m creative_studio",
        description="Uji asap paket Creative Studio (Aspek 11, Teknik 11.1-11.15).")
    parser.add_argument("--filter", metavar="SUBSTR", default=None,
                        help="jalankan hanya cek yang namanya memuat SUBSTR")
    parser.add_argument("--json", action="store_true",
                        help="cetak hasil sebagai array JSON")
    parser.add_argument("--list", action="store_true",
                        help="daftar nama cek tanpa mengeksekusi")
    parser.add_argument("--quiet", action="store_true",
                        help="hanya cetak ringkasan akhir")
    parser.add_argument("--summary", action="store_true",
                        help="ringkasan jumlah cek per grup (comfyui/prompt/...)")
    parser.add_argument("--version", action="store_true",
                        help="cetak versi paket lalu keluar")
    return parser.parse_args(argv)


def _matches(name: str, pattern: Optional[str]) -> bool:
    """True bila nama cek cocok pola substring (case-insensitive)."""
    return pattern is None or pattern.lower() in name.lower()


def _group_of(name: str) -> str:
    """Ambil grup cek dari nama (segmen pertama sebelum titik)."""
    return name.split(".", 1)[0] if "." in name else "lain"


def _summary(hasil: List[tuple]) -> str:
    """Bangun ringkasan jumlah cek per grup.

    Args:
        hasil: list tuple ``(nama, lulus, detail)``.

    Returns:
        String multi-baris "grup n_cek lulus".
    """
    grup: dict = {}
    for nama, ok, _detail in hasil:
        g = _group_of(nama)
        total, lulus = grup.get(g, (0, 0))
        grup[g] = (total + 1, lulus + (1 if ok else 0))
    lebar = max((len(g) for g in grup), default=4)
    return "\n".join(f"{g:<{lebar}}  {t} cek, {l} lulus" for g, (t, l) in sorted(grup.items()))


def main(argv: Optional[List[str]] = None) -> int:
    """Jalankan runner CLI; kembalikan exit code 0 bila semua lulus.

    Args:
        argv: argumen CLI opsional (default: ``sys.argv[1:]``).

    Returns:
        0 bila seluruh cek terpilih lulus, selain itu 1.
    """
    args = _parse_args(argv)
    if args.version:
        print(f"creative_studio {__version__} — {__aspek__}")
        return 0
    hasil = SMOKE()
    if args.filter:
        hasil = [item for item in hasil if _matches(item[0], args.filter)]
    if args.list:
        for nama, _ok, _detail in hasil:
            print(nama)
        return 0
    if args.json:
        print(_json.dumps(
            [{"name": n, "pass": ok, "detail": d} for n, ok, d in hasil],
            ensure_ascii=False, indent=2))
        return 0 if all(ok for _n, ok, _d in hasil) else 1
    if args.summary:
        print(_summary(hasil))
    if not args.quiet:
        for nama, ok, detail in hasil:
            print(f"{'PASS' if ok else 'FAIL'} {nama} {detail}")
    lulus = sum(1 for _n, ok, _d in hasil if ok)
    print(f"SMOKE: {lulus}/{len(hasil)} PASS")
    if lulus != len(hasil):
        print(f"gagal: {[n for n, ok, _d in hasil if not ok]}", file=sys.stderr)
        return 1
    return 0


def _describe_package() -> str:
    """Ringkasan singkat paket untuk mode bantu/diagnostik."""
    ekspor = [name for name in _PKG_ALL if not name.startswith("_")]
    return (f"creative_studio v{__version__} — {__aspek__}; "
            f"{len(ekspor)} simbol publik, {len(SMOKE())} cek SMOKE")


if __name__ == "__main__":
    raise SystemExit(main())

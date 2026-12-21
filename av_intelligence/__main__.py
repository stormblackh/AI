"""
Rencana Upgrade — Aspek 7 (Audio & Video Multimodal Intelligence), Teknik 7.1–7.15: Audio & Video Multimodal Intelligence

Titik masuk CLI paket: `python3 -m av_intelligence` menjalankan SMOKE()
seluruh submodul (murni Python, tanpa dependensi eksternal) dan mencetak
baris "PASS|FAIL <nama> <detail>" per uji, diakhiri "SMOKE: X/Y PASS".
"""

from __future__ import annotations

from av_intelligence import _cetak_smoke


def main() -> int:
    """Jalankan SMOKE seluruh paket; return kode exit (0 = semua lulus)."""
    lolos, total = _cetak_smoke()
    return 0 if lolos == total else 1


if __name__ == "__main__":
    raise SystemExit(main())

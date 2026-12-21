"""
Titik masuk ``python3 -m generative_ui`` — jalankan SMOKE paket.

Rencana Upgrade — Aspek 14 (Interactive Generative UI & Live Artifact Canvas).
Cetak ``PASS|FAIL <nama> <detail>`` per uji lalu ringkasan ``SMOKE: X/Y PASS``.
"""
from __future__ import annotations

import sys

from . import main

if __name__ == "__main__":
    sys.exit(main())

"""
Entry point `python3 -m game_design` — jalankan suite SMOKE paket.

Rencana Upgrade — Aspek 16 (Autonomous Game Design, Procedural Worlds & NPC
Simulation): mencetak "PASS|FAIL <nama> <detail>" per check dan ringkasan
"SMOKE: X/Y PASS". Exit code 0 bila semua lulus.
"""
from __future__ import annotations

from . import run_smoke

if __name__ == "__main__":
    raise SystemExit(min(1, run_smoke()))

"""`python3 -m cad_engineering` — jalankan SMOKE paket (pemanggil _cli)."""
from __future__ import annotations

from . import _cli

if __name__ == "__main__":
    raise SystemExit(_cli())

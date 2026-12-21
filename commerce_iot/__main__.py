"""
Entry CLI paket commerce_iot: `python -m commerce_iot`.

Menjalankan agregasi SMOKE seluruh modul dan mencetak
"PASS|FAIL <nama> <detail>" per uji + baris ringkasan "SMOKE: X/Y PASS".
"""
from __future__ import annotations

import sys

from . import main

if __name__ == "__main__":
    sys.exit(main())

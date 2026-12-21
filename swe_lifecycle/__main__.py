"""
Rencana Upgrade — Aspek 8 (Autonomous Software Engineering & DevOps Lifecycle)
Entry point SMOKE untuk `python3 -m swe_lifecycle`.
"""

from __future__ import annotations

import sys

from . import SMOKE


def main() -> int:
    """Jalankan SMOKE dan cetak PASS/FAIL per modul."""
    results = SMOKE()
    passed = 0
    for name, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        passed += 1 if ok else 0
        print(f"{status} {name} {detail}")
    print(f"SMOKE: {passed}/{len(results)} PASS")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

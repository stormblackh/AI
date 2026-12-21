"""
commerce_iot — Rencana Upgrade — Aspek 15 (Real-World Web Commerce, API
Integration & Physical IoT Bridge).

Paket jembatan AI -> dunia nyata (SaaS, dokumen kantor, transaksi berizin,
perangkat IoT/mikrokontroler, dan jaringan lokal):
- Teknik 15.1  openapi_connector: sintesis konektor dari OpenAPI/Swagger 3.
- Teknik 15.2  credential_vault: OAuth2 PKCE + vault terenkripsi + redaksi.
- Teknik 15.3  escrow: checkout escrow bertanda tangan manusia.
- Teknik 15.4  iot_bridge: kodek MQTT 3.1.1 + Home Assistant discovery.
- Teknik 15.5  iot_bridge: serial/USB framing (NMEA/COBS/CRC16) + sensor.
- Teknik 15.6  automations: mesin aturan webhook/cron/fs + penjadwal.
- Teknik 15.7  web_ops: profil sesi stealth (cookies/UA/pacing).
- Teknik 15.8  web_ops: ekstraktor tabel + pelacak harga sqlite.
- Teknik 15.9  office_docs: pipeline XLSX/DOCX/PPTX (lazy) + fallback.
- Teknik 15.10 audit: tanda terima aksi kriptografis berantai hash.
- Teknik 15.11 api_tools: introspeksi GraphQL + builder bertipe.
- Teknik 15.12 api_tools: penemuan perangkat (mDNS/SSDP/nmap) + inventori.
- Teknik 15.13 api_tools: parser faktur OCR -> ledger CSV/SQLite.
- Teknik 15.14 automations: router notifikasi multi-kanal + eskalasi.
- Teknik 15.15 web_ops: crawler santun robots/sitemap/frontier.

Seluruh modul: stdlib-only saat import, dependensi ekststrict lazy,
SMOKE() lulus tanpa pihak ketiga dan tanpa jaringan nyata.
"""
from __future__ import annotations

import sys
from typing import List, Tuple

from . import openapi_connector
from . import credential_vault
from . import escrow
from . import iot_bridge
from . import automations
from . import web_ops
from . import office_docs
from . import audit
from . import api_tools

__all__ = [
    "openapi_connector",
    "credential_vault",
    "escrow",
    "iot_bridge",
    "automations",
    "web_ops",
    "office_docs",
    "audit",
    "api_tools",
    "SMOKE",
    "main",
]

__version__ = "15.0.0"

# modul SMOKE yang diagregasi (urutan = urutan teknik)
_MODUL_SMOKE = (
    openapi_connector,
    credential_vault,
    escrow,
    iot_bridge,
    automations,
    web_ops,
    office_docs,
    audit,
    api_tools,
)


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Agregasi SMOKE seluruh modul commerce_iot.

    Return daftar (nama, ok, detail); nama berprefiks nama modul.
    """
    hasil: List[Tuple[str, bool, str]] = []
    for modul in _MODUL_SMOKE:
        nama_modul = modul.__name__.rsplit(".", 1)[-1]
        try:
            for nama, ok, detail in modul.SMOKE():
                hasil.append((f"{nama_modul}.{nama}", ok, detail))
        except Exception as exc:  # kegagalan agregasi tidak boleh mematikan lainnya
            hasil.append((f"{nama_modul}.SMOKE", False,
                          f"{type(exc).__name__}: {exc}"))
    return hasil


def main() -> int:
    """Entry __main__: cetak PASS|FAIL per uji + ringkasan SMOKE: X/Y PASS."""
    hasil = SMOKE()
    for nama, ok, detail in hasil:
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
    lulus = sum(1 for _, ok, _ in hasil if ok)
    print(f"SMOKE: {lulus}/{len(hasil)} PASS")
    return 0 if lulus == len(hasil) else 1


if __name__ == "__main__":  # python -m commerce_iot memakai __main__.py
    sys.exit(main())

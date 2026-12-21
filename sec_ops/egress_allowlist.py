"""
Rencana Upgrade — Aspek 10 (Security & Governance Ops),
Teknik 10.9: Network Egress Allowlisting

Mesin kebijakan egress jaringan zero-trust:
- allowlist/denylist berbasis glob (fnmatch),
- blokir IP-literal (hostname berupa alamat IP),
- cek punycode/IDN (label xn--),
- kebijakan port (port di luar daftar = tolak),
- EgressGuard: monkeypatch socket.create_connection in-process,
- audit log JSONL untuk setiap egress yang ditolak.
"""

from __future__ import annotations

import fnmatch
import ipaddress
import json
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set, Tuple
from urllib.parse import urlsplit

__all__ = ["EgressDecision", "EgressPolicy", "EgressGuard"]


@dataclass
class EgressDecision:
    """Keputusan egress untuk satu URL."""
    allowed: bool
    reason: str
    host: str = ""
    port: Optional[int] = None
    scheme: str = ""

    def __str__(self) -> str:  # pragma: no cover - utilitas tampilan
        state = "ALLOW" if self.allowed else "DENY"
        return f"[{state}] {self.scheme}://{self.host}:{self.port} — {self.reason}"


class EgressPolicy:
    """Kumpulan aturan egress; deny selalu menang atas allow."""

    def __init__(self,
                 allowlist: Optional[List[str]] = None,
                 denylist: Optional[List[str]] = None,
                 allowed_ports: Optional[Set[int]] = None,
                 block_ip_literal: bool = True,
                 block_punycode: bool = True,
                 allowed_schemes: Optional[Set[str]] = None) -> None:
        self.allowlist = list(allowlist or [])
        self.denylist = list(denylist or [])
        self.allowed_ports = set(allowed_ports or {80, 443})
        self.block_ip_literal = block_ip_literal
        self.block_punycode = block_punycode
        self.allowed_schemes = set(allowed_schemes or {"http", "https"})

    # ---------------- core ----------------
    def enforce(self, url: str) -> EgressDecision:
        """Evaluasi satu URL terhadap seluruh kebijakan; deny-first."""
        parts = urlsplit(url.strip())
        host = (parts.hostname or "").lower()
        port = parts.port
        scheme = parts.scheme.lower()

        if scheme not in self.allowed_schemes:
            return EgressDecision(False, f"skema {scheme!r} tidak diizinkan", host, port, scheme)
        if not host:
            return EgressDecision(False, "hostname kosong/invalid", host, port, scheme)
        if port is not None and port not in self.allowed_ports:
            return EgressDecision(False, f"port {port} tidak diizinkan", host, port, scheme)

        # cek denylist dulu (deny menang)
        for pattern in self.denylist:
            if fnmatch.fnmatch(host, pattern.lower()):
                return EgressDecision(False, f"host cocok denylist {pattern!r}", host, port, scheme)

        # blokir hostname yang merupakan IP literal
        if self.block_ip_literal:
            try:
                ipaddress.ip_address(host)
                return EgressDecision(False, "IP-literal diblokir (harus via domain)",
                                      host, port, scheme)
            except ValueError:
                pass

        # blokir punycode/IDN (vektor homograph attack)
        if self.block_punycode and any(label.startswith("xn--") for label in host.split(".")):
            return EgressDecision(False, "label punycode (xn--) diblokir", host, port, scheme)

        # cek allowlist
        for pattern in self.allowlist:
            if fnmatch.fnmatch(host, pattern.lower()):
                return EgressDecision(True, f"host cocok allowlist {pattern!r}", host, port, scheme)

        return EgressDecision(False, "host tidak ada di allowlist (default deny)",
                              host, port, scheme)

    def enforce_many(self, urls: List[str]) -> List[EgressDecision]:
        """Evaluasi banyak URL sekaligus."""
        return [self.enforce(u) for u in urls]


class EgressGuard:
    """
    Guard in-process: membungkus socket.create_connection sehingga semua
    koneksi keluar (termasuk dari library pihak-ketiga) dicek kebijakan.

    Usage:
        guard = EgressGuard(policy).install()
        try:
            ...
        finally:
            guard.restore()
    """

    def __init__(self, policy: EgressPolicy,
                 audit_log: Optional[Path] = None) -> None:
        self.policy = policy
        self.audit_log = Path(audit_log) if audit_log else None
        self.denied: List[dict] = []  # salinan in-memory audit
        self._orig_create_connection = None

    # ---------------- audit ----------------
    def _audit(self, decision: EgressDecision, target: Tuple) -> None:
        entry = {
            "ts": time.time(),
            "event": "egress_denied",
            "host": decision.host,
            "port": decision.port,
            "scheme": decision.scheme,
            "reason": decision.reason,
            "target": list(target)[:1],  # hanya host:port pertama
        }
        self.denied.append(entry)
        if self.audit_log is not None:
            with self.audit_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # ---------------- install/restore ----------------
    def install(self):
        """Pasang wrapper pada socket.create_connection."""
        self._orig_create_connection = socket.create_connection
        guard = self

        def guarded_create_connection(address, *args, **kwargs):
            host = address[0] if isinstance(address, tuple) else str(address)
            port = address[1] if isinstance(address, tuple) else None
            # guard memakai skema http/https sesuai kebijakan (tcp implisit)
            scheme = "https" if port == 443 else "http"
            url = f"{scheme}://{host}" + (f":{port}" if port else "")
            decision = guard.policy.enforce(url)
            if not decision.allowed:
                guard._audit(decision, (address,))
                raise ConnectionRefusedError(
                    f"[EgressGuard] egress ditolak: {decision.reason}")
            return guard._orig_create_connection(address, *args, **kwargs)

        socket.create_connection = guarded_create_connection  # type: ignore[assignment]
        return self

    def restore(self) -> None:
        """Kembalikan socket.create_connection asli."""
        if self._orig_create_connection is not None:
            socket.create_connection = self._orig_create_connection  # type: ignore[assignment]
            self._orig_create_connection = None

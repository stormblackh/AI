"""
Rencana Upgrade — Aspek 15 (Real-World Web Commerce, API Integration & Physical IoT Bridge),
Teknik 15.10: Cryptographic Action Receipt & Compliance Log.

Tanda terima aksi kriptografis untuk kepatuhan (compliance):
- Aksi (dict) -> serialisasi kanonik (kunci terurut, pemisah kompak) -> SHA-256.
- Rantai hash: setiap tanda terima mereferensikan hash tanda terima sebelumnya.
- Tanda tangan: HMAC-SHA256 (hmac stdlib) default, ed25519 via cryptography (lazy).
- verify_chain() memvalidasi ulang seluruh rantai + tanda tangan.
- Export JSONL untuk auditor eksternal.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["ReceiptChain", "canonical_json", "SMOKE"]


def canonical_json(obj: Any) -> str:
    """Serialisasi kanonik: kunci terurut, tanpa spasi, UTF-8 eksplisit."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(teks: str) -> str:
    """Hash SHA-256 heksadesimal dari string (via UTF-8)."""
    return hashlib.sha256(teks.encode("utf-8")).hexdigest()


def ed25519_tersedia() -> bool:
    """Deteksi ketersediaan cryptography untuk ed25519 (lazy)."""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (  # noqa: F401
            Ed25519PrivateKey)
        return True
    except ImportError:
        return False


def buat_kunci_ed25519() -> Dict[str, str]:
    """Bangkitkan pasangan kunci ed25519 (PEM) — butuh cryptography."""
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        priv = Ed25519PrivateKey.generate()
        pem_priv = priv.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption()).decode()
        pem_pub = priv.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo).decode()
        return {"private_pem": pem_priv, "public_pem": pem_pub}
    except ImportError as exc:
        return {"error": f"cryptography tidak tersedia: {exc}",
                "hint": "pip install cryptography (fallback: HMAC-SHA256)"}


class ReceiptChain:
    """Rantai tanda terima aksi dengan hash-chain + tanda tangan."""

    def __init__(self, secret_hmac: bytes = b"",
                 public_pem: str = "", private_pem: str = "") -> None:
        self.secret = secret_hmac or b"kilo-swarm-default-secret"
        self.public_pem = public_pem
        self.private_pem = private_pem
        self.gunakan_ed25519 = bool(public_pem and private_pem) and ed25519_tersedia()
        self.receipts: List[Dict[str, Any]] = []
        self.prev_hash = "0" * 64  # genesis

    # ------------------------------ penandatanganan --------------------------
    def _tanda_tangan(self, pesan: str) -> Tuple[str, str]:
        """Tanda tangani pesan -> (sig_b64, algoritma)."""
        if self.gunakan_ed25519:
            from cryptography.hazmat.primitives import serialization
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            priv = serialization.load_pem_private_key(
                self.private_pem.encode(), password=None)
            sig = priv.sign(pesan.encode("utf-8"))
            return base64.b64encode(sig).decode(), "ed25519"
        digest = hmac.new(self.secret, pesan.encode("utf-8"), hashlib.sha256).digest()
        return base64.b64encode(digest).decode(), "hmac-sha256"

    def _verifikasi_ttd(self, pesan: str, sig_b64: str, algo: str) -> bool:
        """Verifikasi tanda tangan sesuai algoritma."""
        try:
            if algo == "ed25519":
                from cryptography.hazmat.primitives import serialization
                from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
                pub = serialization.load_pem_public_key(self.public_pem.encode())
                pub.verify(base64.b64decode(sig_b64), pesan.encode("utf-8"))
                return True
            if algo == "hmac-sha256":
                harapan = hmac.new(self.secret, pesan.encode("utf-8"),
                                   hashlib.sha256).digest()
                return hmac.compare_digest(harapan, base64.b64decode(sig_b64))
        except Exception:
            return False
        return False

    # ------------------------------ rantai ----------------------------------
    def issue(self, aksi: Dict[str, Any], aktor: str = "agent") -> Dict[str, Any]:
        """Terbitkan tanda terima baru untuk sebuah aksi."""
        badan = {"seq": len(self.receipts) + 1, "ts": round(time.time(), 3),
                 "aktor": aktor, "aksi": aksi, "prev": self.prev_hash}
        badan["hash"] = sha256_hex(canonical_json(badan))
        sig, algo = self._tanda_tangan(badan["hash"])
        tanda_terima = dict(badan)
        tanda_terima["sig"], tanda_terima["algo"] = sig, algo
        self.receipts.append(tanda_terima)
        self.prev_hash = badan["hash"]
        return tanda_terima

    def verify_chain(self) -> Dict[str, Any]:
        """Verifikasi ulang seluruh rantai: link prev, hash, tanda tangan."""
        prev = "0" * 64
        for tt in self.receipts:
            badan = {k: tt[k] for k in ("seq", "ts", "aktor", "aksi", "prev")}
            if tt["prev"] != prev:
                return {"ok": False, "seq": tt["seq"], "masalah": "prev tidak cocok"}
            if tt["hash"] != sha256_hex(canonical_json(badan)):
                return {"ok": False, "seq": tt["seq"], "masalah": "hash salah"}
            if not self._verifikasi_ttd(tt["hash"], tt["sig"], tt["algo"]):
                return {"ok": False, "seq": tt["seq"], "masalah": "tanda tangan invalid"}
            prev = tt["hash"]
        return {"ok": True, "jumlah": len(self.receipts)}

    # ------------------------------ ekspor ----------------------------------
    def export_jsonl(self, path: str) -> Dict[str, Any]:
        """Export JSONL untuk auditor (hash rantai tetap diverifikasi auditor)."""
        try:
            with open(path, "w", encoding="utf-8") as f:
                for tt in self.receipts:
                    f.write(json.dumps(tt, ensure_ascii=False) + "\n")
            return {"ok": True, "path": path, "jumlah": len(self.receipts),
                    "genesis": self.receipts[0]["prev"] if self.receipts else ""}
        except OSError as exc:
            return {"error": f"gagal ekspor: {exc}", "hint": "periksa path"}

    @classmethod
    def muat_jsonl(cls, path: str, secret_hmac: bytes = b"",
                   public_pem: str = "", private_pem: str = "") -> "ReceiptChain":
        """Muat rantai dari berkas JSONL auditor untuk diverifikasi ulang."""
        rantai = cls(secret_hmac=secret_hmac, public_pem=public_pem,
                     private_pem=private_pem)
        with open(path, encoding="utf-8") as f:
            for baris in f:
                if baris.strip():
                    tt = json.loads(baris)
                    rantai.receipts.append(tt)
        if rantai.receipts:
            rantai.prev_hash = rantai.receipts[-1]["hash"]
        return rantai


# ---------------------------------------------------------------------------
# SMOKE — lulus tanpa dependensi pihak ketiga (HMAC fallback)
# ---------------------------------------------------------------------------

def _t_rantai() -> str:
    rc = ReceiptChain(secret_hmac=b"kunci-uji")
    rc.issue({"tool": "web_search", "query": "harga kopi"}, aktor="agent-1")
    rc.issue({"tool": "cart_add", "sku": "KOPI-1", "qty": 2}, aktor="agent-1")
    rc.issue({"tool": "pay", "amount_cents": 179000, "approved_by": "human"},
             aktor="agent-1")
    v = rc.verify_chain()
    assert v["ok"] and v["jumlah"] == 3, v
    # setiap tanda terima merujuk hash sebelumnya
    assert rc.receipts[1]["prev"] == rc.receipts[0]["hash"]
    assert rc.receipts[0]["prev"] == "0" * 64
    assert rc.receipts[-1]["algo"] == "hmac-sha256"
    return "3 tanda terima terhubung (genesis -> prev), HMAC valid"


def _t_tamper(tmp: str) -> str:
    rc = ReceiptChain(secret_hmac=b"kunci-uji")
    rc.issue({"aksi": "a"})
    rc.issue({"aksi": "b"})
    # manipulasi isi aksi pada tanda terima ke-2
    rc.receipts[1]["aksi"] = {"aksi": "b-diubah"}
    v = rc.verify_chain()
    assert not v["ok"] and v["seq"] == 2, v
    # manipulasi tanda tangan
    rc2 = ReceiptChain(secret_hmac=b"kunci-uji")
    rc2.issue({"aksi": "x"})
    rc2.receipts[0]["sig"] = base64.b64encode(b"palsu").decode()
    assert not rc2.verify_chain()["ok"]
    # kunci HMAC salah -> tanda tangan tidak cocok
    rc3 = ReceiptChain(secret_hmac=b"kunci-benar")
    rc3.issue({"aksi": "y"})
    rc4 = ReceiptChain(secret_hmac=b"kunci-salah")
    rc4.receipts = [dict(rc3.receipts[0])]
    assert not rc4.verify_chain()["ok"]
    return "deteksi tamper isi, ttd palsu, dan kunci salah"


def _t_ekspor(tmp: str) -> str:
    rc = ReceiptChain(secret_hmac=b"kunci-uji")
    for i in range(3):
        rc.issue({"tool": "step", "i": i})
    path = os.path.join(tmp, "audit-receipts.jsonl")
    ekspor = rc.export_jsonl(path)
    assert ekspor["ok"] and ekspor["jumlah"] == 3, ekspor
    with open(path, encoding="utf-8") as f:
        baris = [json.loads(l) for l in f if l.strip()]
    assert len(baris) == 3 and set(baris[0]) >= {"seq", "hash", "prev", "sig", "aksi"}
    # auditor memuat ulang + verifikasi mandiri
    muat = ReceiptChain.muat_jsonl(path, secret_hmac=b"kunci-uji")
    assert muat.verify_chain()["ok"]
    return "ekspor JSONL + muat ulang auditor, rantai tetap valid"


def _t_ed25519() -> str:
    kunci = buat_kunci_ed25519()
    if "error" in kunci:
        assert "cryptography" in kunci["hint"], kunci
        return "cryptography absen -> jalur HMAC fallback aktif"
    rc = ReceiptChain(public_pem=kunci["public_pem"],
                      private_pem=kunci["private_pem"])
    rc.issue({"aksi": "tes-ed25519"})
    assert rc.receipts[-1]["algo"] == "ed25519"
    assert rc.verify_chain()["ok"]
    return "tanda tangan ed25519 aktif dan terverifikasi"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (tanpa jaringan)."""
    import tempfile
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama, fn) -> None:
        try:
            with tempfile.TemporaryDirectory() as td:
                hasil.append((nama, True, fn(td)))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("rantai", lambda td: _t_rantai())
    _cek("tamper", _t_tamper)
    _cek("ekspor", _t_ekspor)
    _cek("ed25519", lambda td: _t_ed25519())
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")

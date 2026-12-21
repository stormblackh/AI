"""
Rencana Upgrade — Aspek 15 (Real-World Web Commerce, API Integration & Physical IoT Bridge),
Teknik 15.3: Human-Signed Transaction & Checkout Escrow.

Mesin status transaksi berizin manusia:
SEEDED -> CART_FILLED -> REVIEW -> AWAIT_SIGNATURE -> EXECUTED / ABORTED
- Perekam langkah (step recorder) + audit log JSONL berantai hash.
- Mutasi keranjang dicatat dan dapat di-diff (tambah/hapus/ubah qty & harga).
- approve(token) eksplisit dengan token tanda tangan acak; abort kapan pun.
- Penghentian paksa: aksi 'pay' DILARANG sebelum tanda tangan valid (state EXECUTED).
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class EscrowState(Enum):
    """State mesin escrow checkout."""
    SEEDED = "SEEDED"
    CART_FILLED = "CART_FILLED"
    REVIEW = "REVIEW"
    AWAIT_SIGNATURE = "AWAIT_SIGNATURE"
    EXECUTED = "EXECUTED"
    ABORTED = "ABORTED"


# transisi legal (state sekarang -> himpunan state berikutnya)
_TRANSISI: Dict[EscrowState, set] = {
    EscrowState.SEEDED: {EscrowState.CART_FILLED, EscrowState.ABORTED},
    EscrowState.CART_FILLED: {EscrowState.REVIEW, EscrowState.ABORTED},
    EscrowState.REVIEW: {EscrowState.AWAIT_SIGNATURE, EscrowState.ABORTED},
    EscrowState.AWAIT_SIGNATURE: {EscrowState.EXECUTED, EscrowState.ABORTED},
    EscrowState.EXECUTED: set(),
    EscrowState.ABORTED: set(),
}


def _hash_langkah(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class ItemKeranjang:
    """Satu baris item keranjang."""
    sku: str
    nama: str
    qty: int = 1
    harga_satuan_cents: int = 0  # simpan uang sebagai integer sen agar bebas float

    def subtotal_cents(self) -> int:
        return self.qty * self.harga_satuan_cents


def diff_cart(sebelum: List[ItemKeranjang],
              sesudah: List[ItemKeranjang]) -> Dict[str, Any]:
    """Bandingkan dua snapshot keranjang -> tambah/hapus/ubah."""
    idx_a = {i.sku: i for i in sebelum}
    idx_b = {i.sku: i for i in sesudah}
    perubahan: Dict[str, Any] = {"added": [], "removed": [], "changed": []}
    for sku, item in idx_b.items():
        if sku not in idx_a:
            perubahan["added"].append({"sku": sku, "qty": item.qty})
        elif (idx_a[sku].qty, idx_a[sku].harga_satuan_cents) != (item.qty, item.harga_satuan_cents):
            perubahan["changed"].append(
                {"sku": sku, "qty": [idx_a[sku].qty, item.qty],
                 "harga": [idx_a[sku].harga_satuan_cents, item.harga_satuan_cents]})
    for sku, item in idx_a.items():
        if sku not in idx_b:
            perubahan["removed"].append({"sku": sku, "qty": item.qty})
    return perubahan


class CheckoutEscrow:
    """Escrow checkout dengan tanda tangan manusia wajib sebelum eksekusi bayar."""

    def __init__(self, transaksi_id: str, audit_path: Optional[str] = None) -> None:
        self.transaksi_id = transaksi_id
        self.state = EscrowState.SEEDED
        self.cart: List[ItemKeranjang] = []
        self._snapshot_keranjang: List[ItemKeranjang] = []
        self.steps: List[Dict[str, Any]] = []
        self.prev_hash = "0" * 64  # genesis rantai audit
        self.audit_path = audit_path
        self._token_ttd: Optional[str] = None
        self._cart_hash_saat_ttd = ""
        self.catat("SEEDED", "escrow dibuat")

    # ---------------------------- perekam langkah ----------------------------
    def catat(self, aksi: str, detail: str, aktor: str = "system",
              data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Rekam satu langkah + perpanjang rantai hash audit (JSONL bila path diisi)."""
        langkah = {
            "ts": round(time.time(), 3),
            "tx": self.transaksi_id,
            "aksi": aksi,
            "detail": detail,
            "aktor": aktor,
            "state": self.state.value,
            "prev": self.prev_hash,
            "data": data or {},
        }
        langkah["hash"] = _hash_langkah(json.dumps(langkah, sort_keys=True,
                                                   ensure_ascii=False))
        self.steps.append(langkah)
        self.prev_hash = langkah["hash"]
        if self.audit_path:
            with open(self.audit_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(langkah, ensure_ascii=False) + "\n")
        return langkah

    # ------------------------------ keranjang --------------------------------
    def _boleh_mutasi(self) -> None:
        if self.state not in (EscrowState.SEEDED, EscrowState.CART_FILLED):
            raise ValueError(f"mutasi keranjang dilarang pada state {self.state.value}")

    def add_item(self, sku: str, nama: str, qty: int = 1,
                 harga_satuan_cents: int = 0) -> Dict[str, Any]:
        """Tambah / naikkan qty item. Return diff mutasi."""
        self._boleh_mutasi()
        sebelum = [ItemKeranjang(**vars(i)) for i in self.cart]  # snapshot dalam
        for item in self.cart:
            if item.sku == sku:
                item.qty += qty
                item.harga_satuan_cents = harga_satuan_cents or item.harga_satuan_cents
                break
        else:
            self.cart.append(ItemKeranjang(sku, nama, qty, harga_satuan_cents))
        if self.state == EscrowState.SEEDED:
            self._transisi(EscrowState.CART_FILLED, f"item pertama: {sku}")
        d = diff_cart(sebelum, list(self.cart))
        self.catat("CART_MUTATE", f"add {sku}x{qty}", data=d)
        return d

    def remove_item(self, sku: str) -> Dict[str, Any]:
        """Hapus item; keranjang boleh kosong (tetap di CART_FILLED)."""
        self._boleh_mutasi()
        sebelum = [ItemKeranjang(**vars(i)) for i in self.cart]
        self.cart = [i for i in self.cart if i.sku != sku]
        if len(self.cart) == len(sebelum):
            raise ValueError(f"sku {sku} tidak ada di keranjang")
        d = diff_cart(sebelum, list(self.cart))
        self.catat("CART_MUTATE", f"remove {sku}", data=d)
        return d

    def set_qty(self, sku: str, qty: int) -> Dict[str, Any]:
        """Ubah qty item (qty<=0 menghapus)."""
        self._boleh_mutasi()
        if qty <= 0:
            return self.remove_item(sku)
        sebelum = [ItemKeranjang(**vars(i)) for i in self.cart]
        for item in self.cart:
            if item.sku == sku:
                item.qty = qty
                break
        else:
            raise ValueError(f"sku {sku} tidak ada di keranjang")
        d = diff_cart(sebelum, list(self.cart))
        self.catat("CART_MUTATE", f"set_qty {sku}={qty}", data=d)
        return d

    def total_cents(self) -> int:
        return sum(i.subtotal_cents() for i in self.cart)

    # ------------------------------ transisi ---------------------------------
    def _transisi(self, baru: EscrowState, detail: str) -> None:
        if baru not in _TRANSISI[self.state]:
            raise ValueError(f"transisi {self.state.value}->{baru.value} ilegal")
        self.state = baru
        self.catat("TRANSISI", f"{detail} -> {baru.value}")

    def begin_review(self) -> Dict[str, Any]:
        """Kunci keranjang dan mulai telaah manusia."""
        self._snapshot_keranjang = [ItemKeranjang(**vars(i)) for i in self.cart]
        ringkas = {"item": len(self.cart), "total_cents": self.total_cents()}
        self._transisi(EscrowState.REVIEW, "review dimulai")
        return ringkas

    def request_signature(self) -> Dict[str, Any]:
        """Minta tanda tangan: hasilkan token sekali-pakai + hash keranjang."""
        self._transisi(EscrowState.AWAIT_SIGNATURE, "menunggu tanda tangan")
        self._token_ttd = secrets.token_urlsafe(24)
        self._cart_hash_saat_ttd = _hash_langkah(
            json.dumps([vars(i) for i in self._snapshot_keranjang], sort_keys=True))
        self.catat("SIGN_REQUEST", "token ttd dibuat (nilai tidak dicatat)",
                   data={"cart_hash": self._cart_hash_saat_ttd})
        # token dikembalikan ke pemanggil (manusia/agen) — tidak masuk log
        return {"ttx": self.transaksi_id, "token": self._token_ttd,
                "cart_hash": self._cart_hash_saat_ttd,
                "total_cents": sum(i.subtotal_cents() for i in self._snapshot_keranjang)}

    def approve(self, token: str, aktor: str = "human") -> Dict[str, Any]:
        """Setujui dengan token; salah token TIDAK memindahkan state."""
        if self.state != EscrowState.AWAIT_SIGNATURE:
            return {"error": f"approve ditolak pada state {self.state.value}",
                    "hint": "lakukan request_signature() dulu"}
        if not secrets.compare_digest(str(token), self._token_ttd or ""):
            self.catat("SIGN_FAIL", "token ttd salah", aktor=aktor)
            return {"error": "token tanda tangan salah", "hint": "minta token ulang"}
        self._transisi(EscrowState.EXECUTED, f"disetujui oleh {aktor}")
        self.catat("SIGN_OK", "tanda tangan valid", aktor=aktor,
                   data={"cart_hash": self._cart_hash_saat_ttd})
        return {"ok": True, "state": self.state.value}

    def abort(self, alasan: str = "", aktor: str = "human") -> Dict[str, Any]:
        """Batalkan transaksi kapan pun sebelum eksekusi."""
        if self.state in (EscrowState.EXECUTED, EscrowState.ABORTED):
            return {"error": f"abort tidak mungkin pada state {self.state.value}"}
        self.state = EscrowState.ABORTED
        self.catat("ABORT", alasan or "dibatalkan", aktor=aktor)
        return {"ok": True, "state": "ABORTED"}

    # --------------------------- pagar aksi bayar ----------------------------
    def attempt_pay(self) -> Dict[str, Any]:
        """Titik aksi 'pay' — WAJIB gagal kecuali state EXECUTED (post-signature).

        Ini pagar penghentian paksa (enforced stop) sebelum aksi berbayar nyata:
        integrasi payment gateway hanya boleh dipanggil bila hasil {'ok': True}.
        """
        if self.state != EscrowState.EXECUTED:
            self.catat("PAY_BLOCKED",
                       f"pay DITOLAK pada state {self.state.value} — butuh ttd manusia")
            return {"error": "PAY_BLOCKED: aksi bayar membutuhkan tanda tangan manusia",
                    "hint": "alur: begin_review -> request_signature -> approve(token)",
                    "state": self.state.value}
        self.catat("PAY_EXEC", f"bayar dieksekusi {self.total_cents()} cents")
        return {"ok": True, "state": "EXECUTED",
                "total_cents": self.total_cents(),
                "cart_hash": self._cart_hash_saat_ttd}

    def verifikasi_rantai(self) -> bool:
        """Verifikasi rantai hash langkah (integritas audit)."""
        prev = "0" * 64
        for s in self.steps:
            salinan = {k: v for k, v in s.items() if k != "hash"}
            if s["prev"] != prev or s["hash"] != _hash_langkah(
                    json.dumps(salinan, sort_keys=True, ensure_ascii=False)):
                return False
            prev = s["hash"]
        return True


# ---------------------------------------------------------------------------
# SMOKE — lulus tanpa dependensi pihak ketiga, tanpa jaringan
# ---------------------------------------------------------------------------

def _t_alur_penuh(tmp: str) -> str:
    audit = os.path.join(tmp, "audit.jsonl")
    esc = CheckoutEscrow("TX-001", audit_path=audit)
    assert esc.attempt_pay()["error"].startswith("PAY_BLOCKED"), "pay harus terblokir awal"
    esc.add_item("SKU-1", "Kopi Gayo", 2, 55000)
    esc.add_item("SKU-2", "Gula Aren", 1, 15000)
    esc.set_qty("SKU-1", 3)
    ringkas = esc.begin_review()
    assert ringkas == {"item": 2, "total_cents": 3 * 55000 + 15000}, ringkas
    ttd = esc.request_signature()
    assert esc.attempt_pay()["error"].startswith("PAY_BLOCKED"), "belum ttd, tetap blokir"
    assert esc.approve("token-salah")["error"], "token salah ditolak"
    assert esc.state == EscrowState.AWAIT_SIGNATURE, "state tak berubah saat token salah"
    ok = esc.approve(ttd["token"], aktor="budi")
    assert ok.get("ok") and esc.state == EscrowState.EXECUTED
    bayar = esc.attempt_pay()
    assert bayar.get("ok") and bayar["total_cents"] == 3 * 55000 + 15000
    assert esc.verifikasi_rantai(), "rantai audit utuh"
    assert os.path.exists(audit)
    with open(audit, encoding="utf-8") as f:
        baris = [json.loads(l) for l in f if l.strip()]
    assert any(b["aksi"] == "PAY_BLOCKED" for b in baris)
    assert not any("token" in json.dumps(b.get("data", {})) and b["aksi"] == "SIGN_REQUEST"
                   for b in baris), "nilai token tidak boleh tercatat"
    return f"alur penuh ok, {len(baris)} langkah audit JSONL, rantai hash valid"


def _t_diff_dan_abort(tmp: str) -> str:
    esc = CheckoutEscrow("TX-002")
    esc.add_item("A", "A", 1, 100)
    d = esc.add_item("A", "A", 2, 100)  # qty 1 -> 3
    assert d["changed"] and d["changed"][0]["qty"] == [1, 3], d
    esc.begin_review()
    try:
        esc.add_item("B", "B", 1, 1)
        raise AssertionError("mutasi saat REVIEW harus ditolak")
    except ValueError:
        pass
    esc.request_signature()
    hasil = esc.abort("ubah pikiran")
    assert hasil["ok"] and esc.state == EscrowState.ABORTED
    assert esc.approve("apapun")["error"], "approve pasca abort ditolak"
    assert esc.attempt_pay()["error"], "pay pasca abort ditolak"
    return "diff mutasi akurat, abort final, tidak ada jalan ke pay"


def _t_transisi_ilegal(_td: str) -> str:
    esc = CheckoutEscrow("TX-003")
    try:
        esc.begin_review()  # SEEDED -> REVIEW ilegal
        raise AssertionError("transisi ilegal lolos")
    except ValueError as exc:
        assert "ilegal" in str(exc)
    esc2 = CheckoutEscrow("TX-004")
    esc2.abort("kosong")
    try:
        esc2.begin_review()
        raise AssertionError("abort -> review ilegal")
    except ValueError:
        pass
    return "transisi ilegal ditolak keras"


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

    _cek("alur_penuh", _t_alur_penuh)
    _cek("diff_abort", _t_diff_dan_abort)
    _cek("transisi_ilegal", _t_transisi_ilegal)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")

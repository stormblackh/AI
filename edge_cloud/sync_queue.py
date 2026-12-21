"""
Rencana Upgrade — Aspek 20 (Edge-Cloud Hybrid Optimization, Hardware
Acceleration & Self-Hosting), Teknik 20.11: Offline-First Progressive Sync Queue.

Antrean sinkronisasi tahan-offline (durable, sqlite):
- enqueue dengan kunci dedup (idempoten), jalur prioritas (lane 0 paling dulu).
- Coba ulang backoff eksponensial + jitter; dead-letter setelah N kegagalan.
- drain(callback) dipanggil saat koneksi pulih: kontrak callback
  (item) -> {'ok': True} atau apa pun selain itu dianggap gagal.
- Persisten lintas proses; statistik antrean untuk observabilitas.
Murni Python + sqlite3.
"""
from __future__ import annotations

import json
import random
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["SyncQueue", "SMOKE"]


class SyncQueue:
    """Antrean durable: dedup, lane prioritas, backoff, dead-letter."""

    def __init__(self, path: str, dead_letter_maks: int = 3,
                 backoff_dasar: float = 0.1) -> None:
        self.path = path
        self.dead_letter_maks = dead_letter_maks
        self.backoff_dasar = backoff_dasar
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row  # akses kolom by name
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS antrean ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, dedup_key TEXT UNIQUE, "
            "lane INTEGER DEFAULT 2, payload TEXT, percobaan INTEGER DEFAULT 0, "
            "cobalagi_pada REAL DEFAULT 0, dibuat REAL)")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS dead_letter ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, dedup_key TEXT, payload TEXT, "
            "percobaan INTEGER, alasan TEXT, mati_pada REAL)")
        self.db.commit()
        self._kunci = threading.Lock()

    # ------------------------------ enqueue ---------------------------------
    def enqueue(self, payload: Dict[str, Any], dedup_key: str = "",
                lane: int = 2) -> Dict[str, Any]:
        """Tambah item; dedup_key sama ditolak (idempoten)."""
        dedup_key = dedup_key or f"anon-{time.time_ns()}"
        with self._kunci:
            try:
                self.db.execute(
                    "INSERT INTO antrean (dedup_key, lane, payload, dibuat) "
                    "VALUES (?,?,?,?)",
                    (dedup_key, max(0, min(3, lane)),
                     json.dumps(payload, ensure_ascii=False), time.time()))
                self.db.commit()
                return {"ok": True, "dedup_key": dedup_key, "lane": lane}
            except sqlite3.IntegrityError:
                return {"ok": False, "error": "duplikat", "dedup_key": dedup_key,
                        "hint": "item dengan kunci ini sudah mengantre"}

    def _item_due(self) -> Optional[sqlite3.Row]:
        """Item berikut yang jatuh tempo: lane kecil dulu, lalu FIFO."""
        return self.db.execute(
            "SELECT * FROM antrean WHERE cobalagi_pada <= ? "
            "ORDER BY lane, id LIMIT 1", (time.time(),)).fetchone()

    # ------------------------------- drain ----------------------------------
    def drain(self, callback: Callable[[Dict[str, Any]], Any],
              maks: int = 100) -> Dict[str, Any]:
        """Kosongkan antrean dengan kontrak callback; hitung hasil."""
        sukses, gagal, mati = 0, 0, 0
        with self._kunci:
            for _ in range(maks):
                baris = self._item_due()
                if baris is None:
                    break
                payload = json.loads(baris["payload"])
                try:
                    hasil = callback(payload)
                except Exception as exc:
                    hasil = {"ok": False, "error": str(exc)}
                if isinstance(hasil, dict) and hasil.get("ok"):
                    self.db.execute("DELETE FROM antrean WHERE id=?",
                                    (baris["id"],))
                    sukses += 1
                else:
                    percobaan = baris["percobaan"] + 1
                    if percobaan >= self.dead_letter_maks:
                        alasan = str(hasil)[:200] if hasil is not None else "None"
                        self.db.execute(
                            "INSERT INTO dead_letter (dedup_key, payload, "
                            "percobaan, alasan, mati_pada) VALUES (?,?,?,?,?)",
                            (baris["dedup_key"], baris["payload"], percobaan,
                             alasan, time.time()))
                        self.db.execute("DELETE FROM antrean WHERE id=?",
                                        (baris["id"],))
                        mati += 1
                    else:
                        # backoff eksponensial + jitter acak
                        jeda = self.backoff_dasar * (2 ** percobaan) \
                            + random.uniform(0, self.backoff_dasar)
                        self.db.execute(
                            "UPDATE antrean SET percobaan=?, cobalagi_pada=? "
                            "WHERE id=?",
                            (percobaan, time.time() + jeda, baris["id"]))
                    gagal += 1
            self.db.commit()
        return {"sukses": sukses, "gagal": gagal, "dead_letter": mati,
                "sisa": self.statistik()["menunggu"]}

    def drain_semua(self, callback: Callable[[Dict[str, Any]], Any],
                    putaran_maks: int = 8) -> Dict[str, Any]:
        """Drain berulang sampai habis (menghormati jeda backoff)."""
        total: Dict[str, int] = {"sukses": 0, "gagal": 0, "dead_letter": 0}
        for _ in range(putaran_maks):
            # dorong semua yang jatuh tempo
            hasil = self.drain(callback)
            for k in total:
                total[k] += hasil[k]
            berikut = self.db.execute(
                "SELECT MIN(cobalagi_pada) FROM antrean").fetchone()[0]
            if berikut is None:
                break
            tunggu = berikut - time.time()
            if tunggu > 0:
                time.sleep(min(tunggu, 2.0))  # hormati backoff (dibatasi uji)
        total["sisa"] = self.statistik()["menunggu"]
        return total

    # ------------------------------ observability ---------------------------
    def statistik(self) -> Dict[str, Any]:
        """Statistik antrean + dead letter."""
        menunggu = self.db.execute("SELECT COUNT(*) FROM antrean").fetchone()[0]
        mati = self.db.execute("SELECT COUNT(*) FROM dead_letter").fetchone()[0]
        per_lane = {str(lane): n for lane, n in self.db.execute(
            "SELECT lane, COUNT(*) FROM antrean GROUP BY lane")}
        return {"menunggu": menunggu, "dead_letter": mati, "per_lane": per_lane}

    def isi_antrean(self) -> List[Dict[str, Any]]:
        """Snapshot isi antrean (urut lane, id)."""
        return [{"id": r["id"], "dedup_key": r["dedup_key"], "lane": r["lane"],
                 "payload": json.loads(r["payload"]), "percobaan": r["percobaan"]}
                for r in self.db.execute(
                    "SELECT * FROM antrean ORDER BY lane, id")]

    def isi_dead_letter(self) -> List[Dict[str, Any]]:
        return [{"dedup_key": r["dedup_key"], "percobaan": r["percobaan"],
                 "alasan": r["alasan"]} for r in self.db.execute(
                    "SELECT * FROM dead_letter ORDER BY id")]

    def reset_dead_letter(self, dedup_key: str) -> Dict[str, Any]:
        """Kembalikan item dead-letter ke antrean (tangan manusia)."""
        baris = self.db.execute(
            "SELECT payload, percobaan FROM dead_letter WHERE dedup_key=? "
            "ORDER BY id DESC LIMIT 1", (dedup_key,)).fetchone()
        if baris is None:
            return {"error": f"{dedup_key} tidak ada di dead letter"}
        with self._kunci:
            self.db.execute(
                "INSERT OR REPLACE INTO antrean (dedup_key, lane, payload, "
                "percobaan, dibuat) VALUES (?,?,?,?,?)",
                (dedup_key, 2, baris["payload"], 0, time.time()))
            self.db.execute("DELETE FROM dead_letter WHERE dedup_key=?",
                            (dedup_key,))
            self.db.commit()
        return {"ok": True, "dikembalikan": dedup_key}

    def close(self) -> None:
        self.db.close()


# ---------------------------------------------------------------------------
# SMOKE — sqlite temporer, callback diinjeksi (tanpa jaringan)
# ---------------------------------------------------------------------------

def _t_dedup_lane(tmp: str) -> str:
    q = SyncQueue(tmp_path(tmp), backoff_dasar=0.01)
    assert q.enqueue({"a": 1}, dedup_key="x")["ok"]
    tolak = q.enqueue({"a": 2}, dedup_key="x")
    assert not tolak["ok"] and tolak["error"] == "duplikat"
    q.enqueue({"urg": 1}, dedup_key="u", lane=0)   # prioritas tinggi
    q.enqueue({"biasa": 1}, dedup_key="b", lane=2)
    q.enqueue({"rendah": 1}, dedup_key="r", lane=3)
    q.enqueue({"neg": 1}, dedup_key="n", lane=-5)  # dijepit ke 0
    urutan = [i["dedup_key"] for i in q.isi_antrean()]
    assert urutan[:2] == ["u", "n"], urutan  # lane 0 dulu (n dijepit)
    assert urutan.index("b") < urutan.index("r")
    return "dedup menolak kunci ganda; lane diurutkan 0 -> 3"


def tmp_path(tmp: str) -> str:
    import os
    return os.path.join(tmp, "sync.db")


def _t_drain_sukses(tmp: str) -> str:
    q = SyncQueue(tmp_path(tmp), backoff_dasar=0.01)
    for i in range(3):
        q.enqueue({"n": i}, dedup_key=f"k{i}")
    diterima: List[int] = []
    hasil = q.drain(lambda p: (diterima.append(p["n"]), {"ok": True})[1])
    assert hasil["sukses"] == 3 and hasil["sisa"] == 0
    assert diterima == [0, 1, 2]
    assert q.statistik()["menunggu"] == 0
    return "3 item ter-drain berurutan, antrean kosong"


def _t_backoff_deadletter(tmp: str) -> str:
    q = SyncQueue(tmp_path(tmp), dead_letter_maks=3, backoff_dasar=0.01)
    q.enqueue({"bandel": True}, dedup_key="bandel")
    panggilan = {"n": 0}

    def selalu_gagal(p: Dict[str, Any]) -> Dict[str, Any]:
        panggilan["n"] += 1
        return {"ok": False, "error": "server 500"}

    # putaran 1: gagal percobaan ke-1 -> backoff
    h1 = q.drain(selalu_gagal)
    assert h1["gagal"] == 1 and h1["dead_letter"] == 0, h1
    item = q.isi_antrean()[0]
    assert item["percobaan"] == 1
    total = q.drain_semua(selalu_gagal)
    assert total["dead_letter"] == 1 and total["sukses"] == 0, total
    assert q.statistik()["menunggu"] == 0
    mati = q.isi_dead_letter()
    assert len(mati) == 1 and "500" in mati[0]["alasan"]
    assert panggilan["n"] == 3, "tepat 3 percobaan lalu mati"
    # kembalikan dari dead letter lalu sukses
    assert q.reset_dead_letter("bandel")["ok"]
    pulih = q.drain(lambda p: {"ok": True})
    assert pulih["sukses"] == 1 and q.statistik()["dead_letter"] == 0
    return "3 kegagalan -> dead letter (alasan tercatat), bisa dipulihkan manual"


def _t_persist(tmp: str) -> str:
    p = tmp_path(tmp) + "2"
    q = SyncQueue(p)
    q.enqueue({"tahan": "offline"}, dedup_key="off", lane=1)
    q.close()
    q2 = SyncQueue(p)  # proses 'baru' memuat ulang
    isi = q2.isi_antrean()
    assert len(isi) == 1 and isi[0]["payload"] == {"tahan": "offline"}
    hasil = q2.drain(lambda x: {"ok": True})
    assert hasil["sukses"] == 1
    q2.close()
    return "antrean bertahan lintas koneksi (offline-first durable)"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (sqlite temporer, callback injeksi)."""
    import tempfile
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama, fn) -> None:
        try:
            with tempfile.TemporaryDirectory() as td:
                hasil.append((nama, True, fn(td)))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("dedup_lane", _t_dedup_lane)
    _cek("drain_sukses", _t_drain_sukses)
    _cek("backoff_deadletter", _t_backoff_deadletter)
    _cek("persist", _t_persist)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")

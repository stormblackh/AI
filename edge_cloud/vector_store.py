"""
Rencana Upgrade — Aspek 20 (Edge-Cloud Hybrid Optimization, Hardware
Acceleration & Self-Hosting), Teknik 20.8: Local Vector & Relational Unified Engine.

VectorSQLite: mesin gabungan vektor + relasional dalam satu berkas sqlite3:
- Vektor disimpan sebagai BLOB float32 (struct.pack) + metadata JSON.
- Pencarian kosinus top-k murni Python; jalur cepat numpy bila tersedia (lazy).
- Filter hibrida: klausa SQL WHERE pada metadata (json_extract bila JSON1
  tersedia, fallback penyaringan Python).
- Indeks datar (flat) opsional per koleksi; persistensi satu berkas.
Murni Python + sqlite3 stdlib.
"""
from __future__ import annotations

import json
import math
import sqlite3
import struct
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = ["VectorSQLite", "cosine", "SMOKE"]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Kemiripan kosinus murni (aman untuk vektor nol)."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _vektor_ke_blob(v: Sequence[float]) -> bytes:
    """Kompres list float -> BLOB float32 little-endian."""
    return struct.pack(f"<{len(v)}f", *[float(x) for x in v])


def _blob_ke_vektor(b: bytes) -> List[float]:
    n = len(b) // 4
    return list(struct.unpack(f"<{n}f", b[:n * 4]))


class VectorSQLite:
    """Penyimpanan vektor + metadata relasional dalam satu berkas sqlite."""

    def __init__(self, path: str, dim: Optional[int] = None) -> None:
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS items ("
            "id TEXT PRIMARY KEY, koleksi TEXT DEFAULT 'default', "
            "vec BLOB NOT NULL, meta TEXT DEFAULT '{}', dim INTEGER, ts REAL)")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_koleksi "
                        "ON items(koleksi)")
        self.db.commit()
        self.dim = dim
        self._pakai_numpy = self._coba_numpy()

    @staticmethod
    def _coba_numpy() -> bool:
        """Deteksi numpy untuk jalur cepat (lazy import)."""
        try:
            import numpy  # type: ignore # noqa: F401
            return True
        except ImportError:
            return False

    # ------------------------------ tulis -----------------------------------
    def add(self, id_: str, vektor: Sequence[float],
            meta: Optional[Dict[str, Any]] = None,
            koleksi: str = "default") -> Dict[str, Any]:
        """Tambah / timpa item vektor + metadata."""
        if not vektor:
            return {"error": "vektor kosong", "hint": "beri >=1 dimensi"}
        if self.dim is not None and len(vektor) != self.dim:
            return {"error": f"dimensi {len(vektor)} != {self.dim}"}
        try:
            self.db.execute(
                "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?)",
                (id_, koleksi, _vektor_ke_blob(vektor),
                 json.dumps(meta or {}, ensure_ascii=False), len(vektor), time.time()))
            self.db.commit()
        except sqlite3.Error as exc:
            return {"error": f"gagal simpan: {exc}", "hint": "id unik?"}
        return {"ok": True, "id": id_, "dim": len(vektor)}

    def add_batch(self, items: Iterable[Tuple[str, Sequence[float],
                                                Optional[Dict[str, Any]]]],
                  koleksi: str = "default") -> int:
        """Tambah banyak item sekaligus; return jumlah sukses."""
        n = 0
        for id_, vec, meta in items:
            if self.add(id_, vec, meta, koleksi).get("ok"):
                n += 1
        return n

    def delete(self, id_: str) -> bool:
        cur = self.db.execute("DELETE FROM items WHERE id=?", (id_,))
        self.db.commit()
        return cur.rowcount > 0

    # ------------------------------ baca ------------------------------------
    def get(self, id_: str) -> Optional[Dict[str, Any]]:
        row = self.db.execute(
            "SELECT vec, meta, koleksi, ts FROM items WHERE id=?", (id_,)).fetchone()
        if row is None:
            return None
        return {"id": id_, "vektor": _blob_ke_vektor(row[0]),
                "meta": json.loads(row[1]), "koleksi": row[2], "ts": row[3]}

    def jumlah(self, koleksi: Optional[str] = None) -> int:
        if koleksi:
            return self.db.execute("SELECT COUNT(*) FROM items WHERE koleksi=?",
                                   (koleksi,)).fetchone()[0]
        return self.db.execute("SELECT COUNT(*) FROM items").fetchone()[0]

    # ---------------------------- pencarian ---------------------------------
    def _semua(self, koleksi: Optional[str], where: Optional[str],
               params: Tuple) -> List[Tuple[str, bytes, str]]:
        """Ambil kandidat (id, blob, meta_json) sesuai filter SQL hibrida."""
        sql = "SELECT id, vec, meta FROM items"
        klausa, isi = [], list(params)
        if koleksi:
            klausa.append("koleksi=?")
            isi.insert(0, koleksi)
        if where:
            klausa.append(where)
        if klausa:
            sql += " WHERE " + " AND ".join(klausa)
        try:
            return self.db.execute(sql, isi).fetchall()
        except sqlite3.OperationalError:
            # fallback: json1 tidak tersedia -> saring di Python
            semua = self.db.execute(
                "SELECT id, vec, meta FROM items" +
                (" WHERE koleksi=?" if koleksi else ""),
                (koleksi,) if koleksi else ()).fetchall()
            return [r for r in semua if self._python_filter(r[2], where, params)]

    @staticmethod
    def _python_filter(meta_json: str, where: Optional[str],
                       params: Tuple) -> bool:
        """Penyaring kasar bila SQL json1 gagal (mendukung pola umum)."""
        if not where:
            return True
        meta = json.loads(meta_json)
        # dukung pola sederhana: json_extract(meta,'$.k') = ? / > ? / < ?
        import re
        m = re.search(r"json_extract\(meta,\s*'\$\.(\w+)'\)\s*(=|>|<|>=|<=)\s*\?",
                      where)
        if not m:
            return True  # tak bisa menafsirkan: jangan memfilter salah
        kunci, op = m.group(1), m.group(2)
        nilai = params[0] if params else None
        ambil = meta.get(kunci)
        try:
            if op == "=":
                return ambil == nilai
            if op == ">":
                return ambil is not None and ambil > nilai
            if op == "<":
                return ambil is not None and ambil < nilai
            if op == ">=":
                return ambil is not None and ambil >= nilai
            if op == "<=":
                return ambil is not None and ambil <= nilai
        except TypeError:
            return False
        return True

    def search(self, kueri: Sequence[float], top_k: int = 5,
               koleksi: Optional[str] = None,
               where: Optional[str] = None,
               params: Tuple = ()) -> List[Dict[str, Any]]:
        """Cari top-k kosinus; filter hibrida SQL pada metadata."""
        kandidat = self._semua(koleksi, where, params)
        if not kandidat:
            return []
        if self._pakai_numpy:
            import numpy as np  # lazy
            matriks = np.array([_blob_ke_vektor(r[1]) for r in kandidat],
                               dtype=np.float32)
            q = np.array(kueri, dtype=np.float32)
            qn = q / (np.linalg.norm(q) or 1.0)
            mn = matriks / (np.linalg.norm(matriks, axis=1, keepdims=True)
                            .clip(min=1e-9))
            skor = (mn @ qn).tolist()
        else:
            skor = [cosine(kueri, _blob_ke_vektor(r[1])) for r in kandidat]
        urut = sorted(zip(kandidat, skor), key=lambda x: x[1], reverse=True)
        hasil = []
        for (id_, blob, meta_json), s in urut[:top_k]:
            hasil.append({"id": id_, "skor": round(s, 4),
                          "meta": json.loads(meta_json)})
        return hasil

    def close(self) -> None:
        self.db.close()


# ---------------------------------------------------------------------------
# SMOKE — sqlite temporer, geometri vektor diketahui jawabannya
# ---------------------------------------------------------------------------

def _t_dasar(tmp: str) -> str:
    vs = VectorSQLite(_path(tmp))
    assert vs.add("a", [1.0, 0.0, 0.0], {"kelas": "buah"})["ok"]
    assert vs.add("b", [0.0, 1.0, 0.0], {"kelas": "sayur"})["ok"]
    assert vs.add("c", [0.9, 0.1, 0.0], {"kelas": "buah"})["ok"]
    assert vs.add("a", [1.0, 1.0, 0.0])["ok"], "timpa id sama"
    assert vs.jumlah() == 3
    ambil = vs.get("a")
    assert ambil["vektor"] == [1.0, 1.0, 0.0]
    assert ambil["meta"] == {}  # metadata tertimpa
    assert vs.delete("b") and not vs.delete("b")
    return "add/timpa/get/delete + jumlah konsisten"


def _path(tmp: str) -> str:
    """Path db dalam direktori temporer (dipisah agar SMOKE ringkas)."""
    import os
    return os.path.join(tmp, "vec.db")


def _t_cosine(tmp: str) -> str:
    assert abs(cosine([1, 0], [1, 0]) - 1.0) < 1e-9
    assert abs(cosine([1, 0], [0, 1])) < 1e-9
    assert abs(cosine([1, 0], [-1, 0]) + 1.0) < 1e-9
    assert cosine([0, 0], [1, 2]) == 0.0, "vektor nol aman"
    # blob roundtrip float32
    v = [0.25, -0.5, 0.75]
    assert all(abs(a - b) < 1e-6 for a, b in
               zip(_blob_ke_vektor(_vektor_ke_blob(v)), v))
    return "kosinus identik/ortogonal/negatif/nol + blob float32 roundtrip"


def _t_search(tmp: str) -> str:
    vs = VectorSQLite(_path(tmp))
    vs.add_batch([("m1", [1.0, 0.0], {"sumber": "web"}),
                  ("m2", [0.0, 1.0], {"sumber": "lokal"}),
                  ("m3", [0.95, 0.05], {"sumber": "web"})])
    hasil = vs.search([1.0, 0.1], top_k=2)
    assert hasil[0]["id"] in ("m1", "m3"), hasil
    assert {h["id"] for h in hasil} <= {"m1", "m3", "m2"}
    assert hasil[0]["skor"] >= hasil[1]["skor"], "terurut menurun"
    # filter hibrida: hanya sumber=web
    hanya_web = vs.search([1.0, 0.0], top_k=10,
                          where="json_extract(meta, '$.sumber') = 'web'")
    assert {h["id"] for h in hanya_web} == {"m1", "m3"}, hanya_web
    # filter numerik
    vs.add("m4", [0.5, 0.5], {"rating": 9})
    vs.add("m5", [0.5, 0.5], {"rating": 3})
    tinggi = vs.search([0.5, 0.5], top_k=10,
                       where="json_extract(meta, '$.rating') > ?",
                       params=(5,))
    assert {h["id"] for h in tinggi} == {"m4"}, tinggi
    return "top-k terurut, filter SQL hibrida (teks + numerik) bekerja"


def _t_persist(tmp: str) -> str:
    p = _path(tmp) + "2"
    vs = VectorSQLite(p, dim=4)
    vs.add("x", [1, 0, 0, 0], {"note": "uji"})
    vs.close()
    vs2 = VectorSQLite(p, dim=4)
    assert vs2.jumlah() == 1 and vs2.get("x")["meta"]["note"] == "uji"
    # dimensi dijaga
    assert vs2.add("y", [1, 2, 3])["error"], "dimensi salah harus ditolak"
    vs2.close()
    return "persist satu berkas lintas koneksi, validasi dim"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (sqlite temporer)."""
    import tempfile
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama, fn) -> None:
        try:
            with tempfile.TemporaryDirectory() as td:
                hasil.append((nama, True, fn(td)))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("dasar", _t_dasar)
    _cek("cosine", _t_cosine)
    _cek("search", _t_search)
    _cek("persist", _t_persist)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")

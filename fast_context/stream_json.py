"""
Rencana Upgrade — Aspek 5 (Fast Mode & Extended Context Memory),
Teknik 5.15: Streaming JSON Partial-Object Hydration.

Parser JSON inkremental per-karakter: string JSON yang masih mengalir
dari stream LLM di-hidrasi sebagian — kunci tingkat-atas dan butir array
akar langsung di-emisi begitu nilainya lengkap, sedangkan nilai yang
masih terpotong diberi penanda ``"__truncated__"``. UI dapat mulai
merender jauh sebelum generasi selesai.

Isi modul:
- ``IncrementalJSON``: buffer karakter + mesin status (kedalaman string,
  escape, posisi) — ``feed(chunk)`` mengembalikan event delta baru,
  ``snapshot()`` mengembalikan objek parsial, ``finish()`` menutup stream.

Toleran ekor terpotong: tidak pernah raise; bagian tak lengkap tetap
menjadi penanda ``__truncated__``. Murni-python (stdlib: json), tanpa
jaringan, deterministik.
"""
from __future__ import annotations

import json
from typing import Any, List, Optional, Tuple

__all__ = ["IncrementalJSON"]


def _skip_ws(s: str, i: int) -> int:
    """Lompati spasi/whitespace dari posisi ``i``."""
    while i < len(s) and s[i] in " \t\r\n":
        i += 1
    return i


def _try_string(s: str, i: int) -> Tuple[Optional[str], int]:
    """Coba parse string JSON mulai ``s[i] == '"'``.

    Returns:
        (nilai_string, posisi_setelah) atau (None, i) bila belum lengkap.
    """
    j = i + 1
    while j < len(s):
        if s[j] == "\\":
            j += 2  # lewati karakter escape (termasuk \")
            continue
        if s[j] == '"':
            try:
                return json.loads(s[i:j + 1]), j + 1
            except ValueError:  # pragma: no cover - escape tak valid
                return None, i
        j += 1
    return None, i  # tanda kutip penutup belum datang


class IncrementalJSON:
    """Hidrasi parsial objek JSON yang masih mengalir.

    Penggunaan::

        p = IncrementalJSON()
        for chunk in stream:
            for ev in p.feed(chunk):
                render(ev)          # key / item / truncated / root_complete
        objek = p.snapshot()        # nilai parsial + "__truncated__"

    Nilai skalar di ujung buffer (angka yang masih bertambah digit) dianggap
    belum lengkap sampai ada pemisah ``},]`` atau ``finish()``.
    """

    TRUNCATED = "__truncated__"
    _DEC = json.JSONDecoder()

    def __init__(self) -> None:
        self._buf = ""
        self._final = False
        self._root_type: Optional[str] = None   # "object" | "array" | None
        self._root_done = False
        self._values: List[Tuple[str, Any]] = []  # (kunci, nilai) urut
        self._items: List[Any] = []               # butir array akar
        self._done_keys = set()                   # kunci yang sudah di-emisi
        self._done_items = 0                      # jumlah butir ter-emisi
        self._trunc_keys = set()                  # kunci sedang terpotong
        self._trunc_item = False                  # butir akhir terpotong
        self.events: List[dict] = []              # seluruh event sejauh ini

    # ------------------------------------------------------------------
    # API publik
    # ------------------------------------------------------------------
    def feed(self, chunk: str) -> List[dict]:
        """Tambah potongan teks; kembalikan event delta yang baru muncul."""
        if not chunk:
            return []
        self._buf += chunk
        return self._parse()

    def finish(self) -> List[dict]:
        """Tandai stream selesai (angka ekor diterima apa adanya)."""
        self._final = True
        return self._parse()

    @property
    def is_complete(self) -> bool:
        """True bila akar sudah tertutup tanpa nilai terpotong."""
        return self._root_done and not self._trunc_keys and not self._trunc_item

    def snapshot(self) -> Any:
        """Objek parsial saat ini (penanda ``__truncated__`` untuk yg belum)."""
        if self._root_type == "array":
            out: List[Any] = list(self._items)
            if not self._root_done:
                out.append(self.TRUNCATED)  # butir berikutnya masih mengalir
            return out
        objek: dict = {}
        for kunci, nilai in self._values:
            objek[kunci] = nilai
        for kunci in self._trunc_keys:
            if kunci not in objek:
                objek[kunci] = self.TRUNCATED
        return objek

    # ------------------------------------------------------------------
    # Mesin parse (re-parse penuh idempoten; event hanya untuk yang baru)
    # ------------------------------------------------------------------
    def _emit(self, ev: dict, baru: List[dict]) -> None:
        """Catat event ke riwayat penuh + daftar event baru feed ini."""
        self.events.append(ev)
        baru.append(ev)

    def _parse(self) -> List[dict]:
        """Parse ulang seluruh buffer; kembalikan event delta baru."""
        baru: List[dict] = []
        s = self._buf
        i = _skip_ws(s, 0)
        if i >= len(s):
            return baru
        if s[i] not in "{[":
            self._parse_scalar_root(s, i, baru)
            return baru
        self._root_type = "object" if s[i] == "{" else "array"
        if self._root_type == "object":
            self._parse_object(s, i, baru)
        else:
            self._parse_array(s, i, baru)
        return baru

    def _parse_scalar_root(self, s: str, i: int, baru: List[dict]) -> None:
        """Akar skalar (jarang): hanya layak parse saat finish()."""
        if not self._final:
            return
        try:
            nilai, _ = self._DEC.raw_decode(s, i)
        except ValueError:
            return  # ekor rusak dibiarkan tanpa raise
        self._values = [("@value", nilai)]
        self._root_done = True
        if ("@value", nilai) not in [(k, v) for k, v in self._values]:
            self._emit({"type": "root_scalar", "value": nilai}, baru)

    def _value_at(self, s: str, j: int) -> Tuple[Optional[Tuple[Any, int]], bool]:
        """Coba decode nilai di posisi ``j``.

        Returns:
            ((nilai, posisi_lanjut), True) bila lengkap; ``(None, True)``
            bila terpotong (butuh karakter lagi); ``(None, False)`` bila
            buffer habis sebelum nilai dimulai.
        """
        if j >= len(s):
            return None, False
        try:
            nilai, end = self._DEC.raw_decode(s, j)
        except ValueError:
            return None, True  # nilai dimulai tapi belum lengkap
        if isinstance(nilai, (int, float)):  # angka rawan sambung digit
            if end == len(s) and not self._final:
                return None, True  # di ujung buffer: digit bisa masih datang
            if end < len(s) and s[end] not in ",}] \t\r\n":
                return None, True  # mis. "-3." → titik bukan pemisah
        return (nilai, end), True

    def _parse_object(self, s: str, i: int, baru: List[dict]) -> None:
        """Parse objek akar: emisi kunci tingkat-atas begitu lengkap."""
        j = _skip_ws(s, i + 1)
        if j < len(s) and s[j] == "}":
            self._root_done = True
            self._emit({"type": "root_complete", "n": len(self._values)}, baru)
            return
        while True:
            j = _skip_ws(s, j)
            if j >= len(s):
                return
            if s[j] == "}":
                self._root_done = True
                self._emit({"type": "root_complete", "n": len(self._values)}, baru)
                return
            if s[j] != '"':
                return  # kunci belum lengkap / toleran sampah
            kunci, k = _try_string(s, j)
            if kunci is None:
                return
            k = _skip_ws(s, k)
            if k >= len(s) or s[k] != ":":
                return
            k = _skip_ws(s, k + 1)
            hasil, mulai = self._value_at(s, k)
            if not mulai:
                return  # nilai belum dimulai
            if hasil is None:  # nilai terpotong → penanda + event truncated
                if kunci not in self._trunc_keys and kunci not in self._done_keys:
                    self._trunc_keys.add(kunci)
                    self._emit({"type": "truncated", "key": kunci}, baru)
                return
            nilai, lanjut = hasil
            self._trunc_keys.discard(kunci)
            if kunci not in self._done_keys:
                self._done_keys.add(kunci)
                self._values = [(k2, v) for k2, v in self._values if k2 != kunci]
                self._values.append((kunci, nilai))
                self._emit({"type": "key", "key": kunci, "value": nilai}, baru)
            j = _skip_ws(s, lanjut)
            if j >= len(s):
                return
            if s[j] == ",":
                j += 1
                continue
            if s[j] == "}":
                self._root_done = True
                self._emit({"type": "root_complete", "n": len(self._values)}, baru)
                return
            return  # karakter lain: tunggu stream lanjut (toleran)

    def _parse_array(self, s: str, i: int, baru: List[dict]) -> None:
        """Parse array akar: emisi butir satu-per-satu begitu lengkap."""
        j = _skip_ws(s, i + 1)
        if j < len(s) and s[j] == "]":
            self._root_done = True
            self._emit({"type": "root_complete", "n": len(self._items)}, baru)
            return
        indeks = 0
        while True:
            j = _skip_ws(s, j)
            if j >= len(s):
                return
            if s[j] == "]":
                self._root_done = True
                self._emit({"type": "root_complete", "n": len(self._items)}, baru)
                return
            hasil, mulai = self._value_at(s, j)
            if not mulai:
                return
            if hasil is None:
                if not self._trunc_item and indeks >= self._done_items:
                    self._trunc_item = True
                    self._emit({"type": "truncated", "index": indeks}, baru)
                return
            nilai, lanjut = hasil
            while len(self._items) <= indeks:
                self._items.append(None)
            self._items[indeks] = nilai
            if indeks >= self._done_items:
                self._done_items = indeks + 1
                self._trunc_item = False
                self._emit({"type": "item", "index": indeks, "value": nilai}, baru)
            indeks += 1
            j = _skip_ws(s, lanjut)
            if j >= len(s):
                return
            if s[j] == ",":
                j += 1
                continue
            if s[j] == "]":
                self._root_done = True
                self._emit({"type": "root_complete", "n": len(self._items)}, baru)
                return
            return


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []

    # --- objek streaming per potongan besar ---
    p = IncrementalJSON()
    ev1 = p.feed('{"name": "kilo", ')
    ok = any(e["type"] == "key" and e["key"] == "name" for e in ev1)
    hasil.append(("sjson.key_awal", ok, f"event={[e['type'] for e in ev1]}"))

    ev2 = p.feed('"version": ')
    ev3 = p.feed("1")  # angka di ujung buffer → dianggap belum lengkap
    ok = ev2 == [] and any(e["type"] == "truncated" and e["key"] == "version"
                           for e in ev3)
    hasil.append(("sjson.angka_terpotong", ok,
                  f"event={[e['type'] for e in ev3]}"))

    ev4 = p.feed('23, "tags": ["fast", ')
    ok = any(e["type"] == "key" and e["key"] == "version" and e["value"] == 123
             for e in ev4) and any(e["type"] == "truncated" and
                                   e["key"] == "tags" for e in ev4)
    hasil.append(("sjson.key_selesai", ok,
                  f"event={[e['type'] for e in ev4]}"))

    snap = p.snapshot()
    ok = snap["name"] == "kilo" and snap["version"] == 123 \
        and snap["tags"] == IncrementalJSON.TRUNCATED and not p.is_complete
    hasil.append(("sjson.snapshot_parsial", ok, f"snapshot={snap}"))

    ev5 = p.feed('"live"], "ok": true}')
    snap = p.snapshot()
    ok = (snap == {"name": "kilo", "version": 123,
                   "tags": ["fast", "live"], "ok": True}
          and p.is_complete
          and any(e["type"] == "root_complete" for e in ev5))
    hasil.append(("sjson.root_selesai", ok, f"snapshot={snap}"))

    # --- array akar: butir di-emisi satu per satu ---
    a = IncrementalJSON()
    ev = a.feed("[10, 20, ")
    snap = a.snapshot()
    ok = ([e["type"] for e in ev] == ["item", "item"]
          and snap == [10, 20, IncrementalJSON.TRUNCATED])
    hasil.append(("sjson.array_item", ok, f"snapshot={snap}"))
    a.feed("30, 40]")
    ok = a.snapshot() == [10, 20, 30, 40] and a.is_complete
    hasil.append(("sjson.array_selesai", ok, f"snapshot={a.snapshot()}"))

    # --- feed per karakter (kasus terburuk) ---
    c = IncrementalJSON()
    teks = '{"a": [1, 2], "b": "x y", "n": -3.5}'
    for ch in teks:
        c.feed(ch)
    c.finish()
    ok = c.snapshot() == {"a": [1, 2], "b": "x y", "n": -3.5} and c.is_complete
    hasil.append(("sjson.per_karakter", ok, f"snapshot={c.snapshot()}"))

    # --- ekor terpotong permanen tidak pernah raise ---
    t = IncrementalJSON()
    t.feed('{"nama": "swarm')  # string tak berpenutup
    selesai = t.finish()
    ok = t.snapshot()["nama"] == IncrementalJSON.TRUNCATED and not t.is_complete
    hasil.append(("sjson.ekor_terpotong", ok,
                  f"snapshot={t.snapshot()}, eventakhir="
                  f"{[e['type'] for e in selesai]}"))

    # --- toleransi sampah & objek kosong ---
    g = IncrementalJSON()
    g.feed("{}")
    ok = g.is_complete and g.snapshot() == {}
    g2 = IncrementalJSON()
    g2.feed('{"a": ')   # nilai belum datang
    g2.feed("@@@")      # sampah: tetap menunggu, tanpa raise
    ok = ok and not g2.is_complete and g2.snapshot()["a"] == \
        IncrementalJSON.TRUNCATED
    hasil.append(("sjson.toleran_sampah", ok, "objek kosong & sampah aman"))
    return hasil

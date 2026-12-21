"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.14: BOM & Component Sourcing Matcher.

BOM + pencocok komponen ke ukuran standar (murni):
- ekstrak komponen dari netlist PCB (pcb.Netlist) + daftar part mekanik
- agregasi kuantitas per (kategori, spesifikasi standar)
- pencocok ukuran standar: resistor deret E12, sekrup/baut ISO (M-thread,
  panjang dibulatkan ke ATAS), kode bantalan (608, 6201, ...)
- antarmuka cek stok (StockBook) + tabel laporan ketersediaan
- roll-up biaya (biaya satuan dari stok atau estimasi).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import gate_open, require_cad

E12 = [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2]
THREAD_ISO = [1.6, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]
PANJANG_ISO = [4, 6, 8, 10, 12, 16, 20, 25, 30, 40, 50, 60]
BEARINGS: Dict[str, Tuple[float, float, float]] = {
    "606": (6, 17, 6), "695": (5, 13, 4), "608": (8, 22, 7), "6001": (12, 28, 8),
    "6201": (12, 32, 10), "6202": (15, 35, 11), "6203": (17, 40, 12),
}
ESTIMATED_COST: Dict[str, float] = {
    "R": 0.02, "C": 0.05, "L": 0.12, "D": 0.09, "Q": 0.18, "U": 1.50,
    "SW": 0.40, "screw": 0.06, "bearing": 1.80, "unknown": 0.50,
}


# ---------------------------------------------------------------------------
# Pencocok ukuran standar
# ---------------------------------------------------------------------------
@require_cad
def nearest_e_series(nilai: float, seri: Sequence[float] = E12) -> Dict[str, object]:
    """Nilai resistor → terdekat deret E (cari lintas dekade, galat relatif)."""
    if nilai <= 0:
        raise ValueError("nilai harus > 0")
    eks = math.floor(math.log10(nilai))
    kandidat: List[float] = []
    for pangkat in (eks - 1, eks, eks + 1):
        for mant in seri:
            kandidat.append(mant * 10.0 ** pangkat)
    terbaik: Optional[Tuple[float, float]] = None  # (standar, galat relatif)
    for std in kandidat:
        galat = abs(std - nilai) / nilai
        if terbaik is None or galat < terbaik[1]:
            terbaik = (std, galat)
    assert terbaik is not None
    std, galat = terbaik
    return {"standard": std, "error_pct": round(galat * 100.0, 3)}


@require_cad
def match_screw(spec: str) -> Dict[str, object]:
    """'M3x10' → ulir ISO terdekat + panjang dibulatkan ke ATAS (lebih aman)."""
    m = re.fullmatch(r"\s*[Mm](\d+(?:\.\d+)?)\s*[xX×](\d+(?:\.\d+)?)\s*", spec)
    if not m:
        return {"ok": False, "note": f"spesifikasi {spec!r} tidak dikenali"}
    ulir = float(m.group(1))
    panjang = float(m.group(2))
    ulir_std = min(THREAD_ISO, key=lambda t: abs(t - ulir))
    # panjang: pilih standar terkecil yang >= panjang (kelebihan lebih aman)
    lebih = [p for p in PANJANG_ISO if p >= panjang - 1e-9]
    panjang_std = min(lebih) if lebih else max(PANJANG_ISO)
    return {"ok": True, "thread": ulir, "thread_std": ulir_std,
            "thread_ok": abs(ulir_std - ulir) < 1e-9,
            "length": panjang, "length_std": panjang_std,
            "length_ok": abs(panjang_std - panjang) < 1e-9,
            "note": ("" if abs(panjang_std - panjang) < 1e-9
                     else f"panjang {panjang:g} → {panjang_std:g} (dibulatkan ke atas)")}


@require_cad
def match_bearing(kode: str) -> Dict[str, object]:
    """'608ZZ' → dimensi standar (d, D, B) dari tabel."""
    bersih = re.sub(r"(?i)(zz|2rs|rs)", "", kode).strip()
    if bersih in BEARINGS:
        d, D, B = BEARINGS[bersih]
        return {"ok": True, "code": bersih, "d": d, "D": D, "B": B,
                "note": f"bantalan {bersih}: bore {d}×D {D}×lebar {B} mm"}
    return {"ok": False, "note": f"kode bantalan {kode!r} tidak ada di tabel"}


# ---------------------------------------------------------------------------
# Ekstraksi & agregasi BOM
# ---------------------------------------------------------------------------
@dataclass
class BomLine:
    kategori: str        # R/C/... /screw/bearing
    ref: str             # refdes atau nomor baris mekanik
    nilai: str           # nilai asli ("10k", "M3x10", "608ZZ")
    qty: int = 1


@require_cad
def extract_bom(netlist: Any, mekanik: Optional[Sequence[Dict[str, object]]] = None) -> List[BomLine]:
    """Komponen listrik dari netlist + part mekanik (screw/bearing)."""
    baris: List[BomLine] = []
    for refdes, c in sorted(netlist.components.items()):
        baris.append(BomLine(c["symbol"], refdes, c["value"]))
    for i, m in enumerate(mekanik or []):
        baris.append(BomLine(str(m.get("part", "unknown")), f"MEK{i + 1:02d}",
                             str(m.get("spec", "")), int(m.get("qty", 1))))
    return baris


def _standar(b: BomLine) -> Tuple[str, str]:
    """Peta baris BOM → (spesifikasi standar, keterangan)."""
    if b.kategori == "R":
        try:
            angka = _parse_r(b.nilai)
        except ValueError:
            return (b.nilai, "nilai tak terparse")
        m = nearest_e_series(angka)
        return (f"{_fmt(m['standard'])}",  # type: ignore[index]
                f"E12 ±{m['error_pct']}%")  # type: ignore[index]
    if b.kategori == "screw":
        m = match_screw(b.nilai)
        if m.get("ok"):
            return (f"M{m['thread_std']:g}x{m['length_std']:g}", str(m.get("note", "")))  # type: ignore[index]
        return (b.nilai, "tak cocok")
    if b.kategori == "bearing":
        m = match_bearing(b.nilai)
        if m.get("ok"):
            return (str(m["code"]), str(m.get("note", "")))  # type: ignore[index]
        return (b.nilai, "tak cocok")
    return (b.nilai or "-", "")


def _parse_r(t: str) -> float:
    s = t.strip().lower().replace("k", "e3").replace("m", "e6").replace("r", ".")
    return float(s)


def _fmt(v: float) -> str:
    if v >= 1e6:
        return f"{v / 1e6:g}M"
    if v >= 1e3:
        return f"{v / 1e3:g}k"
    return f"{v:g}"


@require_cad
def aggregate(baris: Sequence[BomLine]) -> List[Dict[str, object]]:
    """Agregasi kuantitas per (kategori, spesifikasi standar)."""
    grup: Dict[Tuple[str, str], Dict[str, object]] = {}
    for b in baris:
        spec, catatan = _standar(b)
        kunci = (b.kategori, spec)
        if kunci not in grup:
            grup[kunci] = {"kategori": b.kategori, "spec": spec, "qty": 0,
                           "note": catatan, "refs": []}
        grup[kunci]["qty"] = int(grup[kunci]["qty"]) + b.qty  # type: ignore[index]
        grup[kunci]["refs"].append(b.ref)  # type: ignore[index]
    for g in grup.values():
        g["unit_cost"] = _biaya_satuan(str(g["kategori"]), str(g["spec"]))
        g["total"] = round(float(g["unit_cost"]) * int(g["qty"]), 4)  # type: ignore[index]
    return sorted(grup.values(), key=lambda g: (str(g["kategori"]), str(g["spec"])))


def _biaya_satuan(kategori: str, spec: str) -> float:
    if kategori in ESTIMATED_COST:
        return float(ESTIMATED_COST[kategori])
    return float(ESTIMATED_COST["unknown"])


# ---------------------------------------------------------------------------
# Stok & laporan
# ---------------------------------------------------------------------------
@dataclass
class StockBook:
    """Buku stok sederhana (in-memory) — antarmuka cek ketersediaan."""
    data: Dict[str, Dict[str, object]] = field(default_factory=dict)

    def check(self, part_id: str) -> Dict[str, object]:
        """Kembalikan status stok: in_stock, qty, lead_days, unit_cost."""
        entri = self.data.get(part_id)
        if entri is None:
            return {"in_stock": False, "qty": 0, "lead_days": 30, "unit_cost": None}
        return dict(entri)

    def add(self, part_id: str, qty: int, lead_days: int = 0,
            unit_cost: Optional[float] = None) -> None:
        self.data[part_id] = {"in_stock": qty > 0, "qty": qty,
                              "lead_days": lead_days, "unit_cost": unit_cost}


@require_cad
def availability_report(rows: Sequence[Dict[str, object]], stok: StockBook,
                        ) -> Tuple[str, Dict[str, object]]:
    """Tabel ketersediaan + status OK/ORDER per baris agregat."""
    kepala = f"{'part':<14} {'spec':<12} {'qty':>4} {'stok':>6} {'status':<7} {'lead':>5} biaya"
    baris = [kepala, "-" * len(kepala)]
    ringkas: List[Dict[str, object]] = []
    for r in rows:
        part_id = f"{r['kategori']}:{r['spec']}"
        s = stok.check(part_id)
        if s["in_stock"] and int(s["qty"]) >= int(r["qty"]):
            status = "OK"
        else:
            status = "ORDER"
        biaya = (s["unit_cost"] if s["unit_cost"] is not None
                 else float(r["unit_cost"]))
        baris.append(f"{part_id:<14} {str(r['spec']):<12} {int(r['qty']):>4} "
                      f"{int(s['qty']):>6} {status:<7} {int(s['lead_days']):>5} "
                      f"{biaya * int(r['qty']):.2f}")
        ringkas.append({"part": part_id, "status": status, "qty": r["qty"],
                        "unit_cost": biaya, "lead_days": s["lead_days"]})
    return "\n".join(baris), {"rows": ringkas,
                              "order": [x for x in ringkas if x["status"] == "ORDER"]}


@require_cad
def cost_rollup(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Roll-up biaya total & per kategori."""
    per_kat: Dict[str, float] = {}
    for r in rows:
        k = str(r["kategori"])
        per_kat[k] = round(per_kat.get(k, 0.0) + float(r["total"]), 4)
    return {"total": round(sum(per_kat.values()), 4), "by_category": per_kat}


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        from .pcb import Netlist
        nl = Netlist("bom uji")
        nl.add("R1", "R", "10k").add("R2", "R", "10k").add("R3", "R", "10.5k")
        nl.add("C1", "C", "100n").add("C2", "C", "100n")
        nl.add("U1", "U", "LM358").add("D1", "D", "merah")
        mekanik = [{"part": "screw", "spec": "M3x10", "qty": 4},
                   {"part": "screw", "spec": "M3x9", "qty": 2},
                   {"part": "bearing", "spec": "608ZZ", "qty": 2},
                   {"part": "bearing", "spec": "6201", "qty": 1}]

        m = nearest_e_series(10500.0)
        ok = abs(float(m["standard"]) - 10000.0) < 1e-9 and float(m["error_pct"]) < 5.0  # type: ignore[operator]
        hasil.append(("bom.e12", ok,
                      f"10.5k → {m['standard']} (galat {m['error_pct']}%)"))  # type: ignore[index]

        sk = match_screw("M3x9")
        ok = (sk["ok"] and sk["length_std"] == 10 and sk["thread_std"] == 3.0  # type: ignore[index]
              and "ke atas" in str(sk["note"]))  # type: ignore[index]
        sk2 = match_screw("M2.5x8")
        ok = ok and sk2["thread_std"] == 2.5 and sk2["thread_ok"]  # type: ignore[index]
        hasil.append(("bom.screw_iso", ok,
                      f"M3x9 → M3x10 ({sk['note']}); M2.5x8 cocok eksak"))  # type: ignore[index]

        br = match_bearing("608ZZ")
        ok = br["ok"] and (br["d"], br["D"], br["B"]) == (8, 22, 7)  # type: ignore[index]
        hasil.append(("bom.bearing", ok, f"608ZZ → {br.get('d')}×{br.get('D')}×{br.get('B')}"))

        lines = extract_bom(nl, mekanik)
        ok = len(lines) == 11
        hasil.append(("bom.extract", ok, f"{len(lines)} baris BOM (eks 11)"))

        rows = aggregate(lines)
        by = {(r["kategori"], r["spec"]): r["qty"] for r in rows}  # type: ignore[index]
        ok = (by.get(("R", "10k")) == 3 and by.get(("screw", "M3x10")) == 6
              and by.get(("bearing", "608")) == 2 and by.get(("C", "100n")) == 2)
        hasil.append(("bom.aggregate", ok,
                      f"R@10k=3 (10.5k cocok 10k), sekrup M3x10=6, 608=2"))

        stok = StockBook()
        stok.add("bearing:608", 5, unit_cost=1.90)
        stok.add("R:10k", 100, unit_cost=0.015)
        teks, ring = availability_report(rows, stok)
        ok = ("ORDER" in teks and "OK" in teks
              and len(ring["order"]) >= 1)
        hasil.append(("bom.availability", ok,
                      f"{len(ring['order'])} baris ORDER, tabel {len(teks.splitlines())} baris"))

        roll = cost_rollup(rows)
        ulang = sum(float(r["total"]) for r in rows)  # type: ignore[index]
        ok = abs(float(roll["total"]) - ulang) < 1e-9 and float(roll["total"]) > 0
        hasil.append(("bom.cost_rollup", ok,
                      f"total=${roll['total']:.2f} kategori={len(roll['by_category'])}"))  # type: ignore[index]
    return hasil

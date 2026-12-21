"""
Analisis spektrum (NMR/MS) & kromatografi (HPLC).

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.9: Spectroscopy & Chromatography Peak Analyzer.

Bagian murni (stdlib saja):
- Parser JCAMP-DX lite (rekaman ##TITLE, ##PEAK TABLE=, ##XYDATA= X++(Y..Y)).
- Koreksi baseline (median bergulir), deteksi puncak (maksima lokal +
  prominence), integrasi trapezoid, laporan multiplet (s/d/t/q dari celah
  tetangga dalam satu klaster), tabel pergeseran kimia 1H umum.
- Pola isotop MS (M+1 ~ 1.1% per C; M+2 khas Cl/Br).
- Normalisasi waktu retensi HPLC + kemurnian % (normalisasi area).
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

# ------------------------------------------- tabel pergeseran kimia 1H (ppm)
RENTANG_1H: List[Tuple[str, float, float]] = [
    ("CH3 alkil (R-CH3)", 0.7, 1.3),
    ("CH2 alkil (R-CH2-R)", 1.2, 1.6),
    ("CH alilik / asetil (CH3-C=C, CH3-C=O)", 1.8, 2.5),
    ("CH alpha heteroatom (CH-X, CH-N, CH-O aril)", 2.5, 4.6),
    ("alkuna (C#C-H)", 2.0, 3.1),
    ("alkena (=C-H)", 4.5, 6.5),
    ("aromatik (Ar-H)", 6.0, 8.5),
    ("aldehida (CHO)", 9.0, 10.5),
    ("asam karboksilat / amida (COOH, CONH)", 10.0, 13.0),
]

MULTIPLET_NAMA = {1: "s", 2: "d", 3: "t", 4: "q", 5: "quintet", 6: "septet"}


# -------------------------------------------------------- parser JCAMP-DX
def parse_jcamp(teks: str) -> Dict[str, Any]:
    """Parser JCAMP-DX lite.

    Mendukung: header ##KUNCI=..., ##PEAK TABLE= (XY DATA berpasangan),
    dan ##XYDATA= (X++(Y..Y)) dengan Y tetap-lebar per baris.
    Return {"meta": {...}, "puncak": [(x, y)], "xy": [(x, y)]}.
    """
    meta: Dict[str, str] = {}
    puncak: List[Tuple[float, float]] = []
    xy: List[Tuple[float, float]] = []
    baris_list = teks.splitlines()
    mode: Optional[str] = None
    x_last = 0.0
    xfirst = xlast = xdelta = None
    for baris in baris_list:
        s = baris.rstrip()
        if s.startswith("##"):
            mode = None
            if "=" in s:
                kunci, nilai = s[2:].split("=", 1)
                kunci, nilai = kunci.strip().upper(), nilai.strip()
                meta[kunci] = nilai
                if kunci == "PEAK TABLE":
                    mode = "peak"
                elif kunci == "XYDATA":
                    mode = "xy"
                elif kunci == "XUNITS" and nilai not in ("1/CM", "PPM"):
                    pass  # terima satuan apa pun, catat saja
                if kunci in ("FIRST", "LAST", "DELTAX"):
                    try:
                        v = float(nilai)
                    except ValueError:
                        v = None
                    if kunci == "FIRST":
                        xfirst = v
                    elif kunci == "LAST":
                        xlast = v
                    elif kunci == "DELTAX":
                        xdelta = v
            continue
        if not s.strip():
            continue
        if mode == "peak":
            bag = s.replace(",", " ").split()
            if len(bag) >= 2:
                try:
                    puncak.append((float(bag[0]), float(bag[1])))
                except ValueError:
                    continue
        elif mode == "xy":
            bersih = s.strip().replace(",", " ")
            # format: X [Y Y Y ...] (Y tetap 12-14 karakter)
            m = re.match(r"^(-?[\d.]+E?[+-]?\d*)\s+(.*)$", bersih)
            if not m:
                continue
            try:
                x = float(m.group(1))
            except ValueError:
                continue
            ystr = m.group(2)
            if "." in ystr:
                # asumsi lebar kolom seragam dari posisi titik desimal
                titik = ystr.index(".")
                lebar = None
                pos = [mm.start() for mm in re.finditer(r"-?\d+\.\d+", ystr)]
                if len(pos) > 1:
                    lebar = pos[1] - pos[0]
                nilai_y = [float(ystr[p:p + lebar]) for p in
                           ([pos[0]] if lebar is None else range(0, len(ystr), lebar))]
            else:
                nilai_y = [float(ystr[i:i + 8]) for i in range(0, len(ystr), 8)]
            for k, y in enumerate(nilai_y):
                xy.append((x + k * (xdelta or 1.0), y))
            x_last = x
    if not xy and puncak:
        xy = list(puncak)
    if not puncak and xy:
        # turunkan daftar puncak dari XY lewat deteksi
        puncak = [(x, y) for x, y in deteksi_puncak([v for _x, v in xy], [x for x, _y in xy])]
    return {"meta": meta, "puncak": puncak, "xy": xy, "xfirst": xfirst,
            "xlast": xlast, "xdelta": xdelta}


# ----------------------------------------------------- deteksi & integrasi
def koreksi_baseline(y: List[float], jendela: int = 7) -> List[float]:
    """Koreksi baseline dengan median bergolir (rolling median sederhana)."""
    if len(y) < jendela or jendela < 3:
        return list(y)
    half = jendela // 2
    hasil: List[float] = []
    for i in range(len(y)):
        lo, hi = max(0, i - half), min(len(y), i + half + 1)
        segmen = sorted(y[lo:hi])
        n = len(segmen)
        med = segmen[n // 2] if n % 2 else 0.5 * (segmen[n // 2 - 1] + segmen[n // 2])
        hasil.append(y[i] - med)
    maks = max(hasil) or 1.0
    return [max(0.0, v) if v >= 0 else v for v in hasil] if maks > 0 else hasil


def deteksi_puncak(y: List[float], x: Optional[List[float]] = None,
                   prominence_min: float = 0.05, jarak_min: int = 2
                   ) -> List[Tuple[float, float]]:
    """Deteksi maksima lokal dengan saringan prominence relatif.

    Return daftar (x_puncak, y_puncak). prominence_min adalah fraksi dari
    rentang Y global.
    """
    if not y:
        return []
    if x is None:
        x = list(range(len(y)))
    ymin, ymax = min(y), max(y)
    rentang = (ymax - ymin) or 1.0
    puncak: List[Tuple[float, float]] = []
    for i in range(1, len(y) - 1):
        if y[i] <= y[i - 1] or y[i] < y[i + 1]:
            continue
        # prominence: turun ke lembah dominan di kiri & kanan
        kiri = y[i]
        for j in range(i - 1, -1, -1):
            if y[j] >= y[i]:
                break
            kiri = min(kiri, y[j])
        kanan = y[i]
        for j in range(i + 1, len(y)):
            if y[j] >= y[i]:
                break
            kanan = min(kanan, y[j])
        lembah = max(kiri, kanan)
        prom = y[i] - lembah
        if prom / rentang >= prominence_min:
            puncak.append((float(x[i]), float(y[i])))
    return puncak


def integrasi_trapezoid(x: List[float], y: List[float],
                        x1: float, x2: float) -> float:
    """Integral luas trapezoid antara x1..x2 (asumsi x naik)."""
    if x2 < x1:
        x1, x2 = x2, x1
    luas = 0.0
    for i in range(len(x) - 1):
        if x[i + 1] < x1 or x[i] > x2:
            continue
        luas += 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i])
    return luas


def laporan_multiplet(puncak: List[Tuple[float, float]],
                      tol_ppm: float = 0.35) -> List[Dict[str, Any]]:
    """Kelompokkan puncak NMR jadi klaster & labeli multiplet.

    Dua puncak seklaster bila celahnya < tol_ppm (J-kecil); jumlah garis
    menentukan s/d/t/q; celah antar garis -> tetapan kopling J (Hz, dibutuhkan
    frekuensi spektrometer; default 400 MHz -> 1 ppm = 400 Hz).
    """
    if not puncak:
        return []
    urut = sorted(puncak)
    klaster: List[List[Tuple[float, float]]] = [[urut[0]]]
    for p in urut[1:]:
        if abs(p[0] - klaster[-1][-1][0]) <= tol_ppm:
            klaster[-1].append(p)
        else:
            klaster.append([p])
    laporan: List[Dict[str, Any]] = []
    for kl in klaster:
        n = len(kl)
        celah = [round(abs(kl[i + 1][0] - kl[i][0]), 4) for i in range(n - 1)]
        j_hz = round(sum(celah) / len(celah) * 400.0, 2) if celah else None
        laporan.append({
            "shift_ppm": round(sum(p[0] for p in kl) / n, 3),
            "tinggi": max(p[1] for p in kl),
            "jumlah_garis": n,
            "multiplet": MULTIPLET_NAMA.get(n, "m"),
            "j_hz": j_hz,
            "penugasan": tugas_1h(sum(p[0] for p in kl) / n),
        })
    return laporan


def tugas_1h(shift: float) -> str:
    """Cocokkan pergeseran kimia 1H ke rentang umum (penugasan kasar)."""
    for nama, lo, hi in RENTANG_1H:
        if lo <= shift <= hi:
            return nama
    return "tidak terpetakan"


# ------------------------------------------------------------- MS isotop
def pola_isotop_ms(n_karbon: int = 0, klor: int = 0, brom: int = 0
                   ) -> Dict[str, float]:
    """Intensitas relatif puncak isotop M, M+1, M+2 (normalisasi M=100).

    M+1 ~ 1.1% per 12C (13C); Cl memberi M+2 ~ 32%; Br ~ 98%.
    """
    m = 100.0
    m1 = 1.1 * n_karbon
    m2 = 32.0 * klor + 98.0 * brom
    return {"M": round(m, 1), "M+1": round(m1, 2), "M+2": round(m2, 2)}


def cek_pola_ms(terukur: Dict[str, float], n_karbon: int = 0,
                klor: int = 0, brom: int = 0, toleransi: float = 10.0
                ) -> Dict[str, Any]:
    """Bandingkan pola isotop terukur vs prediksi; return cocok + selisih."""
    prediksi = pola_isotop_ms(n_karbon, klor, brom)
    selisih = {k: round(abs(terukur.get(k, 0.0) - prediksi[k]), 2)
               for k in prediksi}
    return {"prediksi": prediksi, "selisih": selisih,
            "cocok": all(v <= toleransi for v in selisih.values())}


# ---------------------------------------------------------------- HPLC
def normalisasi_rt(rt_sampel: float, rt_standar: float,
                   rt_standar_literatur: float) -> float:
    """Normalisasi waktu retensi relatif terhadap standar internal."""
    if rt_standar <= 0:
        raise ValueError("RT standar harus > 0")
    return round(rt_sampel * rt_standar_literatur / rt_standar, 3)


def kemurnian_hplc(area_puncak: List[float]) -> Dict[str, Any]:
    """Kemurnian % = area puncak utama / total area (normalisasi area)."""
    if not area_puncak or sum(area_puncak) <= 0:
        raise ValueError("Daftar area tidak valid")
    total = float(sum(area_puncak))
    utama = max(area_puncak)
    return {"kemurnian_persen": round(100.0 * utama / total, 2),
            "jumlah_puncak": len(area_puncak),
            "area_total": total, "area_utama": utama}


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul spectroscopy (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        jcamp = ("##TITLE=etanol 1H\n##XUNITS=PPM\n##YUNITS=ARBITRARY\n"
                 "##PEAK TABLE= (XY..XY)\n"
                 "1.2, 100.0\n3.6, 40.0\n##END=\n")
        d = parse_jcamp(jcamp)
        ok = (d["meta"]["TITLE"] == "etanol 1H"
              and len(d["puncak"]) == 2 and d["puncak"][0] == (1.2, 100.0))
        return ok, f"puncak={d['puncak']}"
    tambah("spectroscopy.jcamp_peak_table", _t1)

    def _t2():
        jcamp = ("##TITLE=IR\n##DELTAX=1.0\n##XYDATA= (X++(Y..Y))\n"
                 "4000.0 0.10 0.12 0.11\n3997.0 0.14 0.90 0.13\n##END=\n")
        d = parse_jcamp(jcamp)
        ok = len(d["xy"]) == 6 and abs(d["xy"][4][0] - 3998.0) < 1e-9
        return ok, f"{len(d['xy'])} titik XY, contoh={d['xy'][4]}"
    tambah("spectroscopy.jcamp_xydata", _t2)

    def _t3():
        y = [0, 0, 1, 5, 1, 0, 0, 3, 8, 3, 0, 0]
        x = list(range(len(y)))
        pk = deteksi_puncak(y, x, prominence_min=0.1)
        return (len(pk) == 2 and pk[0][0] == 3 and pk[1][0] == 8), pk
    tambah("spectroscopy.deteksi_puncak", _t3)

    def _t4():
        x = [0.0, 0.5, 1.0, 1.5, 2.0]
        y = [0.0, 1.0, 2.0, 1.0, 0.0]
        luas = integrasi_trapezoid(x, y, 0.0, 2.0)
        # trapezoid: 0.25+0.75+0.75+0.25 = 2.0
        return abs(luas - 2.0) < 1e-9, f"luas={luas}"
    tambah("spectroscopy.integrasi", _t4)

    def _t5():
        lap = laporan_multiplet([(7.26, 100.0)])
        lap2 = laporan_multiplet([(1.22, 60.0), (1.26, 55.0), (1.30, 58.0)])
        ok = lap[0]["multiplet"] == "s" and "aromatik" in lap[0]["penugasan"]
        ok = ok and lap2[0]["jumlah_garis"] == 3 and lap2[0]["multiplet"] == "t"
        return ok, f"{lap[0]['multiplet']}@{lap[0]['shift_ppm']}, {lap2[0]['multiplet']}@{lap2[0]['shift_ppm']}"
    tambah("spectroscopy.multiplet", _t5)

    def _t6():
        p = pola_isotop_ms(n_karbon=6, klor=1)
        return abs(p["M+1"] - 6.6) < 0.01 and abs(p["M+2"] - 32.0) < 0.01, p
    tambah("spectroscopy.isotop_ms", _t6)

    def _t7():
        kem = kemurnian_hplc([9500.0, 300.0, 200.0])
        rt = normalisasi_rt(6.2, 8.0, 7.8)
        return kem["kemurnian_persen"] == 95.0 and abs(rt - 6.045) < 0.01, \
            f"kemurnian={kem['kemurnian_persen']}%, rt_norm={rt}"
    tambah("spectroscopy.hplc", _t7)
    return hasil

"""
Desain Eksperimen Otomatis (DoE): faktorial, fraksional, Taguchi, RSM.

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.10: Automated Experimental Design (DoE) & Factorial
Matrix.

Bagian murni (stdlib saja):
- Full factorial 2-level (dan k-level umum).
- Fractional factorial 2^(k-p) dengan generator standar + tabel alias
  (defining relation) untuk membaca konfounding.
- Plackett-Burman via konstruksi Hadamard Sylvester (N = 4, 8, 16, ...) —
  baris = perlakuan, kolom = faktor ±1.
- Orthogonal array Taguchi L8(2^7) dan L12(2^11) tertanam.
- Central Composite Design (CCD) untuk Response Surface Methodology.
- Randomisasi (seeded) + blok; analisis kontras efek utama & interaksi.
"""

from __future__ import annotations

import itertools
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------- generator fraksional
# generator standar resolusi IV: kolom tambahan = interaksi 2-3 faktor dasar
GENERATOR_STANDAR: Dict[int, List[str]] = {
    # jumlah faktor k -> definisi kolom 5..k dari 4 faktor dasar (A B C D)
    5: ["AB"],
    6: ["AB", "AC"],
    7: ["AB", "AC", "BC"],
    8: ["AB", "AC", "BC", "ABC"],
}


def _tanda(ekspresi: str, baris: Dict[str, int]) -> int:
    """Hitung tanda ±1 dari perkalian huruf (mis. 'AB') pada satu baris."""
    t = 1
    for huruf in ekspresi:
        t *= baris[huruf]
    return t


def desain_frasional(k: int = 8) -> Tuple[List[Dict[str, int]], List[str], List[str]]:
    """Desain 2^(k-4) fraksional resolusi IV dari 4 faktor dasar (16 run).

    Return (matriks run, defining_relation, alias_kolom5plus).
    """
    if k < 5 or k > 8:
        raise ValueError("Desain fraksional bawaan mendukung k=5..8")
    dasar = ["A", "B", "C", "D"]
    gen = GENERATOR_STANDAR[k]
    run: List[Dict[str, int]] = []
    for kombinasi in itertools.product([1, -1], repeat=4):
        baris = dict(zip(dasar, kombinasi))
        for huruf, g in zip("EFGH", gen):
            baris[huruf] = _tanda(g, baris)
        run.append(baris)
    # defining relation: I = generator kolom-kolom tambahan
    relasi = ["I"] + [g for g in gen]
    # alias: kolom dasar dikali tiap generator (resolusi IV: utama vs 3-faktor)
    alias: List[str] = []
    for huruf in dasar:
        bentuk = [huruf]
        for g in gen:
            if huruf[0] in g:
                sisa = g.replace(huruf, "")
                bentuk.append(huruf + sisa if sisa else sisa)
        alias.append(f"{huruf} = " + " = ".join(sorted(set(bentuk))))
    return run, relasi, alias


def desain_penuh_2level(k: int) -> List[Dict[str, int]]:
    """Full factorial 2^k dengan level ±1 (A, B, C, ...)."""
    huruf = [chr(ord("A") + i) for i in range(k)]
    return [dict(zip(huruf, kombinasi))
            for kombinasi in itertools.product([1, -1], repeat=k)]


def desain_faktorial_k(nama_faktor: Sequence[str], level: Sequence[Any]
                        ) -> List[Dict[str, Any]]:
    """Full factorial umum: tiap faktor punya daftar levelnya sendiri."""
    if len(nama_faktor) != len(level):
        raise ValueError("nama_faktor dan level harus sepanjang sama")
    return [dict(zip(nama_faktor, kombinasi))
            for kombinasi in itertools.product(*level)]


# --------------------------------------------------------- Hadamard / PB
def matriks_hadamard(n: int) -> List[List[int]]:
    """Hadamard Sylvester (n = 2^m): H_2n = [[H,H],[H,-H]] dari H_1=[1]."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError("Hadamard Sylvester butuh n pangkat 2")
    h: List[List[int]] = [[1]]
    while len(h) < n:
        h2 = [baris + baris for baris in h]
        bawah = [baris + [-v for v in baris] for baris in h]
        h = h2 + bawah
    return h


def desain_plackett_burman(n_faktor: int) -> List[List[int]]:
    """Plackett-Burman dari Hadamard Sylvester (N run = pangkat 2 berikutnya).

    Kolom pertama Hadamard (semua +1) dibuang; sisanya jadi kolom faktor ±1.
    """
    if n_faktor < 2:
        raise ValueError("Butuh minimal 2 faktor")
    n = 4
    while n - 1 < n_faktor:
        n *= 2
    h = matriks_hadamard(n)
    return [baris[1:n_faktor + 1] for baris in h]


# ------------------------------------------------------------ Taguchi
TAGUCHI_L8: List[List[int]] = [
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 2, 2, 2, 2],
    [1, 2, 2, 1, 1, 2, 2],
    [1, 2, 2, 2, 2, 1, 1],
    [2, 1, 2, 1, 2, 1, 2],
    [2, 1, 2, 2, 1, 2, 1],
    [2, 2, 1, 1, 2, 2, 1],
    [2, 2, 1, 2, 1, 1, 2],
]
TAGUCHI_L12: List[List[int]] = [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
    [1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2],
    [1, 2, 1, 2, 2, 1, 2, 2, 1, 1, 2],
    [1, 2, 2, 1, 2, 2, 1, 2, 1, 2, 1],
    [1, 2, 2, 2, 1, 2, 2, 1, 2, 1, 1],
    [2, 1, 2, 2, 1, 1, 1, 2, 2, 1, 2],
    [2, 1, 2, 1, 2, 2, 2, 1, 1, 1, 2],
    [2, 1, 1, 2, 2, 2, 1, 2, 2, 1, 1],
    [2, 2, 2, 1, 1, 1, 2, 2, 1, 2, 1],
    [2, 2, 1, 2, 1, 2, 1, 1, 1, 2, 2],
    [2, 2, 1, 1, 2, 1, 2, 1, 2, 2, 1],
]


def desain_taguchi(jenis: str = "L8") -> List[List[int]]:
    """Ambil orthogonal array Taguchi (L8 = 2^7, L12 = 2^11)."""
    peta = {"L8": (TAGUCHI_L8, 7), "L12": (TAGUCHI_L12, 11)}
    if jenis not in peta:
        raise ValueError(f"Jenis {jenis!r} tidak tersedia (pilih L8/L12)")
    tabel, _n = peta[jenis]
    return [list(baris) for baris in tabel]


# ------------------------------------------------------- Central Composite
def desain_ccd(k: int, alpha: Optional[float] = None,
               titik_pusat: int = 4) -> List[List[float]]:
    """Central Composite Design: faktorial ±1 + aksial ±alpha + pusat 0."""
    if k < 2:
        raise ValueError("CCD butuh minimal 2 faktor")
    if alpha is None:
        # alpha ortogonal/circumscribed klasik: (2^k)^(1/4)
        alpha = round((2 ** k) ** 0.25, 3)
    titik: List[List[float]] = []
    for kombinasi in itertools.product([1.0, -1.0], repeat=k):
        titik.append(list(kombinasi))
    for i in range(k):
        for tanda in (1.0, -1.0):
            baris = [0.0] * k
            baris[i] = tanda * alpha
            titik.append(baris)
    for _ in range(titik_pusat):
        titik.append([0.0] * k)
    return titik


# ------------------------------------------------- randomisasi & blok
def acak_desain(desain: List[Any], seed: int = 42) -> List[Any]:
    """Acak urutan run (randomisasi) dengan seed deterministik."""
    salin = list(desain)
    rng = random.Random(seed)
    rng.shuffle(salin)
    return salin


def blok_desain(desain: List[Any], jumlah_blok: int = 2) -> List[List[Any]]:
    """Bagi run menjadi blok berurutan (blocking) sebelum randomisasi."""
    if jumlah_blok < 1:
        raise ValueError("jumlah_blok >= 1")
    n = len(desain)
    ukuran = [n // jumlah_blok + (1 if i < n % jumlah_blok else 0)
              for i in range(jumlah_blok)]
    hasil: List[List[Any]] = []
    idx = 0
    for u in ukuran:
        hasil.append(desain[idx:idx + u])
        idx += u
    return hasil


# ------------------------------------------------------------- analisis
def kontras_efek(desain: List[Dict[str, int]], respons: List[float],
                 faktor: str) -> float:
    """Efek utama = rata-rata respons di level +1 dikurangi level -1."""
    plus = [r for baris, r in zip(desain, respons) if baris[faktor] == 1]
    minus = [r for baris, r in zip(desain, respons) if baris[faktor] == -1]
    if not plus or not minus:
        raise ValueError(f"Faktor {faktor!r} tidak ditemukan / level tidak ±1")
    return sum(plus) / len(plus) - sum(minus) / len(minus)


def kontras_interaksi(desain: List[Dict[str, int]], respons: List[float],
                      f1: str, f2: str) -> float:
    """Efek interaksi 2-faktor = 1/2 (AB+ - AB-) gaya Yates klasik:
    (rata2 saat tanda sama) - (rata2 saat tanda beda)."""
    sama = [r for baris, r in zip(desain, respons)
            if baris[f1] * baris[f2] == 1]
    beda = [r for baris, r in zip(desain, respons)
            if baris[f1] * baris[f2] == -1]
    return sum(sama) / len(sama) - sum(beda) / len(beda)


def analisis_efek(desain: List[Dict[str, int]], respons: List[float]
                  ) -> Dict[str, float]:
    """Semua efek utama + interaksi 2-faktor dari desain ±1."""
    if len(desain) != len(respons):
        raise ValueError("Panjang desain dan respons harus sama")
    faktor = sorted(desain[0].keys())
    hasil: Dict[str, float] = {}
    for f in faktor:
        hasil[f] = round(kontras_efek(desain, respons, f), 4)
    for i, f1 in enumerate(faktor):
        for f2 in faktor[i + 1:]:
            hasil[f"{f1}{f2}"] = round(kontras_interaksi(desain, respons, f1, f2), 4)
    return dict(sorted(hasil.items(), key=lambda kv: -abs(kv[1])))


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul doe (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        d = desain_penuh_2level(3)
        return len(d) == 8 and d[0] == {"A": 1, "B": 1, "C": 1}, f"{len(d)} run"
    tambah("doe.full_factorial", _t1)

    def _t2():
        run, relasi, alias = desain_frasional(8)
        ok = len(run) == 16 and "E" in run[0]
        # resolusi IV: E = AB harus dipenuhi di semua baris
        konsisten = all(baris["E"] == baris["A"] * baris["B"] for baris in run)
        return ok and konsisten, f"16 run, I={' '.join(relasi)}, alias[0]={alias[0]}"
    tambah("doe.fractional_generator", _t2)

    def _t3():
        pb = desain_plackett_burman(7)
        ok = len(pb) == 8 and all(len(b) == 7 for b in pb)
        # ortogonalitas: kolom-kolom saling tegak lurus (dot product = 0)
        dot = sum(pb[r][0] * pb[r][1] for r in range(8))
        return ok and dot == 0, f"8 run x 7 faktor, dot(kol1,kol2)={dot}"
    tambah("doe.plackett_burman", _t3)

    def _t4():
        l8, l12 = desain_taguchi("L8"), desain_taguchi("L12")
        ok = len(l8) == 8 and len(l8[0]) == 7 and len(l12) == 12 and len(l12[0]) == 11
        # L8 seimbang: tiap kolom punya 4 level-1 dan 4 level-2
        seimbang = all(kol.count(1) == 4 and kol.count(2) == 4
                       for kol in zip(*l8))
        return ok and seimbang, f"L8 {len(l8)}x{len(l8[0])}, L12 {len(l12)}x{len(l12[0])}"
    tambah("doe.taguchi", _t4)

    def _t5():
        ccd = desain_ccd(2)
        # 4 faktorial + 4 aksial + 4 pusat = 12 titik; alpha k=2 -> (2^2)^(1/4)
        faktorial = sum(1 for t in ccd if set(t) <= {1.0, -1.0} and t != [0.0, 0.0]
                        and all(v != 0.0 for v in t))
        aksial = sum(1 for t in ccd if t.count(0.0) == 1)
        pusat = sum(1 for t in ccd if t == [0.0, 0.0])
        ok = len(ccd) == 12 and faktorial == 4 and aksial == 4 and pusat == 4
        return ok, f"{len(ccd)} titik (faktorial={faktorial}, aksial={aksial}, pusat={pusat})"
    tambah("doe.ccd", _t5)

    def _t6():
        d = desain_penuh_2level(3)
        acak = acak_desain(d, seed=7)
        blok = blok_desain(d, 2)
        ok = (len(acak) == 8 and sorted(map(str, acak)) == sorted(map(str, d))
              and [len(b) for b in blok] == [4, 4])
        return ok, f"acak 8 run, blok {[len(b) for b in blok]}"
    tambah("doe.randomisasi_blok", _t6)

    def _t7():
        # model: y = 5 + 3*A - 2*B + 0.5*A*B; efek DoE = 2 x koefisien regresi
        d = desain_penuh_2level(3)
        y = [5 + 3 * baris["A"] - 2 * baris["B"] + 0.5 * baris["A"] * baris["B"]
             for baris in d]
        efek = analisis_efek(d, y)
        ok = (abs(efek["A"] - 6.0) < 1e-9 and abs(efek["B"] + 4.0) < 1e-9
              and abs(efek["AB"] - 1.0) < 1e-9 and abs(efek["C"]) < 1e-9)
        return ok, f"A={efek['A']}, B={efek['B']}, AB={efek['AB']}, C={efek['C']}"
    tambah("doe.kontras", _t7)
    return hasil

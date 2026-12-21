"""
Inspektor struktur kristal material: kisi, XRD, densitas.

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.11: Materials Science Crystal Structure Inspector
(Pymatgen).

Bagian murni (stdlib saja):
- Primitif kisi: cubic/tetragonal/hexagonal/fcc/bcc/diamond -> vektor kisi +
  koordinat fraksional basis.
- Jarak antar bidang d_hkl (kubik/tetragonal/heksagonal) + sudut Bragg.
- Fraksi packing (PAF) & densitas dari formula + sel unit.
- Puncak XRD: posisi 2θ (Bragg, λ Cu-Kα 1.5406 Å) + intensitas-lite
  (aturan seleksi struktur + multiplisitas).

Fasad pymatgen lazy (opsional): pip install pymatgen
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

AVOGADRO = 6.02214076e23
LAMBDA_CU_KA = 1.5406  # Å

# fraksi packing teoretis untuk struktur umum
FRAKSI_PACKING = {
    "cubic": 0.5236, "bcc": 0.6802, "fcc": 0.7405,
    "hcp": 0.7405, "diamond": 0.3401,
}
# jumlah atom formula per sel unit untuk struktur umum
Z_SEL = {"cubic": 1, "bcc": 2, "fcc": 4, "diamond": 8, "hcp": 2,
         "tetragonal": 2, "hexagonal": 2}


@dataclass
class Struktur:
    """Struktur kristal: jenis kisi + parameter + basis fraksional."""
    jenis: str
    a: float
    c: float = 0.0            # tinggi (tetragonal/heksagonal); 0 bila tak relevan
    basis: List[Tuple[str, Tuple[float, float, float]]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        j = self.jenis.lower()
        if j not in ("cubic", "bcc", "fcc", "diamond", "tetragonal", "hexagonal"):
            raise ValueError(f"Jenis kisi tidak dikenal: {self.jenis!r}")
        if j in ("tetragonal", "hexagonal") and self.c <= 0:
            raise ValueError(f"Kisi {j} membutuhkan parameter c > 0")
        if self.basis is None:
            self.basis = basis_fraksional(j)

    def vektor_kisi(self) -> List[Tuple[float, float, float]]:
        """Vektor kisi primitif/konvensional (Å)."""
        a, c, j = self.a, self.c or self.a, self.jenis.lower()
        if j == "cubic":
            return [(a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a)]
        if j == "tetragonal":
            return [(a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, c)]
        if j in ("hexagonal", "hcp"):
            return [(a, 0.0, 0.0), (-a / 2.0, a * math.sqrt(3) / 2.0, 0.0),
                    (0.0, 0.0, c)]
        # fcc/bcc/diamond memakai sel kubik konvensional
        return [(a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a)]

    def volume_sel(self) -> float:
        """Volume sel konvensional (Å^3)."""
        v = self.vektor_kisi()
        (a1, a2, a3), (b1, b2, b3), (c1, c2, c3) = v
        return abs(a1 * (b2 * c3 - b3 * c2) - a2 * (b1 * c3 - b3 * c1)
                   + a3 * (b1 * c2 - b2 * c1))


def basis_fraksional(jenis: str) -> List[Tuple[str, Tuple[float, float, float]]]:
    """Basis fraksional atom untuk tiap jenis kisi (unsur generik 'X')."""
    j = jenis.lower()
    if j == "cubic":
        return [("X", (0.0, 0.0, 0.0))]
    if j == "bcc":
        return [("X", (0.0, 0.0, 0.0)), ("X", (0.5, 0.5, 0.5))]
    if j == "fcc":
        return [("X", (0.0, 0.0, 0.0)), ("X", (0.5, 0.5, 0.0)),
                ("X", (0.5, 0.0, 0.5)), ("X", (0.0, 0.5, 0.5))]
    if j == "diamond":
        # fcc + pergeseran (1/4,1/4,1/4)
        fcc = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)]
        return ([("X", p) for p in fcc]
                + [("X", ((x + 0.25) % 1.0, (y + 0.25) % 1.0, (z + 0.25) % 1.0))
                   for x, y, z in fcc])
    if j in ("tetragonal", "hexagonal", "hcp"):
        return [("X", (0.0, 0.0, 0.0)), ("X", (0.5, 0.5, 0.5))]
    raise ValueError(f"Jenis tidak dikenal: {jenis!r}")


# ------------------------------------------------------------- d_hkl & Bragg
def jarak_d_hkl(h: int, k: int, l: int, a: float, c: float = 0.0,
                sistem: str = "cubic") -> float:
    """Jarak antar bidang d_hkl (Å) untuk sistem kristalografi umum."""
    if sistem == "cubic":
        return a / math.sqrt(h * h + k * k + l * l)
    if sistem == "tetragonal":
        if c <= 0:
            raise ValueError("Tetragonal butuh c > 0")
        return 1.0 / math.sqrt((h * h + k * k) / (a * a) + (l * l) / (c * c))
    if sistem in ("hexagonal", "hcp"):
        if c <= 0:
            raise ValueError("Heksagonal butuh c > 0")
        return 1.0 / math.sqrt((4.0 / 3.0) * (h * h + h * k + k * k) / (a * a)
                               + (l * l) / (c * c))
    raise ValueError(f"Sistem {sistem!r} tidak didukung (cubic/tetragonal/hexagonal)")


def sudut_bragg(d: float, lamda: float = LAMBDA_CU_KA, orde: int = 1
                ) -> Optional[float]:
    """Sudut Bragg θ (derajat) dari nλ = 2d sinθ; None bila tak terpenuhi."""
    sin_t = (orde * lamda) / (2.0 * d) if d > 0 else 10.0
    if sin_t > 1.0:
        return None
    return math.degrees(math.asin(sin_t))


# ----------------------------------------------------------- densitas & PAF
def densitas(massa_molar_g: float, jenis: str, a: float, c: float = 0.0,
             z_eksplisit: Optional[int] = None) -> Dict[str, float]:
    """Densitas (g/cm^3) = Z*M / (N_A * V_sel) dengan V dalam Å^3."""
    struktur = Struktur(jenis, a, c)
    z = z_eksplisit if z_eksplisit is not None else Z_SEL.get(jenis.lower(), 1)
    vol_a3 = struktur.volume_sel()
    vol_cm3 = vol_a3 * 1e-24  # Å^3 -> cm^3
    rho = (z * massa_molar_g) / (AVOGADRO * vol_cm3)
    return {"densitas": round(rho, 4), "volume_sel_a3": round(vol_a3, 4),
            "z": z, "pa": FRAKSI_PACKING.get(jenis.lower())}


# ------------------------------------------------------------------- XRD
def aturan_seleksi(jenis: str, h: int, k: int, l: int) -> bool:
    """Aturan seleksi struktur (structure factor) untuk intensitas-lite."""
    j = jenis.lower()
    if j in ("cubic", "tetragonal"):
        return True
    if j == "bcc":
        return (h + k + l) % 2 == 0
    if j == "fcc":
        return (h % 2 == k % 2 == l % 2)
    if j == "diamond":
        semua_ganjil = (h % 2 == 1) and (k % 2 == 1) and (l % 2 == 1)
        semua_genap_4n = (h % 2 == 0) and (k % 2 == 0) and (l % 2 == 0) and \
            ((h + k + l) % 4 == 0)
        return semua_ganjil or semua_genap_4n
    return True  # heksagonal: tidak disaring sederhana


MULTIPLISITAS_KUBIK = {
    (0, 0, 0): 1,
    "h00": 6, "hh0": 12, "hhh": 8, "hkl": 48, "hhk": 24,  # berat umum
}


def multiplisitas_kubik(h: int, k: int, l: int) -> int:
    """Multiplisitas keluarga bidang {hkl} kubik."""
    nilai = sorted([abs(h), abs(k), abs(l)], reverse=True)
    if nilai[0] == 0:
        return 1  # hanya (000) — tak berguna untuk XRD
    if nilai[1] == 0:
        return 6    # {h00}
    if nilai[2] == 0:
        return 12 if nilai[0] == nilai[1] else 24  # {hh0} vs {hk0}
    if nilai[0] == nilai[1] == nilai[2]:
        return 8    # {hhh}
    if len(set(nilai)) == 2:
        return 24   # {hkk}
    return 48       # {hkl}


def puncak_xrd(jenis: str, a: float, c: float = 0.0,
               maks_2teta: float = 90.0, lamda: float = LAMBDA_CU_KA
               ) -> List[Dict[str, Any]]:
    """Puncak XRD powder: 2θ, d, multiplisitas, intensitas relatif-lite.

    Intensitas-lite = multiplisitas * (1/sinθ) * faktor Lorentz sederhana,
    dinormalisasi ke puncak terkuat = 100.
    """
    sistem = "cubic" if jenis.lower() in ("cubic", "bcc", "fcc", "diamond") else \
        ("tetragonal" if jenis.lower() == "tetragonal" else "hexagonal")
    kandidat: List[Dict[str, Any]] = []
    rentang = range(0, 8)
    for h in rentang:
        for k in rentang:
            for l in rentang:
                if h == k == l == 0:
                    continue
                if not aturan_seleksi(jenis, h, k, l):
                    continue
                try:
                    d = jarak_d_hkl(h, k, l, a, c, sistem)
                except ValueError:
                    continue
                if d < lamda / 2.0:  # Bragg tak terpenuhi (sinθ > 1)
                    continue
                teta = sudut_bragg(d, lamda)
                if teta is None or 2 * teta > maks_2teta:
                    continue
                kandidat.append({
                    "hkl": (h, k, l), "d": round(d, 4),
                    "2teta": round(2 * teta, 3),
                    "multiplisitas": multiplisitas_kubik(h, k, l),
                    "sin_teta": math.sin(math.radians(teta)),
                })
    if not kandidat:
        return []
    for p in kandidat:
        # intensitas-lite: multiplisitas / sin(θ) / (sinθ+sin2θ)... cukup 1/sin²θ
        p["intensitas"] = p["multiplisitas"] / (p["sin_teta"] ** 2)
    mak = max(p["intensitas"] for p in kandidat)
    for p in kandidat:
        p["intensitas"] = round(100.0 * p["intensitas"] / mak, 2)
        del p["sin_teta"]
    kandidat.sort(key=lambda p: p["2teta"])
    # buang duplikat 2θ (keluarga bidang berbeda bisa bertumpuk di kubik)
    bersih: List[Dict[str, Any]] = []
    for p in kandidat:
        if bersih and abs(p["2teta"] - bersih[-1]["2teta"]) < 0.05:
            if p["intensitas"] > bersih[-1]["intensitas"]:
                bersih[-1] = p
            continue
        bersih.append(p)
    return bersih


# ------------------------------------------------------- fasad pymatgen
def _pymatgen() -> Any:
    """Impor pymatgen secara lazy. Hint: pip install pymatgen"""
    try:
        import pymatgen.core as mc  # type: ignore
        return mc
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pymatgen tidak terpasang. Pasang dengan: pip install pymatgen"
        ) from exc


def pymatgen_struktur(jenis: str, a: float, c: float = 0.0,
                      unsur: str = "Si") -> Any:
    """Bangun Structure pymatgen dari kisi bawaan (lazy import)."""
    mc = _pymatgen()
    struktur = Struktur(jenis, a, c)
    kisi = mc.Lattice(struktur.vektor_kisi())
    spesi = [mc.Element(unsur)] * len(struktur.basis)
    koord = [list(p) for _s, p in struktur.basis]
    return mc.Structure(kisi, spesi, koord)


def pymatgen_xrd(jenis: str, a: float, c: float = 0.0, unsur: str = "Si"
                 ) -> List[Dict[str, Any]]:
    """Pola XRD via pymatgen XRDCalculator (lazy import)."""
    from pymatgen.analysis.diffraction.xrd import XRDCalculator  # type: ignore
    struktur = pymatgen_struktur(jenis, a, c, unsur)
    pola = XRDCalculator().get_pattern(struktur)
    return [{"2teta": round(p.two_theta, 3), "intensitas": round(p.intensity, 2)}
            for p in pola]


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul materials (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        s = Struktur("fcc", 3.61)  # Cu
        ok = len(s.basis) == 4 and abs(s.volume_sel() - 3.61 ** 3) < 1e-6
        return ok, f"basis={len(s.basis)}, V={s.volume_sel():.2f} Å^3"
    tambah("materials.struktur", _t1)

    def _t2():
        # kubik a=4.078 Å (Au): d111 = a/sqrt(3) = 2.3548
        d = jarak_d_hkl(1, 1, 1, 4.078)
        return abs(d - 4.078 / math.sqrt(3)) < 1e-12, f"d111={d:.4f} Å"
    tambah("materials.d_hkl", _t2)

    def _t3():
        # Bragg: d = λ -> sinθ = 0.5 -> θ = 30°, 2θ = 60°
        t = sudut_bragg(LAMBDA_CU_KA)
        return t is not None and abs(2 * t - 60.0) < 1e-6, f"2θ={2 * t:.3f}°"
    tambah("materials.bragg", _t3)

    def _t4():
        # densitas Cu fcc a=3.615, M=63.546 -> ~8.9 g/cm3
        dd = densitas(63.546, "fcc", 3.615)
        return 8.5 < dd["densitas"] < 9.3, f"ρ={dd['densitas']} g/cm3 (acuan 8.96)"
    tambah("materials.densitas", _t4)

    def _t5():
        # silikon diamond a=5.431: puncak pertama (111) 2θ ~ 28.4°
        pk = puncak_xrd("diamond", 5.431)
        ok = pk and abs(pk[0]["2teta"] - 28.44) < 0.3 and pk[0]["hkl"] == (1, 1, 1)
        return ok, f"puncak pertama {pk[0]['hkl']} @ 2θ={pk[0]['2teta']}°, I={pk[0]['intensitas']}"
    tambah("materials.xrd_diamond", _t5)

    def _t6():
        # bcc Fe a=2.866: (100) dilarang, (110) puncak pertama 2θ ~ 44.7°
        pk = puncak_xrd("bcc", 2.866)
        ada100 = any(sorted(p["hkl"]) == [0, 0, 1] for p in pk)
        ok = (not ada100 and pk and sorted(pk[0]["hkl"]) == [0, 1, 1]
              and abs(pk[0]["2teta"] - 44.67) < 0.3)
        return ok, f"puncak pertama {pk[0]['hkl']} @ 2θ={pk[0]['2teta']}°"
    tambah("materials.xrd_bcc", _t6)

    def _t7():
        # multiplisitas kubik: {100}=6, {110}=12, {111}=8, {210}=24
        m = (multiplisitas_kubik(1, 0, 0), multiplisitas_kubik(1, 1, 0),
             multiplisitas_kubik(1, 1, 1), multiplisitas_kubik(2, 1, 0))
        return m == (6, 12, 8, 24), f"multiplisitas={m}"
    tambah("materials.multiplisitas", _t7)
    return hasil

"""
Analisis struktur protein: parser PDB & peta kontak residu.

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.3: Protein Structure Viewer & Contact-Map Analyzer.

Bagian murni (tanpa dependensi pihak ketiga):
- Parser format PDB (rekaman ATOM/HETATM) -> residu dengan koordinat 3D.
- Matriks jarak CA-CA dan peta kontak (ambang umum 8 Å).
- Contact order (parameter lipatan, Plaxco dkk.).
- Kecenderungan struktur sekunder "lite" memakai proxy jarak (i,i+3)/(i,i+4).
- Ekspor peta kontak ke JSON dan heatmap SVG.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class AtomPDB:
    """Satu rekaman ATOM/HETATM PDB (kolom tetap sesuai spesifikasi)."""
    rekaman: str
    nomor: int
    nama: str
    residu: str
    rantai: str
    nomor_residu: int
    x: float
    y: float
    z: float
    okupansi: float = 1.0
    faktor_b: float = 0.0

    @property
    def xyz(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)


@dataclass
class Residu:
    """Satu residu: nama 3 huruf, nomor, rantai, dan atom-atomnya."""
    nama: str
    nomor: int
    rantai: str
    atom: Dict[str, AtomPDB] = field(default_factory=dict)

    def ca(self) -> Optional[AtomPDB]:
        """Atom karbon-alfa (CA)."""
        return self.atom.get("CA")

    def pusat(self) -> Optional[Tuple[float, float, float]]:
        """Pusat residu = rata-rata koordinat atom (fallback CA)."""
        if not self.atom:
            return None
        xs = [a.x for a in self.atom.values()]
        ys = [a.y for a in self.atom.values()]
        zs = [a.z for a in self.atom.values()]
        return (sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs))


NAMA3_KE_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def parse_pdb(teks: str) -> List[AtomPDB]:
    """Parse teks PDB -> daftar atom (rekaman ATOM dan HETATM)."""
    atom: List[AtomPDB] = []
    for baris in teks.splitlines():
        if not (baris.startswith("ATOM") or baris.startswith("HETATM")):
            continue
        try:
            atom.append(AtomPDB(
                rekaman=baris[:6].strip(),
                nomor=int(baris[6:11]),
                nama=baris[12:16].strip(),
                residu=baris[17:20].strip(),
                rantai=baris[21].strip() if len(baris) > 21 else "A",
                nomor_residu=int(baris[22:26]),
                x=float(baris[30:38]),
                y=float(baris[38:46]),
                z=float(baris[46:54]),
                okupansi=float(baris[54:60]) if len(baris) >= 60 else 1.0,
                faktor_b=float(baris[60:66]) if len(baris) >= 66 else 0.0,
            ))
        except (ValueError, IndexError):
            continue  # lewati baris rusak, jangan gagal total
    return atom


def residu_dari_atom(atom: List[AtomPDB], hanya_polimer: bool = True) -> List[Residu]:
    """Kelompokkan atom menjadi residu (rapi, urut berdasar kemunculan)."""
    kelompok: Dict[Tuple[str, int], Residu] = {}
    urut: List[Tuple[str, int]] = []
    for a in atom:
        if hanya_polimer and a.rekaman == "HETATM" and a.residu not in NAMA3_KE_1:
            continue
        kunci = (a.rantai, a.nomor_residu)
        if kunci not in kelompok:
            kelompok[kunci] = Residu(a.residu, a.nomor_residu, a.rantai)
            urut.append(kunci)
        kelompok[kunci].atom[a.nama] = a
    return [kelompok[k] for k in urut]


def jarak(p: Tuple[float, ...], q: Tuple[float, ...]) -> float:
    """Jarak Euclidean dua titik 3D."""
    return math.sqrt(sum((pi - qi) ** 2 for pi, qi in zip(p, q)))


def matriks_jarak_ca(residu: List[Residu]) -> List[List[Optional[float]]]:
    """Matriks jarak CA-CA (Å); None bila residu tanpa CA."""
    ca = [r.ca() for r in residu]
    n = len(ca)
    m: List[List[Optional[float]]] = [[None] * n for _ in range(n)]
    for i in range(n):
        if ca[i] is None:
            continue
        m[i][i] = 0.0
        for j in range(i + 1, n):
            if ca[j] is None:
                continue
            d = jarak(ca[i].xyz, ca[j].xyz)
            m[i][j] = d
            m[j][i] = d
    return m


def peta_kontak(residu: List[Residu], ambang: float = 8.0,
                pisah_min: int = 3) -> List[Tuple[int, int, float]]:
    """Daftar kontak (i, j, jarak) dengan jarak CA <= ambang Å dan |i-j| >= pisah_min."""
    m = matriks_jarak_ca(residu)
    kontak: List[Tuple[int, int, float]] = []
    for i in range(len(residu)):
        for j in range(i + pisah_min, len(residu)):
            d = m[i][j]
            if d is not None and d <= ambang:
                kontak.append((i, j, round(d, 2)))
    return kontak


def contact_order(kontak: List[Tuple[int, int, float]], panjang: int) -> float:
    """Relative contact order = rata-rata |i-j| / panjang (parameter folding)."""
    if not kontak or panjang == 0:
        return 0.0
    total = sum(j - i for i, j, _d in kontak)
    return total / (len(kontak) * panjang)


def kecenderungan_ss(residu: List[Residu]) -> Dict[str, Any]:
    """Proxy struktur sekunder dari jarak CA.

    - Heliks-α: CA(i)-CA(i+4) ≈ 5.0-6.5 Å.
    - Lembar-β / extended: CA(i)-CA(i+2) ≈ 6.6-7.2 Å.
    Return fraksi residu yang memenuhi tiap kriteria (heliks/extended/loop).
    """
    ca = [r.ca() for r in residu]
    if not ca:
        return {"heliks": 0.0, "extended": 0.0, "loop": 0.0, "n": 0}
    n = len(ca)
    heliks = extended = 0
    for i in range(n):
        d4 = jarak(ca[i].xyz, ca[i + 4].xyz) if (i + 4 < n and ca[i] and ca[i + 4]) else None
        d2 = jarak(ca[i].xyz, ca[i + 2].xyz) if (i + 2 < n and ca[i] and ca[i + 2]) else None
        if d4 is not None and 5.0 <= d4 <= 6.5:
            heliks += 1
        elif d2 is not None and 6.6 <= d2 <= 7.4:
            extended += 1
    dinilai = max(1, n - 4)
    return {
        "heliks": round(heliks / dinilai, 3),
        "extended": round(extended / dinilai, 3),
        "loop": round(max(0.0, 1 - (heliks + extended) / dinilai), 3),
        "n": n,
    }


def sekuens_amino(residu: List[Residu]) -> str:
    """Sekuens satu huruf dari daftar residu (X untuk non-standar)."""
    return "".join(NAMA3_KE_1.get(r.nama, "X") for r in residu)


# ------------------------------------------------------------- ekspor
def ekspor_json(residu: List[Residu], ambang: float = 8.0) -> str:
    """Ekspor ringkasan struktur + peta kontak ke JSON."""
    kontak = peta_kontak(residu, ambang=ambang)
    muat = json.dumps({
        "jumlah_residu": len(residu),
        "sekuens": sekuens_amino(residu),
        "ambang_a": ambang,
        "jumlah_kontak": len(kontak),
        "contact_order": round(contact_order(kontak, len(residu)), 4),
        "ss_lite": kecenderungan_ss(residu),
        "kontak": [{"i": i, "j": j, "d": d} for i, j, d in kontak],
    }, indent=1)
    return muat


def svg_heatmap(matriks: List[List[Optional[float]]], ambang: float = 8.0,
                sel: int = 14) -> str:
    """Heatmap peta kontak SVG (merah = kontak, biru = jauh)."""
    n = len(matriks)
    ukuran = max(80, n * sel + 60)
    bagian: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{ukuran}" '
        f'height="{ukuran}" viewBox="0 0 {ukuran} {ukuran}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="8" y="24" font-size="14" font-family="sans-serif">'
        f'Peta Kontak CA-CA (ambang {ambang} A)</text>',
    ]
    x0 = y0 = 40.0

    def warna(d: Optional[float]) -> str:
        if d is None:
            return "#f0f0f0"
        if d <= ambang:
            # merah makin pekat makin dekat
            t = max(0.0, min(1.0, (d - 4.0) / (ambang - 4.0)))
            v = int(200 - 120 * (1 - t))
            return f"rgb({v + 40},60,60)"
        return "#dce8f5"

    for i in range(n):
        for j in range(n):
            bagian.append(
                f'<rect x="{x0 + j * sel}" y="{y0 + i * sel}" width="{sel - 1}" '
                f'height="{sel - 1}" fill="{warna(matriks[i][j])}"/>')
    bagian.append(f'<text x="{x0}" y="{y0 + n * sel + 20}" font-size="12" '
                  'font-family="sans-serif">residu j -></text>')
    bagian.append("</svg>")
    return "\n".join(bagian)


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul protein (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    # bangun heliks-α ideal mini (naik 1.5 Å per residu sepanjang sumbu z,
    # putaran ~3.6 residu) + satu residu jauh
    def _pdb_heliks() -> str:
        baris = []
        for i in range(12):
            sudut = math.radians(i * 100.0)
            x, y, z = 2.3 * math.cos(sudut), 2.3 * math.sin(sudut), 1.5 * i
            baris.append(
                f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C")
        # residu jauh (kontak hanya lewat CA jarak jauh)
        baris.append(
            "ATOM    99  CA  GLY A 99    " + f"{50.0:8.3f}{0.0:8.3f}{0.0:8.3f}"
            "  1.00  0.00           C")
        return "\n".join(baris)

    PDB = _pdb_heliks()

    def _t1():
        atom = parse_pdb(PDB)
        return len(atom) == 13 and atom[0].nama == "CA", f"{len(atom)} atom"
    tambah("protein.parse_pdb", _t1)

    def _t2():
        res = residu_dari_atom(parse_pdb(PDB))
        return (len(res) == 13 and res[0].nama == "ALA"
                and sekuens_amino(res).startswith("AAAA")), sekuens_amino(res)[:10]
    tambah("protein.residu", _t2)

    def _t3():
        res = residu_dari_atom(parse_pdb(PDB))
        m = matriks_jarak_ca(res)
        ok = m[0][0] == 0.0 and abs(m[0][1] - jarak(res[0].ca().xyz, res[1].ca().xyz)) < 1e-9
        return ok, f"d01={m[0][1]:.2f} A, diagonal={m[5][5]}"
    tambah("protein.matriks_jarak", _t3)

    def _t4():
        res = residu_dari_atom(parse_pdb(PDB))
        kontak = peta_kontak(res, ambang=8.0)
        # residu 99 jauh (50 A) tidak boleh muncul sebagai kontak
        jauh = any(12 in (i, j) for i, j, _ in kontak)
        return len(kontak) > 0 and not jauh, f"{len(kontak)} kontak, residu jauh eksklusi={not jauh}"
    tambah("protein.peta_kontak", _t4)

    def _t5():
        res = residu_dari_atom(parse_pdb(PDB))
        kontak = peta_kontak(res, ambang=8.0)
        co = contact_order(kontak, len(res))
        return 0.0 < co < 1.0, f"contact_order={co:.3f}"
    tambah("protein.contact_order", _t5)

    def _t6():
        res = residu_dari_atom(parse_pdb(PDB))
        ss = kecenderungan_ss(res)
        return ss["heliks"] > 0.4, ss
    tambah("protein.ss_lite", _t6)

    def _t7():
        res = residu_dari_atom(parse_pdb(PDB))
        js = ekspor_json(res)
        svg = svg_heatmap(matriks_jarak_ca(res))
        ok = json.loads(js)["jumlah_residu"] == 13 and svg.startswith("<svg")
        return ok, f"json={len(js)} byte, svg={len(svg)} byte"
    tambah("protein.ekspor", _t7)
    return hasil

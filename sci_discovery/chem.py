"""
Cheminformatika & Manipulasi SMILES.

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.1: RDKit Cheminformatics & SMILES Molecular Manipulation.

Bagian murni (tanpa dependensi pihak ketiga):
- Tokenizer SMILES (atom subset organik, kurung siku [Na+], ikatan -, =, #, $,
  :, /, \\, cabang kurung, penutup cincin 1..9 dan %NN).
- Rumus molekul + berat molekul rata-rata dari tabel massa unsur.
- Hitungan atom berat (HAC) dan jumlah pasangan ikatan cincin.
- logP-lite memakai konstanta fragmen atomar (pendekatan Wildman-Crippen
  yang disederhanakan).

Fasad RDKit dimuat secara lazy (opsional): pip install rdkit
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------- tabel unsur
# simbol -> (massa rata-rata [g/mol], valensi default)
MASA_UNSUR: Dict[str, float] = {
    "H": 1.008, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998, "Na": 22.990, "Mg": 24.305, "Si": 28.085, "P": 30.974,
    "S": 32.06, "Cl": 35.45, "K": 39.098, "Ca": 40.078, "Fe": 55.845,
    "Zn": 65.38, "Br": 79.904, "I": 126.904,
}
VALENSI: Dict[str, int] = {
    "H": 1, "B": 3, "C": 4, "N": 3, "O": 2, "F": 1, "Si": 4, "P": 5,
    "S": 6, "Cl": 1, "Br": 1, "I": 1,
}
SUBSET_ORGANIK = set("BCNOPSFIclbr")  # kluster satu huruf SMILES organik

# konstanta fragmen logP-lite (kontribusi per atom terhadap logP)
FRAGMEN_LOGP: Dict[str, float] = {
    "C": 0.20, "N": -0.95, "O": -1.40, "S": 0.20, "P": 0.35, "F": 0.34,
    "Cl": 0.66, "Br": 0.94, "I": 1.22, "B": -0.5, "Si": 0.9, "H": 0.115,
}
BONUS_CINCIN_AROMATIK = 0.55  # koreksi cincin konjugasi (benzena dsb.)


class TokenSMILES:
    """Satu token hasil tokenisasi SMILES."""

    __slots__ = ("jenis", "nilai")

    def __init__(self, jenis: str, nilai: str) -> None:
        self.jenis = jenis  # atom | ikatan | cabang | cincin | titik | aromatik
        self.nilai = nilai

    def __repr__(self) -> str:  # pragma: no cover
        return f"TokenSMILES({self.jenis!r}, {self.nilai!r})"


def tokenisasi_smiles(smiles: str) -> List[TokenSMILES]:
    """Tokenisasi string SMILES menjadi atom, ikatan, cabang, dan cincin.

    Mendukung: subset organik (B C N O P S F Cl Br I), atom aromatik kecil,
    spesies berkurung siku ``[nH+]``, ikatan ``- = # $ : / \\``, cabang
    ``( )``, dan penutup cincin ``1``..``9`` maupun ``%12``.
    """
    token: List[TokenSMILES] = []
    i, n = 0, len(smiles)
    while i < n:
        c = smiles[i]
        if c in "(-=#$:/\\\\)":
            jenis = "cabang" if c in "()" else "ikatan"
            token.append(TokenSMILES(jenis, c))
            i += 1
        elif c == ".":
            token.append(TokenSMILES("titik", c))
            i += 1
        elif c == "%":
            # notasi cincin dua digit: %NN
            if i + 2 < n and smiles[i + 1:i + 3].isdigit():
                token.append(TokenSMILES("cincin", smiles[i + 1:i + 3]))
                i += 3
            else:
                raise ValueError(f"Notasi cincin %NN tidak valid di posisi {i}")
        elif c.isdigit():
            token.append(TokenSMILES("cincin", c))
            i += 1
        elif c == "[":
            j = smiles.find("]", i)
            if j < 0:
                raise ValueError("Kurung siku tidak tertutup")
            token.append(TokenSMILES("atom", smiles[i + 1:j]))
            i = j + 1
        elif c in SUBSET_ORGANIK:
            # dua huruf: Cl / Br
            if c in "ClBr" and i + 1 < n and smiles[i + 1] in "lr" and smiles[i:i + 2] in ("Cl", "Br"):
                token.append(TokenSMILES("atom", smiles[i:i + 2]))
                i += 2
            elif c in "BCNOPSFI":
                token.append(TokenSMILES("atom", c))
                i += 1
            elif c in "bcnops":
                token.append(TokenSMILES("aromatik", c.upper()))
                i += 1
            else:
                raise ValueError(f"Karakter SMILES tidak dikenal: {c!r}")
        else:
            raise ValueError(f"Karakter SMILES tidak dikenal: {c!r}")
    return token


def _urai_atom_berkurung(isi: str) -> Tuple[str, int, int]:
    """Uraikan isi ``[Ulabelhitung+-]`` menjadi (unsur, jumlah_implicit_H, muatan)."""
    muatan = 0
    isi2 = isi
    # muatan di akhir: +, -, ++, +2, -2
    k = len(isi2) - 1
    while k >= 0 and isi2[k] in "+-":
        k -= 1
    if k != len(isi2) - 1:
        kepala, ekor = isi2[:k + 1], isi2[k + 1:]
        tanda = 1 if ekor[0] == "+" else -1
        angka = ekor[1:] if len(ekor) > 1 and ekor[1:].isdigit() else str(len(ekor))
        muatan = tanda * int(angka)
        isi2 = kepala
    # jumlah H implisit di awal/di tengah, mis. [nH] atau [CH3]
    jumlah_h = 0
    simbol = isi2
    if "H" in isi2:
        pos = isi2.index("H")
        simbol = isi2[:pos]
        sisa = isi2[pos + 1:]
        jumlah_h = int(sisa) if sisa.isdigit() else (1 if sisa == "" else 0)
    return simbol, jumlah_h, muatan


def _graf_atom(smiles: str) -> List[Dict[str, Any]]:
    """Bangun graf atom sederhana dari SMILES: simpul = dict dengan kunci
    (simbol, h_eksplisit, aromatik, tetangga: List[Tuple[int, float]]).

    Orde ikatan: eksplisit (-, =, #, :) atau implisit (1.0; 1.5 bila kedua
    atom aromatik). Cabang '(' ')' ditangani dengan tumpukan.
    """
    token = tokenisasi_smiles(smiles)
    atom: List[Dict[str, Any]] = []
    tumpukan: List[int] = []  # indeks atom "terakhir" sebelum '('
    cincin: Dict[str, List[Any]] = {}  # label -> [indeks_atom, orde]
    orde_berikut: Optional[float] = None
    terakhir: Optional[int] = None
    peta_orde = {"-": 1.0, "=": 2.0, "#": 3.0, "$": 4.0, ":": 1.5, "/": 1.0, "\\": 1.0}
    for t in token:
        if t.jenis == "ikatan":
            orde_berikut = peta_orde.get(t.nilai, 1.0)
        elif t.jenis == "cabang":
            if t.nilai == "(":
                if terakhir is None:
                    raise ValueError(" '(' tanpa atom sebelumnya")
                tumpukan.append(terakhir)
            else:
                if not tumpukan:
                    raise ValueError(" ')' tanpa '(' pembuka")
                terakhir = tumpukan.pop()
        elif t.jenis == "titik":
            terakhir = None  # pemisah fragmen
        elif t.jenis in ("atom", "aromatik"):
            if t.jenis == "atom":
                simbol, h_eks, muatan = _urai_atom_berkurung(t.nilai)
                if simbol not in MASA_UNSUR:
                    # atom organik tanpa kurung (mis. "C" di dalam [C])
                    raise ValueError(f"Unsur tidak dikenal: {simbol!r}")
                aromatik = False
            else:
                simbol, h_eks, muatan = t.nilai, 0, 0
                aromatik = True
            atom.append({
                "simbol": simbol, "h": h_eks, "muatan": muatan,
                "aromatik": aromatik, "tetangga": [],
            })
            idx = len(atom) - 1
            if terakhir is not None:
                a, b = atom[terakhir], atom[idx]
                if orde_berikut is None:
                    orde = 1.5 if (a["aromatik"] and b["aromatik"]) else 1.0
                else:
                    orde = orde_berikut
                a["tetangga"].append((idx, orde))
                b["tetangga"].append((terakhir, orde))
            orde_berikut = None
            terakhir = idx
        elif t.jenis == "cincin":
            if terakhir is None:
                raise ValueError("Label cincin tanpa atom sebelumnya")
            if t.nilai in cincin:
                awal, o = cincin.pop(t.nilai)
                if o is not None:
                    orde = o
                elif orde_berikut is not None:
                    orde = orde_berikut
                else:
                    orde = 1.5 if (atom[awal]["aromatik"] and atom[terakhir]["aromatik"]) else 1.0
                if awal != terakhir:
                    atom[awal]["tetangga"].append((terakhir, orde))
                    atom[terakhir]["tetangga"].append((awal, orde))
            else:
                cincin[t.nilai] = [terakhir, orde_berikut]
            orde_berikut = None
    return atom


def rumus_molekul(smiles: str) -> Dict[str, int]:
    """Hitung rumus molekul (termasuk H implisit) dari SMILES sederhana.

    H implisit = valensi default - jumlah orde ikatan; ikatan aromatik
    berorde 1.5 sehingga benzena -> C6H6, dan etanol CCO -> C2H6O.
    """
    atom = _graf_atom(smiles)
    jumlah: Dict[str, int] = {}
    for a in atom:
        jumlah[a["simbol"]] = jumlah.get(a["simbol"], 0) + 1
        val = VALENSI.get(a["simbol"])
        if a["h"]:
            jumlah["H"] = jumlah.get("H", 0) + a["h"]
        elif val is not None and a["muatan"] == 0:
            total = sum(o for _t, o in a["tetangga"])
            sisa = max(0, int(round(val - total)))
            if sisa:
                jumlah["H"] = jumlah.get("H", 0) + sisa
    return {k: v for k, v in jumlah.items() if v}


def berat_molekul(smiles: str) -> float:
    """Berat molekul rata-rata (g/mol) dari SMILES."""
    rumus = rumus_molekul(smiles)
    return sum(MASA_UNSUR.get(sym, 0.0) * n for sym, n in rumus.items())


def hitung_atom_berat(smiles: str) -> int:
    """Jumlah atom berat (non-hidrogen) — Heavy Atom Count (HAC)."""
    rumus = rumus_molekul(smiles)
    return sum(n for sym, n in rumus.items() if sym != "H")


def jumlah_cincin(smiles: str) -> int:
    """Jumlah pasangan ikatan cincin dari notasi penutup (termasuk %NN)."""
    token = tokenisasi_smiles(smiles)
    terbuka: Dict[str, int] = {}
    pasangan = 0
    for t in token:
        if t.jenis == "cincin":
            if t.nilai in terbuka:
                pasangan += 1
                del terbuka[t.nilai]
            else:
                terbuka[t.nilai] = 1
    return pasangan


def logp_lite(smiles: str) -> float:
    """Perkiraan logP memakai konstanta fragmen atomar sederhana.

    Akurat hanya untuk molekul kecil netral; cukup untuk penyaringan kasar
    (screening) kandidat ligan, bukan untuk laporan regulasi.
    """
    rumus = rumus_molekul(smiles)
    nilai = 0.0
    for sym, n in rumus.items():
        nilai += FRAGMEN_LOGP.get(sym, 0.1) * n
    # deteksi aromatisitas: ada token aromatik -> beri bonus cincin
    if any(t.jenis == "aromatik" for t in tokenisasi_smiles(smiles)):
        nilai += BONUS_CINCIN_AROMATIK
    return round(nilai, 3)


def donor_akseptor_h(smiles: str) -> Tuple[int, int]:
    """Perkiraan (donor H, akseptor H) kasar: N/O dihitung akseptor;
    kehadiran O-H / N-H (ada O/N plus H cukup) dihitung donor."""
    rumus = rumus_molekul(smiles)
    n_o = rumus.get("O", 0) + rumus.get("N", 0)
    donor = 0
    if rumus.get("O", 0) and rumus.get("H", 0):
        donor += 1  # minimal satu -OH jika ada O dan H
    if rumus.get("N", 0) and rumus.get("H", 0) >= 2:
        donor += 1
    return donor, n_o


def cek_lipinski(smiles: str) -> Dict[str, Any]:
    """Cek aturan Lipinski of Five (Ro5) versi ringkas."""
    mw = berat_molekul(smiles)
    lp = logp_lite(smiles)
    hbd, hba = donor_akseptor_h(smiles)
    pelanggaran = []
    if mw > 500:
        pelanggaran.append("MW>500")
    if lp > 5:
        pelanggaran.append("logP>5")
    if hbd > 5:
        pelanggaran.append("HBD>5")
    if hba > 10:
        pelanggaran.append("HBA>10")
    return {
        "mw": round(mw, 2), "logp": lp, "hbd": hbd, "hba": hba,
        "lolos": len(pelanggaran) == 0, "pelanggaran": pelanggaran,
    }


# ---------------------------------------------------------------- fasad RDKit
def _rdkit() -> Any:
    """Impor RDKit secara lazy. Hint: pip install rdkit"""
    try:
        from rdkit import Chem  # type: ignore
        return Chem
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "RDKit tidak terpasang. Pasang dengan: pip install rdkit"
        ) from exc


def rdkit_mol(smiles: str):
    """Mol RDKit dari SMILES (lazy import)."""
    Chem = _rdkit()
    return Chem.MolFromSmiles(smiles)


def rdkit_deskriptor(smiles: str) -> Dict[str, float]:
    """Deskriptor RDKit (MolWt, MolLogP, TPSA, NumHDonors, NumHAcceptors)."""
    Chem = _rdkit()
    from rdkit.Chem import Descriptors, rdMolDescriptors  # type: ignore
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES tidak valid untuk RDKit: {smiles}")
    return {
        "MolWt": Descriptors.MolWt(mol),
        "MolLogP": Descriptors.MolLogP(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "NumHDonors": rdMolDescriptors.CalcNumHBD(mol),
        "NumHAcceptors": rdMolDescriptors.CalcNumHBA(mol),
    }


def tanimoto(smiles_a: str, smiles_b: str) -> float:
    """Kemiripan Tanimoto fingerprint Morgan (radius 2) antar dua SMILES."""
    try:
        from rdkit import Chem, DataStructs  # type: ignore
        from rdkit.Chem import AllChem  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Butuh RDKit: pip install rdkit") from exc
    ma, mb = Chem.MolFromSmiles(smiles_a), Chem.MolFromSmiles(smiles_b)
    if ma is None or mb is None:
        raise ValueError("SMILES tidak valid")
    fa = AllChem.GetMorganFingerprintAsBitVect(ma, 2, 2048)
    fb = AllChem.GetMorganFingerprintAsBitVect(mb, 2, 2048)
    return DataStructs.TanimotoSimilarity(fa, fb)


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul chem (tanpa dependensi pihak ketiga)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        tok = tokenisasi_smiles("CC(=O)Oc1ccccc1C(=O)O")
        atom = [t for t in tok if t.jenis in ("atom", "aromatik")]
        return len(tok) > 10 and len(atom) == 13, f"{len(tok)} token, {len(atom)} atom"
    tambah("chem.tokenizer", _t1)

    def _t2():
        re_, rb = rumus_molekul("CCO"), rumus_molekul("c1ccccc1")
        ok = (re_.get("C") == 2 and re_.get("H") == 6 and re_.get("O") == 1
              and rb.get("C") == 6 and rb.get("H") == 6)
        return ok, f"etanol={re_}, benzena={rb}"
    tambah("chem.formula", _t2)

    def _t4():
        mw = berat_molekul("CC(=O)Oc1ccccc1C(=O)O")
        return abs(mw - 180.16) < 0.35, f"MW={mw:.2f} (harapan ~180.16)"
    tambah("chem.mw_aspirin", _t4)

    def _t5():
        nc = jumlah_cincin("c1ccccc1C%10N%10")
        hac = hitung_atom_berat("CCO")
        lpe, lpb = logp_lite("CCO"), logp_lite("c1ccccc1")
        ok = nc == 2 and hac == 3 and lpe < 0 < lpb
        return ok, f"cincin={nc}, HAC={hac}, logP etanol={lpe}, benzena={lpb}"
    tambah("chem.cincin_hac_logp", _t5)

    def _t7():
        c = cek_lipinski("CCO")
        return c["lolos"] and c["mw"] < 100, c
    tambah("chem.lipinski", _t7)

    def _t8():
        tokenisasi_smiles("C1CC%10CCC%101")
        return True, "notasi %NN ok"
    tambah("chem.ring_pct", _t8)
    return hasil

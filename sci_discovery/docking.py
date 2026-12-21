"""
Docking molekular & estimasi afinitas ikatan (AutoDock Vina CLI).

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.5: Molecular Docking & Binding Affinity Estimator
(AutoDock Vina CLI).

- Pembungkus (wrapper) CLI AutoDock Vina: menulis file konfigurasi pdbqt,
  menghitung kotak pencarian (center/size) dari seleksi reseptor PDB,
  menjalankan proses, dan mengurai tabel afinitas output.
- Bagian murni: cek Lipinski Ro5, perkiraan logS (varian ESOL-Delaney),
  peringkat hasil docking.
- Eksekusi Vina hanya terjadi saat fungsi dipanggil (butuh biner `vina`
  terpasang di PATH; tidak ada dependensi Python pihak ketiga).
"""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .chem import berat_molekul, cek_lipinski, logp_lite

# massa & jumlah rotasi bebas dihitung ringkas; konstanta ESOL (Delaney 2004):
# logS = 0.16 - 0.63 logP - 0.0062 MW + 0.066 RB - 0.74 AP
KOEF_ESOL = {"intersep": 0.16, "logp": -0.63, "mw": -0.0062, "rb": 0.066, "ap": -0.74}


@dataclass
class KotakDocking:
    """Kotak pencarian docking Vina (pusat + ukuran, Å)."""
    pusat_x: float
    pusat_y: float
    pusat_z: float
    ukuran_x: float = 22.5
    ukuran_y: float = 22.5
    ukuran_z: float = 22.5

    def ke_konfigurasi(self) -> Dict[str, float]:
        return {
            "center_x": self.pusat_x, "center_y": self.pusat_y,
            "center_z": self.pusat_z, "size_x": self.ukuran_x,
            "size_y": self.ukuran_y, "size_z": self.ukuran_z,
        }


@dataclass
class HasilDocking:
    """Satu mode hasil Vina (afinitas kcal/mol + RMSD terhadap mode terbaik)."""
    mode: int
    afinitas: float
    rmsd_lb: float
    rmsd_ub: float


def kotak_dari_pdb(teks_pdb: str, padding: float = 8.0,
                   rantai: Optional[str] = None,
                   residu_rentang: Optional[Tuple[int, int]] = None
                   ) -> KotakDocking:
    """Hitung bounding box saku pengikat dari seleksi rekaman ATOM PDB.

    padding = margin (Å) di tiap sisi; rantai dan rentang residu opsional
    untuk mempersempit ke saku pengikat.
    """
    xs, ys, zs = [], [], []
    for baris in teks_pdb.splitlines():
        if not baris.startswith(("ATOM", "HETATM")):
            continue
        if rantai and len(baris) > 21 and baris[21].strip() != rantai:
            continue
        if residu_rentang:
            try:
                nomor = int(baris[22:26])
            except ValueError:
                continue
            if not (residu_rentang[0] <= nomor <= residu_rentang[1]):
                continue
        try:
            xs.append(float(baris[30:38]))
            ys.append(float(baris[38:46]))
            zs.append(float(baris[46:54]))
        except ValueError:
            continue
    if not xs:
        raise ValueError("Tidak ada atom yang cocok dengan seleksi reseptor")
    return KotakDocking(
        pusat_x=round((min(xs) + max(xs)) / 2.0, 3),
        pusat_y=round((min(ys) + max(ys)) / 2.0, 3),
        pusat_z=round((min(zs) + max(zs)) / 2.0, 3),
        ukuran_x=round(max(4.0, max(xs) - min(xs) + 2 * padding), 3),
        ukuran_y=round(max(4.0, max(ys) - min(ys) + 2 * padding), 3),
        ukuran_z=round(max(4.0, max(zs) - min(zs) + 2 * padding), 3),
    )


def tulis_konfigurasi_vina(path: Path, reseptor: str, ligan: str,
                           kotak: KotakDocking, seed: int = 42,
                           mode: int = 9, exhaustiveness: int = 8,
                           keluaran: Optional[str] = None) -> Path:
    """Tulis file konfigurasi Vina (.conf) dari parameter kotak."""
    keluaran = keluaran or (str(path).rsplit(".", 1)[0] + "_out.pdbqt")
    baris = [
        f"receptor = {reseptor}", f"ligand = {ligan}",
        f"out = {keluaran}", f"seed = {seed}",
        f"num_modes = {mode}", f"exhaustiveness = {exhaustiveness}",
    ]
    for k, v in kotak.ke_konfigurasi().items():
        baris.append(f"{k} = {v}")
    path.write_text("\n".join(baris) + "\n", encoding="utf-8")
    return path


def jalankan_vina(konfigurasi: Path, biner: str = "vina",
                  timeout: int = 600) -> str:
    """Jalankan `vina --config <file>` lewat subprocess; return stdout.

    Biner Vina harus tersedia (conda install autodock-vina / apt). Tidak
    ada import pihak ketiga — hanya subprocess stdlib.
    """
    if shutil.which(biner) is None:
        raise FileNotFoundError(
            f"Biner {biner!r} tidak ditemukan di PATH. Pasang AutoDock Vina "
            "(mis. `conda install -c conda-forge autodock-vina`).")
    proses = subprocess.run(
        [biner, "--config", str(konfigurasi)],
        capture_output=True, text=True, timeout=timeout)
    if proses.returncode != 0:
        raise RuntimeError(f"Vina gagal (rc={proses.returncode}): {proses.stderr[:400]}")
    return proses.stdout


def parse_output_vina(stdout: str) -> List[HasilDocking]:
    """Parse tabel mode/afinitas/rmsd dari stdout Vina.

    Contoh baris: ` 1        -8.3        0.000      0.000`
    """
    hasil: List[HasilDocking] = []
    for baris in stdout.splitlines():
        bagian = baris.split()
        if len(bagian) == 4 and bagian[0].isdigit():
            try:
                hasil.append(HasilDocking(
                    mode=int(bagian[0]), afinitas=float(bagian[1]),
                    rmsd_lb=float(bagian[2]), rmsd_ub=float(bagian[3])))
            except ValueError:
                continue
    return hasil


# ------------------------------------------------- scoring murni (pre-docking)
def perkiraan_logs(smiles: str, rotasi_bebebas: int = 0,
                   pola_aromatik: int = 0) -> Dict[str, float]:
    """Perkiraan logS (mol/L) memakai regresi ESOL-Delaney.

    Parameter: logP (dari chem.logp_lite), MW, rotasi bebas (RB), dan jumlah
    cincin aromatik (AP) sebagai proksi inikator aromatik.
    """
    mw = berat_molekul(smiles)
    lp = logp_lite(smiles)
    nilai = (KOEF_ESOL["intersep"] + KOEF_ESOL["logp"] * lp
             + KOEF_ESOL["mw"] * mw + KOEF_ESOL["rb"] * rotasi_bebebas
             + KOEF_ESOL["ap"] * pola_aromatik)
    return {"logS": round(nilai, 3), "mg_ml": round((10 ** nilai) * mw * 1e3, 4),
            "logp": lp, "mw": round(mw, 2)}


def skor_druglikeness(smiles: str) -> Dict[str, Any]:
    """Gabungan Ro5 Lipinski + ESOL logS + LE-lite peringkat kandidat ligan."""
    ro5 = cek_lipinski(smiles)
    solub = perkiraan_logs(smiles)
    # skor agregat 0-1: proporsi kriteria yang lolos
    kriteria = [
        ro5["mw"] <= 500, ro5["logp"] <= 5, ro5["hbd"] <= 5,
        ro5["hba"] <= 10, solub["logS"] > -6,
    ]
    skor = sum(kriteria) / len(kriteria)
    return {"smiles": smiles, "ro5": ro5, "solubilitas": solub,
            "skor": round(skor, 3), "lolos": skor >= 0.8}


def peringkat_hasil(hasil: List[HasilDocking], afinitas_maks: float = -5.0
                    ) -> List[HasilDocking]:
    """Urutkan mode docking dari afinitas terbaik (paling negatif)."""
    urut = sorted(hasil, key=lambda h: h.afinitas)
    return [h for h in urut if h.afinitas <= afinitas_maks] or urut


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul docking (murni — tanpa menjalankan biner Vina)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    PDB_MINI = "\n".join(
        f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    "
        f"{10.0 + i:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C"
        for i in range(5))

    def _t1():
        k = kotak_dari_pdb(PDB_MINI, padding=8.0)
        # atom x = 10..14 -> pusat 12, ukuran 4 + 16 = 20
        ok = (abs(k.pusat_x - 12.0) < 1e-6 and abs(k.ukuran_x - 20.0) < 1e-6
              and abs(k.ukuran_y - 16.0) < 1e-6)
        return ok, f"pusat=({k.pusat_x},{k.pusat_y},{k.pusat_z}) ukuran={k.ukuran_x}"
    tambah("docking.kotak_dari_pdb", _t1)

    def _t2():
        import tempfile, os
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "docking.conf"
            tulis_konfigurasi_vina(p, "rec.pdbqt", "lig.pdbqt",
                                   KotakDocking(0, 0, 0), seed=7)
            isi = p.read_text()
        return ("receptor = rec.pdbqt" in isi and "center_x = 0" in isi
                and "seed = 7" in isi), isi.splitlines()[0]
    tambah("docking.konfigurasi", _t2)

    def _t3():
        contoh = ("mode | affinity | dist from best mode\n"
                  "     (kcal/mol) | rmsd l.b.| rmsd u.b.\n"
                  "-----+----------+----------+----------\n"
                  "   1       -8.6      0.000      0.000\n"
                  "   2       -7.9      1.842      2.471\n"
                  "   3       -7.1      3.012      4.220\n")
        hs = parse_output_vina(contoh)
        return (len(hs) == 3 and hs[0].afinitas == -8.6 and hs[2].mode == 3), hs[:2]
    tambah("docking.parse_output", _t3)

    def _t4():
        s = perkiraan_logs("CCO", rotasi_bebebas=0, pola_aromatik=0)
        # etanol logS sebenarnya ~ -0.3 hingga -0.1; ESOL-lite harus dekat
        return -1.5 < s["logS"] < 0.5, s
    tambah("docking.perkiraan_logs", _t4)

    def _t5():
        sk = skor_druglikeness("CC(=O)Oc1ccccc1C(=O)O")
        return sk["lolos"] and sk["skor"] >= 0.8, f"skor={sk['skor']}"
    tambah("docking.druglikeness", _t5)

    def _t6():
        hs = [HasilDocking(1, -6.5, 0, 0), HasilDocking(2, -9.1, 1.2, 1.9),
              HasilDocking(3, -5.5, 3.0, 4.0)]
        urut = peringkat_hasil(hs)
        return [h.mode for h in urut][:2] == [2, 1], [(h.mode, h.afinitas) for h in urut]
    tambah("docking.peringkat", _t6)
    return hasil

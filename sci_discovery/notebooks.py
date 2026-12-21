"""
Pengemas notebook reproducible (Jupyter .ipynb & Quarto .qmd).

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.15: Reproducible Jupyter / Quarto Scientific Notebook
Packager.

- Pembangun .ipynb nbformat v4 minimal-valid (metadata kernelspec/language_info
  dasar, sel markdown & kode, eksekusi = null, output kosong).
- Generator Quarto .qmd dengan header YAML + sel eksekusi.
- Snapshot lingkungan (versi Python + daftar paket via importlib.metadata).
- Eksekusi notebook lewat `jupyter nbconvert` (lazy subprocess; hint install).
- Manifest provenance: daftar file + SHA-256 + parameter + timestamp.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# --------------------------------------------------------------- .ipynb v4
def sel_markdown(teks: str) -> Dict[str, Any]:
    """Sel markdown nbformat v4."""
    return {"cell_type": "markdown", "metadata": {},
            "source": teks.splitlines(keepends=True)}


def sel_kode(kode: str) -> Dict[str, Any]:
    """Sel kode nbformat v4 (belum dieksekusi)."""
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": kode.splitlines(keepends=True)}


def bangun_ipynb(sel: List[Dict[str, Any]], kernel: str = "python3",
                 judul: str = "Analisis") -> Dict[str, Any]:
    """Bangun dokumen .ipynv v4 minimal yang valid (nbformat 4.x).

    Field wajib: nbformat=4, nbformat_minor=5, metadata.kernelspec,
    dan metadata.language_info minimal; tiap sel butuh cell_type + source.
    """
    return {
        "cells": sel,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": kernel},
            "language_info": {"name": "python", "version": sys.version.split()[0],
                              "mimetype": "text/x-python",
                              "file_extension": ".py"},
            "title": judul,
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def tulis_ipynb(path: Path, sel: List[Dict[str, Any]],
                kernel: str = "python3", judul: str = "Analisis") -> Path:
    """Tulis file .ipynb (JSON indent=1 seperti gaya nbformat)."""
    nb = bangun_ipynb(sel, kernel=kernel, judul=judul)
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def muat_ipynb(path: Path) -> Dict[str, Any]:
    """Muat & validasi ringan struktur .ipynb (nbformat 4)."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    if nb.get("nbformat") != 4:
        raise ValueError(f"nbformat harus 4, dapat {nb.get('nbformat')!r}")
    for i, sel in enumerate(nb.get("cells", [])):
        if sel.get("cell_type") not in ("markdown", "code", "raw"):
            raise ValueError(f"Sel {i}: cell_type tidak dikenal")
        if not isinstance(sel.get("source", []), (list, str)):
            raise ValueError(f"Sel {i}: source tidak valid")
    return nb


# ----------------------------------------------------------------- Quarto
def bangun_qmd(judul: str, penulis: str = "AI-Swarm Agent",
               sel: Optional[List[Tuple[str, str]]] = None,
               engine: str = "jupyter", eksekusi: bool = False) -> str:
    """Generator dokumen Quarto .qmd (YAML header + sel markdown/kode)."""
    yaml = [
        "---",
        f'title: "{judul}"',
        f'author: "{penulis}"',
        f'date: "{datetime.date.today().isoformat()}"',
        f"engine: {engine}",
        f"execute: {str(eksekusi).lower()}",
        "format:",
        "  html:",
        "    theme: cosmo",
        "    toc: true",
        "    code-fold: true",
        "---",
        "",
    ]
    isi: List[str] = list(yaml)
    for jenis, teks in (sel or []):
        if jenis == "md":
            isi += [teks, ""]
        elif jenis == "py":
            isi += ["```{python}", teks, "```", ""]
    return "\n".join(isi)


# ------------------------------------------------------ snapshot lingkungan
def snapshot_lingkungan(paket: Optional[List[str]] = None) -> Dict[str, Any]:
    """Snapshot lingkungan: versi Python + versi paket via importlib.metadata.

    Tidak memanggil pip (aman & cepat); paket tak terpasang ditandai None.
    """
    import importlib.metadata as im
    target = paket or ["rdkit", "biopython", "pymatgen", "numpy", "scipy",
                       "pandas", "matplotlib", "jupyter", "quarto"]
    versi: Dict[str, Optional[str]] = {}
    for nama in target:
        try:
            versi[nama] = im.version(nama)
        except im.PackageNotFoundError:
            versi[nama] = None
    return {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "paket": versi,
        "dibuat": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def tulis_requirements(path: Path, tambahan: Optional[List[str]] = None) -> Path:
    """Tulis requirements.txt dari snapshot (hanya paket yang terpasang)."""
    snap = snapshot_lingkungan()
    baris = [f"# snapshot {snap['dibuat']} — python {snap['python']}", ""]
    for nama, v in sorted(snap["paket"].items()):
        if v:
            baris.append(f"{nama}=={v}")
    for ekstra in (tambahan or []):
        baris.append(ekstra)
    path.write_text("\n".join(baris) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------ eksekusi lazy
def jalankan_ipynb(path_nb: Path, timeout: int = 300,
                   sejajar: bool = False) -> Path:
    """Eksekusi notebook via `jupyter nbconvert --execute` (lazy subprocess).

    Butuh paket jupyter/nbclient: pip install jupyter nbclient
    """
    if sejajar:
        raise NotImplementedError("Eksekusi paralel belum didukung")
    out = path_nb.with_suffix("").as_posix() + "_executed.ipynb"
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
           "--execute", "--output", out, str(path_nb)]
    try:
        proses = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=timeout)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "jupyter tidak tersedia. Pasang dengan: pip install jupyter nbclient"
        ) from exc
    if proses.returncode != 0:
        raise RuntimeError(f"Eksekusi gagal: {proses.stderr[:400]}")
    return Path(out)


# ------------------------------------------------------------- provenance
def hash_sha256(path: Path) -> str:
    """SHA-256 file (stream, hemat memori)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(65536), b""):
            h.update(blok)
    return h.hexdigest()


def manifest_provenance(berkas: List[Path], parameter: Optional[Dict[str, Any]] = None,
                        catatan: str = "") -> Dict[str, Any]:
    """Manifest provenance: hash seluruh artefak + parameter + waktu."""
    daftar = []
    for b in berkas:
        p = Path(b)
        daftar.append({
            "file": p.name, "ukuran_byte": p.stat().st_size if p.exists() else 0,
            "sha256": hash_sha256(p) if p.exists() else None,
            "ekstensi": p.suffix,
        })
    return {
        "waktu_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"),
        "python": sys.version.split()[0],
        "parameter": parameter or {},
        "catatan": catatan,
        "berkas": daftar,
        "environment": snapshot_lingkungan(paket=["rdkit", "biopython", "numpy"]),
    }


def tulis_manifest(path: Path, berkas: List[Path],
                   parameter: Optional[Dict[str, Any]] = None) -> Path:
    """Tulis manifest provenance sebagai JSON."""
    data = manifest_provenance(berkas, parameter)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def paket_notebook(nama: str, sel: List[Tuple[str, str]],
                   direktori: Path, parameter: Optional[Dict[str, Any]] = None,
                   data_files: Optional[List[Path]] = None) -> Dict[str, Path]:
    """Paket lengkap: .ipynb + .qmd + requirements + manifest provenance."""
    direktori.mkdir(parents=True, exist_ok=True)
    sel_nb = []
    for jenis, teks in sel:
        sel_nb.append(sel_markdown(teks) if jenis == "md" else sel_kode(teks))
    p_nb = tulis_ipynb(direktori / f"{nama}.ipynb", sel_nb, judul=nama)
    qmd = bangun_qmd(nama, sel=sel)
    p_qmd = direktori / f"{nama}.qmd"
    p_qmd.write_text(qmd, encoding="utf-8")
    p_req = tulis_requirements(direktori / "requirements_snapshot.txt")
    artefak = [p_nb, p_qmd, p_req] + [Path(d) for d in (data_files or [])]
    p_man = tulis_manifest(direktori / "provenance.json", artefak,
                           parameter={"nama": nama, **(parameter or {})})
    return {"ipynb": p_nb, "qmd": p_qmd, "requirements": p_req,
            "manifest": p_man}


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul notebooks (murni — tanpa menjalankan jupyter)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        nb = bangun_ipynb([sel_markdown("# Halo"), sel_kode("x = 1 + 1\nx")])
        ok = (nb["nbformat"] == 4 and len(nb["cells"]) == 2
              and nb["cells"][1]["execution_count"] is None
              and nb["cells"][1]["outputs"] == []
              and nb["metadata"]["kernelspec"]["name"] == "python3")
        return ok, f"{len(nb['cells'])} sel, nbformat={nb['nbformat']}.{nb['nbformat_minor']}"
    tambah("notebooks.bangun_ipynb", _t1)

    def _t2():
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = tulis_ipynb(Path(td) / "uji.ipynb",
                            [sel_markdown("# Uji"), sel_kode("print(1)")])
            nb = muat_ipynb(p)
            ok = nb["nbformat"] == 4 and nb["cells"][0]["cell_type"] == "markdown"
            return ok, f"file {p.name} valid, {len(nb['cells'])} sel"
    tambah("notebooks.tulis_muat", _t2)

    def _t3():
        # JSON yang dihasilkan harus bisa dibaca & strukturnya round-trip
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = tulis_ipynb(Path(td) / "rt.ipynb", [sel_kode("a=42\na")])
            raw = json.loads(p.read_text(encoding="utf-8"))
            ok = raw["cells"][0]["source"] == ["a=42\n", "a"]
            return ok, f"source={raw['cells'][0]['source']}"
    tambah("notebooks.roundtrip_source", _t3)

    def _t4():
        qmd = bangun_qmd("Uji Reproduksi", sel=[("md", "Halo"), ("py", "print(2)")])
        ok = (qmd.startswith("---") and 'title: "Uji Reproduksi"' in qmd
              and "```{python}" in qmd and "print(2)" in qmd
              and "engine: jupyter" in qmd)
        return ok, f"{len(qmd)} byte, header YAML + {qmd.count('```')} fence"
    tambah("notebooks.bangun_qmd", _t4)

    def _t5():
        snap = snapshot_lingkungan(paket=["json", "sys", "paket_tidak_ada_xyz"])
        ok = (snap["python"] == sys.version.split()[0]
              and snap["paket"]["paket_tidak_ada_xyz"] is None)
        return ok, f"python={snap['python']}, paket terdeteksi: " + \
            str([k for k, v in snap["paket"].items() if v])
    tambah("notebooks.snapshot_lingkungan", _t5)

    def _t6():
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            keluar = paket_notebook(
                "eksperimen", [("md", "# Judul"), ("py", "hasil = 6*7\nhasil")],
                Path(td), parameter={"seed": 42})
            man = json.loads(keluar["manifest"].read_text(encoding="utf-8"))
            ok = (all(p.exists() for p in keluar.values())
                  and len(man["berkas"]) == 3
                  and all(b["sha256"] for b in man["berkas"])
                  and man["parameter"]["seed"] == 42)
            return ok, f"artefak: {sorted(p.name for p in keluar.values())}"
    tambah("notebooks.paket_lengkap", _t6)

    def _t7():
        # hash deterministik & sensitif konten
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "data.txt"
            p.write_text("isi-awal", encoding="utf-8")
            h1 = hash_sha256(p)
            p.write_text("isi-diubah", encoding="utf-8")
            h2 = hash_sha256(p)
            return h1 != h2 and len(h1) == 64, f"{h1[:12]}... != {h2[:12]}..."
    tambah("notebooks.sha256", _t7)
    return hasil

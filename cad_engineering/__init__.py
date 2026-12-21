"""
cad_engineering — Rencana Upgrade Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation)

Paket library CAD/CAE lengkap untuk kilo-swarm. Matematika inti MURNI PYTHON
(mesh, proyeksi, kinematika, irisan penampang, FEA truss, PNG/PPM/SVG/DXF
writer); binary eksternal (OpenSCAD, KiCad, ngspice, CalculiX, OpenFOAM,
PrusaSlicer, CadQuery) dibungkus CLI lengkap dengan mode dry-run, sehingga
SMOKE lulus TANPA dependensi pihak-ketiga dan tanpa jaringan.

Cakupan teknik (lihat modul terkait untuk detail):
- Teknik 6.1  views.py         : Automated Multi-View Orthographic Rendering
- Teknik 6.2  parametric.py    : Code-First Parametric CAD Generation
- Teknik 6.3  drawing.py       : Headless 3D-to-2D Technical Drawing Projection
- Teknik 6.4  pcb.py           : PCB Schematic & Netlist Synthesis
- Teknik 6.5  verification.py  : Automated DRC Feedback Loop
- Teknik 6.6  solvers.py       : Headless FEA & CFD Solver Integration
- Teknik 6.7  mesh_analysis.py : Point-Cloud & Mesh Topology Inspection
- Teknik 6.8  maps.py          : Depth-Map & Normal-Map Conditioning
- Teknik 6.9  optimization.py  : Parametric Sweep Optimization
- Teknik 6.10 pipeline.py      : STEP/STL Asset Pipeline
- Teknik 6.11 verification.py  : SPICE Circuit Simulation Loop
- Teknik 6.12 slicer.py        : 3D Print Slicer & Overhang Analysis
- Teknik 6.13 mesh_analysis.py : Cross-Sectional Slicing Render
- Teknik 6.14 bom.py           : BOM & Component Sourcing Matcher
- Teknik 6.15 kinematics.py    : Kinematic & Collision Assembly Verification

GATE (kebijakan pemilik, .kilo/rules/swarm-v10-agent-parity.md bagian 3):
fitur 3D default MATI — SWARM_DISABLE_3D default "1". Setiap entry point publik
dihias @require_cad dan mengembalikan payload error standar saat gate mati.
SMOKE() membuka gate sementara (SWARM_DISABLE_3D=0, dipulihkan sesudahnya)
agar logika nyata ikut teruji.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Gate 3D — kebijakan pemilik (default MATI)
# ---------------------------------------------------------------------------
GATE_ENV = "SWARM_DISABLE_3D"
GATE_ERROR = "fitur 3D/CAD dimatikan sementara (kebijakan pemilik)"
GATE_HINT = ("nyalakan via swarm_features {action:'set', name:'3d', enabled:true} "
             "atau set SWARM_DISABLE_3D=0")


def cad_enabled() -> bool:
    """True hanya bila SWARM_DISABLE_3D == "0" (default "1" = dimatikan)."""
    return os.environ.get(GATE_ENV, "1") == "0"


def disabled_payload() -> Dict[str, str]:
    """Payload error standar yang dikembalikan semua entry point saat gate mati."""
    return {"error": GATE_ERROR, "hint": GATE_HINT}


def _cek_gate() -> Optional[Dict[str, str]]:
    """None bila gate aktif; payload error bila mati (helper internal modul)."""
    return None if cad_enabled() else disabled_payload()


def require_cad(fn: Callable) -> Callable:
    """Dekorator entry point: kembalikan payload error bila gate 3D mati."""
    @wraps(fn)
    def _bungkus(*args: Any, **kwargs: Any) -> Any:
        if not cad_enabled():
            return disabled_payload()
        return fn(*args, **kwargs)
    return _bungkus


@contextmanager
def gate_open() -> Iterator[None]:
    """Buka gate 3D sementara (dipakai SMOKE); pulihkan nilai lama di akhir."""
    lama = os.environ.get(GATE_ENV)
    os.environ[GATE_ENV] = "0"
    try:
        yield
    finally:
        if lama is None:
            os.environ.pop(GATE_ENV, None)
        else:
            os.environ[GATE_ENV] = lama


# ---------------------------------------------------------------------------
# Impor submodul — sengaja DI BAWAH definisi gate supaya `from . import ...`
# di dalam submodul selalu menemukan nama gate yang sudah terdefinisi.
# ---------------------------------------------------------------------------
from . import mesh_core as mesh_core          # noqa: E402
from . import views as views                  # noqa: E402
from . import parametric as parametric        # noqa: E402
from . import drawing as drawing              # noqa: E402
from . import pcb as pcb                      # noqa: E402
from . import verification as verification    # noqa: E402
from . import solvers as solvers              # noqa: E402
from . import mesh_analysis as mesh_analysis  # noqa: E402
from . import maps as maps                    # noqa: E402
from . import optimization as optimization    # noqa: E402
from . import pipeline as pipeline            # noqa: E402
from . import slicer as slicer                # noqa: E402
from . import bom as bom                      # noqa: E402
from . import kinematics as kinematics        # noqa: E402

from .mesh_core import CUBE_OBJ, Mesh, box_mesh, unit_cube  # noqa: E402

_MODULE_SMOKES: Tuple[Callable[[], List[Tuple[str, bool, str]]], ...] = (
    mesh_core.SMOKE, views.SMOKE, parametric.SMOKE, drawing.SMOKE,
    pcb.SMOKE, verification.SMOKE, solvers.SMOKE, mesh_analysis.SMOKE,
    maps.SMOKE, optimization.SMOKE, pipeline.SMOKE, slicer.SMOKE,
    bom.SMOKE, kinematics.SMOKE,
)


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri paket: daftar (nama, lulus, detail).

    Bagian 1 menguji gate MATI (default) — entry point wajib mengembalikan
    payload error/hint kebijakan. Bagian 2 membuka gate sementara
    (SWARM_DISABLE_3D=0) lalu menjalankan SMOKE tiap modul sehingga
    logika nyata ikut teruji, lalu memulihkan lingkungan.
    """
    hasil: List[Tuple[str, bool, str]] = []

    # --- Bagian 1: gate mati (default) -----------------------------------
    tersimpan = os.environ.get(GATE_ENV)
    os.environ.pop(GATE_ENV, None)
    try:
        p1 = Mesh.from_obj(CUBE_OBJ)
        ok1 = isinstance(p1, dict) and p1 == disabled_payload()
        hasil.append(("gate.off.mesh_core", ok1, "payload error/hint kebijakan"))

        p2 = views.render_ascii(None, 8, 4, ["front"])  # gate dicek sebelum mesh
        ok2 = isinstance(p2, dict) and p2 == disabled_payload()
        hasil.append(("gate.off.views", ok2, "payload error/hint kebijakan"))

        p3 = solvers.solve_truss([], [], [], {})
        ok3 = isinstance(p3, dict) and p3 == disabled_payload()
        hasil.append(("gate.off.solvers", ok3, "payload error/hint kebijakan"))
    finally:
        if tersimpan is not None:
            os.environ[GATE_ENV] = tersimpan

    # --- Bagian 2: gate nyala sementara, logika nyata ikut teruji ---------
    with gate_open():
        for smoke in _MODULE_SMOKES:
            nama_modul = smoke.__module__
            try:
                hasil.extend(smoke())
            except Exception as exc:  # pragma: no cover - jaring pengaman
                hasil.append((f"{nama_modul}.CRASH", False, repr(exc)))
    return hasil


def _cli() -> int:
    """Entry `python3 -m cad_engineering`: cetak PASS/FAIL lalu ringkasan."""
    baris = SMOKE()
    lolos = sum(1 for _, ok, _ in baris if ok)
    for nama, ok, detail in baris:
        status = "PASS" if ok else "FAIL"
        print(f"{status} {nama} {detail}")
    print(f"SMOKE: {lolos}/{len(baris)} PASS")
    return 0 if lolos == len(baris) else 1


__all__ = [
    "GATE_ENV", "GATE_ERROR", "GATE_HINT",
    "cad_enabled", "disabled_payload", "require_cad", "gate_open",
    "SMOKE", "_cli",
    "CUBE_OBJ", "Mesh", "box_mesh", "unit_cube",
    "mesh_core", "views", "parametric", "drawing", "pcb", "verification",
    "solvers", "mesh_analysis", "maps", "optimization", "pipeline",
    "slicer", "bom", "kinematics",
]

__version__ = "1.0.0"

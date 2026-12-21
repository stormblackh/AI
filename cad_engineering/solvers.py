"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.6: Headless FEA & CFD Solver Integration.

FEA truss 2D — MURNI PYTHON (inti perhitungan):
- kekakuan elemen (transformasi kosinus), perakitan matriks global,
  syarat batas, penyelesaian eliminasi Gauss (pivoting parsial),
  pemulihan tegangan/reaksi per batang.
- writer .inp CalculiX + parser .dat; wrapper CalculixRunner (dry-run memakai
  solver murni di atas).

CFD OpenFOAM — generator direktori kasus:
- system/blockMeshDict (blok hex + boundary), constant/transportProperties,
  system/controlDict; wrapper OpenFOAMCase.run (dry-run default) +
  parser berkas probe.
"""
from __future__ import annotations

import math
import shutil
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import gate_open, require_cad

Node = Tuple[float, float]


# ---------------------------------------------------------------------------
# Aljabar linear kecil (eliminasi Gauss, pivoting parsial)
# ---------------------------------------------------------------------------
@require_cad
def solve_linear(A: List[List[float]], b: List[float]) -> List[float]:
    """Selesaikan A x = b (murni); ValueError bila singular."""
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(M[i][k]))
        if abs(M[p][k]) < 1e-12:
            raise ValueError("matriks singular (cek syarat batas)")
        M[k], M[p] = M[p], M[k]
        for i in range(k + 1, n):
            f = M[i][k] / M[k][k]
            if f == 0.0:
                continue
            for j in range(k, n + 1):
                M[i][j] -= f * M[k][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / M[i][i]
    return x


# ---------------------------------------------------------------------------
# FEA truss 2D murni
# ---------------------------------------------------------------------------
@dataclass
class TrussElement:
    a: int          # indeks node
    b: int
    E: float        # modulus (Pa / satuan konsisten)
    A: float        # luas penampang


@dataclass
class TrussResult:
    displacements: List[float]              # u per dof (2 per node)
    reactions: List[Tuple[int, float]]      # (dof, gaya reaksi) pada dof tertumpu
    bar_strain: List[float]
    bar_stress: List[float]
    bar_force: List[float]
    K: List[List[float]] = field(default_factory=list)


class Truss2D:
    """Solver truss 2D: kekakuan elemen → rakit → BC → Gauss → pemulihan."""

    def __init__(self, nodes: Sequence[Node], elements: Sequence[TrussElement]) -> None:
        self.nodes: List[Node] = list(nodes)
        self.elements: List[TrussElement] = list(elements)
        for el in self.elements:
            if not (0 <= el.a < len(self.nodes) and 0 <= el.b < len(self.nodes)):
                raise ValueError("indeks node elemen di luar jangkauan")
            if el.E <= 0 or el.A <= 0:
                raise ValueError("E dan A harus > 0")

    def L(self, el: TrussElement) -> float:
        return math.dist(self.nodes[el.a], self.nodes[el.b])

    def cs(self, el: TrussElement) -> Tuple[float, float]:
        dx = self.nodes[el.b][0] - self.nodes[el.a][0]
        dy = self.nodes[el.b][1] - self.nodes[el.a][1]
        L = math.hypot(dx, dy)
        if L < 1e-12:
            raise ValueError("elemen panjang nol")
        return dx / L, dy / L

    def element_stiffness(self, el: TrussElement) -> List[List[float]]:
        """Matriks kekakuan 4x4 elemen dalam kerangka global."""
        c, s = self.cs(el)
        k = el.E * el.A / self.L(el)
        cc, sc, ss = c * c, s * c, s * s
        return [[k * cc, k * sc, -k * cc, -k * sc],
                [k * sc, k * ss, -k * sc, -k * ss],
                [-k * cc, -k * sc, k * cc, k * sc],
                [-k * sc, -k * ss, k * sc, k * ss]]

    def K_global(self) -> List[List[float]]:
        n2 = 2 * len(self.nodes)
        K = [[0.0] * n2 for _ in range(n2)]
        for el in self.elements:
            ke = self.element_stiffness(el)
            peta = [2 * el.a, 2 * el.a + 1, 2 * el.b, 2 * el.b + 1]
            for i in range(4):
                for j in range(4):
                    K[peta[i]][peta[j]] += ke[i][j]
        return K

    def solve(self, fixed: Sequence[int], loads: Dict[int, float]) -> TrussResult:
        """fixed: dof tertumpu (u=0); loads: dof → gaya."""
        K = self.K_global()
        n2 = len(K)
        tetumpu = sorted(set(fixed))
        for d in tetumpu:
            if not (0 <= d < n2):
                raise ValueError("dof syarat batas di luar jangkauan")
        bebas = [d for d in range(n2) if d not in set(tetumpu)]
        f = [loads.get(d, 0.0) for d in bebas]
        Kff = [[K[i][j] for j in bebas] for i in bebas]
        uf = solve_linear(Kff, f)
        u = [0.0] * n2
        for d, val in zip(bebas, uf):
            u[d] = val
        # reaksi: r = (K u) pada dof tertumpu
        reaksi: List[Tuple[int, float]] = []
        for d in tetumpu:
            r = sum(K[d][j] * u[j] for j in range(n2))
            reaksi.append((d, r))
        regan: List[float] = []
        stres: List[float] = []
        gaya: List[float] = []
        for el in self.elements:
            c, s = self.cs(el)
            uz = (u[2 * el.b] - u[2 * el.a]) * c + (u[2 * el.b + 1] - u[2 * el.a + 1]) * s
            eps = uz / self.L(el)
            sig = el.E * eps
            regan.append(eps)
            stres.append(sig)
            gaya.append(sig * el.A)
        return TrussResult(u, reaksi, regan, stres, gaya, K)


@require_cad
def solve_truss(nodes: Sequence[Node], elements: Sequence[TrussElement],
                fixed: Sequence[int], loads: Dict[int, float]) -> TrussResult:
    """Fasad module-level (gate) untuk Truss2D.solve."""
    return Truss2D(nodes, elements).solve(fixed, loads)


# ---------------------------------------------------------------------------
# CalculiX: writer .inp + parser .dat + runner
# ---------------------------------------------------------------------------
@require_cad
def write_inp(nodes: Sequence[Node], elements: Sequence[TrussElement],
              fixed: Sequence[int], loads: Dict[int, float],
              judul: str = "truss") -> str:
    """Writer .inp CalculiX/ABAQUS-style (T2D2 truss)."""
    E = elements[0].E if elements else 1.0
    baris = [f"*HEADING", f" {judul} — cad_engineering.solvers", "*NODE, NSET=Nall"]
    for i, (x, y) in enumerate(nodes, start=1):
        baris.append(f"{i}, {x:.6e}, {y:.6e}")
    baris.append("*ELEMENT, TYPE=T2D2, ELSET=Eall")
    for i, el in enumerate(elements, start=1):
        baris.append(f"{i}, {el.a + 1}, {el.b + 1}")
    baris += ["*MATERIAL, NAME=MAT1", "*ELASTIC", f"{E:.6e}, 0.3",
              "*SOLID SECTION, ELSET=Eall, MATERIAL=MAT1"]
    baris.append("*BOUNDARY")
    for d in fixed:
        baris.append(f"{d // 2 + 1}, {d % 2 + 1}, {d % 2 + 1}, 0.0")
    baris.append("*CLOAD")
    for d, p in sorted(loads.items()):
        baris.append(f"{d // 2 + 1}, {d % 2 + 1}, {p:.6e}")
    baris += ["*STEP", "*STATIC", "*NODE FILE", "U", "*EL FILE", "S", "*END STEP"]
    return "\n".join(baris) + "\n"


@require_cad
def parse_dat(text: str) -> Dict[str, Dict[str, Tuple[float, ...]]]:
    """Parser .dat: seksi DISP (node ux uy) dan STRESS (elemen sigma)."""
    hasil: Dict[str, Dict[str, Tuple[float, ...]]] = {"nodes": {}, "stress": {}}
    seksi = None
    for baris in text.splitlines():
        t = baris.strip()
        if not t:
            continue
        if t in ("DISP", "STRESS"):
            seksi = t
            continue
        bag = t.replace(",", " ").split()
        if seksi == "DISP" and len(bag) >= 3:
            hasil["nodes"][int(bag[0])] = (float(bag[1]), float(bag[2]))
        elif seksi == "STRESS" and len(bag) >= 2:
            hasil["stress"][int(bag[0])] = (float(bag[1]),)
    return hasil


class CalculixRunner:
    """Wrapper CLI CalculiX (ccx). Dry-run: selesaikan dengan Truss2D murni."""

    def __init__(self, binary: str = "ccx", dry_run: Optional[bool] = None) -> None:
        self.binary = binary
        if dry_run is None:
            dry_run = shutil.which(binary) is None
        self.dry_run = dry_run

    @require_cad
    def run(self, nodes: Sequence[Node], elements: Sequence[TrussElement],
            fixed: Sequence[int], loads: Dict[int, float],
            workdir: Optional[str] = None, job: str = "job1") -> Dict[str, object]:
        """Tulis .inp, jalankan, parse .dat. Dry-run: hasil solver murni."""
        import os
        inp = write_inp(nodes, elements, fixed, loads)
        if workdir:
            os.makedirs(workdir, exist_ok=True)
        inp_path = os.path.join(workdir or ".", f"{job}.inp") if workdir else None
        if inp_path:
            with open(inp_path, "w") as f:
                f.write(inp)
        if self.dry_run:
            res = Truss2D(nodes, elements).solve(fixed, loads)
            dat = ["cad_engineering dry-run .dat", "DISP"]
            for i in range(0, len(res.displacements), 2):
                dat.append(f"{i // 2 + 1} {res.displacements[i]:.12e} {res.displacements[i + 1]:.12e}")
            dat.append("STRESS")
            for i, s in enumerate(res.bar_stress, start=1):
                dat.append(f"{i} {s:.12e}")
            teks = "\n".join(dat) + "\n"
            parsed = parse_dat(teks)
            if workdir:
                with open(os.path.join(workdir, f"{job}.dat"), "w") as f:
                    f.write(teks)
            return {"mode": "dry-run", "binary": None, "inp": inp,
                    "dat": teks, "parsed": parsed, "result": res}
        import subprocess
        assert inp_path is not None
        subprocess.run([self.binary, job], cwd=workdir, check=True,
                       capture_output=True, timeout=300)
        with open(os.path.join(workdir or ".", f"{job}.dat")) as f:  # type: ignore[arg-type]
            teks = f.read()
        return {"mode": "live", "binary": self.binary, "inp": inp, "dat": teks,
                "parsed": parse_dat(teks), "result": None}


# ---------------------------------------------------------------------------
# OpenFOAM: generator kasus + probe
# ---------------------------------------------------------------------------
class OpenFOAMCase:
    """Kasus OpenFOAM sederhana (blok kotak) — generator berkas + runner."""

    def __init__(self, bbox: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
                 n: Tuple[int, int, int] = (10, 10, 10), nu: float = 0.01,
                 t_end: float = 0.5, dt: float = 0.005,
                 aplikasi: str = "icoFoam") -> None:
        self.lo, self.hi = bbox
        self.n = n
        self.nu = nu
        self.t_end = t_end
        self.dt = dt
        self.aplikasi = aplikasi

    def _vertices(self) -> List[Tuple[float, float, float]]:
        x0, y0, z0 = self.lo
        x1, y1, z1 = self.hi
        return [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]

    @require_cad
    def block_mesh_dict(self) -> str:
        v = self._vertices()
        baris = ["FoamFile", "{", "    version 2.0;", "    format ascii;",
                 "    class dictionary;", "    object blockMeshDict;", "}",
                 "convertToMeters 1;", "vertices", "("]
        baris += [f"    ({x:.6g} {y:.6g} {z:.6g})" for x, y, z in v]
        baris += [");", "blocks", "(",
                  f"    hex (0 1 2 3 4 5 6 7) ({self.n[0]} {self.n[1]} {self.n[2]}) "
                  "simpleGrading (1 1 1)", ");", "boundary", "(",
                  "    inlet", "    {", "        type patch;", "        faces",
                  "        (", "            (0 4 7 3)", "        );", "    };",
                  "    walls", "    {", "        type wall;", "        faces",
                  "        (", "            (3 2 6 7)", "            (1 5 4 0)",
                  "            (0 3 7 4)", "            (1 2 6 5)", "        );",
                  "    };", ");"]
        return "\n".join(baris) + "\n"

    @require_cad
    def transport_properties(self) -> str:
        return ("FoamFile\n{\n    version 2.0;\n    format ascii;\n"
                "    class dictionary;\n    object transportProperties;\n}\n\n"
                f"nu            nu [0 2 -1 0 0 0 0] {self.nu:g};\n")

    @require_cad
    def control_dict(self) -> str:
        return ("FoamFile\n{\n    version 2.0;\n    format ascii;\n"
                "    class dictionary;\n    object controlDict;\n}\n\n"
                f"application     {self.aplikasi};\n"
                "startFrom       latestTime;\nstopAt          endTime;\n"
                f"endTime         {self.t_end:g};\ndeltaT          {self.dt:g};\n"
                "writeControl    timeStep;\nwriteInterval   20;\n"
                "adjustTimeStep  no;\n")

    @require_cad
    def write(self, direktori: str) -> List[str]:
        """Tulis struktur kasus: system/* constant/* 0/* + probe contoh."""
        import os
        sistem = os.path.join(direktori, "system")
        konst = os.path.join(direktori, "constant")
        os.makedirs(sistem, exist_ok=True)
        os.makedirs(konst, exist_ok=True)
        berkas = []
        for nama, isi in (("blockMeshDict", self.block_mesh_dict()),
                          ("controlDict", self.control_dict())):
            p = os.path.join(sistem, nama)
            with open(p, "w") as f:
                f.write(isi)
            berkas.append(p)
        p = os.path.join(konst, "transportProperties")
        with open(p, "w") as f:
            f.write(self.transport_properties())
        berkas.append(p)
        return berkas

    @require_cad
    def run(self, direktori: str, dry: Optional[bool] = None) -> Dict[str, object]:
        """Jalankan kasus (blockMesh + solver). Dry-run: probe sintetis."""
        import os
        if dry is None:
            dry = shutil.which("blockMesh") is None or shutil.which(self.aplikasi) is None
        self.write(direktori)
        if dry:
            probe_dir = os.path.join(direktori, "postProcessing", "probe", "0")
            os.makedirs(probe_dir, exist_ok=True)
            teks = "# Time  probe0\n" + "\n".join(
                f"{i * self.dt:.4f} {math.exp(-3.0 * i * self.dt / self.t_end):.5f}"
                for i in range(1, int(self.t_end / self.dt) + 1)) + "\n"
            with open(os.path.join(probe_dir, "sample.dat"), "w") as f:
                f.write(teks)
            return {"mode": "dry-run", "probe": teks, "probes": parse_probes(teks)}
        import subprocess
        subprocess.run(["blockMesh", "-case", direktori], check=True,
                       capture_output=True, timeout=300)
        subprocess.run([self.aplikasi, "-case", direktori], check=True,
                       capture_output=True, timeout=600)
        return {"mode": "live", "probe": "", "probes": []}


@require_cad
def parse_probes(text: str) -> List[Tuple[float, ...]]:
    """Parser berkas probe OpenFOAM ('# Time ...' lalu baris angka)."""
    rows: List[Tuple[float, ...]] = []
    for baris in text.splitlines():
        t = baris.strip()
        if not t or t.startswith("#"):
            continue
        bag = t.split()
        try:
            rows.append(tuple(float(x) for x in bag))
        except ValueError:
            continue
    return rows


# ---------------------------------------------------------------------------
# SMOKE — contoh 2 batang simetris dengan solusi analitik diketahui
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        import math as _m
        E, A, P = 1000.0, 10.0, 1000.0
        nodes: List[Node] = [(0.0, 0.0), (2.0, 0.0), (1.0, 1.0)]
        els = [TrussElement(0, 2, E, A), TrussElement(1, 2, E, A)]
        fixed = [0, 1, 2, 3]           # node 0 & 1 tertumpu penuh
        loads = {5: -P}                 # node 2, arah -Y
        res = solve_truss(nodes, els, fixed, loads)

        # ekspektasi analitik (2 batang simetris pada ±45°)
        Lb = _m.sqrt(2.0)
        s2 = 0.5
        u2y = -P / (2 * (E * A / Lb) * s2)     # -0.1414213562373095
        Fbar = E * A * (u2y * _m.sqrt(0.5)) / Lb  # -707.1067811865476
        ok = (abs(res.displacements[5] - u2y) < 1e-9
              and abs(res.displacements[4]) < 1e-12
              and all(abs(f - Fbar) < 1e-9 for f in res.bar_force))
        hasil.append(("solvers.truss_2bar", ok,
                      f"u2y={res.displacements[5]:.9f} (eks {u2y:.9f}), "
                      f"gaya batang={res.bar_force[0]:.6f} (eks {Fbar:.6f})"))

        reaksi = dict(res.reactions)
        ok = (abs(reaksi[0] - 500.0) < 1e-9 and abs(reaksi[1] - 500.0) < 1e-9
              and abs(reaksi[2] + 500.0) < 1e-9 and abs(reaksi[3] - 500.0) < 1e-9
              and abs(reaksi[0] + reaksi[2]) < 1e-9          # keseimbangan horizontal
              and abs(reaksi[1] + reaksi[3] - P) < 1e-9)     # vertikal menopang beban
        hasil.append(("solvers.reaksi_2bar", ok,
                      f"R0=({reaksi[0]:.3f},{reaksi[1]:.3f}) R1=({reaksi[2]:.3f},{reaksi[3]:.3f})"))

        try:
            Truss2D(nodes, els).solve([], loads)
            ok = False
        except ValueError:
            ok = True
        hasil.append(("solvers.singular_terlindungi", ok, "tanpa BC → ValueError"))

        inp = write_inp(nodes, els, fixed, loads, "uji 2 batang")
        ok = ("*NODE, NSET=Nall" in inp and "T2D2" in inp
              and "*CLOAD" in inp and "3, 2, -1.000000e+03" in inp and "*END STEP" in inp)
        hasil.append(("solvers.inp_writer", ok, f"panjang={len(inp)} B"))

        cx = CalculixRunner(dry_run=True)
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            r = cx.run(nodes, els, fixed, loads, workdir=td, job="uji")
            pn = r["parsed"]["nodes"]  # type: ignore[index]
            ok = (r["mode"] == "dry-run" and 3 in pn
                  and abs(pn[3][1] - res.displacements[5]) < 1e-9  # type: ignore[index]
                  and abs(r["parsed"]["stress"][2][0]  # type: ignore[index]
                          - res.bar_stress[1]) < 1e-9)
            hasil.append(("solvers.calculix_dryrun", ok,
                          f"mode={r['mode']} node3 uy={pn[3][1]:.9f}"))

        of = OpenFOAMCase(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), (10, 10, 10))
        with tempfile.TemporaryDirectory() as td:
            import os
            berkas = of.write(td)
            r2 = of.run(td, dry=True)
            ada = all(os.path.exists(b) for b in berkas)
            bmd = open(os.path.join(td, "system", "blockMeshDict")).read()
            probes = parse_probes(str(r2["probe"]))
            ok = (ada and "hex (0 1 2 3 4 5 6 7) (10 10 10)" in bmd
                  and "deltaT          0.005" in open(os.path.join(td, "system", "controlDict")).read()
                  and "nu [0 2 -1 0 0 0 0] 0.01" in open(os.path.join(td, "constant", "transportProperties")).read()
                  and len(probes) == 100 and abs(probes[0][1] - _m.exp(-3.0 * 0.005 / 0.5)) < 1e-4)
            hasil.append(("solvers.openfoam_case", ok,
                          f"berkas={len(berkas)} probe={len(probes)} baris"))
    return hasil

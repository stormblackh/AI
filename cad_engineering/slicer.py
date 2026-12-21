"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.12: 3D Print Slicer & Overhang Analysis.

Pemotong 3D-print headless:
- wrapper CLI PrusaSlicer (konfig layer/infill/support, dry-run default)
- pemotong murni: mesh → tumpukan lapisan (pakai irisan mesh_analysis)
- deteksi wajah overhang (sudut normal vs arah build +Z > 90°+ambang,
  wajah di pelat dikecualikan), estimasi volume support
- analyzer gcode-lite murni: panjang ekstrusi, waktu cetak, filament;
  run dry-run menghasilkan gcode sungguhan dari pemotongan murni.
"""
from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from . import gate_open, require_cad
from .mesh_core import Mesh

Pt = Tuple[float, float]


@dataclass
class SlicerConfig:
    """Konfigurasi pemotongan (satuan mm)."""
    layer_height: float = 0.2
    infill_density: float = 0.20
    line_width: float = 0.45
    perimeters: int = 2
    feedrate: float = 50.0          # mm/s
    filament_d: float = 1.75        # mm
    support_fill: float = 0.15      # fraksi isi kolom support


def _area_filamen(cfg: SlicerConfig) -> float:
    return math.pi * (cfg.filament_d / 2.0) ** 2


# ---------------------------------------------------------------------------
# Pemotongan murni
# ---------------------------------------------------------------------------
@require_cad
def slice_layers(mesh: Mesh, cfg: SlicerConfig = SlicerConfig()) -> List[Dict[str, object]]:
    """Tumpukan lapisan: level z = lo + dh/2, lo + 3dh/2, ... (pintaran penuh)."""
    if cfg.layer_height <= 0:
        raise ValueError("layer_height harus > 0")
    from .mesh_analysis import slice_stack
    return slice_stack(mesh, cfg.layer_height)


@require_cad
def overhang_faces(mesh: Mesh, threshold_deg: float = 45.0,
                    plate_height: float = 0.2, plate_eps: float = 1e-6
                    ) -> List[Dict[str, object]]:
    """Wajah overhang: sudut(normal, +Z) > 90° + ambang.

    Wajah yang seluruh vertexnya di bawah ketinggian lapisan pertama
    (menempel pelat) dianggap didukung pelat → dikecualikan.
    """
    bb = mesh.bounding_box()
    zmin = float(bb["min"][2])
    normals = mesh.face_normals()
    out: List[Dict[str, object]] = []
    for i, (a, b, c) in enumerate(mesh.faces):
        n = normals[i]
        cosz = max(-1.0, min(1.0, n[2]))
        sudut = math.degrees(math.acos(cosz))
        if sudut <= 90.0 + threshold_deg:
            continue
        zs = [mesh.vertices[a][2], mesh.vertices[b][2], mesh.vertices[c][2]]
        if max(zs) - zmin <= plate_height + plate_eps:  # seluruhnya di lapisan pelat
            continue
        va, vb, vc = (mesh.vertices[a], mesh.vertices[b], mesh.vertices[c])
        u = ((vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]))
        v = ((vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]))
        cr = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        area = math.sqrt(cr[0] ** 2 + cr[1] ** 2 + cr[2] ** 2) / 2.0
        out.append({"face": i, "angle_deg": round(sudut, 3), "area": area,
                    "proj_area": area * abs(cosz),
                    "centroid_z": (zs[0] + zs[1] + zs[2]) / 3.0})
    return out


@require_cad
def support_volume(mesh: Mesh, cfg: SlicerConfig = SlicerConfig(),
                   threshold_deg: float = 45.0) -> Dict[str, object]:
    """Estimasi volume support: proyeksi wajah overhang × tinggi jatuh ke pelat
    × fraksi isi (aproksimasi konservatif, kolom sampai pelat)."""
    wj = overhang_faces(mesh, threshold_deg=threshold_deg)
    bb = mesh.bounding_box()
    zmin = float(bb["min"][2])
    vol = 0.0
    for w in wj:
        vol += float(w["proj_area"]) * (float(w["centroid_z"]) - zmin) * cfg.support_fill
    return {"overhang_faces": len(wj), "overhang_area": sum(float(w["area"]) for w in wj),
            "volume": vol, "threshold_deg": threshold_deg}


# ---------------------------------------------------------------------------
# Gcode-lite murni
# ---------------------------------------------------------------------------
@require_cad
def gcode_lite(mesh: Mesh, cfg: SlicerConfig = SlicerConfig()) -> str:
    """Gcode sederhana dari pemotongan murni (perimeter + isian garis lurus)."""
    layers = slice_layers(mesh, cfg)
    e_len = 0.0
    waktu = 0.0
    baris: List[str] = ["; cad_engineering gcode-lite (dry-run kilo-swarm)",
                        f"; layer_height = {cfg.layer_height}",
                        f"; fill_density = {cfg.infill_density * 100:.0f}%"]
    for idx, lapis in enumerate(layers):
        z = float(lapis["z"])
        rings: List[List[Pt]] = list(lapis["polylines"])  # type: ignore[arg-type]
        baris.append(f";LAYER:{idx}")
        total_lapis = 0.0
        for r in rings:
            if len(r) < 2:
                continue
            baris.append(f"G0 Z{z:.3f} X{r[0][0]:.3f} Y{r[0][1]:.3f}")
            for p in r[1:]:
                baris.append(f"G1 X{p[0]:.3f} Y{p[1]:.3f} E1")
            # panjang perimeter: jarak antar titik ring (tertutup)
            for i in range(len(r) - 1):
                total_lapis += math.dist(r[i], r[i + 1])
            baris.append(f"G1 X{r[0][0]:.3f} Y{r[0][1]:.3f} E1")
        # isian: garis lurus melintang bbox ring terluar (lite)
        if rings:
            pts = [p for ring in rings for p in ring]
            x0 = min(p[0] for p in pts) + cfg.line_width
            x1 = max(p[0] for p in pts) - cfg.line_width
            y0 = min(p[1] for p in pts) + cfg.line_width
            y1 = max(p[1] for p in pts) - cfg.line_width
            if x1 > x0 and y1 > y0:
                langkah = cfg.line_width / max(cfg.infill_density, 0.05)
                baris.append(";TYPE:FILL")
                n_isi = 0
                x = x0 + langkah / 2.0
                while x < x1:
                    baris.append(f"G0 X{x:.3f} Y{y0:.3f}")
                    baris.append(f"G1 X{x:.3f} Y{y1:.3f} E1")
                    total_lapis += (y1 - y0)
                    n_isi += 1
                    x += langkah
        e_len += total_lapis
        waktu += total_lapis / cfg.feedrate + 2.0
    filamen = e_len * cfg.line_width * cfg.layer_height / _area_filamen(cfg)
    baris += [f"; layers = {len(layers)}",
              f"; extrusion (mm) = {e_len:.3f}",
              f"; estimated printing time (s) = {waktu:.1f}",
              f"; filament used (mm) = {filamen:.3f}"]
    return "\n".join(baris) + "\n"


@require_cad
def analyze_gcode(text: str) -> Dict[str, object]:
    """Ringkasan gcode: jumlah gerakan, ekstrusi, waktu, filament, lapisan."""
    moves = 0
    ekstrusi = 0.0
    waktu = 0.0
    filamen = 0.0
    lapisan = 0
    for baris in text.splitlines():
        t = baris.strip()
        if t.startswith("G1") or t.startswith("G0"):
            moves += 1
        elif t.startswith("; layers ="):
            lapisan = int(t.split("=")[1])
        elif t.startswith("; extrusion (mm) ="):
            ekstrusi = float(t.split("=")[1])
        elif t.startswith("; estimated printing time (s) ="):
            waktu = float(t.split("=")[1])
        elif t.startswith("; filament used (mm) ="):
            filamen = float(t.split("=")[1])
    return {"moves": moves, "layers": lapisan, "extrusion_mm": ekstrusi,
            "time_s": waktu, "filament_mm": filamen}


# ---------------------------------------------------------------------------
# Wrapper CLI PrusaSlicer
# ---------------------------------------------------------------------------
class PrusaSlicerCLI:
    """Wrapper CLI prusa-slicer; dry-run → gcode-lite murni."""

    def __init__(self, binary: str = "prusa-slicer", dry_run: Optional[bool] = None) -> None:
        self.binary = binary
        if dry_run is None:
            dry_run = shutil.which(binary) is None
        self.dry_run = dry_run

    @require_cad
    def write_config(self, cfg: SlicerConfig = SlicerConfig()) -> str:
        """INI konfigurasi PrusaSlicer (subset yang relevan)."""
        return ("; generated by cad_engineering.slicer (kilo-swarm)\n"
                f"layer_height = {cfg.layer_height}\n"
                "first_layer_height = 0.25\n"
                "nozzle_diameter = 0.4\n"
                f"filament_diameter = {cfg.filament_d}\n"
                f"perimeters = {cfg.perimeters}\n"
                f"fill_density = {cfg.infill_density * 100:.0f}%\n"
                "support_material = 0\n"
                f"default_speed = {cfg.feedrate}\n")

    @require_cad
    def run(self, mesh: Mesh, out_dir: str,
            cfg: SlicerConfig = SlicerConfig()) -> Dict[str, object]:
        """Slice mesh → gcode. Dry-run memakai mesin murni di atas."""
        import os
        from .pipeline import write_stl_binary
        os.makedirs(out_dir, exist_ok=True)
        stl_path = os.path.join(out_dir, "model.stl")
        with open(stl_path, "wb") as f:
            f.write(write_stl_binary(mesh))
        ini = self.write_config(cfg)
        ini_path = os.path.join(out_dir, "config.ini")
        with open(ini_path, "w") as f:
            f.write(ini)
        gcode_path = os.path.join(out_dir, "out.gcode")
        if self.dry_run:
            g = gcode_lite(mesh, cfg)
            with open(gcode_path, "w") as f:
                f.write(g)
            return {"mode": "dry-run", "binary": None, "gcode_path": gcode_path,
                    "stl_path": stl_path, "config": ini, "summary": analyze_gcode(g)}
        import subprocess
        subprocess.run([self.binary, "--slice", ini_path, "--export-gcode", gcode_path],
                       check=True, capture_output=True, timeout=600)
        with open(gcode_path) as f:
            g = f.read()
        return {"mode": "live", "binary": self.binary, "gcode_path": gcode_path,
                "stl_path": stl_path, "config": ini, "summary": analyze_gcode(g)}


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        import tempfile
        from .mesh_core import hollow_cube, unit_cube
        kubus = unit_cube()
        cfg = SlicerConfig()

        lapis = slice_layers(kubus, cfg)
        ok = len(lapis) == 5 and all(len(l["polylines"]) == 1 for l in lapis)  # type: ignore[index]
        hasil.append(("slicer.layers", ok, f"{len(lapis)} lapisan (eks 5)"))

        oh = overhang_faces(kubus)
        ok = len(oh) == 0  # wajah bawah menempel pelat → dikecualikan
        hasil.append(("slicer.overhang_cube", ok, f"{len(oh)} wajah overhang (eks 0)"))

        hc = hollow_cube(1.0, 1.0, 1.0, 0.2)
        oh2 = overhang_faces(hc)
        luas = sum(float(w["area"]) for w in oh2)
        ok = (len(oh2) == 2 and abs(luas - 0.36) < 1e-9
              and all(float(w["angle_deg"]) == 180.0 for w in oh2))
        sv = support_volume(hc, cfg)
        ok = ok and abs(float(sv["volume"]) - 0.36 * 0.8 * 0.15) < 1e-9
        hasil.append(("slicer.overhang_hollow", ok,
                      f"wajah={len(oh2)} luas={luas:.4f} support={sv['volume']:.5f} mm³"))

        g = gcode_lite(kubus, cfg)
        ring = analyze_gcode(g)
        ok = (";LAYER:4" in g and "G1" in g and ring["layers"] == 5
              and float(ring["extrusion_mm"]) > 0 and float(ring["time_s"]) > 0
              and float(ring["filament_mm"]) > 0)
        hasil.append(("slicer.gcode_lite", ok,
                      f"lapisan={ring['layers']} ekstrusi={ring['extrusion_mm']:.2f} mm "
                      f"waktu={ring['time_s']:.1f}s"))

        ps = PrusaSlicerCLI(dry_run=True)
        with tempfile.TemporaryDirectory() as td:
            r = ps.run(kubus, td, cfg)
            s = r["summary"]
            ok = (r["mode"] == "dry-run" and "layer_height = 0.2" in str(r["config"])
                  and s["layers"] == ring["layers"]
                  and abs(float(s["time_s"]) - float(ring["time_s"])) < 1e-9)
        hasil.append(("slicer.prusaslicer_dryrun", ok,
                      f"mode=dry-run lapisan={s['layers']} waktu={s['time_s']:.1f}s"))
    return hasil

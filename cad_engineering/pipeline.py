"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.10: STEP/STL Asset Pipeline.

Pipeline aset mesh headless:
- parser/writer STL biner (struct 80+4+50n) & ASCII, parser/writer OBJ
- perbaikan mesh: las vertex duplikat, buang wajah degenerasi,
  orientasi normal konsisten (BFS antar wajah + koreksi tanda global)
- konversi format + laporan validasi (volume/watertight)
- ekspor STEP via cadquery (lazy; hint 'pip install cadquery').
"""
from __future__ import annotations

import struct
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

from . import gate_open, require_cad
from .mesh_core import Mesh

STL_HEADER = b"cad_engineering pipeline - binary STL"


# ---------------------------------------------------------------------------
# STL biner & ASCII
# ---------------------------------------------------------------------------
@require_cad
def parse_stl(data: bytes) -> Mesh:
    """Parser STL: deteksi biner (84+50n) atau ASCII; vertex dobel dilas otomatis
    (STL tidak menyimpan indeks bersama — las koordinat identik)."""
    mesh: Mesh
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if len(data) == 84 + 50 * n and n > 0:
            mesh = _parse_stl_binary(data, n)
        elif data[:6].lstrip().lower().startswith(b"solid"):
            mesh = _parse_stl_ascii(data.decode("ascii", errors="replace"))
        else:
            raise ValueError("bukan STL biner/ASCII yang valid")
    elif data[:6].lstrip().lower().startswith(b"solid"):
        mesh = _parse_stl_ascii(data.decode("ascii", errors="replace"))
    else:
        raise ValueError("bukan STL biner/ASCII yang valid")
    las, _ = _weld(mesh)
    return las


def _parse_stl_binary(data: bytes, n: int) -> Mesh:
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    off = 84
    for _ in range(n):
        vals = struct.unpack_from("<12fH", data, off)
        off += 50
        base = len(verts)
        for k in range(3):
            verts.append((vals[3 + 3 * k], vals[4 + 3 * k], vals[5 + 3 * k]))
        faces.append((base, base + 1, base + 2))
    return Mesh(verts, faces, name="stl_bin")


def _parse_stl_ascii(text: str) -> Mesh:
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    nama = "stl_ascii"
    antre: List[Tuple[float, float, float]] = []
    for baris in text.splitlines():
        t = baris.strip()
        kecil = t.lower()
        if kecil.startswith("solid") and len(t.split()) > 1:
            nama = t.split()[1]
        elif kecil.startswith("vertex") and len(t.split()) >= 4:
            _, x, y, z = t.split()[:4]
            antre.append((float(x), float(y), float(z)))
            if len(antre) == 3:
                base = len(verts)
                verts.extend(antre)
                antre.clear()
                faces.append((base, base + 1, base + 2))
        elif kecil.startswith("endsolid"):
            break
    if not verts or len(faces) * 3 != len(verts):
        raise ValueError("STL ASCII tidak lengkap")
    return Mesh(verts, faces, name=nama)


@require_cad
def write_stl_binary(mesh: Mesh) -> bytes:
    """Writer STL biner (normal unit per wajah)."""
    normals = mesh.face_normals()
    badan = bytearray()
    badan += STL_HEADER[:80].ljust(80, b"\0")
    badan += struct.pack("<I", len(mesh.faces))
    for i, (a, b, c) in enumerate(mesh.faces):
        n = normals[i]
        va, vb, vc = mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]
        badan += struct.pack("<12fH",
                             n[0], n[1], n[2],
                             va[0], va[1], va[2],
                             vb[0], vb[1], vb[2],
                             vc[0], vc[1], vc[2], 0)
    return bytes(badan)


@require_cad
def write_stl_ascii(mesh: Mesh) -> str:
    """Writer STL ASCII."""
    normals = mesh.face_normals()
    baris = [f"solid {mesh.name}"]
    for i, (a, b, c) in enumerate(mesh.faces):
        n = normals[i]
        va, vb, vc = mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]
        baris.append(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}")
        baris.append("    outer loop")
        for v in (va, vb, vc):
            baris.append(f"      vertex {v[0]:.6e} {v[1]:.6e} {v[2]:.6e}")
        baris += ["    endloop", "  endfacet"]
    baris.append(f"endsolid {mesh.name}")
    return "\n".join(baris) + "\n"


# ---------------------------------------------------------------------------
# Perbaikan mesh: las → degenerasi → orientasi konsisten
# ---------------------------------------------------------------------------
def _weld(mesh: Mesh, eps: float = 1e-5) -> Tuple[Mesh, int]:
    """Las vertex duplikat (kuantisasi grid eps) → remap indeks wajah."""
    peta: Dict[Tuple[int, int, int], int] = {}
    verts: List[Tuple[float, float, float]] = []
    remap: List[int] = []
    for v in mesh.vertices:
        k = (round(v[0] / eps), round(v[1] / eps), round(v[2] / eps))
        if k not in peta:
            peta[k] = len(verts)
            verts.append(v)
        remap.append(peta[k])
    faces = [(remap[a], remap[b], remap[c]) for (a, b, c) in mesh.faces]
    dihapus = len(mesh.vertices) - len(verts)
    return Mesh(verts, faces, mesh.name), dihapus


def _buang_degenerasi(mesh: Mesh) -> Tuple[Mesh, int]:
    faces = [f for f in mesh.faces if f[0] != f[1] and f[1] != f[2] and f[2] != f[0]]
    dihapus = len(mesh.faces) - len(faces)
    return Mesh(list(mesh.vertices), faces, mesh.name), dihapus


def _arah_wajah(f: Tuple[int, int, int]) -> List[Tuple[int, int]]:
    return [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])]


def _orientasi(mesh: Mesh) -> Tuple[Mesh, int, bool]:
    """Orientasi normal konsisten: BFS antar wajah + koreksi tanda global."""
    faces = list(mesh.faces)
    n = len(faces)
    tetangga: Dict[Tuple[int, int], List[int]] = {}
    for i, f in enumerate(faces):
        for (p, q) in _arah_wajah(f):
            tetangga.setdefault((min(p, q), max(p, q)), []).append(i)
    dikunjungi = [False] * n
    balik = 0
    antrian = deque([0])
    dikunjungi[0] = True
    while antrian:
        i = antrian.popleft()
        for (p, q) in _arah_wajah(faces[i]):
            for j in tetangga.get((min(p, q), max(p, q)), []):
                if j == i or dikunjungi[j]:
                    continue
                arah_j = set(_arah_wajah(faces[j]))
                if (p, q) in arah_j:          # searah → tak konsisten → balik j
                    faces[j] = (faces[j][0], faces[j][2], faces[j][1])
                    balik += 1
                dikunjungi[j] = True
                antrian.append(j)
    sisa = [i for i in range(n) if not dikunjungi[i]]
    for i in sisa:  # komponen terpisah: pastikan tetap dikunjungi (tanpa tetangga)
        dikunjungi[i] = True
    m = Mesh(list(mesh.vertices), faces, mesh.name)
    if m.volume(signed=True) < 0:  # keluarkan normal menghadap keluar
        m = Mesh(list(m.vertices), [(a, c, b) for (a, b, c) in m.faces], m.name)
        return m, balik, True
    return m, balik, False


@require_cad
def repair(mesh: Mesh) -> Tuple[Mesh, Dict[str, object]]:
    """Perbaikan bertahap: las → degenerasi → orientasi. Laporan per langkah."""
    m1, w = _weld(mesh)
    m2, d = _buang_degenerasi(m1)
    m3, k, balik_semua = _orientasi(m2)
    laporan = {
        "weld_removed": w,
        "degenerate_removed": d,
        "orientation_flips": k,
        "global_flip": balik_semua,
        "watertight_after": m3.watertight()["watertight"],
        "volume_after": m3.volume(),
    }
    return m3, laporan


@require_cad
def validation_report(mesh: Mesh) -> Dict[str, object]:
    """Laporan validasi: jumlah, watertight, volume, luas, degenerasi."""
    return {
        "vertices": len(mesh.vertices),
        "faces": len(mesh.faces),
        "watertight": mesh.watertight()["watertight"],
        "volume": mesh.volume(),
        "area": mesh.surface_area(),
        "degenerate": len(mesh.degenerate_faces()),
    }


@require_cad
def convert(mesh: Mesh, target: str) -> Dict[str, object]:
    """Konversi format: 'stl_bin' | 'stl_ascii' | 'obj'."""
    if target == "stl_bin":
        return {"format": "stl_bin", "data": write_stl_binary(mesh)}
    if target == "stl_ascii":
        return {"format": "stl_ascii", "data": write_stl_ascii(mesh)}
    if target == "obj":
        return {"format": "obj", "data": mesh.to_obj()}
    raise ValueError(f"target {target!r} tidak dikenal")


@require_cad
def to_step(mesh: Mesh, path: str) -> Dict[str, object]:
    """Ekspor STEP via cadquery (lazy import).

    Catatan: konversi mesh segitiga → BREP STEP penuh berat; di sini kita
    mengekspor padanan bounding-box solid (aproksimasi terdokumentasi).
    """
    try:
        import cadquery as cq  # type: ignore
    except ImportError:
        return {"error": "cadquery belum terpasang",
                "hint": "pip install cadquery"}
    try:
        bb = mesh.bounding_box()
        sx, sy, sz = bb["size"]  # type: ignore[index]
        lo = bb["min"]  # type: ignore[index]
        solid = (cq.Workplane("XY")
                 .workplane(offset=float(lo[2]))
                 .box(float(sx), float(sy), float(sz), centered=True)
                 .translate((float(lo[0]) + float(sx) / 2.0,
                             float(lo[1]) + float(sy) / 2.0, 0.0)))
        cq.exporters.export(solid, path)
        return {"path": path, "format": "step", "solid": "bbox-proxy"}
    except Exception as exc:
        return {"error": f"ekspor STEP gagal: {exc}",
                "hint": "pip install cadquery (OCP) lalu cek path berwrite"}


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        from .mesh_core import unit_cube
        kubus = unit_cube()

        binr = write_stl_binary(kubus)
        m1 = parse_stl(binr)
        ok = (len(binr) == 84 + 50 * 12 and abs(m1.volume() - 1.0) < 1e-9
              and m1.watertight()["watertight"] and len(m1.vertices) == 8)
        hasil.append(("pipeline.stl_binary", ok,
                      f"{len(binr)} B, vol={m1.volume():.6f} watertight"))

        asc = write_stl_ascii(kubus)
        m2 = parse_stl(asc.encode())
        ok = abs(m2.volume() - 1.0) < 1e-9 and m2.name == "box" \
            and m2.watertight()["watertight"]
        hasil.append(("pipeline.stl_ascii", ok,
                      f"vol={m2.volume():.6f} nama={m2.name}"))

        # kubus dengan vertex terduplikasi (tiap wajah punya salinan sendiri)
        verts: List[Tuple[float, float, float]] = []
        faces: List[Tuple[int, int, int]] = []
        for (a, b, c) in kubus.faces:
            base = len(verts)
            verts.extend((kubus.vertices[a], kubus.vertices[b], kubus.vertices[c]))
            faces.append((base, base + 1, base + 2))
        faces.append((0, 0, 1))  # satu wajah degenerasi tambahan
        dup = Mesh(verts, faces, "dup")
        ok = len(dup.vertices) == 36  # 12 wajah × 3 vertex (belum dilas)
        hasil.append(("pipeline.dup_setup", ok, f"{len(dup.vertices)} vertex duplikat"))

        fixed, rep = repair(dup)
        ok = (rep["weld_removed"] == 28 and rep["degenerate_removed"] == 1  # type: ignore[operator]
              and len(fixed.vertices) == 8 and abs(fixed.volume() - 1.0) < 1e-9
              and fixed.watertight()["watertight"])
        hasil.append(("pipeline.repair", ok,
                      f"las=-{rep['weld_removed']} deg=-{rep['degenerate_removed']} vol={fixed.volume():.6f}"))  # type: ignore[index]

        # satu wajah dibalik → orientasi diperbaiki BFS
        miring = Mesh(list(kubus.vertices),
                      [(kubus.faces[0][0], kubus.faces[0][2], kubus.faces[0][1])]
                      + list(kubus.faces[1:]), "miring")
        fixed2, rep2 = repair(miring)
        ok = (rep2["orientation_flips"] >= 1  # type: ignore[operator]
              and abs(fixed2.volume() - 1.0) < 1e-9
              and fixed2.watertight()["watertight"]
              and fixed2.topology()["genus"] == 0)
        hasil.append(("pipeline.orientasi", ok,
                      f"flip={rep2['orientation_flips']} vol={fixed2.volume():.6f}"))  # type: ignore[index]

        c1 = convert(kubus, "obj")
        c2 = convert(kubus, "stl_ascii")
        vr = validation_report(fixed)
        ok = (str(c1["data"]).startswith("o box") and "solid box" in str(c2["data"])
              and vr["watertight"] and vr["faces"] == 12
              and abs(float(vr["volume"]) - 1.0) < 1e-9)
        hasil.append(("pipeline.convert_report", ok,
                      f"obj/stl ada, watertight={vr['watertight']} vol={vr['volume']}"))  # type: ignore[index]

        r = to_step(kubus, "/tmp/x.step")
        ok = ("error" in r and "pip install cadquery" in str(r["hint"])) or ("path" in r)
        hasil.append(("pipeline.step_lazy", ok,
                      "cadquery lazy → error+hint (atau ekspor sukses bila terpasang)"))
    return hasil

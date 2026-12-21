"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.0 (fondasi bersama): inti mesh 3D murni-python.

Modul fondasi dipakai seluruh modul cad_engineering lain:
- kelas Mesh: vertices/faces + parser & writer OBJ teks (dukung quad → fan)
- transformasi murni (translate/rotate/scale) via matriks 3x3 buatan sendiri
- normal wajah, volume (teorema divergensi), luas permukaan, watertight
  (uji manifold tepi), bounding box, topologi (karakteristik Euler → genus).

Semua matematika MURNI PYTHON tanpa dependensi. Seluruh entry point publik
dihias @require_cad (gate kebijakan pemilik, lihat cad_engineering/__init__.py).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from . import gate_open, require_cad

Vec3 = Tuple[float, float, float]
Pt = Tuple[float, float]
Face3 = Tuple[int, int, int]

# OBJ kubus satuan (quad, orientasi keluar terverifikasi tangan) — dipakai SMOKE.
CUBE_OBJ = """\
# kubus satuan — cad_engineering.mesh_core
o unit_cube
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1
v 1 0 1
v 1 1 1
v 0 1 1
f 1 4 3 2
f 5 6 7 8
f 1 2 6 5
f 3 4 8 7
f 2 3 7 6
f 4 1 5 8
"""


# ---------------------------------------------------------------------------
# Aljabar vektor & matriks 3x3 kecil (internal, murni python)
# ---------------------------------------------------------------------------
def _vsub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vadd(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vcross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _vdot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vlen(a: Sequence[float]) -> float:
    return math.sqrt(_vdot(a, a))


def _vunit(a: Sequence[float]) -> Vec3:
    n = _vlen(a)
    if n < 1e-30:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def _det3(a: Vec3, b: Vec3, c: Vec3) -> float:
    """determinan 3x3 [a;b;c] — dipakai rumus volume divergensi."""
    return (a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))


def _m_identity() -> List[float]:
    return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]


def _m_mul(m: Sequence[float], n: Sequence[float]) -> List[float]:
    out = [0.0] * 9
    for i in range(3):
        for j in range(3):
            out[i * 3 + j] = sum(m[i * 3 + k] * n[k * 3 + j] for k in range(3))
    return out


def _m_apply(m: Sequence[float], v: Vec3) -> Vec3:
    return (m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
            m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2])


def _m_scale(sx: float, sy: float, sz: float) -> List[float]:
    return [sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, sz]


def _m_rot_axis(axis: Vec3, deg: float) -> List[float]:
    """Rotasi murni sekitar sembarang axis (formula Rodrigues)."""
    k = _vunit(axis)
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    t = 1.0 - c
    kx, ky, kz = k
    # R = I*cos + sin*K + t*(k k^T); ditulis eksplisit baris-utama.
    return [
        c + kx * kx * t, kx * ky * t - kz * s, kx * kz * t + ky * s,
        ky * kx * t + kz * s, c + ky * ky * t, ky * kz * t - kx * s,
        kz * kx * t - ky * s, kz * ky * t + kx * s, c + kz * kz * t,
    ]


def _axis_mat(axis: str, deg: float) -> List[float]:
    tabel = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    if axis not in tabel:
        raise ValueError(f"axis tidak dikenal: {axis!r} (pakai 'x'/'y'/'z')")
    return _m_rot_axis(tabel[axis], deg)


# ---------------------------------------------------------------------------
# Kelas Mesh
# ---------------------------------------------------------------------------
class Mesh:
    """Mesh segitiga tertutup: vertices List[Vec3], faces List[Face3]."""

    def __init__(self, vertices: List[Vec3], faces: List[Face3],
                 name: str = "mesh") -> None:
        self.vertices: List[Vec3] = list(vertices)
        self.faces: List[Face3] = list(faces)
        self.name = name

    # ------------------------- IO OBJ (gate) -----------------------------
    @classmethod
    @require_cad
    def from_obj(cls, text: str) -> "Mesh":
        """Parser OBJ teks (v/f; f boleh quad/poligon → triangulasi fan)."""
        verts: List[Vec3] = []
        faces: List[Face3] = []
        name = "obj"
        for baris in text.splitlines():
            t = baris.strip()
            if not t or t.startswith("#"):
                continue
            bag = t.split()
            kunci = bag[0].lower()
            if kunci == "v" and len(bag) >= 4:
                verts.append((float(bag[1]), float(bag[2]), float(bag[3])))
            elif kunci == "o" and len(bag) > 1:
                name = bag[1]
            elif kunci == "f" and len(bag) >= 4:
                idx: List[int] = []
                for tok in bag[1:]:
                    raw = tok.split("/")[0]
                    if not raw:
                        continue
                    v = int(raw)
                    if v < 0:  # indeks negatif OBJ = dari belakang
                        v += len(verts) + 1
                    idx.append(v - 1)
                if len(idx) < 3:
                    raise ValueError("wajah OBJ kurang dari 3 vertex")
                for j in range(1, len(idx) - 1):  # fan triangulasi
                    faces.append((idx[0], idx[j], idx[j + 1]))
        if not verts or not faces:
            raise ValueError("OBJ tidak memuat vertex/wajah yang valid")
        return cls(verts, faces, name=name)

    @require_cad
    def to_obj(self) -> str:
        """Writer OBJ teks (trianggle, indeks 1-based)."""
        baris = [f"o {self.name}"]
        baris += [f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in self.vertices]
        baris += [f"f {a + 1} {b + 1} {c + 1}" for (a, b, c) in self.faces]
        return "\n".join(baris) + "\n"

    @classmethod
    @require_cad
    def box(cls, w: float, d: float, h: float,
            x0: float = 0.0, y0: float = 0.0, z0: float = 0.0) -> "Mesh":
        """Balok dari (x0,y0,z0) sampai (+w,+d,+h); orientasi keluar terjaga."""
        if w <= 0 or d <= 0 or h <= 0:
            raise ValueError("dimensi balok harus > 0")
        x1, y1, z1 = x0 + w, y0 + d, z0 + h
        v: List[Vec3] = [
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ]
        quads = [
            (0, 3, 2, 1),  # bawah  (-z)
            (4, 5, 6, 7),  # atas   (+z)
            (0, 1, 5, 4),  # depan  (-y)
            (2, 3, 7, 6),  # belakang (+y)
            (1, 2, 6, 5),  # kanan  (+x)
            (3, 0, 4, 7),  # kiri   (-x)
        ]
        faces: List[Face3] = []
        for (a, b, c, dd) in quads:
            faces.append((a, b, c))
            faces.append((a, c, dd))
        return cls(v, faces, name="box")

    # --------------------- transformasi (gate, Mesh baru) ----------------
    def _clone(self) -> "Mesh":
        return Mesh(list(self.vertices), list(self.faces), self.name)

    @require_cad
    def translated(self, dx: float, dy: float, dz: float) -> "Mesh":
        baru = self._clone()
        baru.vertices = [_vadd(v, (dx, dy, dz)) for v in self.vertices]
        return baru

    @require_cad
    def rotated(self, axis: str, deg: float) -> "Mesh":
        m = _axis_mat(axis, deg)
        baru = self._clone()
        baru.vertices = [_m_apply(m, v) for v in self.vertices]
        return baru

    @require_cad
    def rotated_about(self, axis: Vec3, deg: float) -> "Mesh":
        m = _m_rot_axis(axis, deg)
        baru = self._clone()
        baru.vertices = [_m_apply(m, v) for v in self.vertices]
        return baru

    @require_cad
    def scaled(self, sx: float, sy: Optional[float] = None,
               sz: Optional[float] = None) -> "Mesh":
        """scaled(2) = seragam; scaled(2,1,3) = per-sumbu."""
        if sy is None and sz is None:
            sy = sz = sx
        elif sy is None or sz is None:
            raise ValueError("beri sx saja (seragam) atau ketiganya")
        m = _m_scale(sx, sy, sz)
        baru = self._clone()
        baru.vertices = [_m_apply(m, v) for v in self.vertices]
        return baru

    @require_cad
    def inverted(self) -> "Mesh":
        """Balik orientasi seluruh wajah (untuk rongga/inner shell)."""
        baru = self._clone()
        baru.faces = [(a, c, b) for (a, b, c) in self.faces]
        return baru

    # ------------------------ kueri geometri (gate) ----------------------
    @require_cad
    def face_normals(self) -> List[Vec3]:
        """Normal wajah (unit, arah winding cross product)."""
        V = self.vertices
        return [_vunit(_vcross(_vsub(V[b], V[a]), _vsub(V[c], V[b])))
                for (a, b, c) in self.faces]

    @require_cad
    def volume(self, signed: bool = False) -> float:
        """Volume via teorema divergensi: V = sum det(v0,v1,v2)/6."""
        V = self.vertices
        vol = 0.0
        for (a, b, c) in self.faces:
            vol += _det3(V[a], V[b], V[c])
        vol /= 6.0
        return vol if signed else abs(vol)

    @require_cad
    def surface_area(self) -> float:
        V = self.vertices
        total = 0.0
        for (a, b, c) in self.faces:
            total += _vlen(_vcross(_vsub(V[b], V[a]), _vsub(V[c], V[b])))
        return total / 2.0

    @require_cad
    def bounding_box(self) -> Dict[str, Vec3]:
        lo = (min(v[0] for v in self.vertices), min(v[1] for v in self.vertices),
              min(v[2] for v in self.vertices))
        hi = (max(v[0] for v in self.vertices), max(v[1] for v in self.vertices),
              max(v[2] for v in self.vertices))
        return {"min": lo, "max": hi, "size": _vsub(hi, lo)}

    @require_cad
    def _edge_maps(self) -> Tuple[Dict[Tuple[int, int], int], Dict[Tuple[int, int], int]]:
        dirmap: Dict[Tuple[int, int], int] = {}
        und: Dict[Tuple[int, int], int] = {}
        for (a, b, c) in self.faces:
            for (p, q) in ((a, b), (b, c), (c, a)):
                dirmap[(p, q)] = dirmap.get((p, q), 0) + 1
                und[(min(p, q), max(p, q))] = und.get((min(p, q), max(p, q)), 0) + 1
        return dirmap, und

    @require_cad
    def watertight(self) -> Dict[str, object]:
        """Uji manifold tepi: tiap tepi harus dipakai tepat 2 wajah,
        arah terarah tidak boleh dobel (konsistensi orientasi)."""
        dirmap, und = self._edge_maps()
        tepi_batas = [e for e, n in und.items() if n != 2]
        dobel = [e for e, n in dirmap.items() if n > 1]
        konsisten = not dobel
        rapat = (not tepi_batas) and konsisten
        return {
            "watertight": rapat,
            "boundary_edges": len(tepi_batas),
            "directed_duplicates": len(dobel),
            "consistent_orientation": konsisten,
            "unique_edges": len(und),
            "face_count": len(self.faces),
        }

    @require_cad
    def topology(self) -> Dict[str, object]:
        """Karakteristik Euler chi=V-E+F dan estimasi genus (permukaan tertutup)."""
        _, und = self._edge_maps()
        V, E, F = len(self.vertices), len(und), len(self.faces)
        chi = V - E + F
        wt = self.watertight()
        genus = round((2 - chi) / 2) if (wt["watertight"] and chi % 2 == 0) else None
        return {"V": V, "E": E, "F": F, "euler": chi, "genus": genus,
                "watertight": wt["watertight"]}

    @require_cad
    def degenerate_faces(self, eps: float = 1e-12) -> List[int]:
        """Indeks wajah degenerasi (indeks dobel atau luas ~ 0)."""
        V = self.vertices
        hasil: List[int] = []
        for i, (a, b, c) in enumerate(self.faces):
            if a == b or b == c or c == a:
                hasil.append(i)
                continue
            if _vlen(_vcross(_vsub(V[b], V[a]), _vsub(V[c], V[b]))) < 2.0 * eps:
                hasil.append(i)
        return hasil


# ---------------------------------------------------------------------------
# Pembantu modul-level (gate)
# ---------------------------------------------------------------------------
def unit_cube() -> Mesh:  # gate via Mesh.box
    """Kubus satuan [0,1]^3."""
    return Mesh.box(1.0, 1.0, 1.0)


def box_mesh(w: float, d: float, h: float,
             x0: float = 0.0, y0: float = 0.0, z0: float = 0.0) -> Mesh:
    """Alias Mesh.box."""
    return Mesh.box(w, d, h, x0, y0, z0)


def hollow_cube(w: float, d: float, h: float, t: float) -> Mesh:
    """Kubus berongga (shell luar + shell dalam terbalik) — dipakai uji tebal dinding."""
    if t <= 0 or 2 * t >= min(w, d, h):
        raise ValueError("tebal tidak valid untuk ukuran tersebut")
    luar = Mesh.box(w, d, h)
    dalam = Mesh.box(w - 2 * t, d - 2 * t, h - 2 * t, t, t, t).inverted()
    verts = list(luar.vertices) + list(dalam.vertices)
    ofs = len(luar.vertices)
    faces = list(luar.faces) + [(a + ofs, b + ofs, c + ofs) for (a, b, c) in dalam.faces]
    m = Mesh(verts, faces, name="hollow_cube")
    return m


# ---------------------------------------------------------------------------
# SMOKE — uji mandiri (buka gate sementara)
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        k = Mesh.from_obj(CUBE_OBJ)
        ok = (len(k.vertices) == 8 and len(k.faces) == 12
              and abs(k.volume() - 1.0) < 1e-9)
        hasil.append(("mesh_core.parse_obj", ok,
                      f"v={len(k.vertices)} f={len(k.faces)} vol={k.volume():.9f}"))

        ok = abs(k.volume() - 1.0) < 1e-9 and abs(k.surface_area() - 6.0) < 1e-9
        hasil.append(("mesh_core.vol_area", ok,
                      f"vol={k.volume():.9f} area={k.surface_area():.9f}"))

        bb = k.bounding_box()
        tp = k.topology()
        ok = (abs(bb["min"][0]) < 1e-12 and abs(bb["max"][2] - 1.0) < 1e-12
              and k.watertight()["watertight"] and tp["genus"] == 0)
        hasil.append(("mesh_core.bbox_watertight_genus", ok,
                      f"watertight={k.watertight()['watertight']} genus={tp['genus']}"))

        v2 = k.scaled(2.0)
        r = k.rotated("z", 90.0)
        bbr = r.bounding_box()
        ok = (abs(v2.volume() - 8.0) < 1e-9 and abs(r.volume() - 1.0) < 1e-9
              and abs(bbr["min"][0] + 1.0) < 1e-9 and abs(bbr["max"][0]) < 1e-9)
        hasil.append(("mesh_core.transforms", ok,
                      f"scale vol={v2.volume():.6f} rot bbox x=[{bbr['min'][0]:.3f},{bbr['max'][0]:.3f}]"))

        rt = Mesh.from_obj(k.to_obj())
        ok = abs(rt.volume() - 1.0) < 1e-9 and rt.watertight()["watertight"]
        hasil.append(("mesh_core.obj_roundtrip", ok,
                      f"roundtrip vol={rt.volume():.9f}"))

        inv = k.inverted()
        hc = hollow_cube(1.0, 1.0, 1.0, 0.2)
        ok = (abs(inv.volume(signed=True) + 1.0) < 1e-9
              and abs(hc.volume() - (1.0 - 0.6 ** 3)) < 1e-9
              and hc.watertight()["watertight"])
        hasil.append(("mesh_core.inverted_hollow", ok,
                      f"hollow vol={hc.volume():.6f} (ekspektasi {1.0 - 0.6 ** 3:.6f})"))
    return hasil

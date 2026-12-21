"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.15: Kinematic & Collision Assembly Verification.

Verifikasi kinematik & tabungan rakitan (murni python):
- jenis sendi: revolute (rotasi) & prismatic (translasi), sumbu sembarang
- FK rantai 2D & 3D (matriks homogen 4x4 murni, Rodrigues)
- IK-lite: 2-link analitik (dua cabang siku) + damped least squares numerik
- swept-collision: segmen vs segitiga (Möller–Trumbore), jarak minimum
  (aproksimasi sampel titik/ujung), sapuan range-of-motion, laporan interferensi.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from . import gate_open, require_cad
from .mesh_core import Mesh

Vec3 = Tuple[float, float, float]
Vec2 = Tuple[float, float]
M4 = Tuple[float, ...]   # 16 elemen baris-utama

# ---------------------------------------------------------------------------
# Matriks 4x4 kecil (murni)
# ---------------------------------------------------------------------------
_ID = (1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0)


def _m4_mul(a: M4, b: M4) -> M4:
    o = [0.0] * 16
    for i in range(4):
        for j in range(4):
            o[i * 4 + j] = sum(a[i * 4 + k] * b[k * 4 + j] for k in range(4))
    return tuple(o)


def _m4_translation(t: Vec3) -> M4:
    return (1.0, 0, 0, t[0], 0, 1.0, 0, t[1], 0, 0, 1.0, t[2], 0, 0, 0, 1.0)


def _unit(v: Vec3) -> Vec3:
    n = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    if n < 1e-15:
        raise ValueError("sumbu tidak boleh vektor nol")
    return (v[0] / n, v[1] / n, v[2] / n)


def _m4_rot_axis(axis: Vec3, deg: float) -> M4:
    """Rotasi Rodrigues sekitar sumbu sembarang."""
    kx, ky, kz = _unit(axis)
    th = math.radians(deg)
    c, s, t = math.cos(th), math.sin(th), 1.0 - math.cos(th)
    r = (c + kx * kx * t, kx * ky * t - kz * s, kx * kz * t + ky * s, 0.0,
         ky * kx * t + kz * s, c + ky * ky * t, ky * kz * t - kx * s, 0.0,
         kz * kx * t - ky * s, kz * ky * t + kx * s, c + kz * kz * t, 0.0,
         0.0, 0.0, 0.0, 1.0)
    return r


def _m4_apply(m: M4, p: Vec3) -> Vec3:
    return (m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
            m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
            m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11])


# ---------------------------------------------------------------------------
# Rantai kinematik
# ---------------------------------------------------------------------------
@dataclass
class JointSpec:
    kind: str                      # 'revolute' | 'prismatic'
    axis: Vec3 = (0.0, 0.0, 1.0)
    home: float = 0.0


class KinematicChain:
    """Rantai: sendi ke-i lalu link ke-i (link sepanjang +x lokal).

    Konvensi: semua nilai sendi q dalam RADIAN (revolute) atau mm (prismatic).
    """

    def __init__(self, joints: Sequence[JointSpec], links: Sequence[float]) -> None:
        if len(joints) != len(links):
            raise ValueError("jumlah sendi = jumlah link")
        if any(l <= 0 for l in links):
            raise ValueError("panjang link harus > 0")
        for j in joints:
            if j.kind not in ("revolute", "prismatic"):
                raise ValueError(f"jenis sendi {j.kind!r} tidak dikenal")
        self.joints = list(joints)
        self.links = list(links)

    def _sendi(self, j: JointSpec, q: float) -> M4:
        # q selalu dalam RADIAN (konsisten dengan fk_2d & IK); revolute
        # dikonversi derajat di dalam matriks.
        if j.kind == "revolute":
            return _m4_rot_axis(j.axis, math.degrees(q))
        ax = _unit(j.axis)
        return _m4_translation((ax[0] * q, ax[1] * q, ax[2] * q))

    @require_cad
    def fk(self, q: Sequence[float]) -> Dict[str, object]:
        """FK 3D: {positions: [basis, j1, ..., end], end, transforms}."""
        if len(q) != len(self.joints):
            raise ValueError("panjang q = jumlah sendi")
        T: M4 = _ID
        posisi: List[Vec3] = [(0.0, 0.0, 0.0)]
        trafos: List[M4] = []
        for j, link, qi in zip(self.joints, self.links, q):
            T = _m4_mul(T, self._sendi(j, qi))
            T = _m4_mul(T, _m4_translation((link, 0.0, 0.0)))
            trafos.append(T)
            posisi.append(_m4_apply(T, (0.0, 0.0, 0.0)))
        return {"positions": posisi, "end": posisi[-1], "transforms": trafos}

    def fk_2d(self, q: Sequence[float]) -> List[Vec2]:
        """FK planar cepat (sendi revolute sekitar z)."""
        x, y = 0.0, 0.0
        th = 0.0
        out: List[Vec2] = [(0.0, 0.0)]
        for qi, link in zip(q, self.links):
            th += qi
            x += link * math.cos(th)
            y += link * math.sin(th)
            out.append((x, y))
        return out


# ---------------------------------------------------------------------------
# IK
# ---------------------------------------------------------------------------
@require_cad
def ik_2link(l1: float, l2: float, target: Vec2,
              eps: float = 1e-9) -> Dict[str, object]:
    """IK analitik 2-link: dua solusi (siku atas/bawah) bila terjangkau."""
    if l1 <= 0 or l2 <= 0:
        raise ValueError("panjang link harus > 0")
    tx, ty = target
    D = (tx * tx + ty * ty - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    if D < -1.0 - eps or D > 1.0 + eps:
        return {"reachable": False, "solutions": [], "target": target}
    D = max(-1.0, min(1.0, D))
    solusi = []
    for tanda in (1.0, -1.0):
        t2 = tanda * math.acos(D)
        t1 = math.atan2(ty, tx) - math.atan2(l2 * math.sin(t2), l1 + l2 * math.cos(t2))
        solusi.append({"q1": t1, "q2": t2})
    return {"reachable": True, "solutions": solusi, "target": target}


@require_cad
def ik_dls(chain: KinematicChain, target: Vec2, q0: Optional[Sequence[float]] = None,
           lam: float = 0.05, iters: int = 200, tol: float = 1e-4) -> Dict[str, object]:
    """IK damped least squares numerik (Jakobian numerik 2×n)."""
    n = len(chain.joints)
    q = list(q0) if q0 is not None else [0.0] * n
    dh = 1e-6
    err = float("inf")
    for it in range(1, iters + 1):
        e2 = chain.fk_2d(q)
        ex, ey = target[0] - e2[-1][0], target[1] - e2[-1][1]
        err = math.hypot(ex, ey)
        if err < tol:
            return {"ok": True, "q": q, "err": err, "iters": it}
        # Jakobian 2×n numerik
        J = [[0.0] * n, [0.0] * n]
        for k in range(n):
            qp = list(q)
            qp[k] += dh
            p2 = chain.fk_2d(qp)
            J[0][k] = (p2[-1][0] - e2[-1][0]) / dh
            J[1][k] = (p2[-1][1] - e2[-1][1]) / dh
        # A = J Jᵀ + λ²I (2×2), Δθ = Jᵀ A⁻¹ e
        a11 = sum(J[0][k] * J[0][k] for k in range(n)) + lam * lam
        a22 = sum(J[1][k] * J[1][k] for k in range(n)) + lam * lam
        a12 = sum(J[0][k] * J[1][k] for k in range(n))
        det = a11 * a22 - a12 * a12
        if abs(det) < 1e-18:
            break
        # invers 2×2 eksplisit
        b1 = (a22 * ex - a12 * ey) / det
        b2 = (a11 * ey - a12 * ex) / det
        for k in range(n):
            q[k] += J[0][k] * b1 + J[1][k] * b2
    e2 = chain.fk_2d(q)
    err = math.hypot(target[0] - e2[-1][0], target[1] - e2[-1][1])
    return {"ok": err < tol, "q": q, "err": err, "iters": iters}


# ---------------------------------------------------------------------------
# Tabungan: segmen vs segitiga (Möller) + jarak minimum
# ---------------------------------------------------------------------------
@require_cad
def segment_triangle_hit(p0: Vec3, p1: Vec3, a: Vec3, b: Vec3, c: Vec3,
                         eps: float = 1e-12) -> Optional[Dict[str, float]]:
    """Uji segmen [p0,p1] vs segitiga (t ∈ [0,1])."""
    d = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    e1 = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    e2 = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    px = d[1] * e2[2] - d[2] * e2[1]
    py = d[2] * e2[0] - d[0] * e2[2]
    pz = d[0] * e2[1] - d[1] * e2[0]
    det = e1[0] * px + e1[1] * py + e1[2] * pz
    if abs(det) < eps:
        return None
    inv = 1.0 / det
    tv = (p0[0] - a[0], p0[1] - a[1], p0[2] - a[2])
    u = (tv[0] * px + tv[1] * py + tv[2] * pz) * inv
    if u < -1e-9 or u > 1.0 + 1e-9:
        return None
    qx = tv[1] * e1[2] - tv[2] * e1[1]
    qy = tv[2] * e1[0] - tv[0] * e1[2]
    qz = tv[0] * e1[1] - tv[1] * e1[0]
    v = (d[0] * qx + d[1] * qy + d[2] * qz) * inv
    if v < -1e-9 or u + v > 1.0 + 1e-9:
        return None
    t = (e2[0] * qx + e2[1] * qy + e2[2] * qz) * inv
    if t < -1e-9 or t > 1.0 + 1e-9:
        return None
    titik = (p0[0] + t * (p1[0] - p0[0]),
             p0[1] + t * (p1[1] - p0[1]),
             p0[2] + t * (p1[2] - p0[2]))
    return {"t": t, "u": u, "v": v, "point": titik}


def _titik_terdekat_segitiga(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    """Titik terdekat pada segitiga dari p (klasik,Edge-clamped)."""
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    ac = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    ap = (p[0] - a[0], p[1] - a[1], p[2] - a[2])
    d1 = ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2]
    d2 = ac[0] * ap[0] + ac[1] * ap[1] + ac[2] * ap[2]
    if d1 <= 0 and d2 <= 0:
        return a
    bp = (p[0] - b[0], p[1] - b[1], p[2] - b[2])
    d3 = ab[0] * bp[0] + ab[1] * bp[1] + ab[2] * bp[2]
    d4 = ac[0] * bp[0] + ac[1] * bp[1] + ac[2] * bp[2]
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        s = d1 / (d1 - d3) if (d1 - d3) else 0.0
        return (a[0] + s * ab[0], a[1] + s * ab[1], a[2] + s * ab[2])
    cp = (p[0] - c[0], p[1] - c[1], p[2] - c[2])
    d5 = ab[0] * cp[0] + ab[1] * cp[1] + ab[2] * cp[2]
    d6 = ac[0] * cp[0] + ac[1] * cp[1] + ac[2] * cp[2]
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        s = d2 / (d2 - d6) if (d2 - d6) else 0.0
        return (a[0] + s * ac[0], a[1] + s * ac[1], a[2] + s * ac[2])
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        den = (d4 - d3) + (d5 - d6)
        s = (d4 - d3) / den if den else 0.0
        return (b[0] + s * (c[0] - b[0]), b[1] + s * (c[1] - b[1]), b[2] + s * (c[2] - b[2]))
    n = (ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0])
    nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2]
    r = (n[0] * ap[0] + n[1] * ap[1] + n[2] * ap[2]) / (nn or 1.0)
    return (p[0] - r * n[0], p[1] - r * n[1], p[2] - r * n[2])


def _d_pt_seg3(p: Vec3, a: Vec3, b: Vec3) -> float:
    vx, vy, vz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    L2 = vx * vx + vy * vy + vz * vz
    if L2 < 1e-18:
        return math.dist(p, a)
    t = max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy + (p[2] - a[2]) * vz) / L2))
    return math.dist(p, (a[0] + t * vx, a[1] + t * vy, a[2] + t * vz))


@require_cad
def min_distance_segment_mesh(p0: Vec3, p1: Vec3, mesh: Mesh) -> float:
    """0.0 bila menabrak; selain itu aproksimasi jarak minimum
    (ujung segmen→segitiga dan vertex segitiga→segmen)."""
    V = mesh.vertices
    for (a, b, c) in mesh.faces:
        if segment_triangle_hit(p0, p1, V[a], V[b], V[c]) is not None:
            return 0.0
    terbaik = float("inf")
    for p in (p0, p1):
        for (a, b, c) in mesh.faces:
            q = _titik_terdekat_segitiga(p, V[a], V[b], V[c])
            terbaik = min(terbaik, math.dist(p, q))
    for (a, b, c) in mesh.faces:
        for v in (V[a], V[b], V[c]):
            terbaik = min(terbaik, _d_pt_seg3(v, p0, p1))
    return terbaik


@require_cad
def sweep_rom(chain: KinematicChain, mesh: Mesh, joint_idx: int,
              nilai: Sequence[float], dasar: Optional[Sequence[float]] = None) -> List[Dict[str, object]]:
    """Sapuan ROM satu sendi: FK tiap nilai → cek tabungan tiap link vs mesh."""
    if not (0 <= joint_idx < len(chain.joints)):
        raise ValueError("indeks sendi di luar jangkauan")
    q0 = list(dasar) if dasar is not None else [j.home for j in chain.joints]
    baris: List[Dict[str, object]] = []
    for v in nilai:
        q = list(q0)
        q[joint_idx] = v
        fk = chain.fk(q)
        pos = fk["positions"]  # type: ignore[index]
        nabrak = False
        jarak_min = float("inf")
        for i in range(len(pos) - 1):
            d = min_distance_segment_mesh(pos[i], pos[i + 1], mesh)  # type: ignore[index]
            if d <= 0.0:
                nabrak = True
                break
            jarak_min = min(jarak_min, d)
        baris.append({"value": v, "collision": nabrak,
                      "min_dist": 0.0 if nabrak else jarak_min})
    return baris


@require_cad
def interference_report(baris: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Ringkasan interferensi dari hasil sapuan."""
    nabrak = [b for b in baris if b["collision"]]
    bebas = [b for b in baris if not b["collision"]]
    jarak = [float(b["min_dist"]) for b in bebas]
    return {"total": len(baris), "collisions": len(nabrak), "free": len(bebas),
            "min_dist_overall": min(jarak) if jarak else None}


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def _dekat(a: Sequence[float], b: Sequence[float], tol: float = 1e-9) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        from .mesh_core import unit_cube
        kubus = unit_cube()

        c3 = KinematicChain([JointSpec("revolute")] * 3, [1.0, 1.0, 1.0])
        pos2 = c3.fk_2d([0.0, math.radians(90), math.radians(-90)])
        eks2 = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (2.0, 1.0)]
        ok = len(pos2) == 4 and all(_dekat(p, e) for p, e in zip(pos2, eks2))
        hasil.append(("kinematics.fk2d", ok,
                      f"posisi={[(round(x, 6), round(y, 6)) for x, y in pos2]}"))

        fk = c3.fk([0.0, math.radians(90), math.radians(-90)])
        ujung = fk["end"]  # type: ignore[index]
        ok = abs(ujung[0] - 2.0) < 1e-9 and abs(ujung[1] - 1.0) < 1e-9 and abs(ujung[2]) < 1e-12

        cy = KinematicChain([JointSpec("revolute", axis=(0.0, 1.0, 0.0))], [1.0])
        ujung_y = cy.fk([math.radians(90.0)])["end"]  # type: ignore[index]
        ok = ok and abs(ujung_y[0]) < 1e-9 and abs(ujung_y[1]) < 1e-9 and abs(ujung_y[2] + 1.0) < 1e-9
        hasil.append(("kinematics.fk3d", ok,
                      f"rantai-z ujung=({ujung[0]:.3f},{ujung[1]:.3f},{ujung[2]:.3f}), "
                      f"sumbu-y ujung=({ujung_y[0]:.3f},{ujung_y[1]:.3f},{ujung_y[2]:.3f})"))

        cp = KinematicChain([JointSpec("prismatic", axis=(0.0, 0.0, 1.0))], [1.0])
        ujung_p = cp.fk([0.5])["end"]  # type: ignore[index]
        ok = (abs(ujung_p[0] - 1.0) < 1e-9 and abs(ujung_p[1]) < 1e-9
              and abs(ujung_p[2] - 0.5) < 1e-9)
        hasil.append(("kinematics.prismatic", ok,
                      f"ujung=({ujung_p[0]:.3f},{ujung_p[1]:.3f},{ujung_p[2]:.3f})"))

        ik = ik_2link(1.0, 1.0, (1.2, 0.5))
        ok = ik["reachable"] and len(ik["solutions"]) == 2  # type: ignore[index]
        if ok:
            for s in ik["solutions"]:  # type: ignore[index]
                c2 = KinematicChain([JointSpec("revolute")] * 2, [1.0, 1.0])
                p = c2.fk_2d([s["q1"], s["q2"]])
                ok = ok and math.hypot(p[-1][0] - 1.2, p[-1][1] - 0.5) < 1e-9
        hasil.append(("kinematics.ik2link", ok, "kedua cabang FK balik ke target"))

        jauh = ik_2link(1.0, 1.0, (2.5, 0.0))
        ok = not jauh["reachable"]  # type: ignore[index]
        hasil.append(("kinematics.ik_unreachable", ok, "target 2.5 diluar jangkauan"))

        dls = ik_dls(c3, (1.5, 0.8))
        p = c3.fk_2d(dls["q"])  # type: ignore[index]
        ok = bool(dls["ok"]) and math.hypot(p[-1][0] - 1.5, p[-1][1] - 0.8) < 1e-3
        hasil.append(("kinematics.ik_dls", ok,
                      f"err akhir={dls['err']:.2e} iter={dls['iters']}"))  # type: ignore[index]

        V = kubus.vertices
        seg = ((0.5, -1.0, 0.5), (0.5, 2.0, 0.5))
        hit = None
        titik = (0.0, 0.0, 0.0)
        for (a, b, c) in kubus.faces:
            hit = segment_triangle_hit(seg[0], seg[1], V[a], V[b], V[c])
            if hit:
                titik = hit["point"]  # type: ignore[index]
                break
        ok = hit is not None and abs(hit["t"] - 1.0 / 3.0) < 1e-9  # type: ignore[index]
        ok = ok and _dekat(titik, (0.5, 0.0, 0.5), 1e-9)
        hasil.append(("kinematics.moller_hit", ok,
                      f"t={hit['t']:.6f} titik=({titik[0]:.3f},{titik[1]:.3f},{titik[2]:.3f})"))  # type: ignore[index]

        d = min_distance_segment_mesh((0.5, 2.0, 0.5), (0.5, 3.0, 0.5), kubus)
        eks = 1.0  # titik (0.5,1,0.5) di interior wajah belakang (y=1)
        ok = abs(d - eks) < 1e-6
        hasil.append(("kinematics.min_dist", ok, f"jarak={d:.6f} (eks {eks:.6f})"))

        lengan = KinematicChain([JointSpec("revolute")] * 2, [1.0, 1.0])
        rintangan = kubus.translated(1.8, -0.5, -0.5)
        baris = sweep_rom(lengan, rintangan, 1,
                          [math.radians(a) for a in range(-90, 91, 30)])
        rep = interference_report(baris)
        ok = rep["collisions"] >= 1 and rep["free"] >= 1 and rep["total"] == 7  # type: ignore[operator]
        hasil.append(("kinematics.rom_sweep", ok,
                      f"tabrak={rep['collisions']} bebas={rep['free']} dari {rep['total']}"))
    return hasil

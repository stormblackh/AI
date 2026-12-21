"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.5: Automated DRC Feedback Loop.
Teknik 6.11: SPICE Circuit Simulation Loop.

Dua mesin verifikasi dalam satu modul:

DRC (Teknik 6.5) — geometri pad 2D murni python:
- jarak circle-circle / circle-rect / rect-rect (axis-aligned eksak)
- matriks clearance per kelas jaring (signal/power)
- silkscreen menimpa pad, jaring tak terhubung
- saran perbaikan → patch → terapkan → cek ulang (loop sampai lulus / max iter).

SPICE (Teknik 6.11) — wrapper CLI ngspice + fallback analitik murni:
- writer netlist (R/C/L/V/I/subckt) + analisis (.tran/.op)
- mode dry-run (tanpa binary): RC orde-1 melalui integrator RK4
- parse .out (titik kerja & transien), sweep parameter → tabel hasil,
  cek tangga RC terhadap rumus analitik 1-exp(-t/RC).
"""
from __future__ import annotations

import math
import re
import shutil
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import gate_open, require_cad
from .pcb import POWER_NETS

# ---------------------------------------------------------------------------
# DRC — geometri pad/silk (murni)
# ---------------------------------------------------------------------------
@dataclass
class Pad:
    """Pad 2D: circle (r) atau rect (w×h, rot derajat)."""
    refdes: str
    net: str
    kind: str = "circle"          # 'circle' | 'rect'
    x: float = 0.0
    y: float = 0.0
    r: float = 0.5
    w: float = 1.0
    h: float = 1.0
    rot: float = 0.0

    def center(self) -> Tuple[float, float]:
        return (self.x, self.y)


@dataclass
class Silk:
    """Garis silkscreen (segmen)."""
    x1: float
    y1: float
    x2: float
    y2: float
    width: float = 0.2
    layer: str = "F.SilkS"


DEFAULT_CLEARANCE: Dict[str, Dict[str, float]] = {
    "signal": {"signal": 0.20, "power": 0.40},
    "power": {"signal": 0.40, "power": 0.40},
}


def net_class(net: str) -> str:
    """Kelas jaring: power bila namanya jaring bertenaga."""
    return "power" if net in POWER_NETS else "signal"


def clearance_of(matrix: Dict[str, Dict[str, float]], a: str, b: str) -> float:
    m = matrix or DEFAULT_CLEARANCE
    return m.get(a, m["signal"]).get(b, m["signal"]["signal"])


def _rect_local(pad: Pad) -> Tuple[float, float, float, float]:
    """Rect dalam kerangka lokal (pusat 0,0, tanpa rotasi)."""
    return (-pad.w / 2.0, -pad.h / 2.0, pad.w / 2.0, pad.h / 2.0)


def _d_circle_circle(a: Pad, b: Pad) -> float:
    return math.hypot(a.x - b.x, a.y - b.y) - a.r - b.r


def _d_circle_rect(c: Pad, t: Pad) -> float:
    """Eksak: jarak circle ke rect (rect dirotasi dulu ke kerangka lokal)."""
    th = math.radians(t.rot)
    dx, dy = c.x - t.x, c.y - t.y
    lx = dx * math.cos(th) + dy * math.sin(th)
    ly = -dx * math.sin(th) + dy * math.cos(th)
    x0, y0, x1, y1 = _rect_local(t)
    qx = min(max(lx, x0), x1)
    qy = min(max(ly, y0), y1)
    return math.hypot(lx - qx, ly - qy) - c.r


def _d_rect_rect(a: Pad, b: Pad) -> float:
    """Eksak untuk axis-aligned; rotasi → aproksimasi sudut (dokumentasi)."""
    if a.rot == 0.0 and b.rot == 0.0:
        ax0, ay0, ax1, ay1 = a.x - a.w / 2, a.y - a.h / 2, a.x + a.w / 2, a.y + a.h / 2
        bx0, by0, bx1, by1 = b.x - b.w / 2, b.y - b.h / 2, b.x + b.w / 2, b.y + b.h / 2
        dx = max(0.0, ax0 - bx1, bx0 - ax1)
        dy = max(0.0, ay0 - by1, by0 - ay1)
        return math.hypot(dx, dy)
    # aproksimasi: jarak sudut-satu-ke-rect-lain (batas atas, cukup untuk DRC)
    best = []
    for s, t in ((a, b), (b, a)):
        for kx in (-1, 1):
            for ky in (-1, 1):
                p = Pad("k", "X", "circle", s.x + kx * s.w / 2, s.y + ky * s.h / 2, r=0.0)
                best.append(_d_circle_rect(p, t))
    return min(best)


def _jarak(a: Pad, b: Pad) -> float:
    if a.kind == "circle" and b.kind == "circle":
        return _d_circle_circle(a, b)
    if a.kind == "circle" and b.kind == "rect":
        return _d_circle_rect(a, b)
    if a.kind == "rect" and b.kind == "circle":
        return _d_circle_rect(b, a)
    return _d_rect_rect(a, b)


@require_cad
def check_spacing(pads: Sequence[Pad], matrix: Optional[Dict[str, Dict[str, float]]] = None
                  ) -> List[Dict[str, object]]:
    """Pelanggaran jarak antar pad jaring berbeda."""
    v: List[Dict[str, object]] = []
    for i in range(len(pads)):
        for j in range(i + 1, len(pads)):
            a, b = pads[i], pads[j]
            if a.net == b.net:
                continue
            d = _jarak(a, b)
            butuh = clearance_of(matrix, net_class(a.net), net_class(b.net))
            if d < butuh - 1e-12:
                v.append({"code": "NET_SPACING", "a": a.refdes, "b": b.refdes,
                          "net_a": a.net, "net_b": b.net,
                          "dist": round(d, 4), "required": butuh})
    return v


def _d_point_seg(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    vx, vy = x2 - x1, y2 - y1
    L2 = vx * vx + vy * vy
    if L2 < 1e-18:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / L2))
    return math.hypot(px - (x1 + t * vx), py - (y1 + t * vy))


@require_cad
def check_silkscreen(silks: Sequence[Silk], pads: Sequence[Pad],
                     min_gap: float = 0.15) -> List[Dict[str, object]]:
    """Silkscreen menimpa pad (jarak segmen-ke-pad < gap)."""
    v: List[Dict[str, object]] = []
    for s in silks:
        for p in pads:
            if p.kind == "circle":
                d = _d_point_seg(p.x, p.y, s.x1, s.y1, s.x2, s.y2) - p.r
            else:
                d = min(_d_point_seg(p.x + kx * p.w / 2, p.y + ky * p.h / 2,
                                     s.x1, s.y1, s.x2, s.y2)
                        for kx in (-1, 1) for ky in (-1, 1))
            if d < s.width / 2.0 + min_gap - 1e-12:
                v.append({"code": "SILK_OVER_PAD", "silk": f"({s.x1},{s.y1})-({s.x2},{s.y2})",
                          "pad": p.refdes, "net": p.net,
                          "dist": round(d, 4), "required": s.width / 2.0 + min_gap})
    return v


@require_cad
def unconnected_nets(nl: Any) -> List[Dict[str, object]]:
    """Jaring dengan < 2 node (netlist pcb.Netlist atau objek .nets serupa)."""
    v: List[Dict[str, object]] = []
    for net, nodes in sorted(nl.nets.items()):
        if len(nodes) < 2:
            v.append({"code": "UNCONNECTED_NET", "net": net, "nodes": len(nodes)})
    return v


@require_cad
def suggest_fixes(violations: Sequence[Dict[str, object]], pads: Sequence[Pad],
                  slack: float = 0.05) -> List[Dict[str, object]]:
    """Patch list: geser pad B menjauhi pad A sepanjang sumbu penghubung."""
    by_ref = {p.refdes: p for p in pads}
    patch: List[Dict[str, object]] = []
    for v in violations:
        if v.get("code") != "NET_SPACING":
            continue
        a = by_ref.get(str(v["a"]))
        b = by_ref.get(str(v["b"]))
        if a is None or b is None:
            continue
        ux, uy = b.x - a.x, b.y - a.y
        n = math.hypot(ux, uy)
        if n < 1e-12:
            ux, uy, n = 1.0, 0.0, 1.0
        kurang = float(v["required"]) + slack - float(v["dist"])
        if kurang <= 0:
            continue
        patch.append({"pad": b.refdes, "op": "move",
                      "dx": round(ux / n * kurang, 4), "dy": round(uy / n * kurang, 4)})
    return patch


@require_cad
def apply_patches(pads: Sequence[Pad], patches: Sequence[Dict[str, object]]) -> List[Pad]:
    """Terapkan patch (geser pad) pada salinan daftar pad."""
    baru = [_copy_pad(p) for p in pads]  # salinan dangkal
    indeks = {p.refdes: i for i, p in enumerate(baru)}
    for pt in patches:
        i = indeks.get(str(pt["pad"]))
        if i is None:
            continue
        baru[i].x += float(pt["dx"])
        baru[i].y += float(pt["dy"])
    return baru


def _copy_pad(p: Pad) -> Pad:
    return Pad(p.refdes, p.net, p.kind, p.x, p.y, p.r, p.w, p.h, p.rot)


@require_cad
def drc_loop(pads: Sequence[Pad], matrix: Optional[Dict[str, Dict[str, float]]] = None,
             silks: Sequence[Silk] = (), netlist: Any = None,
             max_iter: int = 8) -> Dict[str, object]:
    """Loop DRC: cek → saran → patch → cek ulang, sampai lulus atau max_iter."""
    current = list(pads)
    semua_patch: List[Dict[str, object]] = []
    riwayat: List[Dict[str, object]] = []
    for it in range(1, max_iter + 1):
        v = check_spacing(current, matrix)
        s = check_silkscreen(silks, current) if silks else []
        riwayat.append({"iter": it, "spacing": len(v), "silk": len(s)})
        if not v and not s:
            break
        patch = suggest_fixes(v, current)
        if not patch:
            break  # tidak bisa diperbaiki otomatis (mis. pelanggaran silk)
        semua_patch += patch
        current = apply_patches(current, patch)
    akhir = check_spacing(current, matrix)
    silk_akhir = check_silkscreen(silks, current) if silks else []
    extra = unconnected_nets(netlist) if netlist is not None else []
    status = "pass" if (not akhir and not silk_akhir) else "fail"
    return {"status": status,
            "iterations": len(riwayat), "history": riwayat, "patches": semua_patch,
            "violations": akhir + silk_akhir, "unconnected": extra, "pads": current}


# ---------------------------------------------------------------------------
# SPICE — netlist writer + ngspice wrapper + fallback RK4
# ---------------------------------------------------------------------------
def _fmt_spice(v: float) -> str:
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return f"{v:.6g}"


@require_cad
def write_netlist(comps: Sequence[Dict[str, Any]], analyses: Sequence[str],
                  judul: str = "kilo-swarm") -> str:
    """Writer netlist SPICE (R/C/L/V/I + .subckt)."""
    baris: List[str] = [f"* {judul} — cad_engineering.verification"]

    def emit(c: Dict[str, Any]) -> List[str]:
        t = c["t"]
        if t == "SUBCKT":
            dalam = [f"  {l}" for l in emit_list(c["body"])]
            prm = " ".join(f"{k}={v}" for k, v in c.get("params", {}).items())
            head = f".subckt {c['name']} {' '.join(c['nodes'])}"
            if prm:
                head += f" {prm}"
            return [head] + dalam + [f".ends {c['name']}"]
        nodes = " ".join(c["nodes"])
        if t in ("R", "C", "L"):
            return [f"{c['name']} {nodes} {c['value']}"]
        if t in ("V", "I"):
            if c.get("step"):
                return [f"{c['name']} {nodes} PWL(0 0 1n {_fmt_spice(float(c['dc']))})"]
            return [f"{c['name']} {nodes} DC {_fmt_spice(float(c['dc']))}"]
        raise ValueError(f"tipe komponen {t!r} tidak dikenal")

    def emit_list(cs: Sequence[Dict[str, Any]]) -> List[str]:
        out: List[str] = []
        for c in cs:
            out += emit(c)
        return out

    baris += emit_list(comps)
    for a in analyses:
        baris.append(a)
    baris += [".control", "run", ".endc", ".end"]
    return "\n".join(baris) + "\n"


_RC_PAT = re.compile(r"^([RCLV])(\w+)\s+(\S+)\s+(\S+)\s+(.+)$", re.M)


@require_cad
def detect_rc_step(text: str) -> Optional[Dict[str, float]]:
    """Deteksi pola RC-tangga: V(in→0), R(in→out), C(out→0)."""
    Rs: Dict[str, Tuple[str, str, str]] = {}
    Cs: Dict[str, Tuple[str, str, str]] = {}
    Vs: Dict[str, Tuple[str, str, str]] = {}
    for t, nama, n1, n2, val in _RC_PAT.findall(text):
        rec = (n1, n2, val)
        if t == "R":
            Rs[nama] = rec
        elif t == "C":
            Cs[nama] = rec
        elif t == "V":
            Vs[nama] = rec
    if len(Rs) != 1 or len(Cs) != 1 or len(Vs) != 1:
        return None
    (rn, (r1, r2, rv)), = Rs.items()
    (cn, (c1, c2, cv)), = Cs.items()
    (vn, (v1, v2, vv)), = Vs.items()
    if not (r1 == v1 and r2 == c1 and c2 == "0" and v2 == "0"):
        return None
    try:
        R = _angka(rv)
        C = _angka(cv)
        m = re.search(r"PWL\(([^)]*)\)", vv)
        if m:  # sumber tangga: PWL(0 0 1n V) → nilai akhir = titik terakhir
            V = _angka(m.group(1).split()[-1])
        else:
            V = _angka(vv.split()[-1])  # 'DC 5' → '5'
    except (ValueError, IndexError):
        return None
    return {"R": R, "C": C, "V": V, "out": r2}


_SUF = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3,
        "k": 1e3, "meg": 1e6, "g": 1e9, "t": 1e12}


def _angka(t: str) -> float:
    """Parse angka SPICE ('1k', '100n', '5')."""
    t = t.strip().lower()
    for suf in ("meg", "k", "m", "u", "n", "p", "f", "g", "t"):
        if t.endswith(suf):
            return float(t[:-len(suf)]) * _SUF[suf]
    return float(t)


def _rk4(f, y0, t0, t1, langkah=400):
    """RK4 murni: integrasi y'=f(t,y) dari t0→t1."""
    y = y0
    dt = (t1 - t0) / langkah
    t = t0
    for _ in range(langkah):
        k1 = f(t, y)
        k2 = f(t + dt / 2, y + dt / 2 * k1)
        k3 = f(t + dt / 2, y + dt / 2 * k2)
        k4 = f(t + dt, y + dt * k3)
        y += dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
    return y


@require_cad
def rc_step_rk4(R: float, C: float, V: float, times: Sequence[float]) -> List[float]:
    """Respons tangga RC orde-1 lewat RK4 (v(0)=0)."""
    tau = R * C
    f = lambda t, v: (V - v) / tau if tau > 0 else 0.0  # noqa: E731
    y = 0.0
    t = 0.0
    out: List[float] = []
    for tt in times:
        y = _rk4(f, y, t, tt, langkah=400)
        t = tt
        out.append(y)
    return out


@require_cad
def check_step_response(R: float, C: float, V: float, t_end: float,
                        sampel: int = 12, tol: float = 1e-6) -> Dict[str, object]:
    """Bandingkan RK4 vs rumus analitik V(1-exp(-t/tau)) — fallback murni."""
    tau = R * C
    times = [t_end * (i + 1) / sampel for i in range(sampel)]
    num = rc_step_rk4(R, C, V, times)
    ana = [V * (1.0 - math.exp(-t / tau)) for t in times]
    err = max(abs(a - b) for a, b in zip(num, ana))
    return {"ok": err < tol, "max_err": err, "tol": tol, "tau": tau,
            "times": times, "numeric": num, "analytic": ana}


class NgSpice:
    """Wrapper CLI ngspice dengan mode dry-run (fallback analitik RK4)."""

    def __init__(self, binary: str = "ngspice", dry_run: Optional[bool] = None) -> None:
        self.binary = binary
        if dry_run is None:
            dry_run = shutil.which(binary) is None
        self.dry_run = dry_run

    @require_cad
    def run(self, netlist_text: str, out_path: Optional[str] = None,
            times: Optional[Sequence[float]] = None) -> Dict[str, object]:
        """Jalankan netlist; hasil .out diparse. Dry-run: RC analitik bila cocok."""
        if not self.dry_run:
            import subprocess
            import tempfile
            with tempfile.NamedTemporaryFile("w", suffix=".cir", delete=False) as f:
                f.write(netlist_text)
                cir = f.name
            proc = subprocess.run([self.binary, "-b", cir], capture_output=True,
                                  text=True, timeout=60)
            teks = proc.stdout
            mode = "live"
        else:
            rc = detect_rc_step(netlist_text)
            teks = self._dry_out(rc, netlist_text, times)
            mode = "dry-run"
        if out_path:
            with open(out_path, "w") as f:
                f.write(teks)
        return {"mode": mode, "binary": None if self.dry_run else self.binary,
                "out": teks, "parsed": self.parse_out(teks)}

    def _dry_out(self, rc: Optional[Dict[str, float]], judul: str,
                 times: Optional[Sequence[float]]) -> str:
        """Fabricate .out dari model analitik (dry-run)."""
        if rc is None:
            return (f"Title: {judul}\n(dry-run cad_engineering — netlist bukan RC-tangga)\n"
                    "Plotname: Operating Point\n")
        if times is None:
            times = [rc["R"] * rc["C"] * (i + 1) for i in range(8)]
        num = rc_step_rk4(rc["R"], rc["C"], rc["V"], times)
        tau = rc["R"] * rc["C"]
        baris = [f"Title: {judul} (dry-run)", "Plotname: Operating Point",
                 f"v({rc['out']}) = {_fmt_spice(num[-1])}",
                 "Plotname: Transient",
                 f"Variables: t v({rc['out']})"]
        for t, v in zip(times, num):
            baris.append(f"{t:.6e} {v:.6e} ; tau={_fmt_spice(tau)}")
        return "\n".join(baris) + "\n"

    @require_cad
    def parse_out(self, text: str) -> Dict[str, object]:
        """Parse .out: 'name = value' (op) dan tabel transien 'Variables:'."""
        op: Dict[str, float] = {}
        tran: Dict[str, List[float]] = {}
        kolom: List[str] = []
        for baris in text.splitlines():
            t = baris.strip()
            if not t or t.startswith(("Title:", "Plotname:", "(")):
                continue
            if t.startswith("Variables:"):
                kolom = [x for x in t.split()[1:]]
                for k in kolom:
                    tran[k] = []
                continue
            if not kolom:
                m = re.fullmatch(r"([A-Za-z_][\w()]*)\s*=\s*([-\d.eE+]+)", t)
                if m:
                    op[m.group(1)] = float(m.group(2))
                continue
            bag = t.split(";")[0].split()
            if len(bag) == len(kolom) and all(_is_num(x) for x in bag):
                for k, v in zip(kolom, bag):
                    tran[k].append(float(v))
        return {"op": op, "tran": tran}

    @require_cad
    def sweep(self, comps: Sequence[Dict[str, Any]], param_name: str,
              values: Sequence[float], analysis: str = ".tran 1u 1m",
              times: Optional[Sequence[float]] = None) -> List[Dict[str, object]]:
        """Sweep parameter → tabel hasil per nilai."""
        tabel: List[Dict[str, object]] = []
        for v in values:
            cs = []
            for c in comps:
                c2 = dict(c)
                if c2.get("t") == "SUBCKT":
                    c2["params"] = {k: (v if k == param_name else vv)
                                    for k, vv in c2.get("params", {}).items()}
                elif c2["name"] == param_name:
                    c2["value"] = _fmt_spice(v)
                cs.append(c2)
            teks = write_netlist(cs, [analysis], judul=f"sweep {param_name}={v}")
            r = self.run(teks, times=times)
            tabel.append({"param": v, "mode": r["mode"], "parsed": r["parsed"]})
        return tabel


def _is_num(t: str) -> bool:
    try:
        float(t)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        # ---- DRC: dua pad terlalu dekat → loop patch → lulus ----
        pads = [Pad("R1.1", "A", "circle", 5.0, 5.0, r=0.5),
                Pad("R2.1", "B", "circle", 5.9, 5.0, r=0.5),
                Pad("T1.1", "A", "rect", 10.0, 10.0, w=2.0, h=1.0),
                Pad("D1.1", "B", "circle", 11.5, 10.0, r=0.4)]
        v0 = check_spacing(pads)
        ok = len(v0) == 2 and all(v["code"] == "NET_SPACING" for v in v0)
        hasil.append(("verification.drc_initial", ok, f"{len(v0)} pelanggaran awal"))

        lop = drc_loop(pads)
        ok = (lop["status"] == "pass" and not lop["violations"]
              and len(lop["patches"]) == 2 and lop["iterations"] == 2)
        d_akhir = _jarak(lop["pads"][0], lop["pads"][1])  # type: ignore[index]
        hasil.append(("verification.drc_loop", ok,
                      f"status={lop['status']} iter={lop['iterations']} "
                      f"jarak akhir R1-R2={d_akhir:.3f} (butuh >= 0.2)"))

        silks = [Silk(4.8, 5.0, 5.2, 5.0, width=0.2)]
        vs = check_silkscreen(silks, pads)
        # R1.1 tertimpa langsung; R2.1 masuk margin (jarak 0.20 < 0.25)
        ok = (len(vs) == 2 and all(v["code"] == "SILK_OVER_PAD" for v in vs))
        hasil.append(("verification.silk_over_pad", ok,
                      f"{len(vs)} pelanggaran silk (tertimpa + margin)"))

        from .pcb import Netlist
        nl = Netlist("uji").add("R1", "R", "10k")
        nl.connect("NC1", "R1", "1")
        ulang = "jaring tunggal"
        un = unconnected_nets(nl)
        ok = len(un) == 1 and un[0]["net"] == "NC1"  # type: ignore[index]
        hasil.append(("verification.unconnected", ok, f"{len(un)} {ulang}"))

        # ---- SPICE: RK4 vs analitik ----
        chk = check_step_response(1e3, 100e-9, 5.0, 1e-3, sampel=12, tol=1e-6)
        ok = bool(chk["ok"]) and abs(chk["numeric"][2] - 5.0 * (1 - math.exp(-2.5))) < 1e-6
        hasil.append(("verification.rc_rk4", ok,
                      f"max_err={chk['max_err']:.2e} tau={chk['tau']:.1e}"))

        comps = [{"t": "V", "name": "V1", "nodes": ("in", "0"), "dc": 5.0, "step": True},
                 {"t": "R", "name": "R1", "nodes": ("in", "out"), "value": "1k"},
                 {"t": "C", "name": "C1", "nodes": ("out", "0"), "value": "100n"}]
        teks = write_netlist(comps, [".tran 1u 1m"], "uji RC")
        ok = ("V1 in 0 PWL(0 0 1n 5)" in teks and "R1 in out 1k" in teks
              and ".tran 1u 1m" in teks and teks.endswith(".end\n"))
        hasil.append(("verification.spice_netlist", ok, f"panjang={len(teks)} B"))

        sub = [{"t": "SUBCKT", "name": "RCS", "nodes": ("p", "n"),
                "params": {"R": "1k"}, "body": [
                    {"t": "R", "name": "Ri", "nodes": ("p", "m"), "value": "1k"},
                    {"t": "C", "name": "Ci", "nodes": ("m", "n"), "value": "100n"}]},
               {"t": "V", "name": "V1", "nodes": ("in", "0"), "dc": 5.0, "step": True}]
        teks_sub = write_netlist(sub, [".op"], "subckt")
        ok = ".subckt RCS p n R=1k" in teks_sub and ".ends RCS" in teks_sub
        hasil.append(("verification.spice_subckt", ok, "subckt/ends tertulis"))

        ng = NgSpice(dry_run=True)
        r = ng.run(teks, times=[1e-4 * (i + 1) for i in range(8)])
        ok = (r["mode"] == "dry-run" and "op" in r["parsed"]
              and len(r["parsed"]["tran"]["t"]) == 8)  # type: ignore[index]
        hasil.append(("verification.ngspice_dryrun", ok,
                      f"mode={r['mode']} baris transien=8"))

        sw = ng.sweep(comps, "R1", [1e3, 2e3, 4e3], times=[1e-4, 2e-4, 4e-4])
        ok = len(sw) == 3
        if ok:
            for baris, tau in zip(sw, [1e-4, 2e-4, 4e-4]):
                tran = baris["parsed"]["tran"]
                idx = min(range(len(tran["t"])),  # type: ignore[index]
                          key=lambda i: abs(tran["t"][i] - tau))  # type: ignore[index]
                ok = ok and abs(tran["v(out)"][idx]  # type: ignore[index]
                                - 5.0 * (1 - math.exp(-1.0))) < 1e-6
        hasil.append(("verification.spice_sweep", ok,
                      f"{len(sw)} baris sweep, v(tau)≈{5.0 * (1 - math.exp(-1)):.4f}"))
    return hasil

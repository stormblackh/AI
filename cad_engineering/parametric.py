"""
Rencana Upgrade — Aspek 6 (3D Spatial Understanding, CAD & Engineering Simulation),
Teknik 6.2: Code-First Parametric CAD Generation.

Generator skrip CAD dari kode (code-first), murni teks:
- ScadBuilder: API bangun node OpenSCAD (box/cylinder/sphere/hull/minkowski/
  linear_extrude/rotate_extrude/difference/union/intersection + translate)
  dengan validasi parameter → keluaran .scad valid.
- to_cadquery(): generator sumber python CadQuery dari pohon node yang sama.
- variants(): tabel parameter → loop varian (satu .scad per varian).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import gate_open, require_cad


def _fmt(v: Any) -> str:
    """Format nilai literal scad: bool → true/false; float rapat."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        if isinstance(v, float) and v == int(v) and abs(v) < 1e15:
            return str(int(v))
        return f"{v:.6g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


class ScadNode:
    """Node pohon skrip: head + params + children."""

    def __init__(self, head: str, params: Sequence[Tuple[str, Any]] = (),
                 children: Sequence["ScadNode"] = ()) -> None:
        self.head = head
        self.params: List[Tuple[str, Any]] = list(params)
        self.children: List[ScadNode] = list(children)

    def to_scad(self, indent: int = 0) -> str:
        pad = "  " * indent
        if not self.params:
            buka = f"{pad}{self.head}()"
        else:
            bag = ", ".join(_fmt(v) if k is None else f"{k}={_fmt(v)}"
                            for k, v in self.params)
            buka = f"{pad}{self.head}({bag})"
        if not self.children:
            return buka + ";"
        dalam = "\n".join(c.to_scad(indent + 1) for c in self.children)
        return f"{buka} {{\n{dalam}\n{pad}}}"


class ScadBuilder:
    """API builder OpenSCAD dengan validasi dimensi positif."""

    def box(self, w: float, d: float, h: float, center: bool = True) -> ScadNode:
        if w <= 0 or d <= 0 or h <= 0:
            raise ValueError("dimensi box harus > 0")
        return ScadNode("cube", [(None, [w, d, h]), ("center", center)])

    def cylinder(self, h: float, r: Optional[float] = None,
                 r1: Optional[float] = None, r2: Optional[float] = None,
                 fn: int = 32) -> ScadNode:
        if h <= 0:
            raise ValueError("tinggi cylinder harus > 0")
        if r is None and (r1 is None or r2 is None):
            raise ValueError("beri r= atau r1= & r2=")
        params: List[Tuple[str, Any]] = [("h", h)]
        if r is not None:
            if r <= 0:
                raise ValueError("radius harus > 0")
            params.append(("r", r))
        else:
            if r1 <= 0 or r2 <= 0:  # type: ignore[operator]
                raise ValueError("radius harus > 0")
            params += [("r1", r1), ("r2", r2)]  # type: ignore[list-item]
        params.append(("$fn", fn))
        return ScadNode("cylinder", params)

    def sphere(self, r: float, fn: int = 32) -> ScadNode:
        if r <= 0:
            raise ValueError("radius harus > 0")
        return ScadNode("sphere", [("r", r), ("$fn", fn)])

    def translate(self, t: Sequence[float], child: ScadNode) -> ScadNode:
        if len(t) != 3:
            raise ValueError("translate butuh 3 angka")
        return ScadNode("translate", [(None, list(t))], [child])

    def difference(self, *anak: ScadNode) -> ScadNode:
        if len(anak) < 2:
            raise ValueError("difference butuh >= 2 anak")
        return ScadNode("difference", (), anak)

    def union(self, *anak: ScadNode) -> ScadNode:
        if not anak:
            raise ValueError("union butuh >= 1 anak")
        return ScadNode("union", (), anak)

    def intersection(self, *anak: ScadNode) -> ScadNode:
        if len(anak) < 2:
            raise ValueError("intersection butuh >= 2 anak")
        return ScadNode("intersection", (), anak)

    def hull(self, *anak: ScadNode) -> ScadNode:
        if not anak:
            raise ValueError("hull butuh >= 1 anak")
        return ScadNode("hull", (), anak)

    def minkowski(self, a: ScadNode, b: ScadNode) -> ScadNode:
        return ScadNode("minkowski", (), [a, b])

    def linear_extrude(self, height: float, child: ScadNode, center: bool = False,
                       twist: float = 0.0, scale: float = 1.0) -> ScadNode:
        if height <= 0:
            raise ValueError("tinggi extrude harus > 0")
        return ScadNode("linear_extrude",
                        [("height", height), ("center", center),
                         ("twist", twist), ("scale", scale)], [child])

    def rotate_extrude(self, child: ScadNode, angle: float = 360.0,
                       fn: int = 32) -> ScadNode:
        if not 0 < angle <= 360:
            raise ValueError("angle rotate_extrude harus (0, 360]")
        return ScadNode("rotate_extrude", [("angle", angle), ("$fn", fn)], [child])


# parameter tanpa nama (posisi) → k=None; render: k=None → hanya nilai.
def _render_head(node: ScadNode) -> str:  # helper kecil (tidak dipakai publik)
    bag = []
    for k, v in node.params:
        bag.append(_fmt(v) if k is None else f"{k}={_fmt(v)}")
    return f"{node.head}({', '.join(bag)})"


# ---------------------------------------------------------------------------
# Validasi & generator CadQuery
# ---------------------------------------------------------------------------
@require_cad
def check_balanced(text: str) -> bool:
    """Semua kurung () [] {} seimbang (syarat .scad/py sintaks benar)."""
    tumpukan: List[str] = []
    pasang = {")": "(", "]": "[", "}": "{"}
    for ch in text:
        if ch in "([{":
            tumpukan.append(ch)
        elif ch in ")]}":
            if not tumpukan or tumpukan.pop() != pasang[ch]:
                return False
    return not tumpukan


def _cq_lines(node: ScadNode, out: List[str], ctr: List[int]) -> str:
    """Rekursi node → baris kode cadquery; kembalikan nama variabel hasil."""
    ctr[0] += 1
    nama = f"_n{ctr[0]}"
    anak = [_cq_lines(c, out, ctr) for c in node.children]
    if node.head == "cube":
        w, d, h = next(v for k, v in node.params if k is None)
        out.append(f"{nama} = cq.Workplane('XY').box({_fmt(w)}, {_fmt(d)}, {_fmt(h)}, centered=True)")
    elif node.head == "cylinder":
        prm = dict((k, v) for k, v in node.params if k)
        if "r" in prm:
            r = prm["r"]
        else:
            r = f"({_fmt(prm['r1'])} + {_fmt(prm['r2'])}) / 2"
        out.append(f"{nama} = cq.Workplane('XY').circle({_fmt(r) if isinstance(r, (int, float)) else r})"
                    f".extrude({_fmt(dict((k, v) for k, v in node.params if k)['h'])})")
    elif node.head == "sphere":
        prm = dict((k, v) for k, v in node.params if k)
        out.append(f"{nama} = cq.Workplane('XY').sphere({_fmt(prm['r'])})")
    elif node.head == "translate":
        t = next(v for k, v in node.params if k is None)
        out.append(f"{nama} = {anak[0]}.translate({_fmt(t)})")
    elif node.head == "difference":
        out.append(f"{nama} = {anak[0]}.cut({anak[1]})")
        for tambahan in anak[2:]:
            out[-1] = f"{nama} = {nama}.cut({tambahan})"
    elif node.head == "union":
        out.append(f"{nama} = {anak[0]}.union({anak[1]})")
        for tambahan in anak[2:]:
            out[-1] = f"{nama} = {nama}.union({tambahan})"
    elif node.head == "intersection":
        out.append(f"{nama} = {anak[0]}.intersect({anak[1]})")
    elif node.head == "hull":
        out.append(f"# hull: cadquery tak punya hull langsung; aproksimasi union")
        out.append(f"{nama} = {anak[0]}.union({anak[1]})" if len(anak) > 1 else f"{nama} = {anak[0]}")
    elif node.head == "minkowski":
        out.append("# minkowski: cadquery tak punya minkowski; aproksimasi union")
        out.append(f"{nama} = {anak[0]}.union({anak[1]})")
    elif node.head == "linear_extrude":
        out.append(f"# linear_extrude: ekstrapolasi .extrude() cadquery")
        out.append(f"{nama} = {anak[0]}.extrude({_fmt(dict((k, v) for k, v in node.params if k)['height'])})")
    elif node.head == "rotate_extrude":
        out.append("# rotate_extrude: aproksimasi revolve 360 derajat")
        out.append(f"{nama} = {anak[0]}.revolve(360)")
    else:
        raise ValueError(f"node tidak dikenal: {node.head}")
    return nama


@require_cad
def to_cadquery(node: ScadNode) -> str:
    """Sumber python CadQuery yang setara (secara aproksimasi) dengan node."""
    out: List[str] = ["import cadquery as cq", "# dihasilkan cad_engineering.parametric"]
    akhir = _cq_lines(node, out, [0])
    out.append(f"result = {akhir}")
    out.append("show_object(result)  # bila berjalan di cq-editor")
    return "\n".join(out) + "\n"


@require_cad
def variants(param_table: Sequence[Dict[str, Any]],
             build_fn: Callable[[Dict[str, Any]], ScadNode]) -> List[Dict[str, Any]]:
    """Loop tabel parameter → satu .scad + sumber cadquery per varian."""
    hasil: List[Dict[str, Any]] = []
    for i, prm in enumerate(param_table):
        node = build_fn(dict(prm))
        scad = node.to_scad()
        if not check_balanced(scad):
            raise ValueError(f"varian {i} menghasilkan scad tak seimbang")
        hasil.append({
            "name": f"variant_{i:03d}",
            "params": dict(prm),
            "scad": scad,
            "cadquery": to_cadquery(node),
        })
    return hasil


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []
    with gate_open():
        b = ScadBuilder()
        node = b.difference(
            b.box(10, 10, 10),
            b.translate((0, 0, -1), b.cylinder(h=12, r=3)),
        )
        skad = node.to_scad()
        ok = (check_balanced(skad) and "difference()" in skad
              and "cube([10, 10, 10], center=true)" in skad
              and "cylinder(h=12, r=3, $fn=32)" in skad
              and "translate([0, 0, -1])" in skad)
        hasil.append(("parametric.scad_valid", ok,
                      f"panjang={len(skad)} seimbang={check_balanced(skad)}"))

        try:
            b.box(0, 1, 1)
            ok = False
        except ValueError:
            ok = True
        try:
            b.cylinder(h=5)
            ok = ok and False
        except ValueError:
            pass
        hasil.append(("parametric.validasi_param", ok, "ValueError untuk dimensi <= 0"))

        cq_src = to_cadquery(node)
        try:
            compile(cq_src, "<cadquery-gen>", "exec")
            sintaks = True
        except SyntaxError:
            sintaks = False
        ok = sintaks and "import cadquery as cq" in cq_src and ".cut(" in cq_src
        hasil.append(("parametric.cadquery_gen", ok,
                      f"sintaks python valid={sintaks}"))

        tabel = [{"w": 10, "hole": 3}, {"w": 12, "hole": 4}]
        var = variants(tabel, lambda p: b.difference(
            b.box(p["w"], p["w"], p["w"]),
            b.cylinder(h=p["w"] + 2, r=p["hole"])))
        ok = (len(var) == 2 and var[0]["scad"] != var[1]["scad"]
              and all(check_balanced(v["scad"]) for v in var)
              and "12" in var[1]["scad"] and "4" in var[1]["scad"])
        hasil.append(("parametric.variants", ok,
                      f"{len(var)} varian, teks berbeda={var[0]['scad'] != var[1]['scad']}"))

        # fitur lanjutan: hull/minkowski/extrude juga seimbang
        maju = b.minkowski(b.hull(b.sphere(2), b.box(4, 4, 2)),
                           b.linear_extrude(5, b.box(6, 6, 1)))
        ok = check_balanced(maju.to_scad()) and "hull()" in maju.to_scad()
        hasil.append(("parametric.scad_lanjutan", ok,
                      f"hull/minkowski/linear_extrude seimbang"))
    return hasil

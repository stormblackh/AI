"""
Rencana Upgrade — Aspek 17 (Pembuktian Teorema Matematika, Komputasi Simbolik & Logika Formal),
Teknik 17.9: Step-by-Step LaTeX Derivation & Dimensional Analysis.

Dua kapabilitas, keduanya murni Python:
1. Pohon derivasi: langkah ber-justifikasi + rujukan langkah sebelumnya; validasi rujukan;
   keluaran LaTeX environment `align` siap kompilasi.
2. Analisis dimensi: registri unit SI (7 dimensi dasar: L, M, T, I, Θ, N, J), parser ekspresi
   unit (perkalian/pembagian/pangkat), pemeriksa konsistensi persamaan, deteksi inkonsistensi
   otomatis + saran faktor koreksi (mis. "RHS kekurangan s^-1 -> gunakan Hz").
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

__all__ = ["Step", "Derivation", "Dimension", "UNITS", "dimension_of", "dim_to_str",
           "check_equation", "check_symbolic", "suggest_units"]

Dim = Tuple[int, int, int, int, int, int, int]  # (L, M, T, I, Theta, N, J)

_L, _M, _T, _I, _TH, _N, _J = range(7)


def _d(**kw: int) -> Dim:
    """Bangun vektor dimensi, mis. _d(L=1, T=-2)."""
    v = [0] * 7
    for k, p in kw.items():
        v[{"L": _L, "M": _M, "T": _T, "I": _I, "TH": _TH, "N": _N, "J": _J}[k]] = p
    return tuple(v)  # type: ignore[return-value]


# registri unit: nama -> vektor dimensi (basis SI + turunan umum + alias tampilan)
UNITS: Dict[str, Dim] = {
    "m": _d(L=1), "km": _d(L=1), "cm": _d(L=1), "mm": _d(L=1), "mi": _d(L=1),
    "kg": _d(M=1), "g": _d(M=1), "t": _d(M=1), "lb": _d(M=1),
    "s": _d(T=1), "ms": _d(T=1), "min": _d(T=1), "h": _d(T=1), "hari": _d(T=1),
    "A": _d(I=1), "K": _d(TH=1), "mol": _d(N=1), "cd": _d(J=1),
    "Hz": _d(T=-1), "N": _d(M=1, L=1, T=-2), "Pa": _d(M=1, L=-1, T=-2), "J": _d(M=1, L=2, T=-2),
    "W": _d(M=1, L=2, T=-3), "Watt": _d(M=1, L=2, T=-3), "C": _d(I=1, T=1),
    "V": _d(M=1, L=2, T=-3, I=-1), "F": _d(M=-1, L=-2, T=4, I=2), "ohm": _d(M=1, L=2, T=-3, I=-2),
    "eV": _d(M=1, L=2, T=-2), "Wh": _d(M=1, L=2, T=-2), "L": _d(L=3),
    # nama tampilan komposit (untuk saran):
    "m/s": _d(L=1, T=-1), "m/s^2": _d(L=1, T=-2), "km/h": _d(L=1, T=-1),
    "kg/m^3": _d(M=1, L=-3), "N*m": _d(M=1, L=2, T=-2), "1/s": _d(T=-1),
}

_DIM_NAMES = [("L", "m"), ("M", "kg"), ("T", "s"), ("I", "A"), ("TH", "K"), ("N", "mol"), ("J", "cd")]


def dim_to_str(dim: Dim) -> str:
    """Representasi teks dimensi, mis. 'kg^1 * m^1 * s^-2'."""
    parts = [f"{unit}^{p}" if p != 1 else unit for (name, unit), p in zip(_DIM_NAMES, dim) if p]
    return " * ".join(parts) if parts else "tanpa dimensi"


def _dim_mul(a: Dim, b: Dim) -> Dim:
    return tuple(x + y for x, y in zip(a, b))


def _dim_pow(a: Dim, p: int) -> Dim:
    return tuple(x * p for x in a)


def dimension_of(expr: str) -> Dim:
    """Dimensi ekspresi unit: 'kg*m/s^2', 'N*m', 'm^2/s', dsb. Raise ValueError bila unit asing."""
    expr = expr.strip().replace("·", "*").replace("Ω", "ohm")
    tokens = re.split(r"([*/])", expr)
    dim: Dim = (0,) * 7
    op = "*"
    for tok in tokens:
        tok = tok.strip()
        if not tok or tok in ("(", ")"):
            continue  # tanda kurung kosmetik pada produk/pembagian planar
        if tok in ("*", "/"):
            op = tok
            continue
        m = re.fullmatch(r"([A-Za-zΩμ]+)(?:\^(-?\d+))?", tok)
        if not m:
            raise ValueError(f"token unit tidak terbaca: '{tok}'")
        name, power = m.group(1), int(m.group(2) or 1)
        if name not in UNITS:
            cand = difflib.get_close_matches(name, UNITS.keys(), n=2)
            raise ValueError(f"unit tidak dikenal: '{name}'"
                             + (f" (maksud Anda: {', '.join(cand)}?)" if cand else ""))
        d = _dim_pow(UNITS[name], power)
        dim = _dim_mul(dim, d) if op == "*" else _dim_mul(dim, tuple(-x for x in d))
    return dim


def suggest_units(dim: Dim) -> List[str]:
    """Semua nama unit pada registri yang berdimensi sama (untuk saran koreksi)."""
    return [u for u, d in UNITS.items() if d == dim]


def check_equation(lhs: str, rhs: str, label: str = "") -> Dict[str, object]:
    """Periksa konsistensi dimensi kedua sisi persamaan + saran bila tidak konsisten."""
    try:
        dl, dr = dimension_of(lhs), dimension_of(rhs)
    except ValueError as e:
        return {"ok": False, "error": str(e), "label": label, "lhs": lhs, "rhs": rhs}
    if dl == dr:
        return {"ok": True, "label": label, "lhs": lhs, "rhs": rhs,
                "dim": dim_to_str(dl), "detail": f"KONSISTEN: kedua sisi berdimensi {dim_to_str(dl)}"}
    missing = tuple(x - y for x, y in zip(dl, dr))  # faktor yang hilang di RHS
    sugg = suggest_units(missing)
    txt = f"INKONSISTEN: LHS {dim_to_str(dl)} vs RHS {dim_to_str(dr)}; " \
          f"RHS memerlukan faktor tambahan {dim_to_str(missing)}"
    if sugg:
        txt += f" (kandidat unit: {', '.join(sugg[:4])})"
    return {"ok": False, "label": label, "lhs": lhs, "rhs": rhs,
            "dim_lhs": dim_to_str(dl), "dim_rhs": dim_to_str(dr),
            "missing": dim_to_str(missing), "suggestions": sugg, "detail": txt}


def _dim_of_symbolic(expr: str, units: Dict[str, str]) -> Dim:
    """Dimensi sisi persamaan simbolik: token = simbol / simbol^pangkat / operator * /."""
    dim: Dim = (0,) * 7
    op = "*"
    for tok in re.split(r"\s+", expr.strip()):
        if not tok:
            continue
        if tok in ("*", "/"):
            op = tok
            continue
        m = re.fullmatch(r"([A-Za-z]\w*)(?:\^(-?\d+))?", tok)
        if not m:
            raise ValueError(f"token simbol tidak terbaca: '{tok}'")
        name, power = m.group(1), int(m.group(2) or 1)
        u = units.get(name, name)  # fallback: nama token adalah nama unit
        d = _dim_pow(dimension_of(u), power)
        dim = _dim_mul(dim, d) if op == "*" else _dim_mul(dim, tuple(-x for x in d))
    return dim


def check_symbolic(equation: str, units: Dict[str, str]) -> Dict[str, object]:
    """Periksa persamaan simbolik 'F = m * a' dengan peta simbol -> unit."""
    parts = [p.strip() for p in equation.split("=")]
    if len(parts) != 2:
        return {"ok": False, "error": "persamaan harus memuat tepat satu '='", "label": equation}
    try:
        dims = [_dim_of_symbolic(p, units) for p in parts]
    except ValueError as e:
        return {"ok": False, "error": str(e), "label": equation}
    if dims[0] == dims[1]:
        return {"ok": True, "label": equation, "dims": [dim_to_str(d) for d in dims],
                "detail": f"KONSISTEN: {equation} -> {dim_to_str(dims[0])}"}
    missing = tuple(a - b for a, b in zip(dims[0], dims[1]))
    sugg = suggest_units(missing)
    return {"ok": False, "label": equation, "dims": [dim_to_str(d) for d in dims],
            "missing": dim_to_str(missing), "suggestions": sugg,
            "detail": f"INKONSISTEN: {equation}: {dim_to_str(dims[0])} vs {dim_to_str(dims[1])}; "
                      f"RHS butuh faktor {dim_to_str(missing)}"}


# ==================== Pohon derivasi + LaTeX ====================

@dataclass
class Step:
    """Satu langkah derivasi: persamaan LaTeX, justifikasi, rujukan langkah sebelumnya."""
    idx: int
    latex: str
    justification: str
    refs: Tuple[int, ...] = ()


@dataclass
class Derivation:
    """Kumpulan langkah derivasi berurutan dengan validasi rujukan."""
    title: str = "Derivasi"
    steps: List[Step] = field(default_factory=list)

    def add_step(self, latex: str, justification: str, refs: Tuple[int, ...] = ()) -> Step:
        for r in refs:
            if not (1 <= r <= len(self.steps)):
                raise ValueError(f"rujukan langkah tidak valid: {r} (ada {len(self.steps)} langkah)")
        st = Step(len(self.steps) + 1, latex, justification, tuple(refs))
        self.steps.append(st)
        return st

    def to_latex(self) -> str:
        """Keluaran LaTeX environment align dengan justifikasi di kolom kanan."""
        lines = [f"% {self.title}", r"\begin{align}"]
        for i, st in enumerate(self.steps):
            ref = f", dari langkah {','.join(map(str, st.refs))}" if st.refs else ""
            tail = f"&& \\text{{({st.justification}{ref})}}"
            lines.append(f"{st.latex}{tail}" + (r" \\" if i < len(self.steps) - 1 else ""))
        lines.append(r"\end{align}")
        return "\n".join(lines)

    def outline(self) -> List[str]:
        """Denik pohon derivasi (teks)."""
        return [f"{'  ' * 0}{s.idx}. {s.justification}"
                + (f"  [dari {','.join(map(str, s.refs))}]" if s.refs else "") for s in self.steps]


# ==================== SMOKE ====================

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (murni, tanpa dependensi)."""
    res: List[Tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str) -> None:
        res.append((name, bool(ok), detail))

    # --- derivasi d/dx x^2 = 2x ---
    dv = Derivation("Turunan x^2")
    dv.add_step(r"f'(x) &= \lim_{h \to 0} \frac{(x+h)^2 - x^2}{h}", "definisi turunan")
    dv.add_step(r"&= \frac{x^2 + 2xh + h^2 - x^2}{h}", "ekspansi kuadrat", refs=(1,))
    dv.add_step(r"&= \frac{h(2x + h)}{h}", "faktorisasi", refs=(2,))
    dv.add_step(r"&= 2x + h", "pembagian h (h!=0)", refs=(3,))
    dv.add_step(r"&= 2x", "limit h -> 0", refs=(4,))
    tex = dv.to_latex()
    ok1 = (r"\begin{align}" in tex and r"\end{align}" in tex and "= 2x" in tex
           and r"\text{(limit h -> 0, dari langkah 4)}" in tex and len(dv.steps) == 5)
    chk("derive.latex", ok1, f"{len(dv.steps)} langkah; memuat align & justifikasi ber-rujukan")
    try:
        dv.add_step("x &= 1", "langkah tanpa rujukan valid", refs=(9,))
        bad_ref_ok = False
    except ValueError:
        bad_ref_ok = True
    chk("derive.refs", bad_ref_ok and len(dv.steps) == 5, "rujukan langkah divalidasi (9 ditolak)")
    # --- analisis dimensi ---
    e1 = check_equation("N", "kg*m/s^2", "Hukum II Newton")
    e2 = check_equation("J", "kg*m^2/s^2", "E = mc^2")
    chk("dim.consistent", e1["ok"] and e2["ok"], f"{e1['detail']} | {e2['detail']}")
    e3 = check_equation("N", "kg*m/s", "F = m*v (salah)")
    ok3 = (not e3["ok"] and "s^-1" in str(e3["missing"]) and "Hz" in e3["suggestions"])
    chk("dim.inconsistent", ok3, e3["detail"])
    e4 = check_symbolic("F = m * a", {"F": "N", "m": "kg", "a": "m/s^2"})
    e5 = check_symbolic("E = m * c^2", {"E": "J", "m": "kg", "c": "m/s"})
    chk("dim.symbolic", e4["ok"] and e5["ok"], f"{e4['label']} ok={e4['ok']}; {e5['label']} ok={e5['ok']}")
    e6 = check_equation("kg*m/waktu", "N", "unit asing")
    ok6 = not e6["ok"] and "tidak dikenal" in str(e6.get("error", e6.get("detail")))
    chk("dim.unknown_unit", ok6, str(e6.get("error", e6.get("detail"))))
    chk("dim.suggest", suggest_units(_d(L=1, T=-2)) == ["m/s^2"],
        f"saran m/s^2: {suggest_units(_d(L=1, T=-2))}")
    return res


if __name__ == "__main__":  # python3 formal_math/derivations.py
    for name, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")

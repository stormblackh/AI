"""
Rencana Upgrade — Aspek 17 (Pembuktian Teorema Matematika, Komputasi Simbolik & Logika Formal),
Teknik 17.4: Neuro-Symbolic Autoformalization.

Autoformalisasi kalimat bahasa alami (Inggris sederhana) menjadi LogicForm — AST logika menengah:
- Pola kuantifier: "for all x, P" -> ForAll, "there exists x such that P" -> Exists.
- Pola implikasi: "if A then B" -> Implies, "A if and only if B" -> Iff.
- Pola agregasi: "the sum of E from i = a to b" -> Sigma.
- Perbandingan kuantitas (>=, <=, >, <, =) dan predikat sifat ("x is prime/even/...").
- Keluaran: teks ala Lean 4 dan SMT-LIB 2, plus daftar bendera ambiguitas.
Semua murni Python (re + dataclasses); tanpa jaringan, tanpa dependensi.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

__all__ = ["Var", "Const", "Atom", "Not", "And", "Or", "Implies", "Iff", "ForAll", "Exists",
           "Sigma", "Cmp", "Autoformalizer", "to_lean", "to_smtlib"]


# ---------- AST LogicForm (bentuk logika menengah) ----------

@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Const:
    value: str


@dataclass(frozen=True)
class Atom:
    pred: str
    args: Tuple[Any, ...] = ()


@dataclass(frozen=True)
class Not:
    a: Any


@dataclass(frozen=True)
class And:
    a: Any
    b: Any


@dataclass(frozen=True)
class Or:
    a: Any
    b: Any


@dataclass(frozen=True)
class Implies:
    a: Any
    b: Any


@dataclass(frozen=True)
class Iff:
    a: Any
    b: Any


@dataclass(frozen=True)
class ForAll:
    var: str
    dom: str
    body: Any


@dataclass(frozen=True)
class Exists:
    var: str
    dom: str
    body: Any


@dataclass(frozen=True)
class Sigma:
    var: str
    lo: str
    hi: str
    expr: str


@dataclass(frozen=True)
class Cmp:
    op: str  # '>=', '<=', '>', '<', '='
    left: Any
    right: Any


_DOM_LEAN = {"integer": "ℤ", "int": "ℤ", "natural": "ℕ", "nat": "ℕ", "real": "ℝ", "rational": "ℚ"}
_OPS_SMT = {">=": ">=", "<=": "<=", ">": ">", "<": "<", "=": "="}
_PROPS = ("even", "odd", "prime", "positive", "negative", "nonnegative", "integer", "rational")


def _term(t: str) -> Any:
    """Ubah token sederhana menjadi Var/Const; selain itu Atom raw."""
    t = t.strip()
    if re.fullmatch(r"[A-Za-z]\w*", t):
        return Var(t)
    if re.fullmatch(r"-?\d+(\.\d+)?", t):
        return Const(t)
    return Atom("raw", (t,))


class Autoformalizer:
    """Mesin autoformalisasi berbasis pola (template NL -> LogicForm)."""

    # urutan & tingkat prioritas: struktural (0) > cmp (1) > prop (2) > is_a (3) > is_plain (4)
    PATTERNS: List[Tuple[str, Any]] = [
        ("forall_in", re.compile(r"^for (?:all|every|each|any) ([A-Za-z]\w*) in ([A-Za-z]+)[ ,]+(.+)$", re.I)),
        ("forall", re.compile(r"^for (?:all|every|each|any) (?:(integer|natural|real|rational)s? )?([A-Za-z]\w*)[ ,]+(.+)$", re.I)),
        ("exists", re.compile(r"^there exists ([A-Za-z]\w*)(?: in ([A-Za-z]+))? such that (.+)$", re.I)),
        ("iff", re.compile(r"^(.+?) if and only if (.+)$", re.I)),
        ("implies", re.compile(r"^if (.+?),? then (.+)$", re.I)),
        ("only_if", re.compile(r"^(.+?) (?<!and )only if (.+)$", re.I)),
        ("sigma", re.compile(r"^the (?:sum|total) of (.+?) (?:from|for) ([A-Za-z]\w*)\s*=\s*(\S+) to (\S+)$", re.I)),
        ("cmp", re.compile(r"^(.+?)\s*(>=|<=|>|<|=|==)\s*(.+)$")),
        ("prop", re.compile(r"^([A-Za-z][\w ]*?) is (even|odd|prime|positive|negative|nonnegative|integer|rational)$", re.I)),
        ("is_a", re.compile(r"^(.+?) is (?:a|an|the) (.+)$", re.I)),
        ("is_plain", re.compile(r"^(.+?) is (.+)$", re.I)),
    ]
    _TIER = {"forall_in": 0, "forall": 0, "exists": 0, "iff": 0, "implies": 0, "only_if": 0,
             "sigma": 0, "cmp": 1, "prop": 2, "is_a": 3, "is_plain": 4}

    def parse(self, text: str) -> Tuple[Any, List[str]]:
        """Kembalikan (LogicForm, daftar bendera ambiguitas)."""
        flags: List[str] = []
        t = text.strip().rstrip(".")
        if not t:
            return Atom("raw", ("",)), ["kalimat kosong"]
        if re.search(r"\b(some|maybe|several|sometimes|often)\b", t, re.I):
            flags.append(f"kata samar terdeteksi: '{re.search(r'(some|maybe|several|sometimes|often)', t, re.I).group(0)}'")
        form = self._parse(t, flags, depth=0)
        if isinstance(form, Atom) and form.pred == "raw":
            flags.append(f"tidak ada pola yang cocok untuk: '{t[:40]}'")
        for v in dict.fromkeys(_free_vars(form)):
            if isinstance(form, (ForAll, Exists, Sigma)):
                break
            flags.append(f"variabel bebas '{v}' tanpa kuantifier (diasumsikan sembarang)")
        return form, flags

    def _parse(self, t: str, flags: List[str], depth: int) -> Any:
        if depth > 6:
            return Atom("raw", (t,))
        hits = [(nm, rx.match(t)) for nm, rx in self.PATTERNS if rx.match(t)]
        if hits:
            best = min(self._TIER[h[0]] for h in hits)
            top = [h for h in hits if self._TIER[h[0]] == best]
            if len(top) > 1:
                flags.append(f"ambigu: pola '{top[0][0]}' & '{top[1][0]}' cocok; memakai '{top[0][0]}'")
            hits = top
        if not hits:
            return _term(t)
        name, m = hits[0]
        if name == "forall":
            dom = (m.group(1) or "integer").lower()
            return ForAll(m.group(2), dom, self._parse(m.group(3), flags, depth + 1))
        if name == "forall_in":
            return ForAll(m.group(1), m.group(2).lower(), self._parse(m.group(3), flags, depth + 1))
        if name == "exists":
            dom = (m.group(2) or "integer").lower()
            return Exists(m.group(1), dom, self._parse(m.group(3), flags, depth + 1))
        if name == "iff":
            return Iff(self._parse(m.group(1), flags, depth + 1), self._parse(m.group(2), flags, depth + 1))
        if name == "implies":
            return Implies(self._parse(m.group(1), flags, depth + 1), self._parse(m.group(2), flags, depth + 1))
        if name == "only_if":
            return Implies(self._parse(m.group(1), flags, depth + 1), self._parse(m.group(2), flags, depth + 1))
        if name == "sigma":
            return Sigma(m.group(2), m.group(3), m.group(4), m.group(1))
        if name == "cmp":
            op = "=" if m.group(2) == "==" else m.group(2)
            return Cmp(op, _term(m.group(1)), _term(m.group(3)))
        if name == "prop":
            pred = m.group(2).lower()
            return Atom(pred, (Var(m.group(1).strip()),))
        if name in ("is_a", "is_plain"):
            return Atom("is", (_term(m.group(1)), _term(m.group(2))))
        return Atom("raw", (t,))


def _free_vars(form: Any, bound: frozenset = frozenset()) -> List[str]:
    """Kumpulkan variabel bebas (untuk deteksi ambiguitas)."""
    if isinstance(form, Var):
        return [] if form.name in bound else [form.name]
    if isinstance(form, Const):
        return []
    if isinstance(form, Atom):
        out: List[str] = []
        for a in form.args:
            out += _free_vars(a, bound)
        return out
    if isinstance(form, (Not,)):
        return _free_vars(form.a, bound)
    if isinstance(form, (And, Or, Implies, Iff)):
        return _free_vars(form.a, bound) + _free_vars(form.b, bound)
    if isinstance(form, (ForAll, Exists)):
        return _free_vars(form.body, bound | {form.var})
    if isinstance(form, (Sigma,)):
        return []
    if isinstance(form, Cmp):
        return _free_vars(form.left, bound) + _free_vars(form.right, bound)
    return []


# ---------- Perender Lean-ish & SMT-LIB ----------

def _lean(f: Any) -> str:
    if isinstance(f, Var):
        return f.name
    if isinstance(f, Const):
        return f.value
    if isinstance(f, Atom):
        cap = f.pred[0].upper() + f.pred[1:]
        args = " ".join(_lean(a) for a in f.args) if f.args else ""
        return f"{cap} {args}".strip() if f.pred != "raw" else f"({f.args[0]})"
    if isinstance(f, Not):
        return f"¬ {_lean(f.a)}"
    if isinstance(f, And):
        return f"({_lean(f.a)} ∧ {_lean(f.b)})"
    if isinstance(f, Or):
        return f"({_lean(f.a)} ∨ {_lean(f.b)})"
    if isinstance(f, Implies):
        return f"({_lean(f.a)} → {_lean(f.b)})"
    if isinstance(f, Iff):
        return f"({_lean(f.a)} ↔ {_lean(f.b)})"
    if isinstance(f, ForAll):
        return f"(∀ {f.var} : {_DOM_LEAN.get(f.dom, 'ℤ')}, {_lean(f.body)})"
    if isinstance(f, Exists):
        return f"(∃ {f.var} : {_DOM_LEAN.get(f.dom, 'ℤ')}, {_lean(f.body)})"
    if isinstance(f, Sigma):
        return f"(∑ {f.var} = {f.lo}..{f.hi}, {f.expr})"
    if isinstance(f, Cmp):
        sym = {">=": "≥", "<=": "≤", ">": ">", "<": "<", "=": "="}[f.op]
        return f"({_lean(f.left)} {sym} {_lean(f.right)})"
    return str(f)


def to_lean(form: Any, thm_name: str = "auto_thm") -> str:
    """Render skeleton teorema ala Lean 4 (draf; butuh pembuktian `by ...`)."""
    return (f"theorem {thm_name} : {_lean(form)} := by\n"
            f"  -- draf autoformalisasi; lengkapi taktik pembuktian\n  sorry")


def _smt(f: Any, decls: List[str]) -> str:
    if isinstance(f, Var):
        return f.name
    if isinstance(f, Const):
        return f.value
    if isinstance(f, Atom):
        if f.pred == "raw":
            return f'"{f.args[0]}"'
        cap = f.pred.capitalize()
        arity = max(1, len(f.args))
        decls.append(f"(declare-fun {cap} ({' '.join(['Int'] * arity)}) Bool)")
        if not f.args:
            return f"({cap} x)"
        return f"({cap} " + " ".join(_smt(a, decls) for a in f.args) + ")"
    if isinstance(f, Not):
        return f"(not {_smt(f.a, decls)})"
    if isinstance(f, And):
        return f"(and {_smt(f.a, decls)} {_smt(f.b, decls)})"
    if isinstance(f, Or):
        return f"(or {_smt(f.a, decls)} {_smt(f.b, decls)})"
    if isinstance(f, Implies):
        return f"(=> {_smt(f.a, decls)} {_smt(f.b, decls)})"
    if isinstance(f, Iff):
        return f"(= {_smt(f.a, decls)} {_smt(f.b, decls)})"
    if isinstance(f, ForAll):
        return f"(forall (({f.var} {_smt_dom(f.dom)})) {_smt(f.body, decls)})"
    if isinstance(f, Exists):
        return f"(exists (({f.var} {_smt_dom(f.dom)})) {_smt(f.body, decls)})"
    if isinstance(f, Sigma):
        decls.append(f"(declare-fun Sum_{f.var} (Int Int) Int) ; batas [{f.lo}, {f.hi}]")
        return f"(Sum_{f.var} {f.lo} {f.hi}) ; expr: {f.expr}"
    if isinstance(f, Cmp):
        return f"({_OPS_SMT[f.op]} {_smt(f.left, decls)} {_smt(f.right, decls)})"
    return str(f)


def _smt_dom(dom: str) -> str:
    return "Real" if dom in ("real",) else "Int"


def to_smtlib(form: Any) -> str:
    """Render asersi SMT-LIB 2 (unsorted Int/Real) + deklarasi predikat tak terinterpretasi."""
    decls: List[str] = []
    body = _smt(form, decls)
    lines = ["(set-logic UFLIA)"]
    for d in dict.fromkeys(decls):  # dedup, jaga urutan
        lines.append(d)
    lines.append(f"(assert {body})")
    lines.append("(check-sat)")
    return "\n".join(lines)


# ---------- SMOKE ----------

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (murni, tanpa dependensi)."""
    res: List[Tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str) -> None:
        res.append((name, bool(ok), detail))

    af = Autoformalizer()
    f1, fl1 = af.parse("for all n, if n is prime then n is positive")
    ok1 = (isinstance(f1, ForAll) and isinstance(f1.body, Implies)
           and f1.body.a == Atom("prime", (Var("n"),)) and not fl1)
    lean1, smt1 = to_lean(f1), to_smtlib(f1)
    ok1 = ok1 and "∀ n : ℤ" in lean1 and "Prime n" in lean1 and "→" in lean1
    ok1 = ok1 and "(forall ((n Int))" in smt1 and "(declare-fun Prime (Int) Bool)" in smt1
    chk("autoform.forall.implies", ok1, f"lean='{lean1.splitlines()[0][:58]}' flags={fl1}")

    f2, fl2 = af.parse("the sum of i*i from i = 1 to 10")
    ok2 = isinstance(f2, Sigma) and f2.lo == "1" and f2.hi == "10" and f2.expr == "i*i"
    chk("autoform.sigma", ok2, f"sigma={_lean(f2)} smt_has_Sum={'Sum_i' in to_smtlib(f2)}")

    f3, fl3 = af.parse("x >= 5")
    ok3 = isinstance(f3, Cmp) and f3.op == ">=" and "(>= x 5)" in to_smtlib(f3)
    chk("autoform.cmp", ok3, f"smt={to_smtlib(f3).splitlines()[-2]}")

    f4, fl4 = af.parse("a is even if and only if a is positive")
    ok4 = isinstance(f4, Iff) and fl4 and all("variabel bebas" in f for f in fl4)
    chk("autoform.iff", ok4, f"lean={_lean(f4)} flags={fl4}")

    f5, fl5 = af.parse("maybe some numbers are sometimes odd")
    ok5 = isinstance(f5, Atom) and len(fl5) >= 2  # kata samar + tidak ada pola
    chk("autoform.ambiguity", ok5, f"flags={fl5}")

    f6, _ = af.parse("there exists x such that x is prime")
    ok6 = isinstance(f6, Exists) and f6.var == "x" and "∃ x : ℤ" in to_lean(f6)
    chk("autoform.exists", ok6, f"lean={_lean(f6)}")
    return res


if __name__ == "__main__":  # python3 formal_math/autoformalize.py
    for name, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")

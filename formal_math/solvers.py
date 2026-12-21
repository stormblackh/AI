"""
Rencana Upgrade — Aspek 17 (Pembuktian Teorema Matematika, Komputasi Simbolik & Logika Formal).
Teknik 17.2: SymPy Symbolic Engine; Teknik 17.3: Z3 SMT Solver; Teknik 17.7: Arbitrary-Precision
Arithmetic; Teknik 17.8: Optimization Modeling.

Mesin inti formal_math; matematika inti MURNI Python (Fraction, tanpa dependensi):
- Poly: polinomial Fraction eksak (tambah/kali/eval/deriv/integral) + gauss_solve eksak.
- Facade SymPy lazy (hint "pip install sympy"): solve/diff/integrate/simplify/series.
- Facade Z3 lazy (hint "pip install z3-solver"): DSL AST -> z3; fallback brute-force murni.
- Presisi arbitrer murni: pi (Machin), e (deret faktorial), sqrt (Newton/Decimal).
- Optimisasi: simplex dua-fase eksak (Fraction, aturan Bland), knapsack 0/1 DP, scipy lazy.
"""

from __future__ import annotations

import math
import operator
from decimal import Decimal, getcontext
from fractions import Fraction
from itertools import product
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_SYM_HINT, _Z3_HINT, _SCIPY_HINT = "pip install sympy", "pip install z3-solver", "pip install scipy"
_BIN = {"add": operator.add, "sub": operator.sub, "mul": operator.mul, "mod": operator.mod,
        "eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le,
        "gt": operator.gt, "ge": operator.ge}

class EngineUnavailable(RuntimeError):
    """Engine pihak-ketiga tidak terpasang (hint pip disertakan)."""

    def __init__(self, engine: str, hint: str) -> None:
        super().__init__(f"Engine '{engine}' tidak tersedia; hint: {hint}")
        self.engine, self.hint = engine, hint

# ==================== Teknik 17.2: Polinomial murni + facade SymPy ====================

class Poly:
    """Polinomial univariat koefisien Fraction eksak; c[i] = koefisien x^i."""

    def __init__(self, coeffs: Optional[Sequence[Any]] = None) -> None:
        c = [Fraction(v) for v in (coeffs if coeffs is not None else [0])] or [Fraction(0)]
        while len(c) > 1 and c[-1] == 0:
            c.pop()
        self.c: List[Fraction] = c

    @property
    def degree(self) -> int:
        return len(self.c) - 1

    def __add__(self, o: "Poly") -> "Poly":
        n = max(len(self.c), len(o.c))
        a = self.c + [Fraction(0)] * (n - len(self.c))
        b = o.c + [Fraction(0)] * (n - len(o.c))
        return Poly([x + y for x, y in zip(a, b)])

    def __sub__(self, o: "Poly") -> "Poly":
        return self + Poly([-x for x in o.c])

    def __mul__(self, o: "Poly") -> "Poly":
        out = [Fraction(0)] * (len(self.c) + len(o.c) - 1)
        for i, a in enumerate(self.c):
            for j, b in enumerate(o.c):
                out[i + j] += a * b
        return Poly(out)

    def deriv(self) -> "Poly":
        """Turunan polinomial (aturan pangkat), murni."""
        if self.degree <= 0:
            return Poly([0])
        return Poly([self.c[i] * i for i in range(1, len(self.c))])

    def integ(self) -> "Poly":
        """Integral tak tentu (konstanta 0)."""
        return Poly([Fraction(0)] + [self.c[i] / (i + 1) for i in range(len(self.c))])

    def __call__(self, x: Any) -> Fraction:
        acc = Fraction(0)  # skema Horner eksak
        for k in reversed(self.c):
            acc = acc * Fraction(x) + k
        return acc

    def __repr__(self) -> str:  # format "3*x^2 + 2*x + 1"
        parts = []
        for i in range(len(self.c) - 1, -1, -1):
            if self.c[i] == 0 and self.degree > 0:
                continue
            if i == 0:
                parts.append(str(self.c[i]))
                continue
            s = "" if self.c[i] == 1 else ("-" if self.c[i] == -1 else f"{self.c[i]}*")
            parts.append(f"{s}x" + (f"^{i}" if i > 1 else ""))
        return " + ".join(parts) if parts else "0"

def gauss_solve(A: Sequence[Sequence[Any]], b: Sequence[Any]) -> List[Fraction]:
    """Selesaikan A x = b secara eksak (Gauss-Jordan atas Fraction)."""
    n = len(A)
    M = [[Fraction(v) for v in A[i]] + [Fraction(b[i])] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if M[r][col] != 0), None)
        if piv is None:
            raise ValueError("matriks singular / solusi tidak unik")
        M[col], M[piv] = M[piv], M[col]
        M[col] = [v / M[col][col] for v in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [a - f * x for a, x in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]

def _sympy() -> Any:
    try:
        import sympy  # lazy: hanya saat facade dipanggil
        return sympy
    except ImportError as e:  # pragma: no cover
        raise EngineUnavailable("sympy", _SYM_HINT) from e

def sym_solve(expr: str, var: str = "x") -> List[str]:
    """Akar persamaan expr = 0, mis. 'x**2 - 4' -> ['-2', '2']."""
    sp = _sympy()
    return sorted(str(s) for s in sp.solve(sp.sympify(expr), sp.symbols(var)))

def sym_diff(expr: str, var: str = "x", order: int = 1) -> str:
    sp = _sympy()
    return str(sp.diff(sp.sympify(expr), sp.symbols(var), order))

def sym_integrate(expr: str, var: str = "x") -> str:
    sp = _sympy()
    return str(sp.integrate(sp.sympify(expr), sp.symbols(var)))

def sym_simplify(expr: str) -> str:
    sp = _sympy()
    return str(sp.simplify(sp.sympify(expr)))

def sym_series(expr: str, var: str = "x", n: int = 6) -> str:
    sp = _sympy()
    return str(sp.expand(sp.series(sp.sympify(expr), sp.symbols(var), 0, n).removeO()))

# ==================== Teknik 17.3: Z3 SMT + fallback brute-force murni ====================

def _ast_eval(node: Any, env: Dict[str, Any], z3: Any = None) -> Any:
    """Evaluasi AST DSL. Leaf: str (variabel)/int; node: (op, anak...).
    z3=None -> evaluasi murni Python; z3=dmodul -> bangun ekspresi z3 (operator ter-overload)."""
    if isinstance(node, str):
        return env[node] if z3 is None else env.setdefault(node, z3.Int(node))
    if isinstance(node, int):
        return node if z3 is None else z3.IntVal(node)
    op, args = node[0], node[1:]
    if op in _BIN:
        return _BIN[op](_ast_eval(args[0], env, z3), _ast_eval(args[1], env, z3))
    if op == "neg":
        return -_ast_eval(args[0], env, z3)
    k = [_ast_eval(a, env, z3) for a in args]
    if op == "and":
        return z3.And(*k) if z3 is not None else all(k)
    if op == "or":
        return z3.Or(*k) if z3 is not None else any(k)
    if op == "not":
        return z3.Not(k[0]) if z3 is not None else not k[0]
    if op == "ite":
        return z3.If(k[0], k[1], k[2]) if z3 is not None else (k[1] if k[0] else k[2])
    raise ValueError(f"operator DSL tidak dikenal: {op}")

def ast_pyeval(node: Any, env: Dict[str, int]) -> Any:
    """Evaluasi murni AST kendala (fallback tanpa z3)."""
    return _ast_eval(node, env, None)

def smt_check(constraints: Sequence[Any], domains: Optional[Dict[str, Tuple[int, int]]] = None,
              use_z3: bool = True) -> Dict[str, Any]:
    """Cek satisfiabilitas kendala AST. Jalur utama z3 (bila terpasang); fallback brute-force
    bounded atas domains {var: (lo, hi)} — murni Python.
    Return {'status': 'sat'|'unsat'|'unknown', 'model': ..., 'engine': ...}."""
    if use_z3:
        try:
            import z3  # lazy
            s, env = z3.Solver(), {}
            for c in constraints:
                s.add(_ast_eval(c, env, z3))
            if s.check() == z3.sat:
                m = s.model()
                model = {}
                for name, e in env.items():
                    try:
                        model[name] = m.eval(e).as_long()
                    except Exception:  # pragma: no cover - var tak terikat
                        pass
                return {"status": "sat", "model": model, "engine": "z3"}
            return {"status": str(s.check()), "model": None, "engine": "z3"}
        except ImportError:
            pass  # lanjut ke brute-force murni
    dom, names = dict(domains or {}), sorted(domains or {})
    if not names:
        ok = all(ast_pyeval(c, {}) for c in constraints)
        return {"status": "sat" if ok else "unsat", "model": {} if ok else None, "engine": "brute-force"}
    for combo in product(*(range(dom[n][0], dom[n][1] + 1) for n in names)):
        env2 = dict(zip(names, combo))
        if all(ast_pyeval(c, env2) for c in constraints):
            return {"status": "sat", "model": env2, "engine": "brute-force"}
    return {"status": "unsat", "model": None, "engine": "brute-force"}

def pi_digits(n: int) -> str:
    """Pi hingga n digit desimal, aritmetika integer murni.
    Rumus Machin: pi = 16*atan(1/5) - 4*atan(1/239); deret atan via pembagian bulat skala."""
    def atan_inv(x: int, one: int) -> int:
        total = term = one // x
        x2, kk, sign = x * x, 3, -1
        while True:
            term //= x2
            if term == 0:
                break
            total += sign * (term // kk)
            sign, kk = -sign, kk + 2
        return total

    one = 10 ** (n + 12)  # 12 digit guard
    s = str(16 * atan_inv(5, one) - 4 * atan_inv(239, one))[: n + 1]
    return s[0] + "." + s[1:]

def e_digits(n: int) -> str:
    """Konstanta e hingga n digit desimal: e = jumlah 1/k! (integer murni)."""
    one, total, fact, kk = 10 ** (n + 12), 0, 1, 1
    while fact <= one:  # suku 1/k! masih signifikan pada skala 10^(n+12)
        total += one // fact
        fact, kk = fact * kk, kk + 1
    s = str(total)[: n + 1]
    return s[0] + "." + s[1:]

def sqrt_decimal(x: Any, n: int) -> Decimal:
    """Akar kuadrat presisi n digit via Newton pada Decimal (stdlib murni)."""
    getcontext().prec = n + 12
    X = Decimal(x)
    if X < 0:
        raise ValueError("sqrt bilangan negatif tidak real")
    if X == 0:
        return Decimal(0)
    y = Decimal(math.isqrt(int(X)) or 1)
    while True:
        ny = (y + X / y) / 2
        if ny == y:
            return +y
        y = ny

def simplex(c: Sequence[Any], A: Sequence[Sequence[Any]], b: Sequence[Any],
            senses: Sequence[str], maximize: bool = True) -> Dict[str, Any]:
    """Simpleks dua-fase eksak atas Fraction (aturan Bland anti-siklus).
    Optimalkan c.x s.t. A_i.x (sense_i) b_i, x >= 0; sense di {'<=','>=','=='}.
    Return {'status': 'optimal'|'infeasible'|'unbounded', 'x': List[Fraction]|None, ...}."""
    m, n = len(A), len(c)
    rows: List[Tuple[List[Fraction], Fraction, str]] = []
    for i in range(m):
        co, rhs, s = [Fraction(v) for v in A[i]], Fraction(b[i]), senses[i]
        if rhs < 0:  # normalisasi rhs >= 0 (balik tanda baris & sense)
            co, rhs = [-v for v in co], -rhs
            s = {"<=": ">=", ">=": "<=", "==": "=="}[s]
        rows.append((co, rhs, s))
    total, art = n, set()
    extra: List[List[Tuple[int, Fraction]]] = [[] for _ in range(m)]
    for i, (_, _, s) in enumerate(rows):
        if s == "<=":
            extra[i].append((total, Fraction(1)))  # slack
            total += 1
        elif s == ">=":
            extra[i] += [(total, Fraction(-1)), (total + 1, Fraction(1))]  # surplus+artifisial
            art.add(total + 1)
            total += 2
        else:
            extra[i].append((total, Fraction(1)))  # artifisial murni
            art.add(total)
            total += 1
    T: List[List[Fraction]] = []
    basis: List[int] = []
    for i, (co, rhs, s) in enumerate(rows):
        row = co + [Fraction(0)] * (total - n) + [rhs]
        for col, val in extra[i]:
            row[col] = val
        T.append(row)
        basis.append(extra[i][0][0] if s == "<=" else extra[i][-1][0])

    def pivot(p: int, q: int) -> None:
        T[p] = [v / T[p][q] for v in T[p]]
        for i in range(len(T)):
            if i != p and T[i][q] != 0:
                f = T[i][q]
                T[i] = [a - f * x for a, x in zip(T[i], T[p])]
        basis[p] = q

    def run(cost: List[Fraction], forbid: set) -> str:
        # baris biaya tereduksi r = c - sum_i c_B(i) T[i]; sel RHS otomatis = -z
        r = cost + [Fraction(0)]
        for i, bi in enumerate(basis):
            if cost[bi] != 0:
                r = [a - cost[bi] * x for a, x in zip(r, T[i])]
        while True:
            q = next((j for j in range(total) if j not in forbid and r[j] > 0), None)
            if q is None:
                return "optimal"
            cand = [i for i in range(len(T)) if T[i][q] > 0]
            if not cand:
                return "unbounded"
            # Bland: rasio minimum, seri -> indeks basis terkecil (anti-siklus)
            pivot(p := min(cand, key=lambda i: (T[i][total] / T[i][q], basis[i])), q)
            r = [a - r[q] * x for a, x in zip(r, T[p])]  # T[p] sudah ternormalisasi

    if art:  # fase-1: maksimumkan -(jumlah artifisial); layak iff optimum == 0
        cost1 = [-Fraction(1) if j in art else Fraction(0) for j in range(total)]
        run(cost1, set())
        if sum(cost1[basis[i]] * T[i][total] for i in range(len(T))) != 0:
            return {"status": "infeasible", "x": None, "objective": None}
        for i, bi in enumerate(basis):  # usir artifisial dari basis bila mungkin
            if bi in art:
                q = next((j for j in range(total) if j not in art and T[i][j] != 0), None)
                if q is not None:
                    pivot(i, q)
    sign = 1 if maximize else -1
    cost2 = [Fraction(sign) * Fraction(c[j]) if j < n else Fraction(0) for j in range(total)]
    if run(cost2, art) == "unbounded":
        return {"status": "unbounded", "x": None, "objective": None}
    x = [Fraction(0)] * n
    for i, bi in enumerate(basis):
        if bi < n:
            x[bi] = T[i][total]
    return {"status": "optimal", "x": x, "objective": sum(Fraction(c[j]) * x[j] for j in range(n))}

def knapsack(values: Sequence[int], weights: Sequence[int], capacity: int) -> Tuple[int, List[int]]:
    """Knapsack 0/1 via pemrograman dinamis (murni). Return (nilai_maks, indeks_item)."""
    dp, keep = [0] * (capacity + 1), [[False] * (capacity + 1) for _ in values]
    for i, (v, w) in enumerate(zip(values, weights)):
        for cap in range(capacity, w - 1, -1):
            if dp[cap - w] + v > dp[cap]:
                dp[cap], keep[i][cap] = dp[cap - w] + v, True
    chosen, cap = [], capacity
    for i in range(len(values) - 1, -1, -1):
        if keep[i][cap]:
            chosen.append(i)
            cap -= weights[i]
    return dp[capacity], chosen[::-1]

def scipy_minimize(objective: Callable[[Any], float], x0: Sequence[float],
                   method: str = "Nelder-Mead") -> Any:
    """Wrapper lazy scipy.optimize.minimize (hint: pip install scipy)."""
    try:
        from scipy.optimize import minimize  # lazy
    except ImportError as e:  # pragma: no cover
        raise EngineUnavailable("scipy", _SCIPY_HINT) from e
    return minimize(objective, list(x0), method=method)

def scipy_linprog(c: Sequence[float], A_ub: Sequence[Sequence[float]], b_ub: Sequence[float]) -> Any:
    """Wrapper lazy scipy.optimize.linprog (minimisasi LP; hint: pip install scipy)."""
    try:
        from scipy.optimize import linprog  # lazy
    except ImportError as e:  # pragma: no cover
        raise EngineUnavailable("scipy", _SCIPY_HINT) from e
    return linprog(list(c), A_ub=[list(r) for r in A_ub], b_ub=list(b_ub))

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul; jalur murni selalu berjalan tanpa dependensi."""
    res: List[Tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str) -> None:
        res.append((name, bool(ok), detail))

    p = Poly([1, 2, 3])  # 1 + 2x + 3x^2
    core = (p(2) == 17 and p.deriv().c == [Fraction(2), Fraction(6)]
            and Poly([1, 1]).__mul__(Poly([-1, 1])).c == [Fraction(-1), Fraction(0), Fraction(1)]
            and Poly([0, 2]).integ().c == [Fraction(0), Fraction(0), Fraction(1)]
            and gauss_solve([[2, 1], [1, 3]], [5, 10]) == [Fraction(1), Fraction(3)])
    chk("poly.gauss.core", core, f"p(2)={p(2)} p'={p.deriv()!r} (x+1)(x-1)={Poly([1, 1]) * Poly([-1, 1])!r}")
    try:  # facade sympy berjalan bila terpasang; jika tidak, jalur Poly murni tetap valid
        ser = sym_series("sin(x)", n=6).replace(" ", "")
        sym = (sorted(sym_solve("x**2 - 4")) == ["-2", "2"] and sym_diff("x**3") == "3*x**2"
               and sym_integrate("2*x") == "x**2" and sym_simplify("x**2+2*x+1-(x+1)**2") == "0"
               and "x**3/6" in ser and "x**5/120" in ser)
        chk("sympy.facade", sym, f"diff={sym_diff('x**3')} integ={sym_integrate('2*x')}")
    except EngineUnavailable as e:
        chk("sympy.facade", True, f"sympy absen -> jalur Poly murni ({e.engine}; {_SYM_HINT})")
    r = smt_check([("gt", "x", 2), ("eq", ("add", "x", "y"), 7), ("ge", "y", 0)],
                  {"x": (0, 10), "y": (0, 10)})
    r2 = smt_check([("gt", "x", 2), ("lt", "x", 2)], {"x": (0, 5)})
    chk("smt.check", r["status"] == "sat" and r["model"]["x"] + r["model"]["y"] == 7
        and r2["status"] == "unsat", f"engine={r['engine']} model={r['model']} unsat_ok={r2['status']}")
    apis = (pi_digits(30).startswith("3.14159265358979323846")
            and e_digits(30).startswith("2.7182818284590452353602")
            and str(sqrt_decimal(2, 30)).startswith("1.4142135623730950488"))
    chk("api.precision", apis, f"pi={pi_digits(16)} e={e_digits(16)} sqrt2={str(sqrt_decimal(2, 16))[:18]}")
    lp = simplex([5, 4], [[6, 4], [1, 2]], [24, 6], ["<=", "<="])
    chk("simplex.lp1", lp["status"] == "optimal" and lp["objective"] == 21 and
        lp["x"] == [Fraction(3), Fraction(3, 2)], f"obj={lp['objective']} x={lp['x']}")
    lp2 = simplex([3, 2], [[1, 1], [1, 3]], [4, 6], ["<=", "<="])
    chk("simplex.lp2", lp2["status"] == "optimal" and lp2["objective"] == 12,
        f"obj={lp2['objective']} x={lp2['x']} (optimum di (4,0))")
    lp3 = simplex([2, 3], [[1, 1]], [10], [">="], maximize=False)
    chk("simplex.min.infeas", lp3["status"] == "optimal" and lp3["objective"] == 20 and
        simplex([1], [[1], [1]], [1, 3], ["<=", ">="])["status"] == "infeasible",
        f"min={lp3['objective']} x={lp3['x']}")
    best, items = knapsack([3, 4, 5, 6], [2, 3, 4, 5], 5)
    chk("knapsack.dp", best == 7 and items == [0, 1], f"best={best} items={items}")
    return res

if __name__ == "__main__":  # python3 formal_math/solvers.py
    for name, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")

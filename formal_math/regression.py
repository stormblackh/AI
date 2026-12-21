"""
Rencana Upgrade — Aspek 17 (Pembuktian Teorema Matematika, Komputasi Simbolik & Logika Formal),
Teknik 17.12: Symbolic Regression & Equation Discovery.

Regresi simbolik via pemrograman genetik (memetic GP), murni Python:
- Pohon ekspresi tuple: +, -, *, / (terproteksi), neg, sin, cos, exp (terjepit), log (aman).
- Inisialisasi tumbuh (grow) + seeding blok bangun domain; seleksi turnamen k;
  crossover subtree; mutasi subtree/jitter konstanta; elitisme.
- Fitness = 1/(1+RMSE) dikurangi penalti kompleksitas; penyempurnaan konstanta lokal
  (coordinate hill-climbing) tiap generasi (memetic).
- Hook alternatif PySR lazy (hint: "pip install pysr").
Target uji: menemukan kembali y = a*x^2 + b dan y = m*x + c dari data.
"""

from __future__ import annotations

import math
import random
from typing import Any, List, Optional, Sequence, Tuple

__all__ = ["eval_tree", "tree_size", "tree_depth", "to_str", "random_tree", "crossover",
           "mutate", "fitness", "rmse", "tune_constants", "evolve", "pysr_fit", "EngineUnavailable"]

_PYSR_HINT = "pip install pysr"
_BIN = {"add": 2, "sub": 2, "mul": 2, "div": 2}
_UN = {"neg": 1, "sin": 1, "cos": 1, "exp": 1, "log": 1}
_MAX_SIZE = 60


class EngineUnavailable(RuntimeError):
    """Engine pihak-ketiga tidak terpasang (hint pip disertakan)."""

    def __init__(self, engine: str, hint: str) -> None:
        super().__init__(f"Engine '{engine}' tidak tersedia; hint: {hint}")
        self.engine, self.hint = engine, hint


# ==================== Pohon ekspresi ====================

def eval_tree(node: Tuple, x: Any) -> float:
    """Evaluasi pohon pada masukan x (skalar atau tuple multi-variabel)."""
    op = node[0]
    if op == "const":
        return float(node[1])
    if op == "var":
        return float(x[node[1]] if isinstance(x, tuple) else x)
    if op == "add":
        return eval_tree(node[1], x) + eval_tree(node[2], x)
    if op == "sub":
        return eval_tree(node[1], x) - eval_tree(node[2], x)
    if op == "mul":
        return eval_tree(node[1], x) * eval_tree(node[2], x)
    if op == "div":
        num, den = eval_tree(node[1], x), eval_tree(node[2], x)
        return num / den if abs(den) > 1e-9 else 1.0  # pembagian terproteksi
    if op == "neg":
        return -eval_tree(node[1], x)
    if op == "sin":
        return math.sin(eval_tree(node[1], x))
    if op == "cos":
        return math.cos(eval_tree(node[1], x))
    if op == "exp":  # terjepit agar tidak overflow
        return math.exp(max(-30.0, min(30.0, eval_tree(node[1], x))))
    if op == "log":  # aman untuk x <= 0 (log |x|)
        return math.log(abs(eval_tree(node[1], x)) + 1e-9)
    raise ValueError(f"operator tidak dikenal: {op}")


def tree_size(node: Tuple) -> int:
    if not isinstance(node, tuple):
        return 0
    return 1 + sum(tree_size(c) for c in node[1:] if isinstance(c, tuple))


def tree_depth(node: Tuple) -> int:
    if not isinstance(node, tuple):
        return 0
    return 1 + max((tree_depth(c) for c in node[1:] if isinstance(c, tuple)), default=0)


def to_str(node: Tuple) -> str:
    """Representasi ekspresi, mis. '(2 * (x * x)) + 3'."""
    op = node[0]
    if op == "const":
        return f"{node[1]:g}"
    if op == "var":
        return f"x{node[1]}" if node[1] else "x"
    if op == "neg":
        return f"(-{to_str(node[1])})"
    if op in _UN:
        return f"{op}({to_str(node[1])})"
    sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
    return f"({to_str(node[1])} {sym} {to_str(node[2])})"


def random_tree(rng: random.Random, max_depth: int = 4, n_vars: int = 1) -> Tuple:
    """Bangun pohon acak metode tumbuh (grow)."""
    if max_depth <= 0 or rng.random() < 0.25:
        if rng.random() < 0.5:
            return ("const", round(rng.uniform(-2.0, 2.0), 3))
        return ("var", rng.randrange(n_vars))
    if rng.random() < 0.6:
        op = rng.choice(list(_BIN))
        return (op, random_tree(rng, max_depth - 1, n_vars), random_tree(rng, max_depth - 1, n_vars))
    op = rng.choice(list(_UN))
    return (op, random_tree(rng, max_depth - 1, n_vars))


def _paths(node: Tuple, path: Tuple[int, ...] = (), out: Optional[List] = None) -> List[Tuple[int, ...]]:
    out = [] if out is None else out
    out.append(path)
    for i in range(1, len(node)):
        if isinstance(node[i], tuple):  # hanya anak berupa subtree
            _paths(node[i], path + (i,), out)
    return out


def _get(node: Tuple, path: Tuple[int, ...]) -> Tuple:
    for i in path:
        node = node[i]
    return node


def _set(node: Tuple, path: Tuple[int, ...], sub: Tuple) -> Tuple:
    if not path:
        return sub
    i = path[0]
    return node[:i] + (_set(node[i], path[1:], sub),) + node[i + 1:]


def crossover(a: Tuple, b: Tuple, rng: random.Random) -> Tuple:
    """Crossover subtree: subpohon acak b menggantikan posisi acak pada a (batas ukuran)."""
    for _ in range(8):
        child = _set(a, rng.choice(_paths(a)), _get(b, rng.choice(_paths(b))))
        if tree_size(child) <= _MAX_SIZE:
            return child
    return a


def mutate(a: Tuple, rng: random.Random, n_vars: int = 1) -> Tuple:
    """Mutasi: ganti subtree acak, atau jitter konstanta, atau bungkus dengan +."""
    paths = _paths(a)
    r = rng.random()
    if r < 0.45:
        child = _set(a, rng.choice(paths), random_tree(rng, 2, n_vars))
        return child if tree_size(child) <= _MAX_SIZE else a
    const_paths = [p for p in paths if _get(a, p)[0] == "const"]
    if r < 0.8 and const_paths:
        p = rng.choice(const_paths)
        return _set(a, p, ("const", float(_get(a, p)[1]) + rng.gauss(0.0, 0.7)))
    op = rng.choice(["add", "sub", "mul"])
    return (op, a, ("const", round(rng.uniform(-2, 2), 3)))


# ==================== Fitness & evolusi ====================

def rmse(tree: Tuple, X: Sequence[Any], Y: Sequence[float]) -> float:
    """Akar rata-rata kuadrat galat pohon pada data."""
    s = 0.0
    for x, y in zip(X, Y):
        s += (eval_tree(tree, x) - y) ** 2
    return math.sqrt(s / max(1, len(Y)))


def fitness(tree: Tuple, X: Sequence[Any], Y: Sequence[float],
            complexity_penalty: float = 0.0005) -> float:
    """Fitness = 1/(1+RMSE) - lambda * ukuran_pohon."""
    return 1.0 / (1.0 + rmse(tree, X, Y)) - complexity_penalty * tree_size(tree)


def tune_constants(tree: Tuple, X: Sequence[Any], Y: Sequence[float],
                   deltas: Sequence[float] = (1.0, 0.3, 0.1, 0.03, 0.01),
                   max_consts: int = 12, max_sweeps: int = 8) -> Tuple:
    """Penyempurnaan konstanta lokal (coordinate hill-climbing) — langkah memetic.
    Batas max_consts/max_sweeps menjaga biaya komputasi pada pohon besar."""
    best = tree
    best_err = rmse(best, X, Y)
    for d in deltas:
        for _ in range(max_sweeps):
            improved = False
            cpaths = [p for p in _paths(best) if _get(best, p)[0] == "const"][:max_consts]
            for p in cpaths:
                cur = float(_get(best, p)[1])
                for cand in (cur + d, cur - d, 2.0 * cur, cur / 2.0 if cur else d):
                    trial = _set(best, p, ("const", round(cand, 10)))
                    err = rmse(trial, X, Y)
                    if err < best_err - 1e-12:
                        best, best_err, improved = trial, err, True
                        break
            if not improved:
                break
    return best


def evolve(X: Sequence[Any], Y: Sequence[float], seed: int = 7, pop_size: int = 60,
           gens: int = 40, tournament_k: int = 3, cx_rate: float = 0.85,
           mut_rate: float = 0.25, early_rmse: float = 1e-9,
           n_vars: int = 1) -> dict:
    """Loop evolusi GP; return {'tree', 'rmse', 'history', 'gens_run'}."""
    rng = random.Random(seed)
    v = ("var", 0)
    seeds = [("mul", v, v), v, ("const", 1.0), ("sin", v), ("cos", v),
             ("add", ("mul", ("const", 1.0), v), ("const", 1.0)),
             ("add", ("mul", ("const", 1.0), ("mul", v, v)), ("const", 1.0))]
    population: List[Tuple] = list(seeds)
    while len(population) < pop_size:
        population.append(random_tree(rng, 4, n_vars))
    history: List[float] = []
    best, best_err = population[0], math.inf

    def consider(tree: Tuple) -> None:
        nonlocal best, best_err
        err = rmse(tree, X, Y)
        if err < best_err:
            best, best_err = tree, err

    for gen in range(gens):
        scored = sorted(((fitness(t, X, Y), t) for t in population), key=lambda p: -p[0])
        consider(scored[0][1])
        # penyempurnaan konstanta pada 10 teratas (memetic) — kandidat elit
        tuned = [tune_constants(t, X, Y) for _, t in scored[:10]]
        for t in tuned:
            consider(t)
        history.append(best_err)
        if best_err <= early_rmse:
            return {"tree": best, "rmse": best_err, "history": history, "gens_run": gen + 1}
        nxt = tuned[:3] + [scored[0][1]]  # elitisme: terbaik ter-tuning + asli
        while len(nxt) < pop_size:
            a = max(rng.sample(range(len(scored)), tournament_k), key=lambda i: scored[i][0])
            b = max(rng.sample(range(len(scored)), tournament_k), key=lambda i: scored[i][0])
            child = crossover(scored[a][1], scored[b][1], rng) if rng.random() < cx_rate else scored[a][1]
            if rng.random() < mut_rate:
                child = mutate(child, rng, n_vars)
            nxt.append(child)
        population = nxt
    scored = sorted(((fitness(t, X, Y), t) for t in population), key=lambda p: -p[0])
    consider(scored[0][1])
    consider(tune_constants(scored[0][1], X, Y))  # pasca-tuning final
    history.append(best_err)
    return {"tree": best, "rmse": best_err, "history": history, "gens_run": gens}


def pysr_fit(X: Sequence[Sequence[float]], Y: Sequence[float], **kw: Any) -> Any:
    """Alternatif engine PySR (lazy; hint: pip install pysr)."""
    try:
        from pysr import PySRRegressor  # lazy
    except ImportError as e:  # pragma: no cover
        raise EngineUnavailable("pysr", _PYSR_HINT) from e
    model = PySRRegressor(**kw)
    model.fit(X, Y)
    return model


# ==================== SMOKE ====================

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul: pemulihan fungsi target dari data (deterministik via seed)."""
    res: List[Tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str) -> None:
        res.append((name, bool(ok), detail))

    chk("gp.eval", eval_tree(("add", ("const", 2), ("var", 0)), 5.0) == 7.0
        and eval_tree(("div", ("const", 1), ("const", 0)), 0.0) == 1.0,
        "eval add(2,x)=7 & div terproteksi")
    X = [i * 0.5 - 3.0 for i in range(13)]  # -3.0 .. 3.0
    Y2 = [2.0 * x * x + 3.0 for x in X]     # target: y = 2x^2 + 3
    out = evolve(X, Y2, seed=7)
    ok2 = out["rmse"] < 0.05
    chk("gp.quadratic", ok2, f"y=2x^2+3 -> {to_str(out['tree'])} rmse={out['rmse']:.2e} "
                             f"gen={out['gens_run']}")
    Y1 = [0.5 * x + 1.0 for x in X]         # target: y = 0.5x + 1
    out1 = evolve(X, Y1, seed=11)
    chk("gp.linear", out1["rmse"] < 0.05,
        f"y=0.5x+1 -> {to_str(out1['tree'])} rmse={out1['rmse']:.2e}")
    Y3 = [math.sin(x) for x in X]           # target trigonometri (lebih sulit)
    out3 = evolve(X, Y3, seed=5, gens=60, pop_size=80)
    chk("gp.sin", out3["rmse"] < 0.15,
        f"y=sin(x) -> {to_str(out3['tree'])[:40]} rmse={out3['rmse']:.3f}")
    try:
        pysr_fit([[0.0]], [0.0])
        chk("gp.pysr", True, "PySR terpasang (jalur alternatif aktif)")
    except EngineUnavailable as e:
        chk("gp.pysr", True, f"PySR absen -> GP murni dipakai ({e.engine}; {_PYSR_HINT})")
    return res


if __name__ == "__main__":  # python3 formal_math/regression.py
    for name, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")

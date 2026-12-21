"""
Rencana Upgrade — Aspek 9 (Deep Research, Fact-Verification & Data Science),
Teknik 9.12: Automated Feature Engineering & AutoML Benchmarking.

Benchmark model tabular otomatis (implementasi inti MURNI PYTHON):
- Rekayasa fitur: bagian tanggal (bulan/hari/dow), log1p/sqrt numerik,
  interaksi pasangan, one-hot kategorikal (kardinalitas <= 12).
- Model murni: ridge closed-form (eliminasi Gauss), regresi logistik
  (gradient descent + L2), k-NN berbobot, decision stump (gini/SSE).
- Validasi silang k-fold deterministik + leaderboard (RMSE / AUC murni).
- Jalur LightGBM/XGBoost LAZY bila terpasang ('pip install lightgbm' /
  'pip install xgboost').
"""

from __future__ import annotations

import math
import random
import re
from typing import Callable, Dict, List, Sequence, Tuple

__all__ = ["engineer_features", "rmse", "mae", "accuracy", "auc",
           "kfold_indices", "cross_validate", "benchmark", "RidgeRegression",
           "LogisticRegressionGD", "KNNClassifier", "DecisionStump",
           "try_lightgbm", "try_xgboost", "SMOKE"]

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
Vector = List[float]
Matrix = List[List[float]]

# ---------------------- rekayasa fitur ----------------------

def _is_float(v: str) -> bool:
    """Cek apakah teks bisa diparse float."""
    try:
        float(v)
        return True
    except ValueError:
        return False

def _dow(y: int, m: int, d: int) -> float:
    """Hari dalam minggu (0=Senin) via rumus Zeller/Sakamoto."""
    t = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4]
    yy = y - 1 if m < 3 else y
    dow = (y + yy // 4 - yy // 100 + yy // 400 + t[m - 1] + d) % 7
    return float((dow + 6) % 7)

def engineer_features(rows: Sequence[Dict], target: str
                      ) -> Tuple[Matrix, Vector, List[str], str]:
    """Ubah baris-dict menjadi matriks fitur + target + nama + tugas.

    Deteksi tugas: 'classification' bila target {0,1} atau string,
    'regression' bila numerik lainnya. Fitur: numerik asli + log1p/sqrt
    (jika >= 0), bagian tanggal ISO, one-hot kategorikal, interaksi
    pasangan 2 kolom numerik pertama.
    """
    if not rows:
        raise ValueError("rows kosong")
    cols = [c for c in rows[0] if c != target]
    kinds: Dict[str, str] = {}
    for c in cols:
        ne = [v for v in (str(r.get(c, "")).strip() for r in rows) if v]
        if ne and all(_DATE_RE.match(v) for v in ne):
            kinds[c] = "date"
        elif ne and all(_is_float(v) for v in ne):
            kinds[c] = "numeric"
        else:
            kinds[c] = "categorical"
    tvals = [str(r.get(target, "")).strip() for r in rows]
    labels: Dict[str, float] = {}
    if all(v in ("0", "1") for v in tvals):
        task, y = "classification", [float(v) for v in tvals]
    elif not all(_is_float(v) for v in tvals):
        task = "classification"
        for v in sorted(set(tvals)):  # label-encode urut abjad (deterministik)
            labels[v] = float(len(labels))
        y = [labels[v] for v in tvals]
    else:
        task, y = "regression", [float(v) for v in tvals]
    names: List[str] = []
    feats: Matrix = [[] for _ in rows]
    num_cols = [c for c in cols if kinds[c] == "numeric"]
    for c in cols:
        kind = kinds[c]
        for i, row in enumerate(rows):
            v = str(row.get(c, "")).strip()
            if kind == "numeric":
                feats[i].append(float(v) if v else 0.0)
                if i == 0:
                    names.append(c)
            elif kind == "date":
                ymd = v.split("-")
                feats[i].extend([float(ymd[1]), float(ymd[2]),
                                 _dow(*map(int, ymd))])
                if i == 0:
                    names += [f"{c}_month", f"{c}_day", f"{c}_dow"]
            else:  # kategorikal -> one-hot (batasi kardinalitas)
                values = sorted({str(r.get(c, "")).strip() for r in rows})[:12]
                feats[i].extend(1.0 if v == u else 0.0 for u in values)
                if i == 0:
                    names += [f"{c}_{u}" for u in values]
    for c in num_cols:  # transformasi monotone utk numerik non-negatif
        idx = names.index(c)
        if min(r[idx] for r in feats) >= 0:
            for row in feats:
                row.append(math.log1p(row[idx]))
                row.append(math.sqrt(row[idx]))
            names += [f"{c}_log1p", f"{c}_sqrt"]
    if len(num_cols) >= 2:  # interaksi pasangan
        i1, i2 = names.index(num_cols[0]), names.index(num_cols[1])
        for row in feats:
            row.append(row[i1] * row[i2])
        names.append(f"{num_cols[0]}x{num_cols[1]}")
    return feats, y, names, task

# ---------------------- metrik (murni) ----------------------

def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Root mean squared error."""
    return math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(y_true, y_pred))
                     / max(1, len(y_true)))

def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean absolute error."""
    return math.fsum(abs(a - b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))

def accuracy(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Akurasi klasifikasi (ambang 0.5)."""
    return sum((b >= 0.5) == (a >= 0.5) for a, b in zip(y_true, y_pred)) \
        / max(1, len(y_true))

def auc(y_true: Sequence[float], scores: Sequence[float]) -> float:
    """AUC rank-based dengan koreksi tie (mid-rank Mann-Whitney)."""
    pairs = sorted(zip(scores, y_true), key=lambda p: p[0])
    n_pos = sum(1 for _, t in pairs if t >= 0.5)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum, i = 0.0, 0
    while i < len(pairs):  # mid-rank untuk setiap grup tie
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        mid = (i + j) / 2.0 + 1.0
        rank_sum += sum(mid for k in range(i, j + 1) if pairs[k][1] >= 0.5)
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

# ---------------------- model murni ----------------------

def _solve(a: Matrix, b: Vector) -> Vector:
    """Selesaikan Ax = b via eliminasi Gauss dengan pivot parsial."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-300:
            raise ValueError("matriks singular")
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x

class RidgeRegression:
    """Regresi ridge closed-form: w = (X'X + aI)^-1 X'y (bias tanpa reg)."""

    def __init__(self, alpha: float = 1e-8):
        self.alpha, self.w = alpha, []  # type: ignore[list-item]

    def fit(self, x: Matrix, y: Vector) -> "RidgeRegression":
        """Fit dengan kolom bias di depan."""
        xd = [[1.0] + row for row in x]
        d = len(xd[0])
        xtx = [[math.fsum(r[a] * r[b] for r in xd) for b in range(d)]
               for a in range(d)]
        for a in range(1, d):
            xtx[a][a] += self.alpha
        xty = [math.fsum(r[a] * t for r, t in zip(xd, y)) for a in range(d)]
        self.w = _solve(xtx, xty)
        return self

    def predict(self, x: Matrix) -> Vector:
        """Prediksi nilai kontinu."""
        return [self.w[0] + math.fsum(wi * xi for wi, xi in zip(self.w[1:], row))
                for row in x]

    @property
    def coef(self) -> Vector:
        """Koefisien (intercept di depan)."""
        return self.w

def _sigmoid(z: float) -> float:
    """Sigmoid numerik stabil."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)

class LogisticRegressionGD:
    """Regresi logistik via batch gradient descent + regularisasi L2."""

    def __init__(self, lr: float = 0.1, epochs: int = 500, l2: float = 0.0):
        self.lr, self.epochs, self.l2, self.w = lr, epochs, l2, []

    def fit(self, x: Matrix, y: Vector) -> "LogisticRegressionGD":
        """Fit batch-GD dengan kolom bias."""
        xd = [[1.0] + row for row in x]
        d = len(xd[0])
        self.w = [0.0] * d
        for _ in range(self.epochs):
            grads = [0.0] * d
            for row, t in zip(xd, y):
                err = _sigmoid(math.fsum(wi * xi for wi, xi in
                                         zip(self.w, row))) - t
                for j in range(d):
                    grads[j] += err * row[j]
            for j in range(d):
                reg = self.l2 * self.w[j] if j > 0 else 0.0
                self.w[j] -= self.lr * (grads[j] + reg) / len(xd)
        return self

    def predict_proba(self, x: Matrix) -> Vector:
        """Probabilitas kelas positif."""
        return [_sigmoid(self.w[0] + math.fsum(wi * xi for wi, xi in
                                               zip(self.w[1:], row)))
                for row in x]

    def predict(self, x: Matrix) -> Vector:
        """Prediksi probabilitas (ambang diterapkan di metrik)."""
        return self.predict_proba(x)

class KNNClassifier:
    """k-nearest neighbor euclidean dengan bobot kebalikan jarak."""

    def __init__(self, k: int = 3):
        self.k, self.x, self.y = k, [], []  # type: ignore[list-item]

    def fit(self, x: Matrix, y: Vector) -> "KNNClassifier":
        """Simpan data latih (lazy learner)."""
        self.x, self.y = [r[:] for r in x], list(y)
        return self

    def predict(self, x: Matrix) -> Vector:
        """Skor positif = jumlah bobot tetangga positif / total."""
        out: Vector = []
        for row in x:
            dists = sorted((math.sqrt(math.fsum((a - b) ** 2 for a, b in
                                                zip(row, r))), t)
                           for r, t in zip(self.x, self.y))[:self.k]
            tot = sum(1.0 / (d + 1e-9) for d, _ in dists)
            pos = sum(1.0 / (d + 1e-9) for d, t in dists if t >= 0.5)
            out.append(pos / tot if tot else 0.5)
        return out

def _gini(vals: Sequence[float]) -> float:
    """Indeks Gini satu daun (klasifikasi)."""
    n = len(vals)
    if n == 0:
        return 0.0
    p = sum(1 for v in vals if v >= 0.5) / n
    return 2.0 * p * (1.0 - p)

def _sse(vals: Sequence[float]) -> float:
    """Jumlah kuadrat galat terhadap rata-rata (regresi)."""
    m = math.fsum(vals) / len(vals)
    return math.fsum((v - m) ** 2 for v in vals)

def _majority(vals: Sequence[float]) -> float:
    """Kelas mayoritas; seri -> rata-rata."""
    if not vals:
        return 0.0
    pos = sum(1 for v in vals if v >= 0.5)
    if pos * 2 == len(vals):
        return math.fsum(vals) / len(vals)
    return 1.0 if pos * 2 > len(vals) else 0.0

class DecisionStump:
    """Decision stump: satu fitur satu ambang (gini/SSE optimal)."""

    def __init__(self, task: str = "classification"):
        self.task = task
        self.feature, self.threshold, self.left, self.right = 0, 0.0, 0.0, 1.0

    def _leaf(self, vals: Sequence[float]) -> float:
        """Nilai daun: mayoritas (klasifikasi) / rata-rata (regresi)."""
        if self.task == "regression":
            return math.fsum(vals) / len(vals) if vals else 0.0
        return _majority(vals)

    def fit(self, x: Matrix, y: Vector) -> "DecisionStump":
        """Cari split terbaik mencoba semua fitur & ambang tengah."""
        best = None
        for f in range(len(x[0])):
            vals = sorted({row[f] for row in x})
            for a, b in zip(vals, vals[1:]):
                thr = (a + b) / 2.0
                lo = [t for row, t in zip(x, y) if row[f] <= thr]
                hi = [t for row, t in zip(x, y) if row[f] > thr]
                if not lo or not hi:
                    continue
                score = (_sse(lo) + _sse(hi) if self.task == "regression"
                         else _gini(lo) * len(lo) + _gini(hi) * len(hi))
                if best is None or score < best[0]:
                    best = (score, f, thr, self._leaf(lo), self._leaf(hi))
        if best is None:  # tak bisa split -> nilai daun global
            self.left = self.right = self._leaf(list(y))
        else:
            _, self.feature, self.threshold, self.left, self.right = best
        return self

    def predict(self, x: Matrix) -> Vector:
        """Prediksi sesuai sisi ambang."""
        return [self.left if row[self.feature] <= self.threshold else self.right
                for row in x]

# ---------------------- validasi silang + leaderboard ----------------------

def kfold_indices(n: int, k: int,
                  seed: int = 42) -> List[Tuple[List[int], List[int]]]:
    """Indeks k-fold deterministik (shuffle seeded) -> [(train, test)]."""
    if k < 2 or k > n:
        raise ValueError("2 <= k <= n")
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    return [(sorted(j for j in idx if j not in set(folds[i])),
             sorted(folds[i])) for i in range(k)]

def cross_validate(x: Matrix, y: Vector, make_model: Callable[[], object],
                   metric: Callable[[Sequence[float], Sequence[float]], float],
                   k: int = 5, seed: int = 42) -> Dict:
    """K-fold CV; kembalikan {fold_scores, mean, std, metric}."""
    scores = []
    for train_idx, test_idx in kfold_indices(len(y), k, seed):
        model = make_model().fit([x[i] for i in train_idx],
                                 [y[i] for i in train_idx])
        scores.append(metric([y[i] for i in test_idx],
                             model.predict([x[i] for i in test_idx])))
    mean = math.fsum(scores) / len(scores)
    std = math.sqrt(math.fsum((s - mean) ** 2 for s in scores) / len(scores))
    return {"fold_scores": scores, "mean": mean, "std": std,
            "metric": metric.__name__}

def benchmark(rows: Sequence[Dict], target: str, k: int = 5,
              seed: int = 42) -> Dict:
    """AutoML benchmark: rekayasa fitur + CV semua model -> leaderboard."""
    x, y, names, task = engineer_features(rows, target)
    if task == "classification":
        metric, models = auc, {
            "logistic_gd": lambda: LogisticRegressionGD(lr=0.3, epochs=800),
            "knn": lambda: KNNClassifier(k=3),
            "decision_stump": lambda: DecisionStump("classification")}
    else:
        metric, models = rmse, {
            "ridge": lambda: RidgeRegression(alpha=1e-8),
            "decision_stump": lambda: DecisionStump("regression")}
    board = []
    for name, factory in models.items():
        res = cross_validate(x, y, factory, metric, k=k, seed=seed)
        res.update(model=name, task=task)
        board.append(res)
    board.sort(key=lambda r: -r["mean"] if task == "classification" else r["mean"])
    return {"task": task, "feature_names": names, "n_features": len(names),
            "leaderboard": board}

def try_lightgbm() -> object:
    """Jalur LAZY LightGBM — butuh 'pip install lightgbm'."""
    try:
        import lightgbm  # noqa: F401 — lazy
        return lightgbm
    except ImportError as exc:
        raise ImportError("lightgbm tidak tersedia — pip install lightgbm") from exc

def try_xgboost() -> object:
    """Jalur LAZY XGBoost — butuh 'pip install xgboost'."""
    try:
        import xgboost  # noqa: F401 — lazy
        return xgboost
    except ImportError as exc:
        raise ImportError("xgboost tidak tersedia — pip install xgboost") from exc

# ---------------------- SMOKE ----------------------

def _smoke_features() -> Tuple[bool, str]:
    """Uji rekayasa fitur: tanggal, log/sqrt, one-hot, interaksi, tugas."""
    rows = [{"date": "2021-03-15", "price": "100", "qty": "2", "cat": "a", "t": "5"},
            {"date": "2021-01-01", "price": "50", "qty": "4", "cat": "b", "t": "7"},
            {"date": "2022-12-25", "price": "80", "qty": "6", "cat": "a", "t": "6"}]
    x, y, names, task = engineer_features(rows, "t")
    if task != "regression" or y != [5.0, 7.0, 6.0]:
        return False, f"target/tugas salah: {task}/{y}"
    for needed in ("date_month", "date_day", "date_dow", "price_log1p",
                   "price_sqrt", "cat_a", "cat_b", "pricexqty"):
        if needed not in names:
            return False, f"fitur hilang: {needed} (ada {names})"
    r0 = dict(zip(names, x[0]))  # 2021-03-15 = Senin (dow=0)
    if (r0["date_month"], r0["date_day"], r0["date_dow"]) != (3.0, 15.0, 0.0):
        return False, f"bagian tanggal salah: {r0}"
    if abs(r0["price_log1p"] - math.log1p(100)) > 1e-9 \
            or abs(r0["price_sqrt"] - 10.0) > 1e-9:
        return False, f"transformasi log/sqrt salah: {r0}"
    if (r0["cat_a"], r0["cat_b"], r0["pricexqty"]) != (1.0, 0.0, 200.0):
        return False, f"one-hot/interaksi salah: {r0}"
    _, yb, _, tb = engineer_features(
        [{"x": str(i), "t": str(i % 2)} for i in range(6)], "t")
    if tb != "classification" or yb != [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]:
        return False, f"target biner salah: {tb}/{yb}"
    _, ys, _, ts = engineer_features(
        [{"x": "1", "t": s} for s in ("b", "a", "c", "a")], "t")
    if ts != "classification" or ys != [1.0, 0.0, 2.0, 0.0]:  # abjad a<b<c
        return False, f"label-encode salah: {ys}"
    return True, "tanggal+log/sqrt+one-hot+interaksi+deteksi tugas ok"

def _smoke_metrics() -> Tuple[bool, str]:
    """Uji metrik murni terhadap nilai manual (AUC koreksi tie)."""
    if abs(rmse([1, 2, 3], [1, 2, 5]) - math.sqrt(4 / 3)) > 1e-9 or \
            abs(mae([1, 2, 3], [4, 2, 0]) - 2.0) > 1e-9 or \
            accuracy([1, 0, 1, 1], [0.9, 0.2, 0.4, 0.9]) != 0.75:
        return False, "RMSE/MAE/akurasi salah"
    # AUC: 0.75 (manual), 1.0 (sempurna), 0.5 (tie penuh / konstan), 4/6 (tie parsial)
    if abs(auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) - 0.75) > 1e-9 \
            or abs(auc([0, 0, 1, 1], [0.1, 0.2, 0.7, 0.9]) - 1.0) > 1e-9 \
            or abs(auc([0, 1], [0.5, 0.5]) - 0.5) > 1e-9 \
            or abs(auc([0, 0, 1, 1], [0.3, 0.3, 0.3, 0.3]) - 0.5) > 1e-9 \
            or abs(auc([1, 1, 0, 0, 1], [0.9, 0.8, 0.5, 0.5, 0.1]) - 4 / 6) > 1e-9:
        return False, "AUC (manual + tie) salah"
    return True, "rmse/mae/akurasi/AUC (0.75, 1.0, 4/6, tie) cocok manual"

def _smoke_models() -> Tuple[bool, str]:
    """Uji model murni pada data deterministik (regresi & klasifikasi)."""
    x = [[float(i)] for i in range(10)]
    y = [3.0 + 2.0 * i for i in range(10)]
    ridge = RidgeRegression(alpha=1e-10).fit(x, y)
    if rmse(y, ridge.predict(x)) > 1e-6:
        return False, f"ridge RMSE besar: {rmse(y, ridge.predict(x))}"
    if abs(ridge.coef[1] - 2.0) > 1e-4 or abs(ridge.coef[0] - 3.0) > 1e-4:
        return False, f"koefisien ridge salah: {ridge.coef}"
    xc = [[float(i), 0.0] if i < 5 else [float(i), 1.0] for i in range(10)]
    yc = [0.0] * 5 + [1.0] * 5
    logi = LogisticRegressionGD(lr=0.3, epochs=2000).fit(xc, yc)
    if accuracy(yc, logi.predict(xc)) < 0.95 \
            or auc(yc, logi.predict_proba(xc)) < 0.99:
        return False, "logistic lemah pada gugus terpisah"
    if accuracy(yc, KNNClassifier(k=3).fit(xc, yc).predict(xc)) < 0.9:
        return False, "kNN akurasi rendah"
    stump = DecisionStump("classification").fit(xc, yc)
    if accuracy(yc, stump.predict(xc)) < 0.9 or stump.feature != 0:
        return False, f"stump klasifikasi salah: fitur={stump.feature}"
    xs, ys = [[float(i)] for i in range(10)], [1.0] * 5 + [9.0] * 5
    st2 = DecisionStump("regression").fit(xs, ys)
    if rmse(ys, st2.predict(xs)) > 1e-9 or st2.threshold != 4.5:
        return False, f"stump regresi salah: thr={st2.threshold}"
    return True, "ridge eksak + logistic/kNN/stump terpisah sempurna"

def _smoke_benchmark() -> Tuple[bool, str]:
    """Uji k-fold CV deterministik + leaderboard terurut + jalur lazy."""
    folds = kfold_indices(10, 5, seed=42)
    if len(folds) != 5 or folds[0][1] != sorted(folds[0][1]):
        return False, "struktur fold salah"
    if sorted(i for _, te in folds for i in te) != list(range(10)):
        return False, "fold tidak menutup semua indeks"
    if kfold_indices(10, 5, seed=42) != folds:
        return False, "kfold tidak deterministik"
    rows = [{"x": str(i), "y": str(3 + 2 * i)} for i in range(20)]
    res = benchmark(rows, "y", k=4)
    if res["task"] != "regression" or res["leaderboard"][0]["model"] != "ridge" \
            or res["leaderboard"][0]["mean"] > 1e-4:
        return False, f"leaderboard regresi salah: {res['leaderboard']}"
    rmse_scores = [e["mean"] for e in res["leaderboard"]]
    if rmse_scores != sorted(rmse_scores):
        return False, "leaderboard RMSE tidak terurut naik"
    rows_c = [{"x": str(i), "t": str(0 if i < 10 else 1)} for i in range(20)]
    res_c = benchmark(rows_c, "t", k=4)
    aucs = [e["mean"] for e in res_c["leaderboard"]]
    if res_c["task"] != "classification" or max(aucs) < 0.99:
        return False, f"leaderboard klasifikasi lemah: {aucs}"
    if aucs != sorted(aucs, reverse=True):
        return False, "leaderboard AUC tidak terurut turun"
    try:
        try_lightgbm()
        try_xgboost()
        note = "lightgbm/xgboost terpasang"
    except ImportError as exc:
        if "pip install" not in str(exc):
            return False, f"hint lazy salah: {exc}"
        note = "jalur lightgbm/xgboost lazy (hint pip install)"
    return True, f"CV deterministik + leaderboard terurut; {note}"

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Smoke test modul; kembalikan list (nama, ok, detail)."""
    tests = [
        ("automl.feature_engineering", _smoke_features()),
        ("automl.metrics", _smoke_metrics()),
        ("automl.pure_models", _smoke_models()),
        ("automl.benchmark_cv", _smoke_benchmark()),
    ]
    return [(name, ok, detail) for name, (ok, detail) in tests]

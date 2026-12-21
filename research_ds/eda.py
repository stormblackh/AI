"""
Rencana Upgrade — Aspek 9 (Deep Research, Fact-Verification & Data Science),
Teknik 9.5: Automated Exploratory Data Analysis (EDA) Pipeline.

Pipeline EDA otomatis murni stdlib (csv + statistik manual):
- Pemuatan CSV + inferensi tipe kolom (integer/float/categorical/date/text).
- Statistik per kolom: jumlah, % kosong, unik, mean/std/kuantil, top nilai.
- Matriks korelasi Pearson antar kolom numerik.
- Skewness, flag pencilan IQR dan z-score.
- Laporan EDA Markdown otomatis siap dibaca agen/manusia.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = ["ColumnProfile", "EDAResult", "quantile", "load_csv", "infer_type",
           "zscore_outliers", "iqr_outliers", "pearson_matrix", "profile_column",
           "run_eda", "markdown_report", "SMOKE"]

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?$")
_INT_RE = re.compile(r"^-?\d+$")
_FLOAT_RE = re.compile(r"^-?\d+\.\d+$|^-?\d*\.\d+$|^-?\d+[eE][+-]?\d+$")


def _to_number(text: str) -> Optional[float]:
    """Konversi teks ke float; None bila bukan angka."""
    text = text.strip()
    if not text:
        return None
    try:
        return float(text.replace(",", "")) if _FLOAT_RE.match(
            text.replace(",", "")) else (float(text) if _is_num(text) else None)
    except ValueError:
        return None


def _is_num(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def infer_type(values: Sequence[str]) -> str:
    """Inferensi tipe kolom dari sampel nilai teks."""
    non_empty = [v for v in values if v and v.strip()]
    if not non_empty:
        return "empty"
    if all(_INT_RE.match(v.strip()) for v in non_empty):
        return "integer"
    if all(_is_num(v.strip()) for v in non_empty):
        return "float"
    if all(_DATE_RE.match(v.strip()) for v in non_empty):
        return "date"
    n_unique = len(set(non_empty))
    # kategorikal: nilai unik sedikit (<= 25) dan tidak semua baris unik
    if n_unique <= max(1, min(len(non_empty), 25)) and n_unique < len(non_empty):
        return "categorical"
    return "text"


def load_csv(path: str, delimiter: str = ",") -> Tuple[List[str], List[Dict[str, str]]]:
    """Muat CSV stdlib -> (header, baris sebagai dict)."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        headers = list(reader.fieldnames or [])
        rows = [{k: (v or "") for k, v in row.items()} for row in reader]
    return headers, rows


def quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Kuantil interpolasi linear (gaya numpy 'linear') pada data terurut."""
    if not sorted_vals:
        raise ValueError("data kosong")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def zscore_outliers(values: Sequence[float],
                    threshold: float = 3.0) -> List[int]:
    """Indeks nilai dengan |z| > threshold (pencilan z-score)."""
    n = len(values)
    if n < 2:
        return []
    m = math.fsum(values) / n
    var = math.fsum((v - m) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(var)
    if sd == 0:
        return []
    return [i for i, v in enumerate(values) if abs((v - m) / sd) > threshold]


def iqr_outliers(values: Sequence[float], k: float = 1.5) -> List[int]:
    """Indeks nilai di luar [Q1 - k*IQR, Q3 + k*IQR] (pencilan Tukey)."""
    if not values:
        return []
    s = sorted(values)
    q1, q3 = quantile(s, 0.25), quantile(s, 0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    return [i for i, v in enumerate(values) if v < lo or v > hi]


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Korelasi Pearson dua list sama panjang; None bila varians nol."""
    n = len(xs)
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = math.fsum((a - mx) ** 2 for a in xs)
    syy = math.fsum((b - my) ** 2 for b in ys)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def pearson_matrix(columns: Dict[str, Sequence[float]]) -> Dict[str, Dict[str, Optional[float]]]:
    """Matriks korelasi Pearson antar kolom numerik (pairwise-complete)."""
    names = list(columns)
    mat: Dict[str, Dict[str, Optional[float]]] = {}
    for a in names:
        mat[a] = {}
        for b in names:
            if a == b:
                mat[a][b] = 1.0
                continue
            pairs = [(x, y) for x, y in zip(columns[a], columns[b])
                     if x is not None and y is not None]
            if len(pairs) < 3:
                mat[a][b] = None
                continue
            xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
            mat[a][b] = _pearson(xs, ys)
    return mat


@dataclass
class ColumnProfile:
    """Profil satu kolom dataset."""
    name: str
    dtype: str
    count: int = 0
    missing_pct: float = 0.0
    unique: int = 0
    mean: Optional[float] = None
    std: Optional[float] = None
    minimum: Optional[float] = None
    q1: Optional[float] = None
    median: Optional[float] = None
    q3: Optional[float] = None
    maximum: Optional[float] = None
    skew: Optional[float] = None
    top_values: List[Tuple[str, int]] = field(default_factory=list)
    iqr_outlier_idx: List[int] = field(default_factory=list)
    zscore_outlier_idx: List[int] = field(default_factory=list)

    @property
    def outlier_count(self) -> int:
        """Jumlah baris ditandai pencilan (gabungan IQR / z-score)."""
        return len(set(self.iqr_outlier_idx) | set(self.zscore_outlier_idx))


def profile_column(name: str, raw: Sequence[str],
                   row_idx: Sequence[int]) -> ColumnProfile:
    """Hitung profil lengkap satu kolom (raw = nilai teks per baris)."""
    dtype = infer_type(raw)
    prof = ColumnProfile(name=name, dtype=dtype, count=len(raw))
    non_empty = [(i, v.strip()) for i, v in enumerate(raw) if v and v.strip()]
    prof.missing_pct = round(100.0 * (len(raw) - len(non_empty))
                             / max(1, len(raw)), 2)
    prof.unique = len({v for _, v in non_empty})
    counts: Dict[str, int] = {}
    for _, v in non_empty:
        counts[v] = counts.get(v, 0) + 1
    prof.top_values = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    if dtype in ("integer", "float"):
        nums = [(orig_i, _to_number(v)) for orig_i, v in non_empty]
        vals = [x for _, x in nums if x is not None]
        if vals:
            n = len(vals)
            m = math.fsum(vals) / n
            var = math.fsum((v - m) ** 2 for v in vals) / max(1, n - 1)
            sd = math.sqrt(var)
            s = sorted(vals)
            prof.mean, prof.std = round(m, 6), round(sd, 6)
            prof.minimum, prof.q1 = s[0], quantile(s, 0.25)
            prof.median, prof.q3 = quantile(s, 0.5), quantile(s, 0.75)
            prof.maximum = s[-1]
            if sd > 0:  # skewness momen sampel (g1)
                prof.skew = round(
                    (n / max(1, (n - 1) * (n - 2)))
                    * math.fsum(((v - m) / sd) ** 3 for v in vals), 6)
            # posisi pencilan di-index ke baris asli dataset
            val_by_row = {orig_i: x for orig_i, x in nums if x is not None}
            rows_sorted = sorted(val_by_row)
            seq = [val_by_row[i] for i in rows_sorted]
            for pos in iqr_outliers(seq):
                prof.iqr_outlier_idx.append(rows_sorted[pos])
            for pos in zscore_outliers(seq):
                prof.zscore_outlier_idx.append(rows_sorted[pos])
    return prof


@dataclass
class EDAResult:
    """Hasil EDA seluruh dataset."""
    n_rows: int
    profiles: Dict[str, ColumnProfile]
    correlations: Dict[str, Dict[str, Optional[float]]]

    def numeric_columns(self) -> List[str]:
        """Nama kolom numerik."""
        return [k for k, p in self.profiles.items()
                if p.dtype in ("integer", "float")]


def run_eda(headers: Sequence[str], rows: Sequence[Dict[str, str]]) -> EDAResult:
    """Jalankan pipeline EDA lengkap pada tabel hasil load_csv."""
    profiles: Dict[str, ColumnProfile] = {}
    numeric: Dict[str, List[Optional[float]]] = {}
    for h in headers:
        raw = [r.get(h, "") for r in rows]
        profiles[h] = profile_column(h, raw, range(len(rows)))
        if profiles[h].dtype in ("integer", "float"):
            numeric[h] = [(_to_number(v) if v and v.strip() else None)
                          for v in raw]
    corr = pearson_matrix(numeric) if len(numeric) >= 2 else {}
    return EDAResult(n_rows=len(rows), profiles=profiles, correlations=corr)


def markdown_report(result: EDAResult, title: str = "Laporan EDA Otomatis") -> str:
    """Laporan EDA Markdown: ringkasan, tabel profil, korelasi, pencilan."""
    lines = [f"# {title}", "",
             f"- Jumlah baris: **{result.n_rows}**",
             f"- Jumlah kolom: **{len(result.profiles)}**",
             f"- Kolom numerik: {len(result.numeric_columns())}", "",
             "## Profil Kolom", "",
             "| Kolom | Tipe | Non-null | % Kosong | Unik | Mean | Std | "
             "Min | Median | Max | Skew | Top Nilai |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in result.profiles.values():
        top = "; ".join(f"{v} ({c})" for v, c in p.top_values[:3]) or "-"
        def _f(x: Optional[float]) -> str:
            return f"{x:.4g}" if x is not None else "-"
        lines.append(
            f"| {p.name} | {p.dtype} | {p.count} | {p.missing_pct}% | "
            f"{p.unique} | {_f(p.mean)} | {_f(p.std)} | {_f(p.minimum)} | "
            f"{_f(p.median)} | {_f(p.maximum)} | {_f(p.skew)} | {top} |")
    if result.correlations:
        names = list(result.correlations)
        lines += ["", "## Matriks Korelasi Pearson", "",
                  "| " + " | ".join([""] + names) + " |",
                  "|" + "---|" * (len(names) + 1)]
        for a in names:
            cells = [f"{result.correlations[a][b]:.3f}"
                     if result.correlations[a][b] is not None else "-"
                     for b in names]
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
    flagged = [(p.name, p.outlier_count) for p in result.profiles.values()
               if p.outlier_count]
    if flagged:
        lines += ["", "## Pencilan Terdeteksi", ""]
        lines += [f"- **{name}**: {cnt} baris (IQR/z-score)"
                  for name, cnt in flagged]
    else:
        lines += ["", "## Pencilan Terdeteksi", "", "- Tidak ada."]
    lines.append("")
    return "\n".join(lines)


# ---------------------- SMOKE ----------------------

def _smoke_types() -> Tuple[bool, str]:
    """Uji inferensi tipe + kuantil interpolasi terhadap nilai manual."""
    if infer_type(["1", "2", "3"]) != "integer":
        return False, "tipe integer salah"
    if infer_type(["1.5", "2", "3.25"]) != "float":
        return False, "tipe float salah"
    if infer_type(["a", "b", "a"]) != "categorical":
        return False, "tipe kategorikal salah"
    if infer_type(["2021-01-05", "2022-12-31"]) != "date":
        return False, "tipe tanggal salah"
    if infer_type(["", "", ""]) != "empty":
        return False, "tipe kosong salah"
    if infer_type(["x" + str(i) for i in range(100)]) != "text":
        return False, "tipe teks salah"
    # kuantil interpolasi: [1..5] Q1=2, Q2=3, Q3=4; [1,2,3,4] Q2=2.5
    if quantile([1, 2, 3, 4, 5], 0.25) != 2.0 or \
            quantile([1, 2, 3, 4, 5], 0.5) != 3.0 or \
            quantile([1, 2, 3, 4], 0.5) != 2.5:
        return False, "kuantil interpolasi salah"
    if quantile([7], 0.9) != 7.0:
        return False, "kuantil satu elemen salah"
    return True, "6 tipe + kuantil interpolasi cocok manual"


def _smoke_outliers() -> Tuple[bool, str]:
    """Uji flag pencilan IQR & z-score terhadap kasus terhitung manual."""
    data = [29, 29, 35, 41, 52, 200]  # IQR: [29, 49.25], batas atas 79.625
    if iqr_outliers(data) != [5]:
        return False, f"IQR salah: {iqr_outliers(data)}"
    vals = [50.0] * 29 + [200.0]  # z(200) ~ 5.29 > 3
    zout = zscore_outliers(vals)
    if zout != [29]:
        return False, f"z-score salah: {zout}"
    if iqr_outliers([1, 2, 3]) != [] or zscore_outliers([5.0] * 10) != []:
        return False, "false positive pencilan"
    return True, "IQR (idx tunggal) + z-score (idx tunggal) tepat"


def _smoke_pipeline() -> Tuple[bool, str]:
    """Uji pipeline penuh: CSV -> profil -> korelasi -> laporan Markdown."""
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        csv_path = Path(td) / "data.csv"
        csv_path.write_text(
            "name,age,salary,city,joined\n"
            "Ali,29,5000,Jakarta,2021-01-15\n"
            "Budi,35,6500,Bandung,2020-05-03\n"
            "Citra,41,,Surabaya,2019-11-20\n"
            "Dewi,29,7200,Jakarta,2022-03-08\n"
            "Eka,52,4800,Bandung,2018-07-30\n", encoding="utf-8")
        headers, rows = load_csv(str(csv_path))
        if headers != ["name", "age", "salary", "city", "joined"]:
            return False, f"header salah: {headers}"
        if len(rows) != 5:
            return False, f"jumlah baris salah: {len(rows)}"
        res = run_eda(headers, rows)
        age = res.profiles["age"]
        if age.dtype != "integer" or abs(age.mean - 37.2) > 1e-9:
            return False, f"profil age salah: {age.dtype}/{age.mean}"
        if abs(age.median - 35.0) > 1e-9 or age.missing_pct != 0.0:
            return False, f"median/kosong age salah: {age.median}/{age.missing_pct}"
        # std age: sampel ddof=1 dari [29,35,41,29,52] = sqrt(93.2) = 9.654015
        if abs(age.std - 9.654015) > 1e-5:
            return False, f"std age salah: {age.std}"
        salary = res.profiles["salary"]
        if salary.missing_pct != 20.0 or salary.count != 5:
            return False, f"%kosong salary salah: {salary.missing_pct}"
        if res.profiles["joined"].dtype != "date":
            return False, "kolom tanggal tidak terdeteksi"
        if res.profiles["city"].dtype != "categorical":
            return False, "kolom kategorikal tidak terdeteksi"
        if ("Jakarta", 2) not in res.profiles["city"].top_values or \
                res.profiles["city"].top_values[0][1] != 2:
            return False, f"top nilai kota salah: {res.profiles['city'].top_values}"
        # korelasi sempurna: kolom gaji x2 -> 1.0; diagonal 1.0
        rows2 = [dict(r, double=str(float(r["age"]) * 2) if r["age"] else "")
                 for r in rows]
        res2 = run_eda(headers + ["double"], rows2)
        corr = res2.correlations["age"]["double"]
        if corr is None or abs(corr - 1.0) > 1e-9:
            return False, f"korelasi age~double bukan 1.0: {corr}"
        if res2.correlations["age"]["age"] != 1.0:
            return False, "diagonal korelasi bukan 1.0"
        # pencilan via pipeline (kolom dgn nilai ekstrem)
        rows3 = [dict(r, ext=str(v)) for r, v in
                 zip(rows, [10, 11, 12, 13, 999])]
        res3 = run_eda(headers + ["ext"], rows3)
        if 4 not in res3.profiles["ext"].iqr_outlier_idx:
            return False, f"pencilan pipeline tak terdeteksi: {res3.profiles['ext'].iqr_outlier_idx}"
        rep = markdown_report(res)
        for needle in ("# Laporan EDA", "## Profil Kolom", "| age |",
                       "37.2", "Jakarta (2)"):
            if needle not in rep:
                return False, f"laporan kurang bagian: {needle!r}"
        if res3.profiles["ext"].outlier_count < 1:
            return False, "outlier_count gabungan salah"
    return True, "CSV -> profil(mean/std/kuantil/kosong) -> korelasi -> md ok"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Smoke test modul; kembalikan list (nama, ok, detail)."""
    tests = [
        ("eda.type_inference", _smoke_types()),
        ("eda.outliers", _smoke_outliers()),
        ("eda.pipeline_report", _smoke_pipeline()),
    ]
    return [(name, ok, detail) for name, (ok, detail) in tests]

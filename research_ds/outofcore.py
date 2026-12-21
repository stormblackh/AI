"""
Rencana Upgrade — Aspek 9 (Deep Research, Fact-Verification & Data Science),
Teknik 9.9: DuckDB / Polars Out-of-Core Data Processing.

Pengolahan tabel berukuran besar tanpa memuat semua ke RAM (stdlib csv):
- GroupBy streaming per-chunk (sum/mean/count/min/max) memakai agregat
  berjalan (memori proporsional jumlah grup, bukan jumlah baris).
- Eksternal sort (sort per-chunk + k-way merge heapq) lalu sorted-merge
  join terbatas memori antar dua CSV.
- Statistik chunk streaming (n/mean/min/max, kombinasi varian Chan).
- Jalur cepat DuckDB/Polars LAZY bila terpasang ('pip install duckdb' /
  'pip install polars').
"""

from __future__ import annotations

import csv
import heapq
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

__all__ = ["iter_chunks", "chunked_groupby", "external_sort_csv",
           "sorted_merge_join", "chunk_stats", "duckdb_query", "SMOKE"]


def iter_chunks(path: str, chunk_size: int = 1000,
                delimiter: str = ",") -> Iterator[List[Dict[str, str]]]:
    """Iterator baris-dict CSV per chunk (memori O(chunk_size))."""
    if chunk_size < 1:
        raise ValueError("chunk_size harus >= 1")
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        buf: List[Dict[str, str]] = []
        for row in reader:
            buf.append({k: (v if v is not None else "") for k, v in row.items()})
            if len(buf) >= chunk_size:
                yield buf
                buf = []
        if buf:
            yield buf


def _to_float(text: str) -> Optional[float]:
    """Parse nilai numerik sel; None bila kosong/bukan angka."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def chunked_groupby(path: str, keys: Sequence[str], value_cols: Sequence[str],
                    chunk_size: int = 1000) -> Dict[Tuple[str, ...], Dict[str, Dict[str, float]]]:
    """Agregat streaming: {grup-kunci: {kolom: {sum/mean/count/min/max}}}.

    Memori hanya menyimpan satu chunk + agregat berjalan per grup.
    """
    if not keys or not value_cols:
        raise ValueError("keys dan value_cols tidak boleh kosong")
    # state per grup per kolom: [sum, count, min, max]
    state: Dict[Tuple[str, ...], Dict[str, List[float]]] = {}
    n_rows = 0
    for chunk in iter_chunks(path, chunk_size):
        for row in chunk:
            n_rows += 1
            gkey = tuple((row.get(k) or "").strip() for k in keys)
            if any(v == "" for v in gkey):
                continue  # baris tanpa kunci grup dilewati
            agg = state.setdefault(
                gkey, {c: [0.0, 0.0, math.inf, -math.inf] for c in value_cols})
            for col in value_cols:
                val = _to_float(row.get(col, ""))
                if val is None:
                    continue  # nilai kosong diabaikan dari agregat
                s = agg[col]
                s[0] += val
                s[1] += 1
                s[2] = min(s[2], val)
                s[3] = max(s[3], val)
    out: Dict[Tuple[str, ...], Dict[str, Dict[str, float]]] = {}
    for gkey, agg in state.items():
        res: Dict[str, Dict[str, float]] = {}
        for col, (s, n, mn, mx) in agg.items():
            res[col] = {"sum": s, "count": n, "mean": s / n if n else 0.0,
                        "min": mn if n else 0.0, "max": mx if n else 0.0}
        out[gkey] = res
    return out


def external_sort_csv(path: str, key: str, out_path: Optional[str] = None,
                      chunk_size: int = 5000) -> str:
    """Sort CSV berdasarkan kolom key: sort per-chunk + k-way merge heapq."""
    tmpdir = tempfile.mkdtemp(prefix="ooc_sort_")
    runs: List[str] = []
    header: List[str] = []
    for i, chunk in enumerate(iter_chunks(path, chunk_size)):
        chunk.sort(key=lambda r: (r.get(key) or ""))
        run_path = os.path.join(tmpdir, f"run_{i:04d}.csv")
        if not header:
            header = list(chunk[0].keys())
        with open(run_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=header)
            w.writeheader()
            w.writerows(chunk)
        runs.append(run_path)
    out_path = out_path or os.path.join(tmpdir, "sorted.csv")
    handles = [open(r, newline="", encoding="utf-8") for r in runs]
    try:
        readers = [csv.DictReader(h) for h in handles]
        # heapq.merge k-way dengan kunci kolom (string) per baris
        merged = heapq.merge(*(
            (((row.get(key) or ""), row) for row in rd) for rd in readers),
            key=lambda kv: kv[0])
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=header)
            w.writeheader()
            for _, row in merged:
                w.writerow(row)
    finally:
        for h in handles:
            h.close()
        for r in runs:
            os.unlink(r)
        os.rmdir(tmpdir) if not os.listdir(tmpdir) else None
    return out_path


def sorted_merge_join(left: str, right: str, key: str,
                      out_path: Optional[str] = None,
                      buffer_rows: int = 1000) -> List[Dict[str, str]]:
    """Inner join dua CSV terurut menurut key (memori <= buffer_rows grup).

    Mengembalikan baris hasil join; juga menulis CSV bila out_path diisi.
    """
    lf = open(left, newline="", encoding="utf-8")
    rf = open(right, newline="", encoding="utf-8")
    try:
        ldr = csv.DictReader(lf)
        rdr = csv.DictReader(rf)
        lit, rit = iter(ldr), iter(rdr)
        out_rows: List[Dict[str, str]] = []
        writer = None
        out_fh = None
        if out_path:
            out_fh = open(out_path, "w", newline="", encoding="utf-8")

        def _emit(lrows: List[Dict[str, str]], rrows: List[Dict[str, str]]) -> None:
            nonlocal writer
            for lr in lrows:  # cross product per grup kunci
                for rr in rrows:
                    merged = {f"l_{k}": v for k, v in lr.items()}
                    merged.update({f"r_{k}": v for k, v in rr.items()})
                    out_rows.append(merged)
                    if out_fh:
                        if writer is None:
                            writer = csv.DictWriter(out_fh, fieldnames=list(merged))
                            writer.writeheader()
                        writer.writerow(merged)

        def _group(it: Iterator[Dict[str, str]],
                   head: Optional[Dict[str, str]]) -> Tuple[List[Dict[str, str]], Optional[Dict[str, str]]]:
            """Kumpulkan semua baris dengan kunci sama dari iterator."""
            if head is None:
                return [], None
            rows = [head]
            cur_key = (head.get(key) or "")
            for row in it:
                if (row.get(key) or "") != cur_key:
                    return rows, row
                if len(rows) >= buffer_rows:
                    raise MemoryError(f"grup kunci {cur_key!r} melebihi "
                                      f"buffer_rows={buffer_rows}")
                rows.append(row)
            return rows, None

        lhead = next(lit, None)
        rhead = next(rit, None)
        while lhead is not None and rhead is not None:
            lk, rk = (lhead.get(key) or ""), (rhead.get(key) or "")
            if lk == rk:
                lgrp, lhead = _group(lit, lhead)
                rgrp, rhead = _group(rit, rhead)
                _emit(lgrp, rgrp)
            elif lk < rk:
                _, lhead = _group(lit, lhead)  # buang grup kiri
            else:
                _, rhead = _group(rit, rhead)  # buang grup kanan
        if out_fh:
            out_fh.close()
        return out_rows
    finally:
        lf.close()
        rf.close()


@dataclass
class ChunkStats:
    """Statistik streaming satu kolom numerik."""
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0  # akumulator varian Welford/Chan
    minimum: float = math.inf
    maximum: float = -math.inf
    n_chunks: int = 0

    @property
    def variance(self) -> float:
        """Varians sampel (ddof=1) hasil kombinasi chunk."""
        return self.m2 / (self.n - 1) if self.n > 1 else 0.0

    def update(self, values: Sequence[float]) -> None:
        """Gabungkan satu chunk (algoritma kombinasi Chan et al.)."""
        k = len(values)
        self.n_chunks += 1
        if k == 0:
            return
        c_mean = math.fsum(values) / k
        c_m2 = math.fsum((v - c_mean) ** 2 for v in values)
        if self.n == 0:
            self.mean, self.m2 = c_mean, c_m2
        else:  # kombinasi dua run statistik
            n_a, n_b = self.n, k
            delta = c_mean - self.mean
            new_n = n_a + n_b
            self.m2 = self.m2 + c_m2 + delta * delta * n_a * n_b / new_n
            self.mean += delta * n_b / new_n
        self.n += k
        self.minimum = min(self.minimum, min(values))
        self.maximum = max(self.maximum, max(values))


def chunk_stats(path: str, value_col: str,
                chunk_size: int = 1000) -> ChunkStats:
    """Statistik streaming kolom numerik CSV (satu pass, per-chunk)."""
    stats = ChunkStats()
    for chunk in iter_chunks(path, chunk_size):
        vals = [v for v in (_to_float(row.get(value_col, ""))
                            for row in chunk) if v is not None]
        stats.update(vals)
    return stats


def duckdb_query(sql: str) -> List[Dict]:
    """Jalur cepat DuckDB (LAZY) — butuh 'pip install duckdb'."""
    try:
        import duckdb  # lazy: hanya saat dipanggil
    except ImportError as exc:
        raise ImportError("duckdb tidak tersedia — pip install duckdb") from exc
    try:
        rel = duckdb.sql(sql)
        cols = [d[0] for d in rel.description] if rel.description else []
        return [dict(zip(cols, row)) for row in rel.fetchall()]
    except Exception as exc:  # pragma: no cover - SQL pengguna
        raise ValueError(f"query duckdb gagal: {exc}") from exc


# ---------------------- SMOKE ----------------------

def _write_csv(path: Path, header: Sequence[str],
               rows: Sequence[Sequence[str]]) -> None:
    """Tulis CSV pembantu uji."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _smoke_groupby() -> Tuple[bool, str]:
    """Uji agregat streaming vs hitungan langsung (ground truth Python)."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sales.csv"
        n = 250
        regions = ["A", "B", "C"]
        rows = [[regions[i % 3], str(i + 1), str(i % 5)] for i in range(n)]
        _write_csv(p, ["region", "sales", "qty"], rows)
        # chunk 37 -> memaksa chunk tak sejajar dgn grup
        res = chunked_groupby(str(p), ["region"], ["sales", "qty"],
                              chunk_size=37)
        if set(res) != {("A",), ("B",), ("C",)}:
            return False, f"grup salah: {set(res)}"
        # ground truth dihitung langsung dari data
        for gi, region in enumerate(regions):
            sales = [i + 1 for i in range(n) if i % 3 == gi]
            qtys = [i % 5 for i in range(n) if i % 3 == gi]
            got = res[(region,)]["sales"]
            if got["count"] != len(sales) or abs(got["sum"] - sum(sales)) > 1e-9 \
                    or abs(got["mean"] - sum(sales) / len(sales)) > 1e-9 \
                    or got["min"] != min(sales) or got["max"] != max(sales):
                return False, f"agregat sales {region} salah: {got}"
            gq = res[(region,)]["qty"]
            if abs(gq["mean"] - sum(qtys) / len(qtys)) > 1e-9:
                return False, f"agregat qty {region} salah: {gq}"
        # nilai kosong diabaikan dari count/mean
        p2 = Path(td) / "missing.csv"
        _write_csv(p2, ["g", "v"], [["x", "10"], ["x", ""], ["y", "5"]])
        r2 = chunked_groupby(str(p2), ["g"], ["v"], chunk_size=1)
        if r2[("x",)]["v"]["count"] != 1 or abs(
                r2[("x",)]["v"]["mean"] - 10.0) > 1e-9:
            return False, f"penanganan nilai kosong salah: {r2[('x',)]}"
    return True, "sum/mean/count/min/max streaming == ground truth (250 baris)"


def _smoke_join() -> Tuple[bool, str]:
    """Uji external sort + sorted-merge join vs join referensi Python."""
    with tempfile.TemporaryDirectory() as td:
        left = Path(td) / "left.csv"
        right = Path(td) / "right.csv"
        _write_csv(left, ["id", "name"],
                   [["7", "Gita"], ["3", "Ari"], ["5", "Budi"], ["3", "Ari2"]])
        _write_csv(right, ["id", "score"],
                   [["5", "90"], ["3", "85"], ["9", "77"], ["3", "88"]])
        sorted_l = external_sort_csv(str(left), "id")
        with open(sorted_l, newline="", encoding="utf-8") as fh:
            ids = [row["id"] for row in csv.DictReader(fh)]
        if ids != sorted(ids):
            return False, f"external sort salah: {ids}"
        sorted_r = external_sort_csv(str(right), "id")
        out = sorted_merge_join(sorted_l, sorted_r, "id", buffer_rows=100)
        # join referensi: id 3 (2 kiri x 2 kanan) + id 5 (1x1) = 5 baris
        if len(out) != 5:
            return False, f"jumlah baris join salah: {len(out)} (harus 5)"
        triple = [r for r in out if r["l_id"] == "3"]
        if len(triple) != 4 or {r["r_score"] for r in triple} != {"85", "88"}:
            return False, f"grup kunci ganda salah: {triple}"
        five = [r for r in out if r["l_id"] == "5"]
        if len(five) != 1 or five[0]["l_name"] != "Budi" \
                or five[0]["r_score"] != "90":
            return False, f"join id 5 salah: {five}"
        if any(r["l_id"] == "7" or r["r_id"] == "9" for r in out):
            return False, "baris tanpa pasangan ikut ter-join"
        # buffer kecil -> grup melebihi buffer harus raise MemoryError
        try:
            sorted_merge_join(sorted_l, sorted_r, "id", buffer_rows=1)
            return False, "buffer_rows tidak ditegakkan"
        except MemoryError:
            pass
        # join menulis file output
        outp = Path(td) / "joined.csv"
        sorted_merge_join(sorted_l, sorted_r, "id", out_path=str(outp))
        with open(outp, newline="", encoding="utf-8") as fh:
            written = list(csv.DictReader(fh))
        if len(written) != 5 or "l_name" not in written[0]:
            return False, "penulisan hasil join salah"
    return True, "sort eksternal + merge join (kunci ganda, buffer) ok"


def _smoke_stats() -> Tuple[bool, str]:
    """Uji statistik streaming (Chan) vs statistik satu-pass penuh."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "vals.csv"
        vals = [((i * 37) % 100) / 7.0 for i in range(101)]  # deterministik
        _write_csv(p, ["v"], [[f"{v}"] for v in vals])
        st = chunk_stats(str(p), "v", chunk_size=13)
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
        if st.n != 101 or st.n_chunks != 8:  # ceil(101/13) = 8 chunk
            return False, f"n/chunk salah: {st.n}/{st.n_chunks}"
        if abs(st.mean - m) > 1e-9 or abs(st.variance - var) > 1e-6:
            return False, f"mean/var salah: {st.mean} vs {m}; {st.variance} vs {var}"
        if st.minimum != min(vals) or st.maximum != max(vals):
            return False, "min/max streaming salah"
        try:
            duckdb_query("SELECT 1")
            note = "jalur duckdb aktif"
        except ImportError as exc:
            if "pip install duckdb" not in str(exc):
                return False, f"hint duckdb salah: {exc}"
            note = "jalur duckdb lazy (hint pip install)"
    return True, f"mean/var Chan == satu-pass; {note}"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Smoke test modul; kembalikan list (nama, ok, detail)."""
    tests = [
        ("outofcore.groupby", _smoke_groupby()),
        ("outofcore.merge_join", _smoke_join()),
        ("outofcore.chunk_stats", _smoke_stats()),
    ]
    return [(name, ok, detail) for name, (ok, detail) in tests]

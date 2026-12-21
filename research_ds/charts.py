"""
Rencana Upgrade — Aspek 9 (Deep Research, Fact-Verification & Data Science),
Teknik 9.7: Automated Visualization & Chart Critique Loop.

Render grafik SVG murni-python (bar/line/scatter/box, tick otomatis mantissa
1-2-5, legenda anti-tabrakan, palet Okabe-Ito aman buta-warna) + checklist
kritik otomatis (jumlah bar, rasio aspek, tabrakan tick, pemotongan label)
beserta saran perbaikan. Alternatif matplotlib LAZY ('pip install matplotlib').
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

__all__ = ["PALETTE", "nice_ticks", "bar_chart", "line_chart", "scatter_plot",
           "box_plot", "critique_chart", "render_matplotlib", "SMOKE"]

# Palet Okabe-Ito (aman untuk buta warna).
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7",
           "#56B4E9", "#F0E442", "#999999"]

_FONT = "font-family=\"Helvetica,Arial,sans-serif\""
_ESC = {"&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;"}

def _esc(text: str) -> str:
    """Escape teks untuk atribut/elemen SVG."""
    return "".join(_ESC.get(c, c) for c in text)

def _text_width(text: str, font_size: float = 12.0) -> float:
    """Estimasi lebar teks (0.62 * font_size per karakter)."""
    return 0.62 * font_size * len(text)

def nice_ticks(lo: float, hi: float, target: int = 6) -> List[float]:
    """Tick 'manis' dengan mantissa 1-2-5 dari rentang [lo, hi]."""
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / max(1, target)
    mag = 10.0 ** math.floor(math.log10(raw))
    for m in (1.0, 2.0, 5.0, 10.0):
        step = m * mag
        if step >= raw:
            break
    start = math.ceil(lo / step) * step
    ticks, val = [], start
    while val <= hi + step * 1e-9:
        ticks.append(round(val, 10))
        val += step
    return ticks

def _fmt(v: float) -> str:
    """Format angka tick ringkas."""
    return f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.2f}"

def _open_svg(width: int, height: int, title: str) -> List[str]:
    """Elemen pembuka SVG + judul."""
    return [f"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" "
            f"height=\"{height}\" viewBox=\"0 0 {width} {height}\">",
            f"<rect width=\"{width}\" height=\"{height}\" fill=\"white\"/>",
            f"<text x=\"{width // 2}\" y=\"24\" text-anchor=\"middle\" "
            f"{_FONT} font-size=\"15\" font-weight=\"bold\">{_esc(title)}</text>"]

def _y_axis(parts: List[str], x0: int, y0: int, y1: int, ticks: List[float],
            lo: float, hi: float) -> None:
    """Gambar sumbu-y + label tick (mutasi list parts)."""
    parts.append(f"<line x1=\"{x0}\" y1=\"{y0}\" x2=\"{x0}\" y2=\"{y1}\" "
                 f"stroke=\"black\" stroke-width=\"1\"/>")
    if hi <= lo:
        return
    for t in ticks:
        y = y0 - (t - lo) / (hi - lo) * (y0 - y1)
        parts.append(f"<line x1=\"{x0 - 4}\" y1=\"{y:.1f}\" x2=\"{x0 + 4}\" "
                     f"y2=\"{y:.1f}\" stroke=\"black\"/>")
        parts.append(f"<text x=\"{x0 - 8}\" y=\"{y + 4:.1f}\" "
                     f"text-anchor=\"end\" {_FONT} font-size=\"11\">"
                     f"{_fmt(t)}</text>")

def bar_chart(categories: Sequence[str], values: Sequence[float],
             title: str = "Bar Chart", width: int = 640,
             height: int = 400) -> str:
    """Diagram batang SVG; label nilai di atas batang, tick otomatis."""
    if len(categories) != len(values):
        raise ValueError("kategori & nilai harus sama panjang")
    parts = _open_svg(width, height, title)
    x0, y0, y1 = 70, height - 50, 60
    lo, hi = (min(values) if values else 0), (max(values) if values else 1)
    if lo > 0:
        lo = 0.0
    if hi == lo:
        hi = lo + 1.0
    _y_axis(parts, x0, y0, y1, nice_ticks(lo, hi), lo, hi)
    n = len(values)
    slot = (width - x0 - 20) / max(1, n)
    bw = slot * 0.7
    for i, (cat, val) in enumerate(zip(categories, values)):
        x = x0 + i * slot + (slot - bw) / 2
        y = y0 - (val - lo) / (hi - lo) * (y0 - y1)
        color = PALETTE[i % len(PALETTE)]
        parts.append(f"<rect x=\"{x:.1f}\" y=\"{y:.1f}\" width=\"{bw:.1f}\" "
                     f"height=\"{max(0.0, y0 - y):.1f}\" fill=\"{color}\"/>")
        parts.append(f"<text x=\"{x + bw / 2:.1f}\" y=\"{y - 5:.1f}\" "
                     f"text-anchor=\"middle\" {_FONT} font-size=\"10\">"
                     f"{_fmt(val)}</text>")
        label = cat if _text_width(cat, 10) <= slot * 1.4 else cat[: max(3, int(slot * 1.4 / 6.2))] + "…"
        parts.append(f"<text x=\"{x + bw / 2:.1f}\" y=\"{y0 + 15}\" "
                     f"text-anchor=\"middle\" {_FONT} font-size=\"10\">"
                     f"{_esc(label)}</text>")
    parts.append(f"<line x1=\"{x0}\" y1=\"{y0}\" x2=\"{width - 15}\" "
                 f"y2=\"{y0}\" stroke=\"black\" stroke-width=\"1\"/>")
    parts.append("</svg>")
    return "\n".join(parts)

def _legend(parts: List[str], labels: Sequence[str], width: int,
            skipped: Optional[List[str]] = None) -> None:
    """Legenda horizontal anti-tabrakan: entri yang kelewat lebar dilewati."""
    x, y = 10, 40
    for i, lab in enumerate(labels):
        w = _text_width(lab, 11) + 26
        if x + w > width - 8:  # tabrakan -> skip (dicatat bila diminta)
            if skipped is not None:
                skipped.append(lab)
            continue
        color = PALETTE[i % len(PALETTE)]
        parts.append(f"<rect x=\"{x}\" y=\"{y - 8}\" width=\"12\" height=\"12\" "
                     f"fill=\"{color}\"/>")
        parts.append(f"<text x=\"{x + 16}\" y=\"{y + 2}\" {_FONT} "
                     f"font-size=\"11\">{_esc(lab)}</text>")
        x += w

def line_chart(series: Sequence[Tuple[str, Sequence[float]]],
               x_labels: Sequence[str], title: str = "Line Chart",
               width: int = 640, height: int = 400) -> str:
    """Diagram garis multi-seri SVG dengan legenda anti-tabrakan."""
    parts = _open_svg(width, height, title)
    x0, y0, y1 = 60, height - 50, 60
    all_vals = [v for _, vals in series for v in vals]
    lo, hi = (min(all_vals) if all_vals else 0), (max(all_vals) if all_vals else 1)
    if hi == lo:
        hi = lo + 1.0
    _y_axis(parts, x0, y0, y1, nice_ticks(lo, hi), lo, hi)
    n = max(len(vals) for _, vals in series)
    step = (width - x0 - 30) / max(1, n - 1) if n > 1 else 0
    skipped: List[str] = []
    _legend(parts, [name for name, _ in series], width, skipped)
    for i, (name, vals) in enumerate(series):
        color = PALETTE[i % len(PALETTE)]
        pts = []
        for j, v in enumerate(vals):
            x = x0 + j * step
            y = y0 - (v - lo) / (hi - lo) * (y0 - y1)
            pts.append(f"{x:.1f},{y:.1f}")
        if pts:
            parts.append(f"<polyline points=\"{' '.join(pts)}\" fill=\"none\" "
                         f"stroke=\"{color}\" stroke-width=\"2\"/>")
    for j, lab in enumerate(x_labels[:n]):
        x = x0 + j * step
        if step == 0:
            x = x0 + 10
        parts.append(f"<text x=\"{x:.1f}\" y=\"{y0 + 16}\" "
                     f"text-anchor=\"middle\" {_FONT} font-size=\"10\">"
                     f"{_esc(str(lab))}</text>")
    parts.append(f"<line x1=\"{x0}\" y1=\"{y0}\" x2=\"{width - 15}\" "
                 f"y2=\"{y0}\" stroke=\"black\" stroke-width=\"1\"/>")
    parts.append("</svg>")
    return "\n".join(parts)

def scatter_plot(xs: Sequence[float], ys: Sequence[float],
                 title: str = "Scatter Plot", width: int = 640,
                 height: int = 400, color: str = PALETTE[0]) -> str:
    """Diagram sebar SVG (satu warna, skala otomatis)."""
    if len(xs) != len(ys):
        raise ValueError("xs & ys harus sama panjang")
    parts = _open_svg(width, height, title)
    x0, y0, y1, x1 = 60, height - 50, 60, width - 20
    lo_x, hi_x = min(xs), max(xs)
    lo_y, hi_y = min(ys), max(ys)
    if hi_x == lo_x:
        hi_x = lo_x + 1.0
    if hi_y == lo_y:
        hi_y = lo_y + 1.0
    _y_axis(parts, x0, y0, y1, nice_ticks(lo_y, hi_y), lo_y, hi_y)
    for t in nice_ticks(lo_x, hi_x):
        x = x0 + (t - lo_x) / (hi_x - lo_x) * (x1 - x0)
        parts.append(f"<text x=\"{x:.1f}\" y=\"{y0 + 16}\" "
                     f"text-anchor=\"middle\" {_FONT} font-size=\"10\">"
                     f"{_fmt(t)}</text>")
    for xv, yv in zip(xs, ys):
        x = x0 + (xv - lo_x) / (hi_x - lo_x) * (x1 - x0)
        y = y0 - (yv - lo_y) / (hi_y - lo_y) * (y0 - y1)
        parts.append(f"<circle cx=\"{x:.1f}\" cy=\"{y:.1f}\" r=\"3.5\" "
                     f"fill=\"{color}\" fill-opacity=\"0.75\"/>")
    parts.append(f"<line x1=\"{x0}\" y1=\"{y0}\" x2=\"{x1}\" y2=\"{y0}\" "
                 f"stroke=\"black\" stroke-width=\"1\"/>")
    parts.append("</svg>")
    return "\n".join(parts)

def _quantile(s: Sequence[float], q: float) -> float:
    """Kuantil interpolasi linear pada data terurut."""
    pos = q * (len(s) - 1)
    lo_i, hi_i = math.floor(pos), math.ceil(pos)
    return s[lo_i] + (pos - lo_i) * (s[hi_i] - s[lo_i])

def box_plot(groups: Sequence[Tuple[str, Sequence[float]]],
             title: str = "Box Plot", width: int = 640,
             height: int = 400) -> str:
    """Box plot SVG per kelompok: Q1/median/Q3 + whisker 1.5*IQR."""
    parts = _open_svg(width, height, title)
    x0, y0, y1 = 60, height - 50, 60
    all_vals = [v for _, vals in groups for v in vals]
    lo, hi = min(all_vals), max(all_vals)
    if hi == lo:
        hi = lo + 1.0
    _y_axis(parts, x0, y0, y1, nice_ticks(lo, hi), lo, hi)
    slot = (width - x0 - 20) / max(1, len(groups))

    def _y(v: float) -> float:
        return y0 - (v - lo) / (hi - lo) * (y0 - y1)

    for i, (name, vals) in enumerate(groups):
        s = sorted(vals)
        q1, med, q3 = _quantile(s, 0.25), _quantile(s, 0.5), _quantile(s, 0.75)
        iqr = q3 - q1
        inliers = [v for v in s if q1 - 1.5 * iqr <= v <= q3 + 1.5 * iqr]
        color = PALETTE[i % len(PALETTE)]
        cx = x0 + (i + 0.5) * slot
        bw = min(slot * 0.5, 90)
        parts.append(f"<line x1=\"{cx:.1f}\" y1=\"{_y(inliers[0]):.1f}\" "
                     f"x2=\"{cx:.1f}\" y2=\"{_y(inliers[-1]):.1f}\" "
                     f"stroke=\"{color}\" stroke-width=\"1.5\"/>")
        parts.append(f"<rect x=\"{cx - bw / 2:.1f}\" y=\"{_y(q3):.1f}\" "
                     f"width=\"{bw:.1f}\" height=\"{_y(q1) - _y(q3):.1f}\" "
                     f"fill=\"{color}\" fill-opacity=\"0.35\" "
                     f"stroke=\"{color}\" stroke-width=\"1.5\"/>")
        parts.append(f"<line x1=\"{cx - bw / 2:.1f}\" y1=\"{_y(med):.1f}\" "
                     f"x2=\"{cx + bw / 2:.1f}\" y2=\"{_y(med):.1f}\" "
                     f"stroke=\"black\" stroke-width=\"2\"/>")
        parts.append(f"<text x=\"{cx:.1f}\" y=\"{y0 + 15}\" "
                     f"text-anchor=\"middle\" {_FONT} font-size=\"10\">"
                     f"{_esc(name)}</text>")
    parts.append(f"<line x1=\"{x0}\" y1=\"{y0}\" x2=\"{width - 15}\" "
                 f"y2=\"{y0}\" stroke=\"black\" stroke-width=\"1\"/>")
    parts.append("</svg>")
    return "\n".join(parts)
# ---------------------- kritik grafik ----------------------

@dataclass
class Critique:
    """Satu temuan kritik grafik + saran perbaikan."""
    issue: str
    severity: str  # 'high' | 'medium' | 'low'
    suggestion: str

def critique_chart(kind: str, n_bars: int = 0, width: int = 640,
                   height: int = 400, tick_labels: Sequence[str] = (),
                   legend_labels: Sequence[str] = (),
                   skipped_legend: Sequence[str] = ()) -> List[Critique]:
    """Checklist kritik grafik -> daftar temuan + saran perbaikan."""
    out: List[Critique] = []
    if kind == "bar" and n_bars > 20:
        out.append(Critique(f"terlalu banyak batang ({n_bars})", "high",
                            "kurangi ke <= 20 batang; gabungkan sisanya ke kategori 'Lainnya' atau gunakan grafik tabel."))
    ratio = width / max(1, height)
    if not (0.6 <= ratio <= 1.8):
        out.append(Critique(f"rasio aspek tidak wajar ({ratio:.2f})", "medium",
                            "gunakan rasio aspek 0.6-1.8 (mis. 640x400) agar tren tidak terdistorsi."))
    if tick_labels:
        est = sum(_text_width(str(t), 10) for t in tick_labels)
        if est > width * 0.9:
            out.append(Critique(f"label tick bertabrakan (est. {est:.0f}px > {int(width * 0.9)}px)", "high",
                                "kurangi jumlah tick, putar label 45 derajat, atau perpendek format angka."))
    for lab in tick_labels:
        if _text_width(str(lab), 10) > width / max(1, len(tick_labels)):
            out.append(Critique(f"label terpotong/terlalu panjang: '{lab}'", "medium",
                                "perpendek label (singkatan/rotasi) atau perbesar lebar kanvas."))
            break
    if kind == "bar" and n_bars and width / n_bars < 24:
        out.append(Critique("slot batang terlalu sempit (< 24px)", "high",
                            "perkecil jumlah batang atau perlebar kanvas agar label terbaca."))
    if skipped_legend:
        out.append(Critique(f"{len(skipped_legend)} entri legenda dilewati (kehabisan ruang)", "low",
                            "pindahkan legenda ke bawah grafik atau pecah menjadi beberapa baris."))
    if legend_labels and len(legend_labels) > 8:
        out.append(Critique(f"terlalu banyak seri ({len(legend_labels)})", "medium",
                            "batasi ke <= 8 seri atau buat small-multiples."))
    return out

def render_matplotlib(kind: str, **kwargs) -> str:
    """Alternatif matplotlib (LAZY) — simpan ke file & kembalikan path."""
    try:
        import matplotlib  # lazy: hanya saat dipanggil
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib tidak tersedia — pip install "
                          "matplotlib") from exc
    import tempfile, os
    fig, ax = plt.subplots(figsize=(8, 5))
    if kind == "bar":
        ax.bar(kwargs["categories"], kwargs["values"])
    elif kind == "line":
        for name, vals in kwargs["series"]:
            ax.plot(vals, label=name)
        ax.legend()
    elif kind == "scatter":
        ax.scatter(kwargs["xs"], kwargs["ys"])
    elif kind == "box":
        ax.boxplot([vals for _, vals in kwargs["groups"]])
    else:
        raise ValueError(f"jenis grafik tidak dikenal: {kind}")
    ax.set_title(kwargs.get("title", ""))
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path

# ---------------------- SMOKE ----------------------

def _smoke_ticks() -> Tuple[bool, str]:
    """Uji langkah tick 1-2-5 terhadap kasus manual."""
    cases = [((0, 100), 20), ((0, 10), 2), ((0, 1), 0.2), ((0, 50), 10),
             ((0, 0.3), 0.05)]
    for (lo, hi), step in cases:
        ticks = nice_ticks(lo, hi)
        if not ticks or abs((ticks[1] - ticks[0]) - step) > 1e-9:
            return False, f"tick ({lo},{hi}) langkah {ticks[:3]} != {step}"
    if nice_ticks(5, 5) != [5]:  # rentang degenerate
        return False, "rentang degenerate salah"
    if nice_ticks(0, 100)[-1] != 100:
        return False, "tick terakhir melebihi/mendekati hi salah"
    return True, "langkah 1-2-5 benar utk 5 rentang + kasus degenerate"

def _smoke_render() -> Tuple[bool, str]:
    """Uji render SVG bar/line/scatter/box: struktur & jumlah elemen."""
    svg = bar_chart(["Alpha", "Beta", "Gamma"], [10, 25, 15], title="Uji Bar")
    if not svg.startswith("<svg") or not svg.rstrip().endswith("</svg>"):
        return False, "struktur SVG bar salah"
    if svg.count("<rect") != 4:  # 3 batang + 1 latar
        return False, f"jumlah rect bar salah: {svg.count('<rect')}"
    if "25" not in svg or "Uji Bar" not in svg:
        return False, "label nilai/judul hilang di bar"
    svg2 = line_chart([("A", [1, 3, 2]), ("B", [2, 2, 4])],
                      ["x", "y", "z"], title="Uji Line")
    if svg2.count("<polyline") != 2:
        return False, f"jumlah polyline salah: {svg2.count('<polyline')}"
    if "A" not in svg2 or "B" not in svg2:
        return False, "legenda hilang di line"
    svg3 = scatter_plot([1, 2, 3, 4], [10, 20, 15, 30], title="Uji Scatter")
    if svg3.count("<circle") != 4:
        return False, f"jumlah circle salah: {svg3.count('<circle')}"
    svg4 = box_plot([("G1", [1, 2, 3, 4, 5, 6, 9]),
                     ("G2", [2, 3, 3, 4, 8, 10])], title="Uji Box")
    if svg4.count("<rect") != 3 or svg4.count("stroke-width=\"2\"") < 2:
        return False, "struktur box plot salah (kotak/median garis)"
    # legenda anti-tabrakan: seri panjang -> sebagian dilewati
    long_series = [(f"Serapan-Sangat-Panjang-{i}", [i, i + 1]) for i in range(8)]
    svg5 = line_chart(long_series, ["a", "b"], title="Legenda Penuh")
    if "Serapan-Sangat-Panjang-7" in svg5:
        return False, "legenda kelewat lebar tidak dilewati (tabrakan)"
    if "Serapan-Sangat-Panjang-0" not in svg5:
        return False, "entri legenda pertama ikut hilang"
    return True, "bar/line/scatter/box SVG valid + legenda anti-tabrakan"

def _smoke_critique() -> Tuple[bool, str]:
    """Uji checklist kritik: bar banyak, aspek, tick, label, legenda."""
    issues = critique_chart("bar", n_bars=25, width=100, height=400,
                            tick_labels=["label-sangat-panjang-1", "x"],
                            legend_labels=[f"s{i}" for i in range(10)],
                            skipped_legend=["s8", "s9"])
    kinds = {i.issue.split("(")[0].strip() for i in issues}
    for expected in ("terlalu banyak batang", "rasio aspek tidak wajar",
                     "label tick bertabrakan", "label terpotong",
                     "slot batang terlalu sempit", "terlalu banyak seri",
                     "entri legenda dilewati"):
        if not any(expected in i.issue for i in issues):
            return False, f"kritik '{expected}' tidak terdeteksi: {kinds}"
    if not all(i.suggestion for i in issues):
        return False, "ada kritik tanpa saran perbaikan"
    ok_chart = critique_chart("bar", n_bars=5, width=640, height=400,
                              tick_labels=["a", "b"])
    if ok_chart:
        return False, f"false positive kritik: {[i.issue for i in ok_chart]}"
    try:
        render_matplotlib("bar", categories=["a"], values=[1])
        note = "matplotlib aktif — render alternatif ok"
    except ImportError as exc:
        if "pip install matplotlib" not in str(exc):
            return False, f"hint lazy matplotlib salah: {exc}"
        note = "lazy matplotlib ok (hint pip install)"
    return True, f"7 kategori kritik + saran + tanpa false positive; {note}"

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Smoke test modul; kembalikan list (nama, ok, detail)."""
    tests = [
        ("charts.nice_ticks", _smoke_ticks()),
        ("charts.svg_render", _smoke_render()),
        ("charts.critique", _smoke_critique()),
    ]
    return [(name, ok, detail) for name, (ok, detail) in tests]

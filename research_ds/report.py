"""
Rencana Upgrade — Aspek 9 (Deep Research, Fact-Verification & Data Science),
Teknik 9.10: Automated Executive Report Synthesis.

Penyusun laporan eksekutif terstruktur (murni stdlib):
- Ringkasan eksekutif, tabel KPI, tabel perbandingan, metodologi,
  temuan bernomor, lampiran sitasi.
- Output Markdown dengan penomoran bagian + daftar isi (TOC) ber-anchor.
- Output HTML siap-cetak: TOC ber-link, tabel bergaris, CSS @media print.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Sequence, Tuple, Union

__all__ = ["Citation", "ReportBuilder", "SMOKE"]

# jenis bagian yang didukung builder
_SECTIONS: List[str] = ["exec_summary", "kpi", "comparison", "methodology",
                        "findings", "appendix"]


@dataclass
class Citation:
    """Satu sitasi sumber untuk lampiran laporan."""
    text: str
    url: str
    accessed: str = ""

    def __post_init__(self) -> None:
        if not self.accessed:
            self.accessed = date.today().isoformat()

    def markdown(self, index: int) -> str:
        """Baris sitasi format Markdown [n]."""
        return f"[{index}] {self.text} — {self.url} (diakses {self.accessed})"


def _slug(text: str) -> str:
    """Anchor heading Markdown (gaya GitHub)."""
    s = re.sub(r"[^\w\s-]", "", text.lower())
    return re.sub(r"\s+", "-", s.strip())


def _md_table(columns: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    """Tabel pipe Markdown dari kolom + baris."""
    lines = ["| " + " | ".join(columns) + " |",
             "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return lines


class ReportBuilder:
    """Builder laporan eksekutif -> Markdown + HTML siap cetak."""

    def __init__(self, title: str, author: str = "kilo-swarm",
                 date_str: Optional[str] = None):
        """Inisialisasi laporan dengan judul, penulis, dan tanggal."""
        self.title = title
        self.author = author
        self.date = date_str or date.today().isoformat()
        self.exec_bullets: List[str] = []
        self.kpis: List[Tuple[str, str, str]] = []  # (nama, nilai, delta)
        self.comparisons: List[Tuple[str, List[str], List[List[str]]]] = []
        self.methods: List[str] = []
        self.findings: List[Tuple[str, str]] = []  # (judul, isi)
        self.citations: List[Citation] = []

    # ---------------- penyusunan konten ----------------

    def add_exec_summary(self, bullets: Sequence[str]) -> "ReportBuilder":
        """Tambahkan butir ringkasan eksekutif."""
        self.exec_bullets.extend(bullets)
        return self

    def add_kpi_table(self, kpis: Sequence[Tuple[str, str, str]]) -> "ReportBuilder":
        """Tambahkan baris KPI (nama, nilai, perubahan)."""
        self.kpis.extend(kpis)
        return self

    def add_comparison_table(self, title: str, columns: Sequence[str],
                             rows: Sequence[Sequence[str]]) -> "ReportBuilder":
        """Tambahkan tabel perbandingan berjudul."""
        self.comparisons.append((title, list(columns),
                                 [list(r) for r in rows]))
        return self

    def add_methodology(self, steps: Sequence[str]) -> "ReportBuilder":
        """Tambahkan langkah metodologi bernomor."""
        self.methods.extend(steps)
        return self

    def add_finding(self, heading: str, body: str) -> "ReportBuilder":
        """Tambahkan temuan (sub-bagian bernomor)."""
        self.findings.append((heading, body))
        return self

    def add_citation(self, text: str, url: str,
                     accessed: str = "") -> "ReportBuilder":
        """Tambahkan sitasi sumber untuk lampiran."""
        self.citations.append(Citation(text, url, accessed))
        return self

    # ---------------- render ----------------

    def _section_number(self, kind: str, sub: int = 0) -> str:
        """Nomor bagian: urutan kemunculan pertama tiap jenis."""
        base = 1  # ringkasan eksekutif selalu bagian 1
        order = {"kpi": 2, "comparison": 3, "findings": 4, "methodology": 5,
                 "appendix": 6}
        n = order.get(kind, 0)
        return f"{n}.{sub}" if sub else str(n)

    def to_markdown(self) -> str:
        """Render laporan Markdown lengkap dengan TOC."""
        lines = [f"# {self.title}", "",
                 f"*Disusun oleh {self.author} pada {self.date}*", ""]
        toc: List[str] = []
        body: List[str] = []
        # 1. ringkasan eksekutif
        if self.exec_bullets:
            toc.append(f"1. [Ringkasan Eksekutif](#1-ringkasan-eksekutif)")
            body += ["## 1. Ringkasan Eksekutif", ""] + \
                [f"- {b}" for b in self.exec_bullets] + [""]
        # 2. KPI
        if self.kpis:
            toc.append("2. [Indikator Kinerja Utama](#2-indikator-kinerja-utama)")
            body += ["## 2. Indikator Kinerja Utama (KPI)", ""]
            body += _md_table(["KPI", "Nilai", "Perubahan"],
                              [(k, v, d) for k, v, d in self.kpis]) + [""]
        # 3. tabel perbandingan
        if self.comparisons:
            toc.append("3. [Perbandingan](#3-perbandingan)")
            body += ["## 3. Perbandingan", ""]
            for i, (title, cols, rows) in enumerate(self.comparisons, 1):
                anchor = _slug(f"3{i} {title}")
                toc.append(f"   - 3.{i} [{title}](#{anchor})")
                body += [f"### 3.{i} {title}", ""] + _md_table(cols, rows) + [""]
        # 4. temuan
        if self.findings:
            toc.append("4. [Temuan](#4-temuan)")
            body += ["## 4. Temuan", ""]
            for i, (head, text) in enumerate(self.findings, 1):
                anchor = _slug(f"4{i} {head}")
                toc.append(f"   - 4.{i} [{head}](#{anchor})")
                body += [f"### 4.{i} {head}", "", text, ""]
        # 5. metodologi
        if self.methods:
            toc.append("5. [Metodologi](#5-metodologi)")
            body += ["## 5. Metodologi", ""] + \
                [f"{i}. {s}" for i, s in enumerate(self.methods, 1)] + [""]
        # 6. lampiran sitasi
        if self.citations:
            toc.append("6. [Lampiran: Sitasi](#6-lampiran-sitasi)")
            body += ["## 6. Lampiran: Sitasi", ""]
            body += [c.markdown(i) for i, c in enumerate(self.citations, 1)] + [""]
        if toc:
            toc = ["## Daftar Isi", ""] + toc
        return "\n".join(lines + toc + [""] + body).rstrip() + "\n"

    def to_html(self) -> str:
        """Render laporan HTML siap cetak (TOC, tabel, CSS print)."""
        md = self.to_markdown()
        toc_items = []
        for m in re.finditer(r"^\s*(?:\d+\.|-)\s+(?:\d+\.\d+\s+)?\[([^\]]+)\]"
                             r"\(#([^)]+)\)", md, re.M):
            toc_items.append((m.group(1), m.group(2)))
        # render ulang bagian demi bagian agar rapi (bukan parser md umum)
        h = html.escape
        parts = [f"<!DOCTYPE html><html lang=\"id\"><head><meta charset=\"utf-8\">",
                 f"<title>{h(self.title)}</title><style>",
                 "body{font-family:Georgia,serif;max-width:900px;margin:2em auto;"
                 "line-height:1.55;color:#1a1a1a} h1{border-bottom:3px solid #333}",
                 "table{border-collapse:collapse;width:100%;margin:1em 0} "
                 "th,td{border:1px solid #999;padding:6px 10px;text-align:left}",
                 "th{background:#efefef} .toc{background:#f7f7f7;border:1px "
                 "solid #ddd;padding:12px 20px} .toc li{margin:2px 0}",
                 ".meta{color:#555;font-style:italic}",
                 "@media print{body{margin:0} .toc{page-break-after:always}}",
                 "</style></head><body>",
                 f"<h1>{h(self.title)}</h1>",
                 f"<p class=\"meta\">Disusun oleh {h(self.author)} pada "
                 f"{h(self.date)}</p>",
                 "<div class=\"toc\"><b>Daftar Isi</b><ol>"]
        for label, anchor in toc_items:
            parts.append(f"<li><a href=\"#{anchor}\">{h(label)}</a></li>")
        parts.append("</ol></div>")
        # konversi markdown minimal: heading, tabel, butir, paragraf
        lines = md.split("\n")
        i = 0
        while i < len(lines):
            ln = lines[i]
            if ln.startswith("# ") and i == 0:
                i += 1
                continue
            if ln.startswith("## "):
                text = ln[3:].strip()
                parts.append(f"<h2 id=\"{_slug(text)}\">{h(text)}</h2>")
            elif ln.startswith("### "):
                text = ln[4:].strip()
                parts.append(f"<h3 id=\"{_slug(text)}\">{h(text)}</h3>")
            elif ln.startswith("|"):
                tbl: List[str] = []
                while i < len(lines) and lines[i].startswith("|"):
                    tbl.append(lines[i])
                    i += 1
                i -= 1
                rows = [[c.strip() for c in r.strip("|").split("|")]
                        for r in tbl if not set(r) <= {"|", "-", " ", ":"}]
                if rows:
                    parts.append("<table><thead><tr>" + "".join(
                        f"<th>{h(c)}</th>" for c in rows[0]) + "</tr></thead><tbody>")
                    for r in rows[1:]:
                        parts.append("<tr>" + "".join(
                            f"<td>{h(c)}</td>" for c in r) + "</tr>")
                    parts.append("</tbody></table>")
            elif ln.startswith("- "):
                parts.append(f"<ul><li>{h(ln[2:])}</li></ul>")
            elif re.match(r"^\[\d+\]", ln):
                parts.append(f"<p class=\"cite\">{h(ln)}</p>")
            elif ln.startswith("*") and ln.endswith("*") and len(ln) > 2:
                parts.append(f"<p class=\"meta\">{h(ln.strip('*'))}</p>")
            elif ln.strip() and not ln.startswith("## Daftar Isi"):
                parts.append(f"<p>{h(ln)}</p>")
            i += 1
        parts.append("</body></html>")
        return "\n".join(parts)


# ---------------------- SMOKE ----------------------

def _build_sample() -> ReportBuilder:
    """Laporan contoh untuk pengujian."""
    return (ReportBuilder("Laporan Riset Pasar AI 2024", author="agen-riset",
                          date_str="2024-06-01")
            .add_exec_summary(["Pasar AI tumbuh 38% YoY.",
                               "Segmen edge-AI paling cepat."]
                              ).add_kpi_table([
                                ("Pendapatan", "$1.2 M", "+38%"),
                                ("Pengguna aktif", "3.4 jt", "+12%"),
                                ("Churn", "2.1%", "-0.3pp")])
            .add_comparison_table("Perbandingan Vendor",
                                  ["Vendor", "Lisensi", "Skor"],
                                  [["Acme", "MIT", "88"],
                                   ["Globex", "Komersial", "91"]])
            .add_methodology(["Kumpulkan 42 sumber via dekomposisi kueri.",
                              "Triangulasi minimal 3 sumber per klaim.",
                              "Uji statistik Welch t pada sampel independen."])
            .add_finding("Pertumbuhan Segmen",
                         "Segmen edge-AI tumbuh 2x lebih cepat dari rata-rata.")
            .add_citation("Laporan Pasar AI Global 2024",
                          "https://example.com/report", accessed="2024-06-01")
            .add_citation("Dataset Edge-AI",
                          "https://example.com/data", accessed="2024-06-01"))


def _smoke_markdown() -> Tuple[bool, str]:
    """Uji struktur Markdown: TOC, penomoran, tabel, sitasi."""
    md = _build_sample().to_markdown()
    for needle in ("# Laporan Riset Pasar AI 2024", "## Daftar Isi",
                   "## 1. Ringkasan Eksekutif", "## 2. Indikator Kinerja Utama",
                   "### 3.1 Perbandingan Vendor", "### 4.1 Pertumbuhan Segmen",
                   "## 5. Metodologi", "## 6. Lampiran: Sitasi",
                   "| KPI | Nilai | Perubahan |", "| Pendapatan | $1.2 M | +38% |",
                   "[1] Laporan Pasar AI Global 2024 — https://example.com/report",
                   "- Pasar AI tumbuh 38% YoY."):
        if needle not in md:
            return False, f"bagian Markdown hilang: {needle!r}"
    if md.count("](#") < 6:
        return False, "TOC tidak memiliki anchor link cukup"
    if "1. Kumpulkan 42 sumber" not in md:
        return False, "langkah metodologi tidak bernomor"
    if md.index("## 1.") < md.index("## Daftar Isi"):
        return False, "TOC seharusnya sebelum isi"
    # laporan kosong tetap valid
    empty = ReportBuilder("Kosong").to_markdown()
    if "# Kosong" not in empty or "Daftar Isi" in empty:
        return False, "laporan kosong tidak valid"
    return True, "TOC + 6 bagian bernomor + tabel pipe + sitasi [n] lengkap"


def _smoke_html() -> Tuple[bool, str]:
    """Uji HTML siap cetak: style, TOC link, tabel, id anchor."""
    doc = _build_sample().to_html()
    for needle in ("<!DOCTYPE html>", "<style>", "@media print",
                   "class=\"toc\"", "<table>", "<th>Vendor</th>",
                   "<td>91</td>", "id=\"1-ringkasan-eksekutif\"",
                   "<a href=\"#6-lampiran-sitasi\">",
                   "https://example.com/report",
                   "<li>Pasar AI tumbuh 38% YoY.</li>",
                   "agen-riset", "2024-06-01"):
        if needle not in doc:
            return False, f"elemen HTML hilang: {needle!r}"
    if doc.count("<h2") < 6:
        return False, f"jumlah h2 salah: {doc.count('<h2')}"
    if "</html>" not in doc:
        return False, "HTML tidak ditutup"
    if "&amp;" not in doc and "&" in doc.replace("&amp;", ""):
        return False, "escape HTML tidak konsisten"
    return True, "HTML print-ready: style + TOC link + tabel + anchor id"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Smoke test modul; kembalikan list (nama, ok, detail)."""
    tests = [
        ("report.markdown", _smoke_markdown()),
        ("report.html", _smoke_html()),
    ]
    return [(name, ok, detail) for name, (ok, detail) in tests]

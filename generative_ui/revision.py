"""
Revisi Seksi Terarah + Diff Inline + Percabangan Versi Artefak.

Rencana Upgrade — Aspek 14 (Interactive Generative UI & Live Artifact Canvas),
Teknik 14.3: Inline Diff & Targeted Section Revision
Teknik 14.7: Multi-Version Artifact Branching & Comparison

Isi modul:
- ``SectionedDocument``: dokumen HTML dipecah menjadi blok seksi berjangkar
  stabil (``<!-- @section:id -->``), dengan diff unified (difflib), penerapan
  patch hanya pada satu seksi, dan render HTML sebelum/sesudah berdampingan.
- ``VersionDAG``: graf versi tersimpan di disk (``versions/dag.json``) dengan
  commit/branch/revert, plus generator halaman perbandingan dua versi
  berdampingan beserta diff per seksi.

Murni Python stdlib; tanpa jaringan saat import.
"""
from __future__ import annotations

import difflib
import html as _html
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

__all__ = [
    "SectionedDocument", "Section", "section_unified_diff",
    "apply_section_patch", "before_after_html",
    "VersionDAG", "compare_page",
]

# ---------------------------------------------------------------- Teknik 14.3

_SECTION_MARK = re.compile(
    r"<!--\s*@section:(?P<id>[A-Za-z0-9_\-\.]+)\s*-->", re.IGNORECASE)
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _auto_id(candidate: str, used: set) -> str:
    """Buat ID seksi stabil dari kandidat teks (slug + penomoran unik)."""
    base = _SLUG_RE.sub("-", candidate.lower()).strip("-")[:24] or "sec"
    sid, n = base, 1
    while sid in used:
        n += 1
        sid = "%s-%d" % (base, n)
    used.add(sid)
    return sid


@dataclass
class Section:
    """Satu blok seksi dokumen dengan jangkar stabil."""

    id: str
    content: str

    def marker(self) -> str:
        """Kembalikan komentar jangkar seksi."""
        return "<!-- @section:%s -->" % self.id


class SectionedDocument:
    """Dokumen HTML terpecah menjadi seksi berjangkar stabil.

    Seksi ditandai ``<!-- @section:id -->``. Konten di luar marker
    (preambul/epilog) dipertahankan sebagai seksi ``__head__``/``__tail__``.
    Jika tidak ada marker sama sekali, dokumen dipecah otomatis per elemen
    level-atas (``<section>``, ``<h2>``-blok) agar revisi tetap tertarget.
    """

    def __init__(self, html_text: str) -> None:
        self.preamble = ""
        self.sections: List[Section] = []
        self._parse(html_text)

    def _parse(self, html_text: str) -> None:
        matches = list(_SECTION_MARK.finditer(html_text))
        if not matches:
            self._parse_auto(html_text)
            return
        self.preamble = html_text[:matches[0].start()]
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(html_text)
            self.sections.append(Section(m.group("id"), html_text[m.end():end]))

    def _parse_auto(self, html_text: str) -> None:
        """Pemecahan otomatis: per tag level-atas atau heading sebagai batas."""
        parts = re.split(r"(?=<(?:section|article|h[1-6]|table|pre|ul|ol)\b)",
                         html_text)
        used: set = set()
        for part in parts:
            if not part.strip():
                continue  # buang potongan kosong di awal/akhir
            head = re.match(r"<([a-z0-9]+)[^>]*>([^<]*)", part)
            if head and head.group(2).strip():
                label = head.group(2).strip()[:40]
            elif head:
                label = head.group(1)
            else:
                label = part.strip()[:40]
            self.sections.append(Section(_auto_id(label, used), part))

    # ---------------------------------------------------------------- akses
    def get(self, section_id: str) -> Optional[Section]:
        """Ambil seksi ber-ID, ``None`` jika tidak ada."""
        for s in self.sections:
            if s.id == section_id:
                return s
        return None

    def to_html(self) -> str:
        """Rakit ulang dokumen utuh (preambul + semua seksi berjangkar)."""
        body = "".join("%s\n%s\n" % (s.marker(), s.content.rstrip("\n"))
                       for s in self.sections)
        return self.preamble + body

    def ids(self) -> List[str]:
        """Daftar ID seksi terurut posisi."""
        return [s.id for s in self.sections]


def section_unified_diff(doc: SectionedDocument, section_id: str,
                         new_content: str, context: int = 2) -> str:
    """Diff unified (difflib) isi seksi saat ini vs konten baru."""
    sec = doc.get(section_id)
    if sec is None:
        raise KeyError("seksi %r tidak ditemukan" % section_id)
    return "\n".join(difflib.unified_diff(
        sec.content.splitlines(), new_content.splitlines(),
        fromfile="a/%s" % section_id, tofile="b/%s" % section_id,
        lineterm="", n=context))


def apply_section_patch(doc: SectionedDocument, section_id: str,
                        new_content: str) -> SectionedDocument:
    """Terapkan patch pada SATU seksi; seksi lain tak tersentuh.

    :return: dokumen baru (objek asli tidak diubah — imutable ala patch).
    """
    sec = doc.get(section_id)
    if sec is None:
        raise KeyError("seksi %r tidak ditemukan" % section_id)
    clone = SectionedDocument.__new__(SectionedDocument)
    clone.preamble = doc.preamble
    clone.sections = [
        Section(s.id, new_content if s.id == section_id else s.content)
        for s in doc.sections]
    return clone


def before_after_html(before_html: str, after_html: str,
                      title: str = "Perbandingan Sebelum/Sesudah") -> str:
    """Render dua panel berdampingan (sebelum | sesudah) dalam satu halaman."""
    diff = "\n".join(difflib.unified_diff(
        before_html.splitlines(), after_html.splitlines(),
        fromfile="sebelum", tofile="sesudah", lineterm=""))
    return """<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<title>__TITLE__</title><style>
body{font:14px/1.5 sans-serif;margin:0;padding:16px;background:#f8fafc}
h1{font-size:18px}.cols{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.panel{background:#fff;border:1px solid #cbd5e1;border-radius:8px;padding:10px;
min-height:120px;white-space:pre-wrap;font:12px/1.5 monospace;overflow:auto}
.panel h2{font:600 13px sans-serif;margin:0 0 8px}
.diff{margin-top:14px;background:#0f172a;color:#e2e8f0;border-radius:8px;
padding:12px;font:12px/1.5 monospace;white-space:pre-wrap}
</style></head><body><h1>__TITLE__</h1>
<div class="cols"><div class="panel"><h2>Sebelum</h2>__BEFORE__</div>
<div class="panel"><h2>Sesudah</h2>__AFTER__</div></div>
<div class="diff">__DIFF__</div></body></html>""".replace(
        "__TITLE__", _html.escape(title)).replace(
        "__BEFORE__", _html.escape(before_html)).replace(
        "__AFTER__", _html.escape(after_html)).replace(
        "__DIFF__", _html.escape(diff) or "(tidak ada perbedaan)")


# ---------------------------------------------------------------- Teknik 14.7

class VersionDAG:
    """Graf versi artefak tersimpan di disk dengan commit/branch/revert.

    Berkas: ``<dir>/vNNN.html`` (isi) dan ``<dir>/dag.json``
    (``{"head": ..., "nodes": {vid: {parent, label, ts, branch}}}``).
    """

    def __init__(self, versions_dir: Path | str) -> None:
        self.dir = Path(versions_dir).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- inti
    def _dag_path(self) -> Path:
        return self.dir / "dag.json"

    def _load(self) -> Dict:
        p = self._dag_path()
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {"head": None, "nodes": {}}

    def _save(self, dag: Dict) -> None:
        self._dag_path().write_text(
            json.dumps(dag, indent=2, ensure_ascii=False), encoding="utf-8")

    def commit(self, content: str, label: str, parent: Optional[str] = None,
               branch: str = "main") -> str:
        """Simpan konten baru sebagai node anak dari ``parent`` (default head)."""
        dag = self._load()
        vid = "v%03d" % (len(dag["nodes"]) + 1)
        if parent is None:
            parent = dag["head"]
        if parent is not None and parent not in dag["nodes"]:
            raise KeyError("parent %r tidak ada di DAG" % parent)
        (self.dir / (vid + ".html")).write_text(content, encoding="utf-8")
        dag["nodes"][vid] = {"parent": parent, "label": label,
                             "ts": round(time.time(), 3), "branch": branch}
        dag["head"] = vid
        self._save(dag)
        return vid

    def read(self, vid: str) -> str:
        """Baca isi sebuah versi."""
        if vid not in self._load()["nodes"]:
            raise KeyError("versi %r tidak ada" % vid)
        return (self.dir / (vid + ".html")).read_text(encoding="utf-8")

    def list_versions(self) -> List[Dict]:
        """Metadata seluruh versi terurut waktu."""
        dag = self._load()
        rows = [{"id": v, **m} for v, m in dag["nodes"].items()]
        return sorted(rows, key=lambda d: d.get("ts") or 0)

    @property
    def head(self) -> Optional[str]:
        """ID versi terkini (head)."""
        return self._load()["head"]

    def children(self, vid: str) -> List[str]:
        """Daftar anak langsung sebuah node."""
        dag = self._load()
        return sorted(v for v, m in dag["nodes"].items() if m["parent"] == vid)

    def branch(self, from_vid: str, label: str, branch: str = "fitur") -> str:
        """Buka cabang baru dari versi tertentu (isi disalin dari sumber)."""
        return self.commit(self.read(from_vid), label,
                           parent=from_vid, branch=branch)

    def revert_to(self, vid: str) -> str:
        """Revert: commit baru berisi isi versi lama (riwayat tak dihapus)."""
        label = "revert->%s" % vid
        return self.commit(self.read(vid), label, parent=None,
                           branch="revert")

    def ancestry(self, vid: Optional[str] = None) -> List[str]:
        """Jalur dari head (atau vid) ke akar."""
        dag = self._load()
        cur = vid or dag["head"]
        chain = []
        while cur is not None:
            chain.append(cur)
            cur = dag["nodes"][cur]["parent"]
        return chain


def compare_page(dag: VersionDAG, vid_a: str, vid_b: str,
                 title: str = "Perbandingan Versi") -> str:
    """Halaman perbandingan dua versi: panel berdampingan + diff per seksi."""
    html_a, html_b = dag.read(vid_a), dag.read(vid_b)
    doc_a, doc_b = SectionedDocument(html_a), SectionedDocument(html_b)
    parts: List[str] = []
    for sid in dict.fromkeys(doc_a.ids() + doc_b.ids()):
        sa = doc_a.get(sid)
        sb = doc_b.get(sid)
        ca = sa.content if sa else "(seksi tidak ada)"
        cb = sb.content if sb else "(seksi tidak ada)"
        d = "\n".join(difflib.unified_diff(
            ca.splitlines(), cb.splitlines(), lineterm="", n=1))
        parts.append('<section class="cmp"><h2>%s</h2><div class="cols">'
                     '<div class="panel">%s</div><div class="panel">%s</div>'
                     '</div><pre class="diff">%s</pre></section>'
                     % (_html.escape(sid), _html.escape(ca), _html.escape(cb),
                        _html.escape(d) or "(identik)"))
    return """<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<title>__TITLE__</title><style>
body{font:14px/1.5 sans-serif;margin:0;padding:16px;background:#f8fafc}
h1{font-size:18px}.cmp{margin-bottom:18px}.cmp h2{font-size:15px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.panel{background:#fff;border:1px solid #cbd5e1;border-radius:6px;padding:8px;
white-space:pre-wrap;font:12px/1.45 monospace;max-height:280px;overflow:auto}
.diff{background:#0f172a;color:#e2e8f0;border-radius:6px;padding:10px;
font:12px/1.45 monospace;white-space:pre-wrap;overflow:auto}
</style></head><body><h1>__TITLE__ — __A__ vs __B__</h1>__PARTS__
</body></html>""".replace("__TITLE__", _html.escape(title)).replace(
        "__A__", _html.escape(vid_a)).replace(
        "__B__", _html.escape(vid_b)).replace("__PARTS__", "\n".join(parts))

"""
Rencana Upgrade — Aspek 9 (Deep Research, Fact-Verification & Data Science),
Teknik 9.11: Academic ArXiv / Semantic Scholar Citation Snowballing.

Penelusuran sitasi maju-mundur (backward/forward snowballing) bertingkat:
- Klien arXiv (Atom XML via urllib) + Semantic Scholar (JSON) murni stdlib.
- MODE FIXTURE OFFLINE WAJIB untuk SMOKE: respons contoh tertanam dipakai
  bila env RESEARCH_DS_OFFLINE=1 atau jaringan tidak tersedia — tidak ada
  akses jaringan saat import maupun saat SMOKE.
- Deduplikasi hasil via DOI / judul ternormalisasi; laporan pertumbuhan
  per kedalaman (growth report).
"""

from __future__ import annotations

import json
import os
import re
import socket
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["Paper", "ArxivClient", "SemanticScholarClient", "snowball",
           "normalize_title", "SMOKE"]

_ARXIV_API = "http://export.arxiv.org/api/query"
_S2_API = "https://api.semanticscholar.org/graph/v1/paper"
_ATOM = "{http://www.w3.org/2005/Atom}"

# ---------------------- fixture offline (respons contoh) ----------------------

ARXIV_XML_FIXTURE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>ArXiv Query</title>
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <title>Attention Is All You Need Revisited</title>
    <published>2017-06-12T00:00:00Z</published>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <summary>Transformer architectures without recurrence.</summary>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2001.08361v1</id>
    <title>Scaling Laws for Neural Language Models</title>
    <published>2020-01-10T00:00:00Z</published>
    <author><name>Jared Kaplan</name></author>
    <summary>Empirical scaling laws for language model loss.</summary>
  </entry>
</feed>"""

S2_JSON_FIXTURE = {
    "paperId": "seed-001",
    "title": "Transformer Architectures Survey",
    "year": 2022,
    "externalIds": {"DOI": "10.1000/survey"},
    "authors": [{"name": "B. Peneliti"}],
    "references": [
        {"paperId": "r1", "title": "Attention Is All You Need",
         "year": 2017, "externalIds": {"DOI": "10.1000/att"}},
        {"paperId": "r2", "title": "Deep Residual Learning for Recognition",
         "year": 2015, "externalIds": {"DOI": "10.1000/res"}}],
    "citations": [
        {"paperId": "c1", "title": "Efficient Transformer Survey",
         "year": 2023, "externalIds": {"DOI": "10.1000/c1"}},
        {"paperId": "c2", "title": "attention is all you need",
         "year": 2023, "externalIds": {"DOI": "10.1000/att"}}],
}


@dataclass
class Paper:
    """Satu makalah ilmiah dalam graf sitasi."""
    paper_id: str
    title: str
    year: Optional[int] = None
    authors: List[str] = field(default_factory=list)
    doi: Optional[str] = None
    source: str = "manual"
    refs: List["Paper"] = field(default_factory=list)
    cited_by: List["Paper"] = field(default_factory=list)

    @property
    def key(self) -> str:
        """Kunci dedup: DOI bila ada, jika tidak judul ternormalisasi."""
        return (self.doi or "").lower().strip() or normalize_title(self.title)


def normalize_title(title: str) -> str:
    """Normalisasi judul untuk dedup: lower + buang non-alfanumerik."""
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())


def _offline_flag(explicit: Optional[bool]) -> bool:
    """Tentukan mode offline: eksplisit > env > probe jaringan cepat."""
    if explicit is not None:
        return explicit
    if os.environ.get("RESEARCH_DS_OFFLINE", "") == "1":
        return True
    try:  # probe ringan (hanya saat pemanggilan, bukan import)
        sock = socket.create_connection(("export.arxiv.org", 80), timeout=1.5)
        sock.close()
        return False
    except OSError:
        return True


def _fetch(url: str, timeout: float = 10.0) -> bytes:
    """Ambil URL via urllib (dipakai hanya saat mode online)."""
    req = urllib.request.Request(url, headers={"User-Agent": "research-ds/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


# ---------------------- klien arXiv ----------------------

class ArxivClient:
    """Klien API arXiv (Atom XML) dengan mode fixture offline."""

    def __init__(self, offline: Optional[bool] = None):
        """offline=None -> deteksi otomatis (env/probe jaringan)."""
        self.offline = _offline_flag(offline)

    def search(self, query: str, max_results: int = 10) -> List[Paper]:
        """Cari makalah arXiv; offline -> filter fixture berdasarkan kueri."""
        if self.offline:
            xml_text = ARXIV_XML_FIXTURE
        else:
            params = urllib.parse.urlencode(
                {"search_query": f"all:{query}", "max_results": max_results})
            xml_text = _fetch(f"{_ARXIV_API}?{params}").decode("utf-8", "replace")
        return self._parse_atom(xml_text, query)

    def _parse_atom(self, xml_text: str, query: str = "") -> List[Paper]:
        """Parse Atom XML -> list Paper (namespace Atom ditangani)."""
        root = ET.fromstring(xml_text)
        papers: List[Paper] = []
        for entry in root.findall(f"{_ATOM}entry"):
            title = (entry.findtext(f"{_ATOM}title") or "").strip()
            if self.offline and query and query.lower() not in title.lower():
                continue  # fixture: tirukan perilaku filter hasil
            year = None
            published = entry.findtext(f"{_ATOM}published") or ""
            if published[:4].isdigit():
                year = int(published[:4])
            authors = [a.findtext(f"{_ATOM}name") or ""
                       for a in entry.findall(f"{_ATOM}author")]
            paper_id = (entry.findtext(f"{_ATOM}id") or "").strip()
            m = re.search(r"abs/([0-9.]+v\d+|\d+\.\d+)", paper_id)
            papers.append(Paper(
                paper_id=m.group(1) if m else paper_id, title=title, year=year,
                authors=[a for a in authors if a], source="arxiv"))
        return papers


# ---------------------- klien Semantic Scholar ----------------------

class SemanticScholarClient:
    """Klien Semantic Scholar Graph API (JSON) dengan fixture offline."""

    def __init__(self, offline: Optional[bool] = None):
        """offline=None -> deteksi otomatis (env/probe jaringan)."""
        self.offline = _offline_flag(offline)

    def paper(self, paper_id: str) -> Paper:
        """Ambil satu makalah + referensi + sitasi (backward/forward)."""
        if self.offline:
            data = dict(S2_JSON_FIXTURE)
            data["paperId"] = paper_id or data["paperId"]
        else:
            fields = ("title,year,authors,externalIds,"
                      "references.title,references.year,references.externalIds,"
                      "citations.title,citations.year,citations.externalIds")
            url = f"{_S2_API}/{urllib.parse.quote(paper_id)}?fields={fields}"
            data = json.loads(_fetch(url).decode("utf-8", "replace"))
        return self._parse_paper(data)

    def _parse_paper(self, data: Dict) -> Paper:
        """Parse dict JSON Semantic Scholar -> Paper (rekursif 1 tingkat)."""
        def _mini(d: Dict) -> Paper:
            return Paper(
                paper_id=d.get("paperId", ""),
                title=(d.get("title") or "").strip(),
                year=d.get("year"),
                doi=(d.get("externalIds") or {}).get("DOI"),
                source="s2")

        main = _mini(data)
        main.authors = [a.get("name", "") for a in data.get("authors", [])]
        main.refs = [_mini(r.get("paper", r))
                     for r in data.get("references", [])]
        main.cited_by = [_mini(c.get("paper", c))
                         for c in data.get("citations", [])]
        return main


# ---------------------- snowballing ----------------------

def snowball(seeds: Sequence[Paper], s2: Optional[SemanticScholarClient] = None,
             max_depth: int = 1, backward: bool = True,
             forward: bool = True) -> Dict:
    """Snowballing BFS: backward (referensi) + forward (sitasi).

    Kembalikan {papers: semua makalah unik, growth: jumlah baru per
    kedalaman, frontier per depth}.
    """
    if max_depth < 0:
        raise ValueError("max_depth harus >= 0")
    client = s2 or SemanticScholarClient(offline=True)
    seen: Dict[str, Paper] = {}
    frontier: List[Paper] = []
    for s in seeds:
        if s.key not in seen:
            seen[s.key] = s
            frontier.append(s)
    growth = {0: len(seen)}
    depth = 0
    while frontier and depth < max_depth:
        depth += 1
        nxt: List[Paper] = []
        for paper in frontier:
            try:  # ambil detail (referensi & sitasi) via klien
                full = client.paper(paper.paper_id) if paper.paper_id else paper
            except Exception:
                full = paper
            related: List[Paper] = []
            if backward:
                related += full.refs or paper.refs
            if forward:
                related += full.cited_by or paper.cited_by
            for rel in related:
                if rel.key and rel.key not in seen:
                    seen[rel.key] = rel
                    nxt.append(rel)
        frontier = nxt
        growth[depth] = len(nxt)
    return {"papers": list(seen.values()), "growth": growth,
            "total_unique": len(seen)}


def growth_report(result: Dict) -> str:
    """Laporan pertumbuhan snowballing per kedalaman (teks)."""
    growth = result["growth"]
    total = result["total_unique"]
    lines = [f"Snowballing: {total} makalah unik"]
    cum = 0
    for d in sorted(growth):
        cum += growth[d]
        label = "benih" if d == 0 else f"kedalaman {d}"
        lines.append(f"- {label}: +{growth[d]} baru (kumulatif {cum})")
    return "\n".join(lines)


# ---------------------- SMOKE (WAJIB offline) ----------------------

def _smoke_arxiv() -> Tuple[bool, str]:
    """Uji parse Atom XML fixture (SMOKE selalu offline)."""
    client = ArxivClient(offline=True)
    papers = client.search("attention")
    if len(papers) != 1 or papers[0].title != "Attention Is All You Need Revisited":
        return False, f"filter kueri fixture salah: {[p.title for p in papers]}"
    p = papers[0]
    if p.year != 2017 or p.source != "arxiv":
        return False, f"tahun/sumber salah: {p.year}/{p.source}"
    if "Ashish Vaswani" not in p.authors or len(p.authors) != 2:
        return False, f"penulis salah: {p.authors}"
    if p.paper_id != "1706.03762v7":
        return False, f"ekstraksi id arXiv salah: {p.paper_id}"
    all_p = ArxivClient(offline=True).search("")
    if len(all_p) != 2 or all_p[1].year != 2020:
        return False, f"parse fixture penuh salah: {[p.title for p in all_p]}"
    return True, "parse Atom fixture: judul/tahun/penulis/id ter ekstrak"


def _smoke_s2() -> Tuple[bool, str]:
    """Uji parse JSON fixture Semantic Scholar (ref + sitasi)."""
    client = SemanticScholarClient(offline=True)
    p = client.paper("seed-001")
    if p.title != "Transformer Architectures Survey" or p.year != 2022:
        return False, f"makalah utama salah: {p.title}/{p.year}"
    if p.doi != "10.1000/survey":
        return False, f"DOI utama salah: {p.doi}"
    if len(p.refs) != 2 or len(p.cited_by) != 2:
        return False, f"jumlah ref/sitasi salah: {len(p.refs)}/{len(p.cited_by)}"
    if p.refs[0].doi != "10.1000/att" or p.refs[0].year != 2017:
        return False, f"parse referensi salah: {p.refs[0]}"
    if p.cited_by[1].doi != "10.1000/att":
        return False, f"parse sitasi salah: {p.cited_by[1]}"
    # kunci dedup: DOI sama untuk judul beda kapitalisasi
    if p.refs[0].key != p.cited_by[1].key:
        return False, "kunci dedup DOI tidak konsisten"
    if normalize_title("Attention Is All You Need!") != \
            normalize_title("attention is all you need"):
        return False, "normalisasi judul gagal"
    return True, "parse S2 fixture: paper + 2 refs + 2 sitasi + dedup key"


def _smoke_snowball() -> Tuple[bool, str]:
    """Uji snowball BFS: backward+forward, dedup DOI, growth report."""
    seed = Paper(paper_id="seed-001", title="Transformer Architectures Survey",
                 year=2022, doi="10.1000/survey")
    res = snowball([seed], s2=SemanticScholarClient(offline=True), max_depth=1)
    # fixture: refs {att, res} + citations {c1, att(dup DOI dgn ref)} -> 3 baru
    if res["total_unique"] != 4:
        return False, f"total unik salah: {res['total_unique']} (harus 4)"
    if res["growth"] != {0: 1, 1: 3}:
        return False, f"growth salah: {res['growth']} (harus 3 baru, att dedup)"
    titles = {p.title for p in res["papers"]}
    if "Deep Residual Learning for Recognition" not in titles:
        return False, f"referensi backward hilang: {sorted(titles)}"
    if "Efficient Transformer Survey" not in titles:
        return False, f"sitasi forward hilang: {sorted(titles)}"
    # hanya backward
    res_b = snowball([seed], s2=SemanticScholarClient(offline=True),
                     max_depth=1, forward=False)
    if res_b["total_unique"] != 3 or res_b["growth"][1] != 2:
        return False, f"mode backward-only salah: {res_b['growth']}"
    # kedalaman 0 -> hanya benih
    res0 = snowball([seed], max_depth=0)
    if res0["total_unique"] != 1 or res0["growth"] != {0: 1}:
        return False, f"max_depth=0 salah: {res0['growth']}"
    rep = growth_report(res)
    if "4 makalah unik" not in rep or "kedalaman 1: +3 baru" not in rep:
        return False, f"laporan pertumbuhan salah: {rep!r}"
    # seed ganda didedup pada kedalaman 0
    res_dup = snowball([seed, seed], max_depth=0)
    if res_dup["growth"][0] != 1:
        return False, "seed duplikat tidak didedup"
    return True, "BFS depth-1: 3 baru (DOI dup 1x), growth + laporan ok"


def _smoke_env_flag() -> Tuple[bool, str]:
    """Uji env RESEARCH_DS_OFFLINE=1 memaksa fixture tanpa probe jaringan."""
    old = os.environ.get("RESEARCH_DS_OFFLINE")
    try:
        os.environ["RESEARCH_DS_OFFLINE"] = "1"
        client = ArxivClient()  # tanpa argumen -> harus offline via env
        if not client.offline:
            return False, "env RESEARCH_DS_OFFLINE tidak dihormati"
        papers = client.search("scaling")
        if len(papers) != 1 or "Scaling Laws" not in papers[0].title:
            return False, f"fixture via env gagal: {[p.title for p in papers]}"
        s2 = SemanticScholarClient()
        if not s2.offline or s2.paper("x").year != 2022:
            return False, "klien S2 tidak mengikuti env offline"
    finally:
        if old is None:
            os.environ.pop("RESEARCH_DS_OFFLINE", None)
        else:
            os.environ["RESEARCH_DS_OFFLINE"] = old
    return True, "env RESEARCH_DS_OFFLINE=1 -> fixture tanpa jaringan"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Smoke test modul (selalu offline); kembalikan list (nama, ok, detail)."""
    tests = [
        ("snowballing.arxiv_fixture", _smoke_arxiv()),
        ("snowballing.s2_fixture", _smoke_s2()),
        ("snowballing.bfs_dedup", _smoke_snowball()),
        ("snowballing.offline_env", _smoke_env_flag()),
    ]
    return [(name, ok, detail) for name, (ok, detail) in tests]

"""
Rencana Upgrade — Aspek 9 (Deep Research, Fact-Verification & Data Science),
Teknik 9.13: Source Credibility & Recency Weighting.

Penilaian otomatis kredibilitas & kemutakhiran sumber (murni stdlib):
- Tabel tier domain (pemerintah/akademik/organisasi internasional > media
  besar > wiki > blog > sosial media) dengan pencocokan akhiran domain.
- Pemeriksaan HTTPS, ekstraksi tanggal publikasi (ISO, "March 3, 2021",
  "(2021)", dst.), peluruhan half-life, skor komposit terbobot.
- Peringkat massal (bulk ranker) untuk banyak sumber sekaligus.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

__all__ = ["DOMAIN_TIERS", "tier_for", "parse_date", "recency_score",
           "score_source", "rank_sources", "SMOKE"]

# Tier domain: (akhiran domain, skor 0-1, label). Pencocokan terpanjang menang.
DOMAIN_TIERS: List[Tuple[str, float, str]] = [
    # tier 1: pemerintah, pendidikan, organisasi internasional (otoritatif)
    ("who.int", 1.00, "organisasi kesehatan internasional"),
    ("un.org", 1.00, "organisasi internasional PBB"),
    ("oecd.org", 1.00, "organisasi ekonomi internasional"),
    ("worldbank.org", 1.00, "lembaga multilateral"),
    ("imf.org", 1.00, "lembaga keuangan internasional"),
    ("nasa.gov", 1.00, "lembaga pemerintah"),
    (".gov", 1.00, "pemerintah (gov)"),
    (".gov.uk", 1.00, "pemerintah Inggris"),
    (".go.jp", 1.00, "pemerintah Jepang"),
    (".go.id", 1.00, "pemerintah Indonesia"),
    (".edu", 1.00, "institusi pendidikan"),
    (".ac.uk", 1.00, "pendidikan Inggris"),
    # tier 2: jurnal peer-review & preprint terkurasi
    ("arxiv.org", 0.95, "preprint akademik"),
    ("pubmed.ncbi.nlm.nih.gov", 0.95, "basis data biomedis"),
    ("nature.com", 0.95, "jurnal peer-review"),
    ("science.org", 0.95, "jurnal peer-review"),
    ("nejm.org", 0.95, "jurnal medis peer-review"),
    ("sciencedirect.com", 0.95, "penerbit peer-review"),
    ("springer.com", 0.95, "penerbit peer-review"),
    ("ieee.org", 0.95, "penerbit teknik peer-review"),
    ("acm.org", 0.95, "penerbit ilmu komputer"),
    ("ssrn.com", 0.90, "preprint riset"),
    # tier 3: media besar dgn editor (verifikasi editorial)
    ("reuters.com", 0.80, "media global (editorial)"),
    ("apnews.com", 0.80, "kantor berita (editorial)"),
    ("bbc.com", 0.80, "media global (editorial)"),
    ("nytimes.com", 0.80, "media besar (editorial)"),
    ("ft.com", 0.80, "media keuangan (editorial)"),
    ("bloomberg.com", 0.80, "media keuangan (editorial)"),
    # tier 4: ensiklopedia komunitas & dokumentasi resmi vendor
    ("wikipedia.org", 0.60, "ensiklopedia komunitas"),
    ("docs.python.org", 0.70, "dokumentasi resmi"),
    ("microsoft.com", 0.65, "dokumentasi vendor"),
    # tier 5: blog / platform konten terbuka
    ("medium.com", 0.50, "blog platform"),
    ("substack.com", 0.50, "buletin independen"),
    ("dev.to", 0.50, "blog komunitas"),
    ("github.com", 0.55, "repositori kode"),
    # tier 6: sosial media & forum (kredibilitas rendah)
    ("reddit.com", 0.30, "forum sosial"),
    ("twitter.com", 0.30, "sosial media"),
    ("x.com", 0.30, "sosial media"),
    ("facebook.com", 0.30, "sosial media"),
    ("quora.com", 0.30, "tanya-jawab komunitas"),
    ("tiktok.com", 0.25, "sosial media video"),
    ("blogspot.com", 0.35, "blog pribadi"),
    ("wordpress.com", 0.35, "blog pribadi"),
]

_DEFAULT_TIER = (0.40, "domain tidak dikenal")

# Bobot skor komposit.
W_DOMAIN, W_RECENCY, W_SECURITY = 0.55, 0.30, 0.15

_MONTHS = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], 1)}
# pola tanggal: ISO, "March 3, 2021", "3 March 2021", "(2021)", "2021"
_DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), "ymd"),
    (re.compile(r"\b([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})\b"), "mdy"),
    (re.compile(r"\b(\d{1,2})\s+([A-Za-z]+)\.?\s+(\d{4})\b"), "dmy"),
    (re.compile(r"[((](\d{4})[))]\b"), "year"),
    (re.compile(r"\b(19|20)(\d{2})\b"), "year2"),
]


def tier_for(url: str) -> Tuple[float, str]:
    """Skor tier domain sebuah URL (pencocokan akhiran terpanjang)."""
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return _DEFAULT_TIER
    if not host:
        return _DEFAULT_TIER
    best = _DEFAULT_TIER
    best_len = -1
    for suffix, score, label in DOMAIN_TIERS:
        if (host == suffix or host.endswith("." + suffix)
                or host.endswith(suffix)) and len(suffix) > best_len:
            best, best_len = (score, label), len(suffix)
    return best


def parse_date(text: str) -> Optional[date]:
    """Ekstraksi tanggal publikasi dari teks/HTML sumber."""
    if not text:
        return None
    for pattern, kind in _DATE_PATTERNS:
        m = pattern.search(text)
        if not m:
            continue
        try:
            if kind == "ymd":
                return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if kind == "mdy":
                mon = _MONTHS.get(m.group(1).lower())
                if mon:
                    return date(int(m.group(3)), mon, int(m.group(2)))
            if kind == "dmy":
                mon = _MONTHS.get(m.group(2).lower())
                if mon:
                    return date(int(m.group(3)), mon, int(m.group(1)))
            if kind in ("year", "year2"):
                year = int("".join(m.groups())) if kind == "year2" \
                    else int(m.group(1))
                if 1900 <= year <= 2100:
                    return date(year, 1, 1)  # presisi tahun saja
        except ValueError:
            continue
    return None


def recency_score(publish: Optional[date], now: Optional[date] = None,
                  half_life_days: float = 365.0) -> float:
    """Skor kemutakhiran: 0.5^(umur_hari / half_life).

    Tanpa tanggal -> 0.5 netral; tanggal masa depan dikunci 1.0.
    """
    if publish is None:
        return 0.5
    ref = now or datetime.now(timezone.utc).date()
    if isinstance(ref, datetime):
        ref = ref.date()
    age_days = (ref - publish).days
    if age_days <= 0:
        return 1.0
    return 0.5 ** (age_days / max(1.0, half_life_days))


@dataclass
class CredibilityScore:
    """Skor kredibilitas satu sumber + komponennya."""
    url: str
    domain_score: float
    domain_label: str
    security: float
    recency: float
    publish_date: Optional[date]
    composite: float

    def summary(self) -> str:
        """Ringkasan satu baris."""
        d = self.publish_date.isoformat() if self.publish_date else "?"
        return (f"{self.url}: domain={self.domain_score:.2f} "
                f"({self.domain_label}), https={self.security:.1f}, "
                f"tanggal={d}, recency={self.recency:.3f}, "
                f"komposit={self.composite:.3f}")


def score_source(url: str, publish_text: str = "",
                 publish: Optional[date] = None,
                 now: Optional[date] = None,
                 half_life_days: float = 365.0) -> CredibilityScore:
    """Skor komposit satu sumber: 0.55*domain + 0.30*recency + 0.15*https."""
    domain_score, label = tier_for(url)
    https = 1.0 if url.lower().startswith("https://") else 0.3
    if publish is None:
        publish = parse_date(publish_text)
    rec = recency_score(publish, now=now, half_life_days=half_life_days)
    composite = (W_DOMAIN * domain_score + W_RECENCY * rec
                 + W_SECURITY * https)
    return CredibilityScore(url=url, domain_score=domain_score,
                            domain_label=label, security=https, recency=rec,
                            publish_date=publish, composite=round(composite, 4))


def rank_sources(sources: Sequence[Dict], now: Optional[date] = None,
                 half_life_days: float = 365.0
                 ) -> List[CredibilityScore]:
    """Peringkat massal sumber [{url, date?}] terurut komposit menurun."""
    scores = []
    for s in sources:
        pub = s.get("date") or s.get("publish_date")
        if isinstance(pub, str):
            pub = parse_date(pub) if not re.match(r"^\d{4}-\d{2}-\d{2}$", pub) \
                else date.fromisoformat(pub)
        scores.append(score_source(s["url"], s.get("text", ""), publish=pub,
                                   now=now, half_life_days=half_life_days))
    return sorted(scores, key=lambda c: -c.composite)


# ---------------------- SMOKE ----------------------

def _smoke_tier() -> Tuple[bool, str]:
    """Uji tier domain: pencocokan akhiran, subdomain, keamanan HTTPS."""
    cases = [
        ("https://www.who.int/news/x", 1.00),
        ("https://www.cdc.gov/disease", 1.00),      # akhiran .gov
        ("https://mit.edu/research", 1.00),          # akhiran .edu
        ("https://arxiv.org/abs/1234.5678", 0.95),   # preprint
        ("https://www.nature.com/articles/x", 0.95),  # jurnal
        ("https://www.reuters.com/article/x", 0.80),  # media
        ("https://en.wikipedia.org/wiki/X", 0.60),    # wiki
        ("https://medium.com/@user/post", 0.50),      # blog
        ("https://www.reddit.com/r/x", 0.30),         # sosial
        ("https://unknown.example.org/page", 0.40),   # tak dikenal
    ]
    for url, expected in cases:
        got, label = tier_for(url)
        if abs(got - expected) > 1e-9:
            return False, f"tier {url} = {got} (harus {expected}, {label})"
    # subdomain tetap cocok; pubmed lebih spesifik dari .gov-ish nih
    if tier_for("https://pubmed.ncbi.nlm.nih.gov/1")[0] != 0.95:
        return False, "pencocokan subdomain pubmed gagal"
    if tier_for("not a url")[0] != 0.40:
        return False, "URL rusak tidak jatuh ke default"
    if tier_for("https://api.who.int/x")[1] != "organisasi kesehatan internasional":
        return False, "label tier salah"
    return True, "10 tier + subdomain + default cocok (who/gov/edu/arxiv/...)"


def _smoke_date() -> Tuple[bool, str]:
    """Uji ekstraksi tanggal pada berbagai format umum."""
    cases = [
        ("Published: 2021-03-03 by editor", date(2021, 3, 3)),
        ("March 3, 2021 — updated report", date(2021, 3, 3)),
        ("3 March 2021 (final)", date(2021, 3, 3)),
        ("Study (2019) concluded", date(2019, 1, 1)),
        ("In 2022 the market grew", date(2022, 1, 1)),
    ]
    for text, expected in cases:
        got = parse_date(text)
        if got != expected:
            return False, f"parse {text!r} -> {got} (harus {expected})"
    if parse_date("no date here at all") is not None:
        return False, "teks tanpa tanggal seharusnya None"
    if parse_date("") is not None:
        return False, "teks kosong seharusnya None"
    return True, "5 format tanggal (ISO/US/EU/tahun/kurung) terparse benar"


def _smoke_composite() -> Tuple[bool, str]:
    """Uji peluruhan half-life + skor komposit terhadap hitungan manual."""
    now = date(2024, 1, 1)
    # tepat satu half-life (365 hari) -> recency 0.5
    s = score_source("https://www.who.int/x", now=now,
                     publish=date(2023, 1, 1))
    if abs(s.recency - 0.5) > 1e-9:
        return False, f"recency 365 hari != 0.5: {s.recency}"
    # dua half-life (730 hari) -> 0.25
    s2 = score_source("https://www.who.int/x", now=now,
                      publish=date(2022, 1, 1))
    if abs(s2.recency - 0.25) > 1e-9:
        return False, f"recency 730 hari != 0.25: {s2.recency}"
    # tanpa tanggal -> 0.5 netral; masa depan -> 1.0
    if score_source("https://a.com/x", now=now).recency != 0.5:
        return False, "tanpa tanggal seharusnya 0.5"
    if score_source("https://a.com/x", now=now,
                    publish=date(2025, 6, 1)).recency != 1.0:
        return False, "tanggal masa depan seharusnya 1.0"
    # komposit manual: who.int (1.0) + https (1.0) + recency 0.5
    expected = 0.55 * 1.0 + 0.30 * 0.5 + 0.15 * 1.0  # = 0.85
    if abs(s.composite - expected) > 1e-3:
        return False, f"komposit who: {s.composite} != {expected}"
    # http dipidanakan (0.3): komposit turun
    s_http = score_source("http://www.who.int/x", now=now,
                          publish=date(2023, 1, 1))
    if s_http.composite >= s.composite or s_http.security != 0.3:
        return False, "penalti HTTP tidak bekerja"
    # reddit kalah dari reuters pada tanggal sama
    r_red = score_source("https://www.reddit.com/x", now=now,
                         publish=date(2023, 1, 1))
    r_reu = score_source("https://www.reuters.com/x", now=now,
                         publish=date(2023, 1, 1))
    if r_red.composite >= r_reu.composite:
        return False, "urutan tier (reuters > reddit) salah"
    # parse tanggal dari teks di dalam score_source
    s_txt = score_source("https://www.nature.com/a",
                         "Nature (2021) study published 2021-06-15", now=now)
    if s_txt.publish_date != date(2021, 6, 15):
        return False, f"tanggal dari teks salah: {s_txt.publish_date}"
    return True, "half-life 0.5/0.25 + komposit manual 0.85 + penalti http ok"


def _smoke_rank() -> Tuple[bool, str]:
    """Uji peringkat massal: urutan komposit menurun + ringkasan."""
    now = date(2024, 1, 1)
    sources = [
        {"url": "https://www.reddit.com/r/stocks", "date": "2023-06-01"},
        {"url": "https://arxiv.org/abs/2401.00001", "date": "2023-12-01"},
        {"url": "https://www.who.int/report", "text": "Published 2023-11-15"},
        {"url": "http://blog-unknown.example.net/post", "text": "posted (2020)"},
        {"url": "https://www.reuters.com/markets", "date": "2023-12-20"},
    ]
    ranked = rank_sources(sources, now=now)
    if len(ranked) != 5:
        return False, f"jumlah hasil salah: {len(ranked)}"
    comps = [c.composite for c in ranked]
    if comps != sorted(comps, reverse=True):
        return False, f"peringkat tidak menurun: {comps}"
    if ranked[0].url != "https://www.who.int/report":
        return False, f"juara seharusnya who.int: {ranked[0].summary()}"
    if "who.int" not in ranked[0].summary() or "komposit=" not in \
            ranked[0].summary():
        return False, "ringkasan tidak informatif"
    # sumber paling lemah: http + tak dikenal + tua
    if ranked[-1].url != "http://blog-unknown.example.net/post":
        return False, f"terakhir seharusnya blog http tua: {ranked[-1].summary()}"
    return True, "peringkat massal 5 sumber terurut komposit menurun"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Smoke test modul; kembalikan list (nama, ok, detail)."""
    tests = [
        ("credibility.domain_tier", _smoke_tier()),
        ("credibility.date_parsing", _smoke_date()),
        ("credibility.composite_decay", _smoke_composite()),
        ("credibility.bulk_ranking", _smoke_rank()),
    ]
    return [(name, ok, detail) for name, (ok, detail) in tests]

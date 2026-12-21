"""
Enrichment Gene Ontology & jalur biologis (KEGG-lite).

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.13: Gene Ontology & Pathway Enrichment Mapper.

Bagian murni (stdlib saja):
- Parser OBO-lite blok [Term]: id, name, namespace, is_a.
- Uji enrichment hypergeometrik eksak (p-value via log-gamma agar aman
  untuk angka besar) + tabel gen yang mengenai tiap term.
- Koreksi multiple-testing Benjamini-Hochberg (FDR).
- Bubble plot SVG (ukuran = jumlah gen, warna = -log10 p).
- Tabel alias jalur KEGG-lite tertanam.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple


# --------------------------------------------------- hypergeometrik eksak
def log_p_hypergeometric(k_teramati: int, n_sampel: int, K_berhasil: int,
                         N_populasi: int) -> float:
    """log P(X = k) untuk distribusi hypergeometrik via log-gamma.

    X ~ Hypergeom(N populasi, K sukses, n sampel); aman untuk N besar.
    """
    if not (0 <= k_teramati <= min(n_sampel, K_berhasil)):
        return float("-inf")
    # log[ C(K,k) C(N-K, n-k) / C(N, n) ] memakai lgamma
    ln = (math.lgamma(K_berhasil + 1) - math.lgamma(k_teramati + 1)
          - math.lgamma(K_berhasil - k_teramati + 1)
          + math.lgamma(N_populasi - K_berhasil + 1)
          - math.lgamma(n_sampel - k_teramati + 1)
          - math.lgamma(N_populasi - K_berhasil - n_sampel + k_teramati + 1)
          - (math.lgamma(N_populasi + 1) - math.lgamma(n_sampel + 1)
             - math.lgamma(N_populasi - n_sampel + 1)))
    return ln


def p_hypergeometric_sf(k: int, n: int, K: int, N: int) -> float:
    """P(X >= k) — survival function hypergeometrik eksak.

    Contoh terverifikasi: N=10, K=3, n=4 -> P(X>=2) = 1/3;
    uji lady tasting tea: N=8, K=4, n=4 -> P(X>=4) = 1/70.
    """
    if k <= max(0, n + K - N):
        return 1.0
    lo = max(k, 0)
    hi = min(n, K)
    if lo > hi:
        return 0.0
    total = 0.0
    for kk in range(lo, hi + 1):
        total += math.exp(log_p_hypergeometric(kk, n, K, N))
    return min(1.0, total)


def koreksi_bh(p_nilai: List[float]) -> List[float]:
    """Koreksi Benjamini-Hochberg: q-value (FDR) terurut asli kembali."""
    if not p_nilai:
        return []
    m = len(p_nilai)
    urut = sorted(range(m), key=lambda i: p_nilai[i])
    q = [0.0] * m
    berjalan = float("inf")
    for rank in range(m - 1, -1, -1):
        idx = urut[rank]
        berjalan = min(berjalan, p_nilai[idx] * m / (rank + 1))
        q[idx] = min(1.0, berjalan)
    return [round(v, 8) for v in q]


# ------------------------------------------------------------ parser OBO
def parse_obo(teks: str) -> Dict[str, Dict[str, Any]]:
    """Parser OBO-lite: blok [Term] dengan id/name/namespace/is_a/obsolete."""
    term: Dict[str, Dict[str, Any]] = {}
    saat: Optional[Dict[str, Any]] = None
    for baris in teks.splitlines():
        baris = baris.strip()
        if baris == "[Term]":
            if saat is not None and saat.get("id"):
                term[saat["id"]] = saat
            saat = {"is_a": [], "obsolete": False}
        elif baris.startswith("[") and saat is not None:
            if saat.get("id"):
                term[saat["id"]] = saat
            saat = None
        elif saat is not None and ":" in baris:
            kunci, nilai = baris.split(":", 1)
            kunci, nilai = kunci.strip(), nilai.strip()
            if kunci == "id":
                saat["id"] = nilai
            elif kunci == "name":
                saat["nama"] = nilai
            elif kunci == "namespace":
                saat["namespace"] = nilai
            elif kunci == "is_a":
                # format: GO:0000001 ! nama term
                go_id = nilai.split("!")[0].strip()
                saat["is_a"].append(go_id)
            elif kunci == "is_obsolete" and nilai == "true":
                saat["obsolete"] = True
    if saat is not None and saat.get("id"):
        term[saat["id"]] = saat
    return {k: v for k, v in term.items() if not v.get("obsolete", False)}


def induk_semua(term: Dict[str, Dict[str, Any]], go_id: str) -> set:
    """Kumpulkan semua leluhur (transitif) dari is_a."""
    hasil: set = set()
    tumpukan = list(term.get(go_id, {}).get("is_a", []))
    while tumpukan:
        cur = tumpukan.pop()
        if cur in hasil:
            continue
        hasil.add(cur)
        tumpukan.extend(term.get(cur, {}).get("is_a", []))
    return hasil


# ---------------------------------------------------------- enrichment GO
def enrichment_go(gen_terpilih: List[str], peta_gen_go: Dict[str, List[str]],
                  term: Dict[str, Dict[str, Any]], universe: Optional[int] = None
                  ) -> List[Dict[str, Any]]:
    """Uji enrichment tiap term GO atas daftar gen terpilih.

    peta_gen_go: gen -> daftar GO id (termasuk leluhur via propagate_is_a).
    Universe = seluruh gen yang muncul di peta (atau diberikan eksplisit).
    """
    univers = universe or len(peta_gen_go)
    gen_set = set(gen_terpilih) & set(peta_gen_go.keys())
    n = len(gen_set)
    if n == 0:
        return []
    # hitung jumlah gen per term (di universe & di sampel)
    hitung_univers: Dict[str, int] = {}
    hitung_sampel: Dict[str, int] = {}
    for g in peta_gen_go:
        for t in peta_gen_go[g]:
            hitung_univers[t] = hitung_univers.get(t, 0) + 1
    gen_sampel_term: Dict[str, List[str]] = {}
    for g in gen_set:
        for t in peta_gen_go[g]:
            hitung_sampel[t] = hitung_sampel.get(t, 0) + 1
            gen_sampel_term.setdefault(t, []).append(g)
    baris: List[Dict[str, Any]] = []
    for t, k in hitung_sampel.items():
        K = hitung_univers.get(t, 0)
        if K == 0 or k < 2:
            continue
        p = p_hypergeometric_sf(k, n, K, univers)
        if p <= 0:
            logp = float("inf")
        else:
            logp = -math.log10(p) if p > 0 else float("inf")
        baris.append({
            "go_id": t,
            "nama": term.get(t, {}).get("nama", f"term {t}"),
            "namespace": term.get(t, {}).get("namespace", "?"),
            "gen_term": k, "gen_univers": K, "gen_sampel": n,
            "p_value": round(p, 10) if p > 1e-300 else 0.0,
            "neg_log10_p": round(logp, 3),
            "gen": sorted(gen_sampel_term[t]),
        })
    # koreksi BH (Benjamini-Hochberg FDR)
    qs = koreksi_bh([b["p_value"] for b in baris])
    for b, q in zip(baris, qs):
        b["q_value"] = q
    baris.sort(key=lambda b: b["p_value"])
    return baris


def perluas_dengan_leluhur(peta_gen_go: Dict[str, List[str]],
                           term: Dict[str, Dict[str, Any]]
                           ) -> Dict[str, List[str]]:
    """Propagasi true-path rule: tiap gen mewarisi semua leluhur term-nya."""
    hasil: Dict[str, List[str]] = {}
    for g, daftar in peta_gen_go.items():
        tambahan: set = set(daftar)
        for t in daftar:
            tambahan |= induk_semua(term, t)
        hasil[g] = sorted(tambahan)
    return hasil


# ------------------------------------------------------------- KEGG-lite
# tabel alias jalur KEGG (sub-set kurasi untuk demo offline)
PATHWAY_KEGG: Dict[str, str] = {
    "hsa00010": "Glycolysis / Gluconeogenesis",
    "hsa00020": "Citrate cycle (TCA cycle)",
    "hsa00100": "Steroid biosynthesis",
    "hsa03010": "Ribosome",
    "hsa04110": "Cell cycle",
    "hsa04151": "PI3K-Akt signaling pathway",
    "hsa04210": "Apoptosis",
    "hsa04510": "Focal adhesion",
    "hsa04910": "Insulin signaling pathway",
    "hsa05010": "Alzheimer disease",
    "hsa05012": "Parkinson disease",
    "hsa05200": "Pathways in cancer",
    "hsa05205": "Proteoglycans in cancer",
    "hsa05230": "Central carbon metabolism in cancer",
}

GEN_KEGG_CONTOH: Dict[str, List[str]] = {
    "HK1": ["hsa00010"], "GAPDH": ["hsa00010", "hsa04910"],
    "PKM": ["hsa00010", "hsa05230"], "IDH1": ["hsa00020", "hsa05230"],
    "TP53": ["hsa04110", "hsa04210", "hsa05200"],
    "PIK3CA": ["hsa04151", "hsa04910", "hsa05200"],
    "AKT1": ["hsa04151", "hsa04910"], "BCL2": ["hsa04210", "hsa05200"],
    "EGFR": ["hsa05200", "hsa04510"], "MAPK1": ["hsa05200"],
}


def kegg_nama(id_jalur: str) -> str:
    """Nama jalur KEGG dari tabel alias tertanam."""
    return PATHWAY_KEGG.get(id_jalur, f"jalur {id_jalur} (tak dikenal)")


# --------------------------------------------------------- bubble plot SVG
def svg_bubble(baris: List[Dict[str, Any]], lebar: int = 560,
               tinggi: int = 360) -> str:
    """Bubble plot enrichment: x=-log10(p), y=term, radius=~gen."""
    if not baris:
        return '<svg xmlns="http://www.w3.org/2000/svg"></svg>'
    tampil = baris[:12]
    x_maks = max(b["neg_log10_p"] for b in tampil) or 1.0
    baris_tinggi = (tinggi - 70) / len(tampil)
    y0 = 46.0

    def warna(neglog: float) -> str:
        t = min(1.0, neglog / max(x_maks, 1e-9))
        r = int(40 + 180 * t)
        g = int(140 - 100 * t)
        b = 220
        return f"rgb({r},{g},{b})"

    bag: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{lebar}" '
        f'height="{tinggi}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="8" y="20" font-size="13" font-family="sans-serif">'
        'Enrichment GO/Pathway (-log10 p)</text>',
        f'<line x1="200" y1="{y0 - 8}" x2="{lebar - 20}" y2="{y0 - 8}" '
        'stroke="#ccc"/>',
    ]
    for i, b in enumerate(tampil):
        cy = y0 + i * baris_tinggi + baris_tinggi / 2
        r = 4 + 2.2 * math.sqrt(b["gen_term"])
        cx = 200 + (lebar - 240) * (b["neg_log10_p"] / x_maks)
        nama = b["nama"][:26]
        bag.append(f'<text x="8" y="{cy + 4}" font-size="10" '
                   f'font-family="sans-serif">{nama}</text>')
        bag.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" '
                   f'fill="{warna(b["neg_log10_p"])}" fill-opacity="0.75">'
                   '</circle>')
        bag.append(f'<text x="{lebar - 120}" y="{cy + 4}" font-size="9" '
                   f'font-family="sans-serif">p={b["p_value"]:.2e}</text>')
    bag.append("</svg>")
    return "\n".join(bag)


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul pathways (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        # contoh terverifikasi manual: N=10, K=3, n=4 -> P(X>=2) = 70/210 = 1/3
        p = p_hypergeometric_sf(2, 4, 3, 10)
        return abs(p - 1.0 / 3.0) < 1e-12, f"P={p:.10f} (harapan 0.3333...)"
    tambah("pathways.hypergeom_contoh", _t1)

    def _t2():
        # lady tasting tea: N=8, K=4, n=4 -> P(X>=4) = 1/C(8,4) = 1/70
        p = p_hypergeometric_sf(4, 4, 4, 8)
        return abs(p - 1.0 / 70.0) < 1e-15, f"P={p:.10f} (harapan 1/70)"
    tambah("pathways.hypergeom_teh", _t2)

    def _t3():
        obo = ("[Term]\nid: GO:0000001\nname: mitokondria\n"
               "namespace: biological_process\n\n"
               "[Term]\nid: GO:0000002\nname: respirasi sel\n"
               "namespace: biological_process\nis_a: GO:0000001 ! mitokondria\n")
        t = parse_obo(obo)
        return (len(t) == 2 and t["GO:0000002"]["is_a"] == ["GO:0000001"]
                and t["GO:0000001"]["nama"] == "mitokondria"), sorted(t)
    tambah("pathways.parse_obo", _t3)

    def _t4():
        # propagasi leluhur: gen dengan GO:0000002 juga mengenai GO:0000001
        obo = ("[Term]\nid: GO:0000001\nname: induk\nnamespace: biological_process\n"
               "[Term]\nid: GO:0000002\nname: anak\nnamespace: biological_process\n"
               "is_a: GO:0000001 ! induk\n")
        term = parse_obo(obo)
        peta = {"GEN1": ["GO:0000002"]}
        luas = perluas_dengan_leluhur(peta, term)
        return luas["GEN1"] == ["GO:0000001", "GO:0000002"], luas["GEN1"]
    tambah("pathways.propagasi_is_a", _t4)

    def _t5():
        # enrichment: 5 dari 6 gen jalur kanker pada sampel 6 dari 15 universe
        sampel = ["TP53", "PIK3CA", "BCL2", "EGFR", "MAPK1", "GAPDH"]
        baris = enrichment_go(sampel, GEN_KEGG_CONTOH, {})
        atas = [b for b in baris if "05200" in b["go_id"]]
        ok = bool(atas) and atas[0]["gen_term"] == 5
        svg = svg_bubble(baris)
        return ok and svg.startswith("<svg"), \
            f"top={baris[0]['go_id']} p={baris[0]['p_value']:.2e}" if baris else "kosong"
    tambah("pathways.enrichment", _t5)

    def _t6():
        # koreksi BH monoton: q >= p dan q terurut naik seiring p naik
        p = [0.001, 0.008, 0.02, 0.04, 0.4]
        q = koreksi_bh(p)
        ok = all(qi >= pi for qi, pi in zip(q, p)) and q == sorted(q)
        return ok, f"p={p} -> q={q}"
    tambah("pathways.bh", _t6)

    def _t7():
        return kegg_nama("hsa00010") == "Glycolysis / Gluconeogenesis", \
            kegg_nama("hsa00010")
    tambah("pathways.kegg_alias", _t7)
    return hasil

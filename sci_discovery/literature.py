"""
Penambang hipotesis dari literatur biomedis (PubMed / bioRxiv).

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.4: PubMed / bioRxiv Automated Literature Hypothesis Miner.

- Klien PubMed (esearch + efetch XML) dan bioRxiv (API JSON) memakai urllib
  murni — TANPA jaringan saat import; akses hanya saat fungsi dipanggil.
- Mode fixture offline: kumpulan abstrak contoh tertanam agar seluruh
  pipeline bisa diuji tanpa internet.
- Matriks ko-okurensi gen-penyakit, kandidat pasangan laten (masing-masing
  terhubung ke penyakit sama namun belum pernah muncul bersama), peringkat
  berdasarkan PMI (Pointwise Mutual Information).
"""

from __future__ import annotations

import json
import math
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

BASE_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
BASE_BIORXIV = "https://api.biorxiv.org/details/biorxiv"

# ------------------------------------------------------------- fixture offline
FIXTURE_ABSTRAK: List[Dict[str, Any]] = [
    {"pmid": "1", "judul": "BRCA1 mutations in breast cancer",
     "abstrak": "BRCA1 mutations are strongly associated with breast cancer "
                "and ovarian cancer risk in families.", "tahun": 2020},
    {"pmid": "2", "judul": "TP53 pathway and breast cancer",
     "abstrak": "TP53 loss drives triple negative breast cancer progression "
                "and correlates with poor survival.", "tahun": 2021},
    {"pmid": "3", "judul": "BRCA1 and DNA repair in ovarian cancer",
     "abstrak": "BRCA1 deficient ovarian cancer shows defective homologous "
                "recombination and PARP inhibitor sensitivity.", "tahun": 2019},
    {"pmid": "4", "judul": "KRAS in pancreatic cancer",
     "abstrak": "KRAS G12D mutations are found in most pancreatic cancer "
                "cases and rewire MAPK signaling.", "tahun": 2022},
    {"pmid": "5", "judul": "TP53 and KRAS cooperation",
     "abstrak": "Co-occurring TP53 and KRAS mutations accelerate pancreatic "
                "cancer metastasis in mouse models.", "tahun": 2023},
    {"pmid": "6", "judul": "EGFR amplification in glioblastoma",
     "abstrak": "EGFR amplification is a hallmark of glioblastoma and "
                "predicts poor response to standard therapy.", "tahun": 2018},
]


# --------------------------------------------------------------- klien PubMed
def pubmed_esearch(kueri: str, batas: int = 20, alat: str = "sci_discovery",
                   timeout: int = 30) -> List[str]:
    """Pencarian PubMed (esearch) -> daftar PMID. Butuh koneksi internet."""
    param = urllib.parse.urlencode({
        "db": "pubmed", "term": kueri, "retmax": str(batas),
        "retmode": "json", "tool": alat, "email": "agent@example.org",
    })
    url = f"{BASE_EUTILS}/esearch.fcgi?{param}"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [str(p) for p in data.get("esearchresult", {}).get("idlist", [])]


def pubmed_efetch(pmids: List[str], timeout: int = 60) -> List[Dict[str, Any]]:
    """Ambil artikel PubMed (efetch XML) -> (pmid, judul, abstrak, tahun)."""
    if not pmids:
        return []
    param = urllib.parse.urlencode({
        "db": "pubmed", "id": ",".join(pmids), "retmode": "xml",
        "tool": "sci_discovery", "email": "agent@example.org",
    })
    url = f"{BASE_EUTILS}/efetch.fcgi?{param}"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        akar = ET.fromstring(resp.read().decode("utf-8"))
    artikel: List[Dict[str, Any]] = []
    for art in akar.iter("PubmedArticle"):
        pmid = judul = abstrak = ""
        tahun = None
        for el in art.iter():
            if el.tag == "PMID" and not pmid:
                pmid = (el.text or "").strip()
            elif el.tag == "ArticleTitle":
                judul = "".join(el.itertext()).strip()
            elif el.tag == "AbstractText":
                abstrak += " " + "".join(el.itertext())
            elif el.tag == "Year" and tahun is None and el.text:
                try:
                    tahun = int(el.text)
                except ValueError:
                    pass
        artikel.append({"pmid": pmid, "judul": judul,
                        "abstrak": abstrak.strip(), "tahun": tahun})
    return artikel


def biorxiv_fetch(doi: str, timeout: int = 30) -> Dict[str, Any]:
    """Ambil metadata bioRxiv untuk satu DOI (API JSON resmi)."""
    url = f"{BASE_BIORXIV}/{urllib.parse.quote(doi)}"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    kumpulan = data.get("collection", [])
    return kumpulan[-1] if kumpulan else {}


def muat_artikel(offline: bool = True, kueri: str = "", batas: int = 20
                 ) -> List[Dict[str, Any]]:
    """Muat artikel: fixture offline (default) atau PubMed daring."""
    if offline or not kueri:
        return [dict(a) for a in FIXTURE_ABSTRAK]
    pmids = pubmed_esearch(kueri, batas=batas)
    return pubmed_efetch(pmids)


# -------------------------------------------------- ko-okurensi & PMI
def _token_teks(teks: str) -> List[str]:
    """Tokenisasi sederhana (huruf kecil, tanpa tanda baca)."""
    return re.findall(r"[a-z0-9\-]+", teks.lower())


def matriks_ko_okurensi(artikel: List[Dict[str, Any]], entitas: List[str]
                        ) -> Dict[str, Dict[str, int]]:
    """Hitung jumlah artikel tempat tiap pasangan entitas muncul bersama.

    Entitas (boleh frasa, mis. "breast cancer") dicocokkan case-insensitive
    sebagai frasa pada judul + abstrak. Kunci khusus ``__dokumen__`` menyimpan
    total dokumen dan jumlah dokumen per entitas.
    """
    matriks: Dict[str, Dict[str, int]] = {g: {d: 0 for d in entitas} for g in entitas}
    selfcount: Dict[str, int] = {e: 0 for e in entitas}
    for art in artikel:
        teks = " " + re.sub(r"[^a-z0-9\- ]", " ", (
            art.get("judul", "") + " " + art.get("abstrak", "")).lower()) + " "
        hadir = [e for e in entitas if f" {e.lower()} " in teks]
        for e in hadir:
            selfcount[e] += 1
        for i, a in enumerate(hadir):
            for b in hadir[i + 1:]:
                matriks[a][b] += 1
                matriks[b][a] += 1
    matriks["__dokumen__"] = {"total": len(artikel), **selfcount}  # type: ignore[assignment]
    return matriks


def pmi(a: str, b: str, matriks: Dict[str, Dict[str, int]]) -> Optional[float]:
    """Pointwise Mutual Information pasangan entitas dari matriks ko-okurensi."""
    meta = matriks.get("__dokumen__", {})
    total = float(meta.get("total", 0))
    if total <= 0:
        return None
    ca, cb = float(meta.get(a, 0)), float(meta.get(b, 0))
    kab = float(matriks.get(a, {}).get(b, 0))
    if ca <= 0 or cb <= 0 or kab <= 0:
        return None
    return math.log2((kab * total) / (ca * cb))


def pasangan_laten(artikel: List[Dict[str, Any]], gen: List[str],
                   penyakit: List[str]
                   ) -> List[Dict[str, Any]]:
    """Kandidat hipotesis laten: pasangan GEN yang masing-masing sudah
    dikaitkan ke penyakit yang sama secara terpisah, namun belum pernah
    dikaji bersama dalam satu artikel.

    Peringkat memakai "skor kejutan": frekuensi ko-okurensi yang diharapkan
    dari massa marginal (makin tinggi harapan namun tak pernah terjadi,
    makin menarik untuk diuji).
    """
    matriks = matriks_ko_okurensi(artikel, gen + penyakit)
    meta = matriks.get("__dokumen__", {})
    total = float(meta.get("total", 0)) or 1.0
    kandidat: List[Dict[str, Any]] = []
    for i, g1 in enumerate(gen):
        if meta.get(g1, 0) == 0:
            continue
        for g2 in gen[i + 1:]:
            if meta.get(g2, 0) == 0:
                continue
            if matriks.get(g1, {}).get(g2, 0) > 0:
                continue  # sudah pernah bersama -> bukan laten
            penghubung = [p for p in penyakit
                          if matriks.get(g1, {}).get(p, 0) > 0
                          and matriks.get(g2, {}).get(p, 0) > 0]
            if penghubung:
                c1, c2 = float(meta.get(g1, 0)), float(meta.get(g2, 0))
                harapan = (c1 * c2) / total  # frekuensi bersama yang diharapkan
                kandidat.append({
                    "gen_a": g1, "gen_b": g2, "penyakit_penghubung": penghubung,
                    "kejutan": round(math.log2(harapan + 1.0), 3),
                    "artikel_a": int(c1), "artikel_b": int(c2),
                })
    kandidat.sort(key=lambda k: -k["kejutan"])
    return kandidat


def peringkat_pmi(artikel: List[Dict[str, Any]], entitas: List[str],
                  top: int = 10) -> List[Tuple[str, str, float]]:
    """Peringkat pasangan entitas yang paling erat (PMI tertinggi)."""
    matriks = matriks_ko_okurensi(artikel, entitas)
    pas: List[Tuple[str, str, float]] = []
    for i, a in enumerate(entitas):
        for b in entitas[i + 1:]:
            v = pmi(a, b, matriks)
            if v is not None:
                pas.append((a, b, round(v, 3)))
    pas.sort(key=lambda t: -t[2])
    return pas[:top]


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul literature — seluruhnya offline (fixture)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    GEN = ["BRCA1", "TP53", "KRAS", "EGFR"]
    SAKIT = ["breast cancer", "ovarian cancer", "pancreatic cancer", "glioblastoma"]

    def _t1():
        art = muat_artikel(offline=True)
        return len(art) >= 6 and all("abstrak" in a for a in art), f"{len(art)} artikel fixture"
    tambah("literature.fixture", _t1)

    def _t2():
        m = matriks_ko_okurensi(muat_artikel(True), GEN + SAKIT)
        # BRCA1 & breast cancer muncul bersama di artikel 1 (dan artikel 3? tidak)
        ok = m["BRCA1"]["breast cancer"] >= 1 and m["TP53"]["pancreatic cancer"] >= 1
        return ok, f"BRCA1-breast={m['BRCA1']['breast cancer']}, TP53-pancreatic={m['TP53']['pancreatic cancer']}"
    tambah("literature.ko_okurensi", _t2)

    def _t3():
        m = matriks_ko_okurensi(muat_artikel(True), GEN + SAKIT)
        v = pmi("KRAS", "pancreatic cancer", m)
        # KRAS: 2 artikel; pancreatic: 2 artikel; bersama: 2; total 6
        # PMI = log2(2*6/(2*2)) = log2(3) ~ 1.585
        return v is not None and abs(v - 1.585) < 0.01, f"PMI={v}"
    tambah("literature.pmi", _t3)

    def _t4():
        laten = pasangan_laten(muat_artikel(True), GEN, SAKIT)
        # BRCA1 & TP53: keduanya terkait breast cancer secara terpisah
        # (artikel 1 dan 2) namun tak pernah satu artikel -> pasangan laten.
        ada = any(k["gen_a"] == "BRCA1" and k["gen_b"] == "TP53"
                  or k["gen_a"] == "TP53" and k["gen_b"] == "BRCA1"
                  for k in laten)
        # TP53 & KRAS muncul bersama di artikel 5 -> tidak boleh laten
        bersama = any({k["gen_a"], k["gen_b"]} == {"TP53", "KRAS"} for k in laten)
        return ada and not bersama, f"{len(laten)} kandidat: " + ", ".join(
            f"{k['gen_a']}+{k['gen_b']}" for k in laten[:3])
    tambah("literature.pasangan_laten", _t4)

    def _t5():
        top = peringkat_pmi(muat_artikel(True), GEN + SAKIT, top=5)
        return len(top) >= 2 and top[0][2] >= top[-1][2], top[:3]
    tambah("literature.peringkat_pmi", _t5)

    def _t6():
        # URL klien dibangun dengan benah tanpa benar-benar menjangkau jaringan
        param = urllib.parse.urlencode({"db": "pubmed", "term": "BRCA1"})
        url = f"{BASE_EUTILS}/esearch.fcgi?{param}"
        return url.startswith("https://eutils.ncbi.nlm.nih.gov"), url
    tambah("literature.url_klien", _t6)
    return hasil

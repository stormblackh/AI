"""
Paket sci_discovery — Asisten riset sains komputasional.

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.1–18.15:

- chem            : 18.1  RDKit Cheminformatics & SMILES Molecular Manipulation
- bio             : 18.2  Biopython Sequence Alignment & Genomic Parser
- protein         : 18.3  Protein Structure Viewer & Contact-Map Analyzer
- literature      : 18.4  PubMed/bioRxiv Automated Literature Hypothesis Miner
- docking         : 18.5  Molecular Docking & Binding Affinity (AutoDock Vina)
- lab             : 18.6  Automated Lab Protocol & Wet-Lab SOP Generator
                    18.7  Chemical Safety & SDS Hazard Compliance Checker
- models          : 18.8  Epidemiological & Compartment Modeling (SIR/SEIR)
- spectroscopy    : 18.9  Spectroscopy & Chromatography Peak Analyzer
- doe             : 18.10 Automated Experimental Design (DoE)
- materials       : 18.11 Materials Science Crystal Structure Inspector
- meta_analysis   : 18.12 Clinical Trial & Meta-Analysis Forest-Plot Synthesizer
- pathways        : 18.13 Gene Ontology & Pathway Enrichment Mapper
- peer_review     : 18.14 Hypothesis Tournament & Peer-Review Simulator
- notebooks       : 18.15 Reproducible Jupyter / Quarto Notebook Packager

Seluruh logika inti murni Python (stdlib saja); dependensi pihak ketiga
(rdkit/biopython/pymatgen) diimor secara lazy dengan petunjuk instalasi.
"""

from __future__ import annotations

from typing import List, Tuple

from .chem import (SMOKE as _SMOKE_CHEM, MASA_UNSUR, berat_molekul,
                   cek_lipinski, hitung_atom_berat, jumlah_cincin,
                   logp_lite, rumus_molekul, tokenisasi_smiles)
from .bio import (SMOKE as _SMOKE_BIO, cari_eksak, hitung_gc, needleman_wunsch,
                  parse_fasta, parse_genbank, reverse_complement, translasi,
                  tulis_fasta)
from .protein import (SMOKE as _SMOKE_PROTEIN, contact_order, ekspor_json,
                      matriks_jarak_ca, parse_pdb, peta_kontak, residu_dari_atom,
                      svg_heatmap)
from .literature import (SMOKE as _SMOKE_LITERATURE, matriks_ko_okurensi,
                          muat_artikel, pasangan_laten, peringkat_pmi, pmi,
                          pubmed_esearch, pubmed_efetch, biorxiv_fetch)
from .docking import (SMOKE as _SMOKE_DOCKING, HasilDocking, KotakDocking,
                      kotak_dari_pdb, parse_output_vina, peringkat_hasil,
                      perkiraan_logs, skor_druglikeness, tulis_konfigurasi_vina)
from .lab import (SMOKE as _SMOKE_LAB, cek_kompatibilitas_penyimpanan,
                  checklist_sds, dekode_h, ekspor_markdown, generator_langkah,
                  molaritas, pengenceran, rekomendasi_apd,
                  rencana_serial_dilution)
from .models import (SMOKE as _SMOKE_MODELS, ParameterSEIR, ParameterSIR,
                     grid_skenario, jalankan_seir, jalankan_sir, lotka_volterra,
                     r0_sir, rk4, statistik_puncak, svg_kurva)
from .spectroscopy import (SMOKE as _SMOKE_SPEKTRO, cek_pola_ms, deteksi_puncak,
                           kemurnian_hplc, laporan_multiplet, normalisasi_rt,
                           parse_jcamp, pola_isotop_ms, tugas_1h)
from .doe import (SMOKE as _SMOKE_DOE, analisis_efek, blok_desain, desain_ccd,
                  desain_faktorial_k, desain_frasional, desain_penuh_2level,
                  desain_plackett_burman, desain_taguchi, acak_desain)
from .materials import (SMOKE as _SMOKE_MATERIALS, Struktur, densitas,
                        jarak_d_hkl, multiplisitas_kubik, puncak_xrd,
                        sudut_bragg)
from .meta_analysis import (SMOKE as _SMOKE_META, Studi2x2, StudiMean,
                            analisis_2x2, analisis_mean, data_forest,
                            fail_safe_n, heterogenitas, pool_inverse_variance,
                            svg_forest)
from .pathways import (SMOKE as _SMOKE_PATHWAYS, enrichment_go, koreksi_bh,
                       parse_obo, perluas_dengan_leluhur, p_hypergeometric_sf,
                       svg_bubble)
from .peer_review import (SMOKE as _SMOKE_PEER, PERSONA, Hipotesis,
                          checklist_review, laporan_kelemahan, skor_konsensus,
                          skor_persona, turnamen)
from .notebooks import (SMOKE as _SMOKE_NOTEBOOKS, bangun_ipynb, bangun_qmd,
                        manifest_provenance, muat_ipynb, paket_notebook,
                        sel_kode, sel_markdown, snapshot_lingkungan, tulis_ipynb)

__version__ = "18.0.0"

__all__ = [
    # chem (Teknik 18.1)
    "MASA_UNSUR", "tokenisasi_smiles", "rumus_molekul", "berat_molekul",
    "hitung_atom_berat", "jumlah_cincin", "logp_lite", "cek_lipinski",
    # bio (Teknik 18.2)
    "parse_fasta", "tulis_fasta", "parse_genbank", "reverse_complement",
    "translasi", "hitung_gc", "needleman_wunsch", "cari_eksak",
    # protein (Teknik 18.3)
    "parse_pdb", "residu_dari_atom", "matriks_jarak_ca", "peta_kontak",
    "contact_order", "ekspor_json", "svg_heatmap",
    # literature (Teknik 18.4)
    "pubmed_esearch", "pubmed_efetch", "biorxiv_fetch", "muat_artikel",
    "matriks_ko_okurensi", "pmi", "pasangan_laten", "peringkat_pmi",
    # docking (Teknik 18.5)
    "KotakDocking", "HasilDocking", "kotak_dari_pdb", "tulis_konfigurasi_vina",
    "parse_output_vina", "perkiraan_logS", "skor_druglikeness", "peringkat_hasil",
    # lab (Teknik 18.6 + 18.7)
    "molaritas", "pengenceran", "rencana_serial_dilution", "generator_langkah",
    "ekspor_markdown", "dekode_h", "cek_kompatibilitas_penyimpanan",
    "rekomendasi_apd", "checklist_sds",
    # models (Teknik 18.8)
    "rk4", "ParameterSIR", "ParameterSEIR", "r0_sir", "jalankan_sir",
    "jalankan_seir", "grid_skenario", "statistik_puncak", "svg_kurva",
    "lotka_volterra",
    # spectroscopy (Teknik 18.9)
    "parse_jcamp", "deteksi_puncak", "laporan_multiplet", "tugas_1h",
    "pola_isotop_ms", "cek_pola_ms", "normalisasi_rt", "kemurnian_hplc",
    # doe (Teknik 18.10)
    "desain_penuh_2level", "desain_faktorial_k", "desain_frasional",
    "desain_plackett_burman", "desain_taguchi", "desain_ccd", "acak_desain",
    "blok_desain", "analisis_efek",
    # materials (Teknik 18.11)
    "Struktur", "jarak_d_hkl", "sudut_bragg", "densitas", "puncak_xrd",
    "multiplisitas_kubik",
    # meta_analysis (Teknik 18.12)
    "Studi2x2", "StudiMean", "analisis_2x2", "analisis_mean", "heterogenitas",
    "pool_inverse_variance", "fail_safe_n", "data_forest", "svg_forest",
    # pathways (Teknik 18.13)
    "p_hypergeometric_sf", "koreksi_bh", "parse_obo", "perluas_dengan_leluhur",
    "enrichment_go", "svg_bubble",
    # peer_review (Teknik 18.14)
    "Hipotesis", "PERSONA", "skor_persona", "skor_konsensus", "turnamen",
    "laporan_kelemahan", "checklist_review",
    # notebooks (Teknik 18.15)
    "sel_markdown", "sel_kode", "bangun_ipynb", "tulis_ipynb", "muat_ipynb",
    "bangun_qmd", "snapshot_lingkungan", "manifest_provenance",
    "paket_notebook",
]

# pemetaan nama modul -> fungsi SMOKE-nya (urutan sesuai Teknik 18.x)
_MODUL_SMOKE = [
    ("chem", _SMOKE_CHEM), ("bio", _SMOKE_BIO), ("protein", _SMOKE_PROTEIN),
    ("literature", _SMOKE_LITERATURE), ("docking", _SMOKE_DOCKING),
    ("lab", _SMOKE_LAB), ("models", _SMOKE_MODELS),
    ("spectroscopy", _SMOKE_SPEKTRO), ("doe", _SMOKE_DOE),
    ("materials", _SMOKE_MATERIALS), ("meta_analysis", _SMOKE_META),
    ("pathways", _SMOKE_PATHWAYS), ("peer_review", _SMOKE_PEER),
    ("notebooks", _SMOKE_NOTEBOOKS),
]


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Kumpulkan seluruh SMOKE tiap modul (murni, tanpa pihak ketiga/jaringan)."""
    hasil: List[Tuple[str, bool, str]] = []
    for _nama, fn in _MODUL_SMOKE:
        try:
            hasil.extend(fn())
        except Exception as e:  # pragma: no cover
            hasil.append((f"{_nama}.SMOKE", False, f"error: {e!r}"))
    return hasil


if __name__ == "__main__":  # dieksekusi via `python3 -m sci_discovery`
    laporan = SMOKE()
    for nama, ok, det in laporan:
        print(("PASS" if ok else "FAIL"), nama, det)
    lulus = sum(1 for _n, ok, _d in laporan if ok)
    print(f"SMOKE: {lulus}/{len(laporan)} PASS")
    raise SystemExit(0 if lulus == len(laporan) else 1)

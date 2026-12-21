"""
adaptive_tutor — Rencana Upgrade — Aspek 19 (Hyper-Personalized Adaptive
Tutor & Skill Mastery Coach).

Paket tutor adaptif hiper-personal: pelacakan penguasaan probabilistik,
sokratik, kalibrasi ZPD, diagnosis miskonsepsi, analogi multi-modal,
evaluasi Feynman, latihan interaktif, penjadwal repetisi FSRS,
roleplay imersif, kurikulum personal, monitor beban kognitif, dan
visualisator pohon keahlian:
- Teknik 19.1  bkt: Bayesian Knowledge Tracing + graf prasyarat.
- Teknik 19.2  socratic: pertanyaan pancingan bertingkat.
- Teknik 19.3  zpd: kalibrasi dinamis zona perkembangan proksimal.
- Teknik 19.4  misconceptions: diagnosis akar & drill remediasi.
- Teknik 19.5  analogies: analogi konsep & model mental.
- Teknik 19.6  feynman: evaluator teach-back dengan rubrik.
- Teknik 19.7  exercises: sandbox latihan + auto-grader + petunjuk.
- Teknik 19.8  fsrs: penjadwal repetisi FSRS-4.5 (+fallback SM-2).
- Teknik 19.9  roleplay: simulasi skenario & imersi bahasa.
- Teknik 19.10/19.13 curriculum: silabus DAG + milestone + capstone.
- Teknik 19.12 pacing: monitor beban kognitif + mikro-chunk + jeda.
- Teknik 19.15 skill_tree: analitik & pohon keahlian (Mermaid/SVG).

Seluruh modul: stdlib-only saat import, tanpa jaringan; SMOKE() agregat
lulus tanpa pihak ketiga (sandbox latihan memakai subprocess lokal).
"""
from __future__ import annotations

import sys
from typing import List, Tuple

from . import bkt
from . import socratic
from . import zpd
from . import misconceptions
from . import analogies
from . import feynman
from . import exercises
from . import fsrs
from . import roleplay
from . import curriculum
from . import pacing
from . import skill_tree
from .analogies import PemetaanAnalogi, buat_pemetaan, diagram_mermaid
from .bkt import GrafPenguasaan, ParameterBKT, jejak_bkt, update_bkt
from .curriculum import (Kurikulum, RancanganCapstone, jalur_kritis,
                         rancang_capstone, rencana_mingguan,
                         roadmap_markdown, susun_kurikulum)
from .exercises import SesiLatihan, gen_kuadrat, nilai_jawaban
from .feynman import RubrikTopik, evaluasi_feynman, umpan_balik
from .fsrs import KartuFSRS, PenjadwalFSRS, retrievability, review_sm2
from .misconceptions import ProfilMiskonsepsi, diagnosis, paket_drill_profil
from .pacing import MikroChunker, SinyalBeban, estimasi_beban, jadwal_jeda
from .roleplay import SesiRoleplay, Skenario, ambil_skenario
from .skill_tree import PohonKeahlian
from .socratic import SesiSokratik, bank_pertanyaan, tangga_pertanyaan
from .zpd import PembelajarZPD, pilih_latihan, prob_sukses

__all__ = [
    "bkt", "socratic", "zpd", "misconceptions", "analogies", "feynman",
    "exercises", "fsrs", "roleplay", "curriculum", "pacing", "skill_tree",
    "PemetaanAnalogi", "buat_pemetaan", "diagram_mermaid", "GrafPenguasaan",
    "ParameterBKT", "jejak_bkt", "update_bkt", "Kurikulum",
    "RancanganCapstone", "jalur_kritis", "rancang_capstone",
    "rencana_mingguan", "roadmap_markdown", "susun_kurikulum",
    "SesiLatihan", "gen_kuadrat", "nilai_jawaban", "RubrikTopik",
    "evaluasi_feynman", "umpan_balik", "KartuFSRS", "PenjadwalFSRS",
    "retrievability", "review_sm2", "ProfilMiskonsepsi", "diagnosis",
    "paket_drill_profil", "MikroChunker", "SinyalBeban", "estimasi_beban",
    "jadwal_jeda", "SesiRoleplay", "Skenario", "ambil_skenario",
    "PohonKeahlian", "SesiSokratik", "bank_pertanyaan",
    "tangga_pertanyaan", "PembelajarZPD", "pilih_latihan", "prob_sukses",
    "SMOKE", "main",
]

__version__ = "19.0.0"

# modul SMOKE yang diagregasi (urutan = urutan teknik)
_MODUL_SMOKE = (
    bkt,
    socratic,
    zpd,
    misconceptions,
    analogies,
    feynman,
    exercises,
    fsrs,
    roleplay,
    curriculum,
    pacing,
    skill_tree,
)


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Agregasi SMOKE seluruh modul adaptive_tutor.

    Return daftar (nama, ok, detail); nama berprefiks nama modul;
    kegagalan satu modul tidak menghentikan modul lain.
    """
    hasil: List[Tuple[str, bool, str]] = []
    for modul in _MODUL_SMOKE:
        nama_modul = modul.__name__.rsplit(".", 1)[-1]
        try:
            for nama, ok, detail in modul.SMOKE():
                # hindari prefiks ganda bila submodul sudah menyertakannya
                pendek = (nama.split(".", 1)[1]
                          if nama.startswith(nama_modul + ".") else nama)
                hasil.append((f"{nama_modul}.{pendek}", ok, detail))
        except Exception as exc:  # kegagalan satu modul terisolasi
            hasil.append((f"{nama_modul}.SMOKE", False,
                          f"{type(exc).__name__}: {exc}"))
    return hasil


def main() -> int:
    """Entry __main__: cetak PASS|FAIL per uji + ringkasan SMOKE: X/Y PASS."""
    hasil = SMOKE()
    for nama, ok, detail in hasil:
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")
    lulus = sum(1 for _, ok, _ in hasil if ok)
    print(f"SMOKE: {lulus}/{len(hasil)} PASS")
    return 0 if lulus == len(hasil) else 1


if __name__ == "__main__":  # python -m adaptive_tutor memakai __main__.py
    sys.exit(main())

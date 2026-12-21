"""
Turnamen hipotesis & simulator peer-review.

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation), Teknik 18.14: Hypothesis Tournament & Peer-Review Simulator.

- Hipotesis dinilai atas 4 kriteria: kebaruan (novelty), kelayakan
  (feasibility), kejelasan mekanisme, dan kekuatan bukti pendukung.
- Tiga persona juri berbobot berbeda: Ketat (Skeptis), Optimis, dan
  Skeptis-anggaran — tiap juri memberi skor 1-5 per kriteria.
- Sistem gugurtasi (bracket): pertandingan berpasangan, yang kalah
  mendapat kritik terstruktur; pemenang maju sampai final.
- Laporan: peringkat akhir, kelemahan terkumpul, checklist review.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

KRITERIA = ["kebaruan", "kelayakan", "mekanisme", "bukti"]


@dataclass
class Hipotesis:
    """Satu hipotesis ilmiah beserta bukti pendukung awal."""
    nama: str
    pernyataan: str
    bukti_awal: List[str] = field(default_factory=list)

    def skor_kriteria(self, kriteria: str) -> int:
        """Skor 1-5 deterministik dari hash konten + bukti (proxy LLM judge)."""
        dasar = 3
        if kriteria == "kebaruan":
            dasar = 2 + (len(set(self.pernyataan.split())) // 8)
        elif kriteria == "kelayakan":
            dasar = 5 - min(2, len(self.bukti_awal) // 3)
        elif kriteria == "mekanisme":
            dasar = 3 + (1 if any("via" in b or "melalui" in b or "pathway" in b
                                  for b in self.bukti_awal) else 0)
        elif kriteria == "bukti":
            dasar = 1 + len(self.bukti_awal)
        # hash ringan untuk variasi stabil antar hipotesis
        garam = sum(ord(c) for c in (self.nama + kriteria)) % 2
        return max(1, min(5, dasar + garam - (1 if dasar > 5 else 0)))


# --------------------------------------------------------------- persona juri
PERSONA: Dict[str, Dict[str, Any]] = {
    "ketat": {
        "nama": "Reviewer Ketat",
        "deskripsi": "Standar tinggi; menekankan bukti & mekanisme.",
        "bobot": {"kebaruan": 0.2, "kelayakan": 0.2, "mekanisme": 0.3, "bukti": 0.3},
        "kalibrasi": -0.6,  # menggeser skor ke bawah
    },
    "optimis": {
        "nama": "Reviewer Optimis",
        "deskripsi": "Mendorong eksplorasi ide berisiko tinggi.",
        "bobot": {"kebaruan": 0.4, "kelayakan": 0.2, "mekanisme": 0.2, "bukti": 0.2},
        "kalibrasi": +0.5,
    },
    "skeptis": {
        "nama": "Skeptis Metodologis",
        "deskripsi": "Fokus pada confounder, power, dan replikabilitas.",
        "bobot": {"kebaruan": 0.15, "kelayakan": 0.25, "mekanisme": 0.25, "bukti": 0.35},
        "kalibrasi": -0.2,
    },
}


def skor_persona(h: Hipotesis, persona: str, noise: float = 0.0,
                 rng: Optional[random.Random] = None) -> Dict[str, Any]:
    """Skor satu hipotesis oleh satu persona (1-5 per kriteria + total)."""
    p = PERSONA[persona]
    rng = rng or random.Random(0)
    detail: Dict[str, float] = {}
    total = 0.0
    for k in KRITERIA:
        dasar = h.skor_kriteria(k) + p["kalibrasi"]
        if noise:
            dasar += rng.gauss(0.0, noise)
        dasar = max(0.5, min(5.0, dasar))
        detail[k] = round(dasar, 2)
        total += p["bobot"][k] * dasar
    return {"persona": persona, "nama_persona": p["nama"],
            "detail": detail, "total": round(total, 3)}


def skor_konsensus(h: Hipotesis, noise: float = 0.0,
                   rng: Optional[random.Random] = None) -> Dict[str, Any]:
    """Rata-rata seluruh persona (konsensus dewan juri)."""
    rng = rng or random.Random(0)
    semua = [skor_persona(h, p, noise=noise, rng=rng) for p in PERSONA]
    total = sum(s["total"] for s in semua) / len(semua)
    detail_rata = {k: round(sum(s["detail"][k] for s in semua) / len(semua), 2)
                   for k in KRITERIA}
    return {"hipotesis": h.nama, "skor": round(total, 3),
            "detail": detail_rata, "juri": semua}


# ------------------------------------------------------------------ bracket
def kritik(h: Hipotesis, skor: Dict[str, Any]) -> List[str]:
    """Kritik terstruktur berbasis kriteria terlemah."""
    lemah = sorted(KRITERIA, key=lambda k: skor["detail"][k])
    templat = {
        "kebaruan": ("kebaruan rendah — perbandingan eksplisit dengan hipotesis "
                     "yang sudah ada di literatur belum dilampirkan"),
        "kelayakan": ("kelayakan diragukan — estimasi biaya/waktu/sampel dan "
                      "akses instrumen belum dihitung"),
        "mekanisme": ("mekanisme tidak tajam — jalur kausal 'A -> B' belum "
                      "menyebut mediator dan confounder"),
        "bukti": ("bukti pendukung tipis — data preliminer atau referensi "
                  "terukur masih kurang"),
    }
    return [f"[{lemah[0]}] {templat[lemah[0]]}",
            f"[{lemah[1]}] {templat[lemah[1]]}"]


def turnamen(daftar: List[Hipotesis], seed: int = 42
             ) -> Dict[str, Any]:
    """Sistem gugur: pasangan acak, skor konsensus menentukan pemenang.

    Return: papan skor penuh + riwayat pertandingan + kritik yang kalah.
    """
    if len(daftar) < 2:
        raise ValueError("Turnamen butuh minimal 2 hipotesis")
    rng = random.Random(seed)
    peserta = list(daftar)
    rng.shuffle(peserta)
    riwayat: List[Dict[str, Any]] = []
    babak = 1
    while len(peserta) > 1:
        lolos: List[Hipotesis] = []
        for i in range(0, len(peserta) - 1, 2):
            a, b = peserta[i], peserta[i + 1]
            sa = skor_konsensus(a, rng=rng)
            sb = skor_konsensus(b, rng=rng)
            menang, kalah, sk, sl = (a, b, sa, sb) if sa["skor"] >= sb["skor"] else (b, a, sb, sa)
            riwayat.append({
                "babak": babak, "pertandingan": f"{a.nama} vs {b.nama}",
                "skor": f"{sa['skor']:.2f} : {sb['skor']:.2f}",
                "pemenang": menang.nama, "kritik_yang_kalah": kritik(kalah, sl),
            })
            lolos.append(menang)
        if len(peserta) % 2 == 1:  # bye: peserta terakhir langsung lolos
            lolos.append(peserta[-1])
            riwayat.append({"babak": babak, "pertandingan": f"{peserta[-1].nama} (bye)",
                            "skor": "-", "pemenang": peserta[-1].nama,
                            "kritik_yang_kalah": []})
        peserta = lolos
        babak += 1
    # papan skor akhir
    papan = [skor_konsensus(h, rng=rng) for h in daftar]
    papan.sort(key=lambda s: -s["skor"])
    semua_kritik = [k for r in riwayat for k in r["kritik_yang_kalah"]]
    return {"juara": peserta[0].nama, "papan_skor": papan,
            "riwayat": riwayat, "kritik_terkumpul": semua_kritik}


def laporan_kelemahan(hasil: Dict[str, Any]) -> str:
    """Laporan kelemahan final untuk hipotesis pemenang."""
    baris = [f"# Laporan Peer-Review: juara = {hasil['juara']}", ""]
    baris.append("## Peringkat Akhir")
    for i, s in enumerate(hasil["papan_skor"], 1):
        detail = ", ".join(f"{k}={v}" for k, v in s["detail"].items())
        baris.append(f"{i}. **{s['hipotesis']}** — skor {s['skor']:.2f} ({detail})")
    baris += ["", "## Kritik Terkumpul (untuk perbaikan proposal)"]
    for k in hasil["kritik_terkumpul"]:
        baris.append(f"- {k}")
    return "\n".join(baris) + "\n"


def checklist_review(h: Optional[Hipotesis] = None) -> List[str]:
    """Checklist peer-review standar (siap dipakai agen pengulas)."""
    daftar = [
        "[ ] Klaim utama dinyatakan dalam satu kalimat falsifiable",
        "[ ] Hipotesis nol & alternatif eksplisit",
        "[ ] Ukuran efek + kekuatan statistik (power) dihitung",
        "[ ] Variabel confounder dipetakan & strategi kontrol disebut",
        "[ ] Rencana replikasi independen (dataset/instrumen berbeda)",
        "[ ] Definisi operasional tiap variabel",
        "[ ] Prediksi pembeda: hasil apa yang menggugurkan hipotesis",
        "[ ] Etika, biaya, dan timeline realistis",
    ]
    if h is not None and not h.bukti_awal:
        daftar.insert(1, "[ ] PERINGATAN: belum ada bukti pendukung awal")
    return daftar


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul peer_review (murni, deterministik)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    HIP = [
        Hipotesis("Omega", "Inhibisi X menekan metastasis via jalur Y",
                  bukti_awal=["uji in vitro menunjukkan penurunan 40%",
                              "kohort retrospektif n=300"]),
        Hipotesis("Delta", "Diet Z mengubah mikrobioma usus",
                  bukti_awal=["pilot n=12"]),
        Hipotesis("Sigma", "Medan magnet mempercepat enzim katalase",
                  bukti_awal=[]),
        Hipotesis("Gamma", "Polimorfisme TERT memperpanjang telomer",
                  bukti_awal=["GWAS p<1e-8", "replikasi 3 kohort",
                              "assay in vitro"]),
    ]

    def _t1():
        s = skor_persona(HIP[0], "ketat")
        ok = (all(0.5 <= v <= 5.0 for v in s["detail"].values())
              and 0.5 <= s["total"] <= 5.0
              and abs(sum(PERSONA["ketat"]["bobot"].values()) - 1.0) < 1e-9)
        return ok, f"total={s['total']}, detail={s['detail']}"
    tambah("peer_review.skor_persona", _t1)

    def _t2():
        # persona ketat harus lebih rendah dari optimis utk hipotesis sama
        ketat = skor_persona(HIP[0], "ketat")["total"]
        optimis = skor_persona(HIP[0], "optimis")["total"]
        return ketat < optimis, f"ketat={ketat:.2f} < optimis={optimis:.2f}"
    tambah("peer_review.persona_kalibrasi", _t2)

    def _t3():
        t = turnamen(HIP, seed=42)
        ok = (t["juara"] in {h.nama for h in HIP}
              and len(t["papan_skor"]) == 4
              and t["papan_skor"][0]["skor"] >= t["papan_skor"][-1]["skor"]
              and len(t["riwayat"]) >= 3)
        return ok, f"juara={t['juara']}, {len(t['riwayat'])} pertandingan"
    tambah("peer_review.turnamen", _t3)

    def _t4():
        t = turnamen(HIP, seed=1)
        lap = laporan_kelemahan(t)
        ok = lap.startswith("# Laporan Peer-Review") and "Peringkat Akhir" in lap
        ok = ok and len(t["kritik_terkumpul"]) >= 2
        return ok, f"laporan {len(lap)} byte, {len(t['kritik_terkumpul'])} kritik"
    tambah("peer_review.laporan", _t4)

    def _t5():
        c1 = checklist_review(HIP[2])  # tanpa bukti -> ada peringatan
        c2 = checklist_review(None)
        return (any("PERINGATAN" in c for c in c1) and len(c2) == 8
                and all(c.startswith("[ ]") for c in c2)), f"{len(c1)} item"
    tambah("peer_review.checklist", _t5)

    def _t6():
        # deterministik: seed sama -> juara sama
        t1 = turnamen(HIP, seed=7)["juara"]
        t2 = turnamen(HIP, seed=7)["juara"]
        return t1 == t2, f"juara={t1}"
    tambah("peer_review.deterministik", _t6)
    return hasil

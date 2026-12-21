"""
Kalibrasi Zona Perkembangan Proksimal (ZPD) dinamis.

Rencana Upgrade — Aspek 19 (Hyper-Personalized Adaptive Tutor & Skill Mastery
Coach), Teknik 19.3: Dynamic Zone-of-Proximal-Development Calibration.

- Skala kesulitan latihan 0-1; estimasi kemampuan pebelajar diperbarui
  bergaya Elo (rating + pembaruan K adaptif).
- Probabilitas sukses dimodelkan logistik: p = 1/(1 + exp(-(θ - d)·slope)).
- Pemilihan latihan berikutnya menjaga probabilitas sukses di rentang ZPD
  ideal 0.6-0.8 (menantang namun tercapai).
- Log kurva kesulitan sesi untuk analisis pacing.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

ZPD_BAWAH = 0.6   # batas bawah probabilitas sukses target
ZPD_ATAS = 0.8    # batas atas probabilitas sukses target


@dataclass
class Latihan:
    """Satu butir latihan dengan kesulitan 0-1 dan topiknya."""
    id_latihan: str
    topik: str
    kesulitan: float  # 0.0 (mudah) .. 1.0 (sulit)

    def __post_init__(self) -> None:
        if not 0.0 <= self.kesulitan <= 1.0:
            raise ValueError(f"Kesulitan harus 0-1: {self.kesulitan}")


def prob_sukses(theta: float, d: float, slope: float = 4.0) -> float:
    """Probabilitas sukses model logistik 2-parameter (Rasch-ish)."""
    return 1.0 / (1.0 + math.exp(-(theta - d) * slope))


@dataclass
class PembelajarZPD:
    """Status pebelajar: rating kemampuan + riwayat sesi."""
    nama: str
    theta: float = 0.25          # estimasi kemampuan awal (skala 0-1)
    slope: float = 4.0           # kemiringan kurva logistik
    k_adaptif: float = 0.08      # laju pembaruan Elo
    riwayat: List[Dict[str, Any]] = field(default_factory=list)

    def update(self, latihan: Latihan, benar: bool, waktu_s: float = 0.0
               ) -> float:
        """Pembaruan Elo-ish: θ += K · (hasil − E[hasil]) dengan K adaptif.

        K membesar saat pebelajar baru (sedikit riwayat) dan saat jawaban
        cepat-benar (sinyal kemampuan lebih tinggi dari estimasi).
        """
        e = prob_sukses(self.theta, latihan.kesulitan, self.slope)
        k = self.k_adaptif * (1.5 if len(self.riwayat) < 5 else 1.0)
        if benar and 0 < waktu_s < 20:
            k *= 1.2  # jawaban benar cepat: sinyal lebih kuat
        hasil = 1.0 if benar else 0.0
        self.theta = min(1.0, max(0.0, self.theta + k * (hasil - e)))
        self.riwayat.append({
            "latihan": latihan.id_latihan, "topik": latihan.topik,
            "kesulitan": latihan.kesulitan, "benar": benar,
            "p_diharapkan": round(e, 3), "theta_baru": round(self.theta, 4),
        })
        return self.theta

    def rentang_kesulitan_zpd(self) -> Tuple[float, float]:
        """Rentang kesulitan yang menjaga p(sukses) di [0.6, 0.8].

        Dari p = 1/(1+e^{-(θ-d)s}) diperoleh d = θ + ln(1/p - 1)/s;
        p=0.8 memberi batas kesulitan bawah (lebih mudah), p=0.6 batas atas.
        """
        bawah = self.theta + math.log(1.0 / ZPD_ATAS - 1.0) / self.slope
        atas = self.theta + math.log(1.0 / ZPD_BAWAH - 1.0) / self.slope
        return (round(min(1.0, max(0.0, bawah)), 4),
                round(min(1.0, max(0.0, atas)), 4))


def pilih_latihan(pebelajar: PembelajarZPD, bank: List[Latihan],
                  rng: Optional[random.Random] = None
                  ) -> Optional[Latihan]:
    """Pilih latihan berikutnya yang probabilitas suksesnya 0.6-0.8.

    Bila tidak ada yang pas persis, ambil yang paling dekat ke tengah ZPD,
    lalu beri sedikit eksplorasi acak antar kandidat terdekat.
    """
    if not bank:
        return None
    rng = rng or random.Random()
    target_p = (ZPD_BAWAH + ZPD_ATAS) / 2.0
    kandidat = [(abs(prob_sukses(pebelajar.theta, l.kesulitan,
                                 pebelajar.slope) - target_p), l) for l in bank]
    kandidat.sort(key=lambda t: t[0])
    # eksplorasi di antara 3 terdekat agar sesi tidak monoton
    pilihan = rng.choice([l for _d, l in kandidat[:min(3, len(kandidat))]])
    return pilihan


def kurva_kesulitan_sesi(pebelajar: PembelajarZPD) -> Dict[str, Any]:
    """Log kurva kesulitan + probabilitas harapan per butir untuk analisis."""
    if not pebelajar.riwayat:
        return {"jumlah": 0, "rata_kesulitan": 0.0, "tren": 0.0, "kurva": []}
    kes = [r["kesulitan"] for r in pebelajar.riwayat]
    benar = [r["benar"] for r in pebelajar.riwayat]
    # tren = kemiringan regresi linear sederhana atas indeks butir
    n = len(kes)
    rata_i = (n - 1) / 2.0
    rata_k = sum(kes) / n
    pembilang = sum((i - rata_i) * (k - rata_k) for i, k in enumerate(kes))
    penyebut = sum((i - rata_i) ** 2 for i in range(n)) or 1.0
    tren = pembilang / penyebut
    return {
        "jumlah": n,
        "rata_kesulitan": round(rata_k, 4),
        "akurasi": round(sum(benar) / n, 3),
        "tren_kesulitan": round(tren, 5),
        "theta": round(pebelajar.theta, 4),
        "kurva": [{"i": i, "d": r["kesulitan"], "benar": r["benar"],
                   "p_harap": r["p_diharapkan"]}
                  for i, r in enumerate(pebelajar.riwayat)],
    }


def sesi_simulasi(bank: List[Latihan], jumlah: int = 12,
                  benar_dari_theta: Optional[float] = None,
                  seed: int = 42) -> Dict[str, Any]:
    """Jalankan sesi simulasi (agen pebelajar stokastik) untuk uji end-to-end.

    Benar_dari_theta: fungsi pebelajar simulasi (None -> pakai p nyata + noise).
    """
    rng = random.Random(seed)
    pb = PembelajarZPD("simulasi")
    pilihan_riwayat: List[str] = []
    for _ in range(jumlah):
        l = pilih_latihan(pb, bank, rng=rng)
        if l is None:
            break
        p = prob_sukses(pb.theta, l.kesulitan, pb.slope)
        benar = rng.random() < (benar_dari_theta(pb.theta) if benar_dari_theta else p)
        pb.update(l, benar, waktu_s=rng.uniform(8, 40))
        pilihan_riwayat.append(l.id_latihan)
    return {"kurva": kurva_kesulitan_sesi(pb), "butir": pilihan_riwayat,
            "theta_akhir": round(pb.theta, 4)}


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul zpd (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    BANK = [Latihan(f"L{i}", "aljabar", i / 10.0) for i in range(10)]

    def _t1():
        # theta = d -> p = 0.5 ; theta > d -> p besar
        p1 = prob_sukses(0.5, 0.5)
        p2 = prob_sukses(0.7, 0.3)
        return abs(p1 - 0.5) < 1e-12 and p2 > 0.8, f"p(θ=d)={p1}, p(θ>d)={p2:.3f}"
    tambah("zpd.prob_sukses", _t1)

    def _t2():
        pb = PembelajarZPD("andi", theta=0.5)
        bawah, atas = pb.rentang_kesulitan_zpd()
        # p pada batas bawah ~0.8 (mudah), batas atas ~0.6 (menantang)
        p_bawah = prob_sukses(0.5, bawah, pb.slope)
        p_atas = prob_sukses(0.5, atas, pb.slope)
        ok = (abs(p_bawah - 0.8) < 1e-3 and abs(p_atas - 0.6) < 1e-3
              and 0 <= bawah <= atas <= 1)
        return ok, f"ZPD kesulitan [{bawah:.3f}, {atas:.3f}], p=[{p_bawah:.3f}, {p_atas:.3f}]"
    tambah("zpd.rentang_zpd", _t2)

    def _t3():
        # jawaban benar menaikkan theta; salah menurunkan
        pb1 = PembelajarZPD("a", theta=0.5)
        pb1.update(Latihan("x", "t", 0.5), True, waktu_s=15)
        pb2 = PembelajarZPD("b", theta=0.5)
        pb2.update(Latihan("x", "t", 0.5), False, waktu_s=30)
        return pb1.theta > 0.5 > pb2.theta, \
            f"benar->θ={pb1.theta:.3f}, salah->θ={pb2.theta:.3f}"
    tambah("zpd.update_elo", _t3)

    def _t4():
        # pemilihan latihan: p sukses terpilih berada di 0.55-0.85 (ZPD)
        pb = PembelajarZPD("cici", theta=0.4)
        rng = random.Random(0)
        dalam_zona = 0
        for _ in range(30):
            l = pilih_latihan(pb, BANK, rng=rng)
            p = prob_sukses(pb.theta, l.kesulitan, pb.slope)
            if 0.55 <= p <= 0.85:
                dalam_zona += 1
        return dalam_zona >= 27, f"{dalam_zona}/30 pilihan dalam ZPD"
    tambah("zpd.pilih_latihan", _t4)

    def _t5():
        # pebelajar kuat (theta tinggi) mendapat latihan lebih sulit
        pb_lemah = PembelajarZPD("lemah", theta=0.1)
        pb_kuat = PembelajarZPD("kuat", theta=0.8)
        rng = random.Random(1)
        d_lemah = sum(pilih_latihan(pb_lemah, BANK, rng=rng).kesulitan
                      for _ in range(10)) / 10
        d_kuat = sum(pilih_latihan(pb_kuat, BANK, rng=rng).kesulitan
                     for _ in range(10)) / 10
        return d_kuat > d_lemah + 0.1, f"rata d: lemah={d_lemah:.2f} < kuat={d_kuat:.2f}"
    tambah("zpd.adaptif_kemampuan", _t5)

    def _t6():
        out = sesi_simulasi(BANK, jumlah=15, seed=3)
        k = out["kurva"]
        ok = (k["jumlah"] == 15 and 0 <= k["akurasi"] <= 1
              and 0 <= out["theta_akhir"] <= 1 and len(k["kurva"]) == 15)
        return ok, f"n={k['jumlah']}, akurasi={k['akurasi']}, θakhir={out['theta_akhir']}"
    tambah("zpd.sesi_simulasi", _t6)

    def _t7():
        try:
            Latihan("buruk", "t", 1.5)
            return False, "kesulitan 1.5 seharusnya ditolak"
        except ValueError:
            return True, "kesulitan di luar 0-1 ditolak"
    tambah("zpd.validasi_kesulitan", _t7)
    return hasil

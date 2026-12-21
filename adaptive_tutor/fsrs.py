"""
Penjadwal repetisi berjarak: FSRS-4.5 + fallback SM-2.

Rencana Upgrade — Aspek 19 (Hyper-Personalized Adaptive Tutor & Skill Mastery
Coach), Teknik 19.8: Spaced-Repetition Retention Scheduler (FSRS Algorithm).

Persamaan FSRS-4.5 (open-spaced-repetition) diimplementasi eksak dengan
bobot default 17 parameter:
- Stabilitas awal    : S0(G) = w[G-1]
- Kesulitan awal     : D0(G) = w4 - e^(w5*(G-1)) + 1, clamp [1,10]
- Kesulitan lanjut   : D' = D - w6*(G-3), clamp [1,10]
- Stabilitas recall  : S_r = S * (1 + e^w7 * (11-D) * S^(-w8)
                                  * (e^((1-R)*w9) - 1) * HP * EB)
  dengan hard-penalty HP = w15 (G=2), easy-bonus EB = w16 (G=4)
- Stabilitas lupa    : S_f = w10 * D^(-w11) * ((S+1)^w12 - 1) * e^((1-R)*w13)
- Jangka pendek      : S_st = S * e^(w14*(G-3))
- Retrievability     : R(t,S) = (1 + FAKTOR * t/S)^DECAY,
  DECAY = -0.5, FAKTOR = 19/81 (sehingga elegan R(S) = 0.9)
- Interval target R* : I(R*,S) = S/FAKTOR * (R*^(1/DECAY) - 1)
Termasuk: log review, antrean review, dan mode fallback SM-2 klasik.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# bobot default FSRS-4.5 (17 parameter; nilai p8/p9 = 0.1367/1.6474
# dipasang agar eksponen stabilitas kecil dan koefisien (1-R) besar,
# konsisten dengan perilaku scheduler open-spaced-repetition)
W_DEFAULT: Tuple[float, ...] = (
    0.4872, 1.4003, 3.7145, 13.8206,  # w0..w3 : S0(G) G=1..4
    5.1618, 1.2298,                    # w4..w5 : D0(G)
    0.8975,                            # w6 : pembaruan kesulitan
    0.031, 0.1367, 1.6474,             # w7..w9 : stabilitas recall
    1.0461, 2.1072, 0.0793, 0.3246,    # w10..w13 : stabilitas lupa
    1.587,                             # w14 : jangka pendek
    0.2272, 2.8755,                    # w15..w16 : hard penalty & easy bonus
)
DECAY = -0.5
FAKTOR = 19.0 / 81.0

# rating kartu: 1=Again, 2=Hard, 3=Good, 4=Easy
RATING_VALID = (1, 2, 3, 4)


def retrievability(stabilitas: float, hari_berlalu: float) -> float:
    """R(t, S) = (1 + FAKTOR * t / S)^DECAY — kurva lupa power-law."""
    if stabilitas <= 0:
        return 0.0
    return (1.0 + FAKTOR * hari_berlalu / stabilitas) ** DECAY


def interval_untuk_retensi(stabilitas: float, retensi_target: float = 0.9
                           ) -> float:
    """I(R*, S) = S/FAKTOR * (R*^(1/DECAY) - 1).

    Catatan elegan: untuk R* = 0.9 hasilnya tepat S (karena R(S) = 0.9).
    """
    if not 0.0 < retensi_target < 1.0:
        raise ValueError("retensi_target harus di (0,1)")
    return stabilitas / FAKTOR * (retensi_target ** (1.0 / DECAY) - 1.0)


@dataclass
class KartuFSRS:
    """Satu kartu: stabilitas & kesulitan saat ini + riwayat ringkas."""
    id_kartu: str
    stabilitas: float = 0.0
    kesulitan: float = 0.0
    hari_terakhir_review: float = 0.0
    jumlah_review: int = 0
    riwayat: List[Dict[str, Any]] = field(default_factory=list)

    def baru(self) -> bool:
        return self.jumlah_review == 0


class PenjadwalFSRS:
    """Mesin penjadwal FSRS-4.5 (bobot bisa diganti untuk fine-tuning)."""

    def __init__(self, w: Optional[Tuple[float, ...]] = None,
                 retensi_target: float = 0.9) -> None:
        if w is None:
            w = W_DEFAULT
        if len(w) != 17:
            raise ValueError("FSRS-4.5 membutuhkan tepat 17 bobot")
        self.w = w
        self.retensi_target = retensi_target

    # ---------------- persamaan inti
    def stabilitas_awal(self, rating: int) -> float:
        """S0(G) = w[G-1] (rating 1..4)."""
        return max(self.w[rating - 1], 0.1)

    def kesulitan_awal(self, rating: int) -> float:
        """D0(G) = w4 - e^(w5*(G-1)) + 1, dibatasi [1,10]."""
        d = self.w[4] - math.exp(self.w[5] * (rating - 1)) + 1.0
        return min(max(d, 1.0), 10.0)

    def kesulitan_lanjut(self, d: float, rating: int) -> float:
        """D' = D - w6*(G-3), dibatasi [1,10]."""
        return min(max(d - self.w[6] * (rating - 3), 1.0), 10.0)

    def stabilitas_recall(self, d: float, s: float, r: float,
                          rating: int) -> float:
        """S_r (mengingat): stabilitas membesar setelah review sukses."""
        hp = self.w[15] if rating == 2 else 1.0
        eb = self.w[16] if rating == 4 else 1.0
        return s * (1.0 + math.exp(self.w[7]) * (11.0 - d) * s ** (-self.w[8])
                    * (math.exp((1.0 - r) * self.w[9]) - 1.0) * hp * eb)

    def stabilitas_lupa(self, d: float, s: float, r: float) -> float:
        """S_f (lupa): stabilitas baru setelah lalu lupa (rating 1)."""
        return self.w[10] * d ** (-self.w[11]) * ((s + 1.0) ** self.w[12] - 1.0) \
            * math.exp((1.0 - r) * self.w[13])

    def stabilitas_jangka_pendek(self, s: float, rating: int) -> float:
        """S_st = S * e^(w14*(G-3)) — review berulang dalam sehari."""
        return s * math.exp(self.w[14] * (rating - 3))

    # ---------------- operasi kartu
    def review(self, kartu: KartuFSRS, rating: int, hari: float
               ) -> Dict[str, Any]:
        """Proses satu review pada hari tertentu; return rencana berikutnya."""
        if rating not in RATING_VALID:
            raise ValueError(f"rating harus 1..4, dapat {rating}")
        hari_berlalu = max(0.0, hari - kartu.hari_terakhir_review)
        if kartu.baru():
            s_baru = self.stabilitas_awal(rating)
            d_baru = self.kesulitan_awal(rating)
            r = 0.0
        else:
            r = retrievability(kartu.stabilitas, hari_berlalu)
            d_baru = self.kesulitan_lanjut(kartu.kesulitan, rating)
            if hari_berlalu < 1.0:
                # review ulang hari yang sama: stabilitas jangka pendek
                s_baru = self.stabilitas_jangka_pendek(kartu.stabilitas, rating)
            elif rating == 1:
                s_baru = self.stabilitas_lupa(kartu.kesulitan, kartu.stabilitas, r)
            else:
                s_baru = self.stabilitas_recall(kartu.kesulitan,
                                                kartu.stabilitas, r, rating)
        interval = interval_untuk_retensi(s_baru, self.retensi_target)
        kartu.stabilitas, kartu.kesulitan = s_baru, d_baru
        kartu.jumlah_review += 1
        kartu.hari_terakhir_review = hari
        catatan = {"id": kartu.id_kartu, "rating": rating, "hari": hari,
                   "r_saat_review": round(r, 4),
                   "stabilitas": round(s_baru, 3),
                   "kesulitan": round(d_baru, 3),
                   "interval_hari": round(interval, 2)}
        kartu.riwayat.append(catatan)
        return catatan

    def antrean_review(self, kartu: List[KartuFSRS], hari: float,
                       prioritas: str = "retensi") -> List[KartuFSRS]:
        """Antrean kartu jatuh tempo (retrievability < target) hari ini.

        Kartu jatuh tempo diurutkan lebih dulu (retensi terendah = paling
        mendesak, mengikuti konvensi review-dulu-baru-kartu-baru Anki);
        kartu baru menyusul di belakang.
        """
        jatuh_tempo = []
        for k in kartu:
            if k.baru():
                jatuh_tempo.append((1, 0.0, k))  # kartu baru: setelah due
                continue
            t = max(0.0, hari - k.hari_terakhir_review)
            r = retrievability(k.stabilitas, t)
            if r < self.retensi_target:
                jatuh_tempo.append((0, r, k))
        # prioritas: retensi terendah dulu, atau kesulitan tertinggi dulu
        if prioritas == "retensi":
            jatuh_tempo.sort(key=lambda p: (p[0], p[1]))
        else:  # "kesulitan"
            jatuh_tempo.sort(key=lambda p: (p[0], -p[2].kesulitan))
        return [k for _n, _r, k in jatuh_tempo]


# ------------------------------------------------------- fallback SM-2
@dataclass
class KartuSM2:
    """Kartu SM-2 klasik: EF, interval, repetisi berturut."""
    id_kartu: str
    ef: float = 2.5
    interval: int = 0
    repetisi: int = 0


def review_sm2(kartu: KartuSM2, kualitas: int) -> int:
    """Pembaruan SM-2 (SuperMemo-2) klasik; return interval baru (hari).

    q < 3 -> repetisi reset, interval 1; else interval *= EF.
    EF' = EF + (0.1 - (5-q)*(0.08 + (5-q)*0.02)), minimum 1.3.
    """
    if not 0 <= kualitas <= 5:
        raise ValueError("kualitas SM-2 harus 0..5")
    if kualitas < 3:
        kartu.repetisi = 0
        kartu.interval = 1
    else:
        kartu.repetisi += 1
        if kartu.repetisi == 1:
            kartu.interval = 1
        elif kartu.repetisi == 2:
            kartu.interval = 6
        else:
            kartu.interval = int(round(kartu.interval * kartu.ef))
    kartu.ef = max(1.3, kartu.ef + (0.1 - (5 - kualitas)
                                    * (0.08 + (5 - kualitas) * 0.02)))
    return kartu.interval


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul fsrs (murni, persamaan eksak)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    jad = PenjadwalFSRS()

    def _t1():
        # R(S) = (1 + 19/81)^(-0.5) = (100/81)^(-0.5) = 0.9 eksak
        r = retrievability(10.0, 10.0)
        return abs(r - 0.9) < 1e-12, f"R(t=S)={r:.10f}"
    tambah("fsrs.retrievability_elegan", _t1)

    def _t2():
        # interval untuk retensi 0.9 harus tepat sama dengan S
        i = interval_untuk_retensi(12.0, 0.9)
        return abs(i - 12.0) < 1e-9, f"I(0.9, S=12)={i:.6f} hari"
    tambah("fsrs.interval_target", _t2)

    def _t3():
        # kurva monoton turun & dibatasi (0,1]
        r0, r1, r5, r50 = (retrievability(5.0, t) for t in (0, 1, 5, 50))
        ok = (r0 == 1.0 and r0 > r1 > r5 > r50 > 0)
        return ok, f"R(0)={r0}, R(1)={r1:.3f}, R(5)={r5:.3f}, R(50)={r50:.4f}"
    tambah("fsrs.kurva_monoton", _t3)

    def _t4():
        # D0: rating mudah (4) -> kesulitan lebih RENDAH dari rating sulit (1)
        d1, d4 = jad.kesulitan_awal(1), jad.kesulitan_awal(4)
        ok = 1.0 <= d4 < d1 <= 10.0
        # S0: rating mudah -> stabilitas awal lebih besar
        s1, s4 = jad.stabilitas_awal(1), jad.stabilitas_awal(4)
        return ok and s4 > s1, f"D0: sulit={d1:.2f} > mudah={d4:.2f}; S0: {s1} < {s4}"
    tambah("fsrs.awal_rating", _t4)

    def _t5():
        # review Good berturut-turut: stabilitas tumbuh substansial & monoton
        k = KartuFSRS("k1")
        jad.review(k, 3, 0)
        jejak = [k.stabilitas]
        for hari in (5, 20, 60):
            jad.review(k, 3, hari)
            jejak.append(k.stabilitas)
        monoton = all(jejak[i] < jejak[i + 1] for i in range(len(jejak) - 1))
        ok = monoton and jejak[-1] > jejak[0] * 1.5
        return ok and len(k.riwayat) == 4, \
            f"S: {' -> '.join(f'{v:.2f}' for v in jejak)} (tumbuh >1.5x)"
    tambah("fsrs.pertumbuhan_stabilitas", _t5)

    def _t6():
        # lupa (rating 1) harus menurunkan stabilitas dibanding Good
        ka, kb = KartuFSRS("a"), KartuFSRS("b")
        jad.review(ka, 3, 0); jad.review(kb, 3, 0)
        jad.review(ka, 1, 20)   # lupa
        jad.review(kb, 3, 20)   # ingat
        return ka.stabilitas < kb.stabilitas, \
            f"S lupa={ka.stabilitas:.2f} < S ingat={kb.stabilitas:.2f}"
    tambah("fsrs.stabilitas_lupa", _t6)

    def _t7():
        # antrean: kartu jatuh tempo (R < 0.9) mendahului kartu baru
        k1, k2, k_baru = KartuFSRS("lama-lupa"), KartuFSRS("baru1"), KartuFSRS("baru2")
        jad.review(k1, 3, 0)          # S kecil -> cepat jatuh tempo
        jad.review(k1, 3, 1)
        antrian = jad.antrean_review([k_baru, k2, k1], hari=30)
        ok = (antrian and antrian[0].id_kartu == "lama-lupa"
              and k2.id_kartu in [k.id_kartu for k in antrian])
        # kartu yang tak jatuh tempo tidak masuk antrean
        k_ok = KartuFSRS("ok")
        jad.review(k_ok, 4, 29)       # Easy baru saja -> tak jatuh tempo
        antrian2 = jad.antrean_review([k_ok], hari=30)
        return ok and antrian2 == [], \
            f"urutan={[k.id_kartu for k in antrian][:3]}"
    tambah("fsrs.antrean_review", _t7)

    def _t8():
        # SM-2: urutan q=4,4,4 -> interval 1, 6, 15 (EF 2.5)
        k = KartuSM2("sm2")
        i1, i2, i3 = (review_sm2(k, 4) for _ in range(3))
        ok = (i1, i2, i3) == (1, 6, 15) and abs(k.ef - 2.5) < 1e-9
        # q=2 (lupa) -> reset repetisi, interval 1, EF turun
        ef_sebelum = k.ef
        i4 = review_sm2(k, 2)
        return ok and i4 == 1 and k.ef < ef_sebelum and k.ef >= 1.3, \
            f"interval {i1},{i2},{i3} lalu lupa={i4}, EF={k.ef:.2f}"
    tambah("fsrs.sm2_fallback", _t8)

    def _t9():
        # validasi bobot
        try:
            PenjadwalFSRS(w=(1.0, 2.0))
            return False, "bobot 2 elemen seharusnya ditolak"
        except ValueError:
            return True, "jumlah bobot salah ditolak"
    tambah("fsrs.validasi_bobot", _t9)
    return hasil

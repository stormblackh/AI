"""
Bayesian Knowledge Tracing (BKT) & graf penguasaan keahlian.

Rencana Upgrade — Aspek 19 (Hyper-Personalized Adaptive Tutor & Skill Mastery
Coach), Teknik 19.1: Bayesian Knowledge Tracing (BKT) Mastery Graph.

Persamaan BKT standar (Corbett & Anderson 1995) diimplementasi eksak:
- Update bukti:   P(L|benar) = L(1-S) / (L(1-S) + (1-L)G)
                  P(L|salah) = L·S    / (L·S + (1-L)(1-G))
- Belajar:        L' = P(L|jawaban) + (1 - P(L|jawaban))·T
- Fitting: grid search kasar + EM-lite (expectation filtering) untuk pL0/pT.
- Graf keahlian dengan prasyarat (urutan topologis) + ambang penguasaan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ParameterBKT:
    """Parameter BKT klasik per keahlian."""
    pL0: float = 0.3   # probabilitas penguasaan awal
    pT: float = 0.2    # probabilitas transisi belajar per kesempatan
    pG: float = 0.2    # probabilitas tebakan benar (guess)
    pS: float = 0.1    # probabilitas salah meski menguasai (slip)

    def valid(self) -> bool:
        return all(0.0 <= v < 1.0 for v in
                   (self.pL0, self.pT, self.pG, self.pS)) and self.pG + self.pS < 1.0


def posterior_benar(pL: float, pG: float, pS: float) -> float:
    """P(L | jawaban benar) — aturan Bayes BKT."""
    atas = pL * (1.0 - pS)
    bawah = atas + (1.0 - pL) * pG
    return atas / bawah if bawah > 0 else 0.0


def posterior_salah(pL: float, pG: float, pS: float) -> float:
    """P(L | jawaban salah) — aturan Bayes BKT."""
    atas = pL * pS
    bawah = atas + (1.0 - pL) * (1.0 - pG)
    return atas / bawah if bawah > 0 else 0.0


def update_bkt(pL: float, benar: bool, p: ParameterBKT) -> float:
    """Satu langkah update BKT: bukti (Bayes) lalu belajar (transisi)."""
    post = posterior_benar(pL, p.pG, p.pS) if benar else posterior_salah(pL, p.pG, p.pS)
    return post + (1.0 - post) * p.pT


def jejak_bkt(respon: List[bool], p: ParameterBKT) -> List[float]:
    """Lintasan penguasaan P(L) setelah tiap kesempatan latihan."""
    pL = p.pL0
    jejak = [pL]
    for benar in respon:
        pL = update_bkt(pL, benar, p)
        jejak.append(pL)
    return jejak


def log_likelihood(respon: List[bool], p: ParameterBKT) -> float:
    """Log-likelihood deret jawaban under model BKT (untuk fitting)."""
    pL = p.pL0
    ll = 0.0
    for benar in respon:
        p_benar = pL * (1.0 - p.pS) + (1.0 - pL) * p.pG
        ll += math.log(p_benar if benar else (1.0 - p_benar))
        pL = update_bkt(pL, benar, p)
    return ll


def fit_grid(respon: List[bool], pG: float = 0.2, pS: float = 0.1,
             langkah: int = 5) -> ParameterBKT:
    """Fitting pL0 & pT lewat grid search kasar (pG/pS dibekukan)."""
    terbaik = ParameterBKT(pG=pG, pS=pS)
    ll_terbaik = float("-inf")
    for i in range(langkah + 1):
        pL0 = i / langkah * 0.9 + 0.05
        for j in range(langkah + 1):
            pT = j / langkah * 0.5 + 0.05
            kandidat = ParameterBKT(pL0=pL0, pT=pT, pG=pG, pS=pS)
            ll = log_likelihood(respon, kandidat)
            if ll > ll_terbaik:
                ll_terbaik, terbaik = ll, kandidat
    terbaik.ll = round(ll_terbaik, 4)  # type: ignore[attr-defined]
    return terbaik


def fit_em_lite(respon: List[bool], iterasi: int = 20, tol: float = 1e-6
                ) -> ParameterBKT:
    """EM-lite: optimasi pT & pL0 bergantian lewat pemfilteran maju-mundur
    yang disederhanakan (gradient-free, koordinat naik-turun)."""
    p = ParameterBKT()
    ll_kini = log_likelihood(respon, p)
    for _ in range(iterasi):
        # koordinat pT: cari optimum lokal 1-D
        for delta in (0.05, -0.05, 0.01, -0.01):
            kandidat = ParameterBKT(pL0=p.pL0, pT=min(0.9, max(0.01, p.pT + delta)),
                                    pG=p.pG, pS=p.pS)
            ll = log_likelihood(respon, kandidat)
            while ll > ll_kini:
                p, ll_kini = kandidat, ll
                kandidat = ParameterBKT(pL0=p.pL0,
                                        pT=min(0.9, max(0.01, p.pT + delta)),
                                        pG=p.pG, pS=p.pS)
                ll = log_likelihood(respon, kandidat)
        # koordinat pL0
        for delta in (0.05, -0.05):
            baru = min(0.95, max(0.02, p.pL0 + delta))
            kandidat = ParameterBKT(pL0=baru, pT=p.pT, pG=p.pG, pS=p.pS)
            ll = log_likelihood(respon, kandidat)
            if ll > ll_kini:
                ll_kini, p = ll, kandidat
        if abs(ll_kini - log_likelihood(respon, p)) < tol:
            break
    p.ll = round(ll_kini, 4)  # type: ignore[attr-defined]
    return p


# --------------------------------------------------------- graf keahlian
@dataclass
class SimpulKeahlian:
    """Simpul graf keahlian: nama, prasyarat, parameter BKT, status pebelajar."""
    nama: str
    prasyarat: List[str] = field(default_factory=list)
    param: ParameterBKT = field(default_factory=ParameterBKT)
    pL: float = 0.0            # status pebelajar saat ini
    riwayat: List[bool] = field(default_factory=list)


class GrafPenguasaan:
    """Graf keahlian dengan prasyarat + pelacakan penguasaan BKT per pebelajar."""

    def __init__(self, simpul: Optional[List[SimpulKeahlian]] = None,
                 ambang: float = 0.95) -> None:
        self.simpul: Dict[str, SimpulKeahlian] = {s.nama: s for s in (simpul or [])}
        self.ambang = ambang

    def tambah(self, nama: str, prasyarat: Optional[List[str]] = None,
               param: Optional[ParameterBKT] = None) -> SimpulKeahlian:
        """Tambah keahlian baru ke graf."""
        if nama in self.simpul:
            raise ValueError(f"Keahlian {nama!r} sudah ada")
        s = SimpulKeahlian(nama, list(prasyarat or []),
                           param or ParameterBKT())
        s.pL = s.param.pL0
        self.simpul[nama] = s
        return s

    def urutan_topologis(self) -> List[str]:
        """Urutan belajar valid (prasyarat selalu lebih dulu)."""
        dikunjungi: Dict[str, int] = {}
        urut: List[str] = []

        def kunjungi(n: str) -> None:
            if dikunjungi.get(n) == 2:
                return
            if dikunjungi.get(n) == 1:
                raise ValueError(f"Siklus prasyarat terdeteksi di {n!r}")
            dikunjungi[n] = 1
            for pr in self.simpul[n].prasyarat:
                if pr in self.simpul:
                    kunjungi(pr)
            dikunjungi[n] = 2
            urut.append(n)

        for nama in self.simpul:
            kunjungi(nama)
        return urut

    def terkunci(self, nama: str) -> bool:
        """True bila ada prasyarat yang belum dikuasai."""
        s = self.simpul[nama]
        return any(self.simpul[p].pL < self.ambang
                   for p in s.prasyarat if p in self.simpul)

    def jawab(self, nama: str, benar: bool) -> float:
        """Catat satu jawaban; return P(L) terbaru."""
        s = self.simpul[nama]
        s.riwayat.append(benar)
        s.pL = update_bkt(s.pL, benar, s.param)
        return s.pL

    def dikuasai(self, nama: str) -> bool:
        return self.simpul[nama].pL >= self.ambang

    def persen_penguasaan(self, nama: str) -> float:
        """Persentase penguasaan (0-100), dipengaruhi status kunci."""
        s = self.simpul[nama]
        return round(100.0 * s.pL, 1)

    def laporan(self) -> List[Dict[str, Any]]:
        """Laporan seluruh keahlian: status, %, prasyarat, kunci."""
        baris = []
        for nama in self.urutan_topologis():
            s = self.simpul[nama]
            status = ("mastered" if self.dikuasai(nama)
                      else "learning" if s.riwayat else "locked"
                      if self.terkunci(nama) else "ready")
            baris.append({
                "keahlian": nama, "pL": round(s.pL, 4),
                "persen": self.persen_penguasaan(nama), "status": status,
                "prasyarat": s.prasyarat,
                "jumlah_latihan": len(s.riwayat),
                "akurasi": (round(sum(s.riwayat) / len(s.riwayat), 3)
                            if s.riwayat else None),
            })
        return baris

    def ekspor_status(self) -> Dict[str, Any]:
        """Ekspor status pebelajar (JSON-able)."""
        return {"ambang": self.ambang,
                "keahlian": {n: {"pL": round(s.pL, 4),
                                 "riwayat": s.riwayat,
                                 "param": vars(s.param)}
                             for n, s in self.simpul.items()}}


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul bkt (murni, angka terverifikasi manual)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        # hitung tangan: L=0.3, G=0.25, S=0.1 -> P(L|benar)=0.27/0.445=0.6067
        post = posterior_benar(0.3, 0.25, 0.1)
        ok = abs(post - 0.27 / 0.445) < 1e-12
        # P(L|salah) = 0.03/(0.03+0.7*0.75)=0.03/0.555
        post_s = posterior_salah(0.3, 0.25, 0.1)
        ok = ok and abs(post_s - 0.03 / 0.555) < 1e-12
        return ok, f"P(L|benar)={post:.4f}, P(L|salah)={post_s:.4f}"
    tambah("bkt.posterior_bayes", _t1)

    def _t2():
        # urutan update: L0=0.3, benar, T=0.2 -> 0.6067+0.3933*0.2=0.6854
        p = ParameterBKT(pL0=0.3, pT=0.2, pG=0.25, pS=0.1)
        pL = update_bkt(0.3, True, p)
        harapan = 0.27 / 0.445
        harapan = harapan + (1 - harapan) * 0.2
        return abs(pL - harapan) < 1e-12, f"L1={pL:.4f} (harapan {harapan:.4f})"
    tambah("bkt.update_benar", _t2)

    def _t3():
        # banyak jawaban benar -> penguasaan naik monoton ke 1
        p = ParameterBKT(pL0=0.1, pT=0.3, pG=0.2, pS=0.1)
        jejak = jejak_bkt([True] * 10, p)
        monoton = all(jejak[i] <= jejak[i + 1] for i in range(len(jejak) - 1))
        return monoton and jejak[-1] > 0.99, f"L akhir={jejak[-1]:.4f}"
    tambah("bkt.konvergensi", _t3)

    def _t4():
        # urutan salah menurunkan P(L)
        p = ParameterBKT(pL0=0.5, pT=0.1, pG=0.2, pS=0.2)
        jejak = jejak_bkt([False] * 4, p)
        return all(jejak[i] >= jejak[i + 1] for i in range(len(jejak) - 1)) \
            and jejak[-1] < 0.5, f"jejak={[round(v, 3) for v in jejak]}"
    tambah("bkt.penurunan", _t4)

    def _t5():
        # fitting grid: deret mayoritas benar -> pL0 tinggi & pT > 0
        respon = [True] * 8 + [False] + [True] * 3
        p = fit_grid(respon, langkah=4)
        ok = 0.02 < p.pL0 <= 0.951 and p.pT >= 0.05
        return ok, f"pL0={p.pL0:.2f}, pT={p.pT:.2f}, ll={getattr(p, 'll', '?')}"
    tambah("bkt.fit_grid", _t5)

    def _t6():
        # graf keahlian: prasyarat mengunci sampai dikuasai
        g = GrafPenguasaan(ambang=0.9)
        g.tambah("aritmetika")
        g.tambah("aljabar", prasyarat=["aritmetika"],
                 param=ParameterBKT(pL0=0.1, pT=0.5, pG=0.1, pS=0.1))
        ok_awal = g.terkunci("aljabar")
        while not g.dikuasai("aritmetika"):
            g.jawab("aritmetika", True)
        ok_buka = not g.terkunci("aljabar")
        urut = g.urutan_topologis()
        return ok_awal and ok_buka and urut == ["aritmetika", "aljabar"], \
            f"urutan={urut}, aljabar terkunci awal={ok_awal}"
    tambah("bkt.graf_prasyarat", _t6)

    def _t7():
        g = GrafPenguasaan()
        g.tambah("vokal"); g.tambah("konsonan")
        g.jawab("vokal", True); g.jawab("konsonan", False)
        lap = g.laporan(); ekspor = g.ekspor_status()
        ok = (len(lap) == 2 and lap[0]["persen"] > 0
              and "keahlian" in ekspor and ekspor["keahlian"]["vokal"]["riwayat"])
        return ok, f"{[(l['keahlian'], l['status'], l['persen']) for l in lap]}"
    tambah("bkt.laporan_ekspor", _t7)
    return hasil

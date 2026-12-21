"""
Monitor Beban Kognitif & Penjadwalan Irama Belajar.

Rencana Upgrade — Aspek 19 (Hyper-Personalized Adaptive Tutor & Skill
Mastery Coach), Teknik 19.12: Cognitive Load & Pacing Monitor.

- ``SinyalBeban`` + ``estimasi_beban``: gabungkan empat sinyal sesi —
  tren waktu-per-butir (kemiringan regresi linear), rentetan kesalahan
  di akhir sesi, laju permintaan petunjuk, dan panjang sesi — menjadi
  skor beban 0..1 via aturan berbobot, diklasifikasikan HIGH/MED/LOW
  lengkap dengan daftar aturan yang terpicu dan rekomendasi tindakan.
- ``MikroChunker``: pemecah materi padat menjadi potongan mikro — tiap
  potongan maksimal 1 konsep + 1 contoh + 1 soal cek pemahaman.
- ``jadwal_jeda``: penjadwal istirahat pomodoro-lite dengan kurva
  kelelahan — blok kerja tetap namun durasi jeda memanjang setiap
  siklus; beban HIGH memperpendek blok kerja dan memperpanjang jeda.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["SinyalBeban", "estimasi_beban", "PotonganMikro", "MikroChunker",
           "jadwal_jeda", "SMOKE"]

# ------------------------------------------------- Teknik 19.12: beban

@dataclass
class SinyalBeban:
    """Sinyal sesi belajar sebagai masalah estimator beban."""

    durasi_per_butir: List[float]      # detik per butir, berurutan
    benar: List[bool]                  # hasil per butir
    permintaan_petunjuk: int = 0       # jumlah hint yang diminta
    durasi_sesi_menit: float = 0.0     # panjang sesi berjalan


def _kemiringan(nilai: List[float]) -> float:
    """Kemiringan regresi linear sederhana y terhadap indeks butir."""
    n = len(nilai)
    if n < 2:
        return 0.0
    rata_i = (n - 1) / 2.0
    rata_y = sum(nilai) / n
    pembilang = sum((i - rata_i) * (y - rata_y)
                    for i, y in enumerate(nilai))
    penyebut = sum((i - rata_i) ** 2 for i in range(n))
    return pembilang / penyebut if penyebut else 0.0


def _rentetan_salah(benar: List[bool]) -> int:
    """Jumlah jawaban salah berturut-turut di AKHIR sesi."""
    n = 0
    for b in reversed(benar):
        if b:
            break
        n += 1
    return n


def _clamp01(x: float) -> float:
    """Batasi nilai ke [0, 1]."""
    return min(1.0, max(0.0, x))


def estimasi_beban(s: SinyalBeban) -> Dict[str, Any]:
    """Estimasi beban kognitif → HIGH/MED/LOW + skor + aturan terpicu.

    Komponen skor (bobot): tren waktu-per-butir naik (0.3), rentetan
    salah ≥3 (0.3), laju petunjuk ≥0.5/butir (0.2), panjang sesi — 0 di
    bawah 30 menit lalu penuh pada 60 menit (0.2). Ambang: skor ≥ 0.6
    HIGH (istirahat), ≥ 0.35 MED (mikro-chunk), selebihnya LOW (lanjut).
    """
    aturan: List[str] = []
    n = len(s.durasi_per_butir)
    rata = (sum(s.durasi_per_butir) / n) if n else 0.0
    kemiringan = _kemiringan(s.durasi_per_butir)
    # tren: kemiringan ≥ 50% rata-rata per butir = komponen penuh
    r_tren = _clamp01(kemiringan / (0.5 * rata)) if rata > 0 else 0.0
    if r_tren > 0:
        aturan.append(f"waktu per butir menanjak (+{kemiringan:.1f}s/butir "
                      f"vs rata-rata {rata:.0f}s)")
    rentet = _rentetan_salah(s.benar)
    r_streak = _clamp01(rentet / 3.0)
    if rentet >= 2:
        aturan.append(f"rentetan {rentet} jawaban salah di akhir sesi")
    laju_petunjuk = (s.permintaan_petunjuk / n) if n else 0.0
    r_petunjuk = _clamp01(laju_petunjuk / 0.5)
    if laju_petunjuk >= 0.25:
        aturan.append(f"laju petunjuk {laju_petunjuk:.2f}/butir "
                      "(bergantung bantuan)")
    r_sesi = _clamp01((s.durasi_sesi_menit - 30.0) / 30.0)
    if s.durasi_sesi_menit >= 45:
        aturan.append(f"sesi sudah {s.durasi_sesi_menit:.0f} menit")
    skor = round(0.3 * r_tren + 0.3 * r_streak + 0.2 * r_petunjuk
                 + 0.2 * r_sesi, 3)
    if skor >= 0.6:
        beban, rekomendasi = "HIGH", "istirahat sekarang (jeda panjang)"
    elif skor >= 0.35:
        beban, rekomendasi = "MED", "pecah materi berikutnya jadi mikro"
    else:
        beban, rekomendasi = "LOW", "lanjutkan ritme saat ini"
    return {"beban": beban, "skor": skor, "aturan": aturan,
            "rekomendasi": rekomendasi,
            "komponen": {"tren": round(r_tren, 3),
                         "rentetan": round(r_streak, 3),
                         "petunjuk": round(r_petunjuk, 3),
                         "sesi": round(r_sesi, 3)}}


# ------------------------------------------------- mikro-chunker

@dataclass
class PotonganMikro:
    """Satu potongan mikro: ≤1 konsep + ≤1 contoh + 1 soal cek."""

    konsep: str
    contoh: Optional[str] = None
    cek: str = ""
    kunci: str = ""                    # jawaban singkat utk soal cek


_RE_CONTOH = re.compile(r"^(misalnya|contohnya|sebagai contoh|contoh|"
                        r"mis\.|ilustrasinya)\b", re.IGNORECASE)
_RE_DEF = re.compile(r"^(?P<subj>[A-ZÀ-ÿ][\w\- ]{2,40}?)\s+"
                     r"(?:adalah|ialah|yaitu|merupakan)\b")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


class MikroChunker:
    """Pemecah materi padat → potongan ≤1 konsep + 1 contoh + 1 cek.

    Kalimat penanda contoh (``misalnya``, ``sebagai contoh``, dst.)
    ditempelkan sebagai contoh pada potongan yang sedang berjalan
    (maksimal satu); kalimat lain membuka potongan konsep baru. Soal cek
    dibangkitkan dari kalimat konsep: pola "X adalah Y" → "Apa itu X?",
    selain itu → "Jelaskan kembali: …?".
    """

    def pecah(self, materi: str) -> List[PotonganMikro]:
        """Pecah materi menjadi daftar potongan mikro."""
        potongan: List[PotonganMikro] = []
        for kalimat in (k.strip() for k in _SENT_RE.split(materi)
                        if k.strip()):
            if _RE_CONTOH.match(kalimat) and potongan:
                if potongan[-1].contoh is None:  # maks 1 contoh/potongan
                    potongan[-1].contoh = kalimat
                continue
            potongan.append(PotonganMikro(
                konsep=kalimat, cek=self._buat_cek(kalimat)[0],
                kunci=self._buat_cek(kalimat)[1]))
        return potongan

    @staticmethod
    def _buat_cek(konsep: str) -> Tuple[str, str]:
        """Bangkitkan satu soal cek + kunci jawaban dari kalimat konsep."""
        m = _RE_DEF.match(konsep)
        if m:
            subj = m.group("subj").strip()
            return "Apa itu %s?" % subj, subj
        ringkas = konsep if len(konsep) <= 64 else konsep[:61].rstrip() + "…"
        return "Jelaskan kembali: %s?" % ringkas, konsep


# ------------------------------------------------- penjadwal jeda

def jadwal_jeda(durasi_sesi_menit: float, beban: str = "LOW"
                ) -> List[Dict[str, Any]]:
    """Jadwal istirahat pomodoro-lite dengan kurva kelelahan.

    Blok kerja 25 menit (HIGH: 20 menit); durasi jeda siklus ke-k
    memanjang: 5 + 2,5·(k-1) menit (HIGH: dikali 1,5) — makin lelah
    makin panjang istirahatnya. Jeda hanya dijadwalkan bila sesi masih
    muat satu blok kerja penuh setelahnya.
    """
    if beban not in ("LOW", "MED", "HIGH"):
        raise ValueError("beban harus LOW/MED/HIGH")
    kerja = 20.0 if beban == "HIGH" else 25.0
    pengali = 1.5 if beban == "HIGH" else 1.0
    jadwal: List[Dict[str, Any]] = []
    t, k = 0.0, 0
    while durasi_sesi_menit - t >= kerja:  # masih muat satu blok kerja
        k += 1
        jeda = round((5.0 + 2.5 * (k - 1)) * pengali, 1)
        jadwal.append({"siklus": k, "mulai_menit": round(t, 1),
                       "kerja_menit": kerja, "jeda_menit": jeda})
        t += kerja + jeda
    return jadwal


# ------------------------------------------------------------------- SMOKE

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul pacing (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:
            hasil.append((nama, False, repr(e)))

    def _t1():
        # durasi membaik, semua benar, tanpa petunjuk, sesi singkat → LOW
        h = estimasi_beban(SinyalBeban([30, 28, 25, 24], [True] * 4,
                                       0, 15))
        return (h["beban"] == "LOW" and h["skor"] == 0.0
                and h["rekomendasi"].startswith("lanjut")
                and not h["aturan"]), \
            f"beban={h['beban']} skor={h['skor']}"
    tambah("pacing.beban_low", _t1)

    def _t2():
        # durasi menanjak + 3 salah beruntun + petunjuk banyak + 60 mnt
        h = estimasi_beban(SinyalBeban([10, 20, 40, 80, 160],
                                       [True, True, False, False, False],
                                       3, 60))
        kompon = h["komponen"]
        return (h["beban"] == "HIGH" and h["skor"] >= 0.99
                and len(h["aturan"]) == 4
                and all(v >= 0.99 for v in kompon.values())), \
            f"beban={h['beban']} skor={h['skor']} aturan={len(h['aturan'])}"
    tambah("pacing.beban_high", _t2)

    def _t3():
        # sinyal campuran sedang → MED + rekomendasi mikro-chunk
        h = estimasi_beban(SinyalBeban([30, 30, 35, 40],
                                       [True, False, True, False], 1, 45))
        return (h["beban"] == "MED" and 0.35 <= h["skor"] < 0.6
                and h["rekomendasi"].startswith("pecah")
                and 2 <= len(h["aturan"]) <= 4), \
            f"beban={h['beban']} skor={h['skor']}"
    tambah("pacing.beban_med", _t3)

    def _t4():
        materi = ("Rekursi adalah fungsi yang memanggil dirinya sendiri. "
                  "Kasus dasar menghentikan rekursi. Misalnya, faktorial "
                  "didefinisikan rekursif. Memoisasi menyimpan hasil "
                  "submasalah. Sebagai contoh, tabel fibonacci.")
        pot = MikroChunker().pecah(materi)
        ok = (len(pot) == 3
              and all(p.konsep and p.cek.endswith("?") for p in pot)
              and pot[0].cek == "Apa itu Rekursi?"
              and pot[0].kunci == "Rekursi"
              and pot[1].contoh and "faktorial" in pot[1].contoh
              and pot[2].contoh and "fibonacci" in pot[2].contoh
              and pot[0].contoh is None)
        return ok, f"{len(pot)} potongan, cek='?', contoh menempel"
    tambah("pacing.mikro_chunker", _t4)

    def _t5():
        jadwal = jadwal_jeda(100, "LOW")
        jeda = [j["jeda_menit"] for j in jadwal]
        naik = all(jeda[i] < jeda[i + 1] for i in range(len(jeda) - 1))
        ok = (len(jadwal) == 3 and jadwal[0]["mulai_menit"] == 0
              and jadwal[0]["kerja_menit"] == 25 and jeda[0] == 5
              and naik and jadwal[-1]["mulai_menit"]
              + jadwal[-1]["kerja_menit"] <= 100)
        return ok, f"jeda menanjak {jeda} (kurva kelelahan)"
    tambah("pacing.jadwal_jeda", _t5)

    def _t6():
        # beban HIGH: blok kerja lebih pendek & jeda pertama lebih panjang
        tinggi = jadwal_jeda(100, "HIGH")
        rendah = jadwal_jeda(100, "LOW")
        ok = (tinggi[0]["kerja_menit"] == 20
              and tinggi[0]["jeda_menit"] > rendah[0]["jeda_menit"]
              and len(tinggi) >= 3 and jadwal_jeda(10, "LOW") == []
              and jadwal_jeda(30, "LOW")[0]["jeda_menit"] == 5)
        return ok, f"HIGH kerja=20 jeda={tinggi[0]['jeda_menit']} vs LOW=5"
    tambah("pacing.jeda_high", _t6)
    return hasil


if __name__ == "__main__":  # python3 adaptive_tutor/pacing.py
    for nama, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {nama} {detail}")

"""
Evaluator Feynman Teach-Back.

Rencana Upgrade — Aspek 19 (Hyper-Personalized Adaptive Tutor & Skill Mastery
Coach), Teknik 19.6: Feynman-Technique Teach-Back Evaluator.

Pebelajar diminta menjelaskan topik dengan bahasanya sendiri; evaluator
menilai dengan rubrik 4 dimensi:
- kelengkapan (completeness): konsep wajib yang disebut,
- akurasi (accuracy): klaim salah yang terdeteksi dari bank miskonsepsi,
- kesederhanaan (simplicity): panjang kalimat & jargon,
- contoh (example): ada tidaknya ilustrasi konkret.
Termasuk: umpan balik celah + prompt tindak lanjut, dan pelacak iterasi.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

KONJUNGSI_JARGON = ["tersebut", "sebagaimana", "adapun", "dimaksud",
                    "sehubungan", "merupakan"]


@dataclass
class RubrikTopik:
    """Rubrik per topik: konsep wajib, klaim salah, kata kunci contoh."""
    topik: str
    konsep_wajib: List[str]
    klaim_salah: Dict[str, str] = field(default_factory=dict)  # frasa -> koreksi
    kata_contoh: List[str] = field(default_factory=lambda: ["misalnya", "contohnya",
                                                            "seperti", "andaikan", "ibarat"])


RUBRIK_BANK: Dict[str, RubrikTopik] = {
    "fotosintesis": RubrikTopik(
        "fotosintesis",
        konsep_wajib=["cahaya", "klorofil", "karbon dioksida", "air",
                      "glukosa", "oksigen", "kloroplas"],
        klaim_salah={
            "akar menyerap cahaya": "yang menyerap cahaya adalah klorofil di daun",
            "malam hari fotosintesis": "fotosintesis butuh cahaya; malam hanya respirasi",
            "menghasilkan karbon dioksida": "hasil fotosintesis adalah glukosa dan oksigen",
        },
        kata_contoh=["misalnya", "contohnya", "seperti", "tumbuhan"]),
    "hukum newton": RubrikTopik(
        "hukum newton",
        konsep_wajib=["gaya", "massa", "percepatan", "aksi", "reaksi",
                      "inersia", "kelembaman"],
        klaim_salah={
            "gaya menjaga benda bergerak": "benda bergerak tanpa gaya (inersia)",
            "aksi reaksi saling meniadakan": "aksi-reaksi bekerja pada benda berbeda",
            "massa sama dengan berat": "massa (kg) berbeda dengan berat (gaya)",
        },
        kata_contoh=["misalnya", "contohnya", "seperti", "dorongan"]),
    "nilai tempat": RubrikTopik(
        "nilai tempat",
        konsep_wajib=["satuan", "puluhan", "ratusan", "angka", "posisi"],
        klaim_salah={
            "3 di 34 bernilai tiga": "angka 3 di 34 bernilai tiga puluh (3 x 10)",
        },
        kata_contoh=["misalnya", "contohnya", "angka 34", "seperti"]),
}


def _kalimat(teks: str) -> List[str]:
    """Pecah teks menjadi kalimat (deteksi . ! ? sederhana)."""
    bagian = re.split(r"[.!?]+", teks)
    return [b.strip() for b in bagian if b.strip()]


def skor_kelengkapan(teks: str, rubrik: RubrikTopik) -> Tuple[float, List[str]]:
    """Kelengkapan: proporsi konsep wajib yang muncul; return (skor, hilang)."""
    t = teks.lower()
    ada = [k for k in rubrik.konsep_wajib if k.lower() in t]
    hilang = [k for k in rubrik.konsep_wajib if k.lower() not in t]
    skor = len(ada) / len(rubrik.konsep_wajib) if rubrik.konsep_wajib else 1.0
    return skor, hilang


def skor_akurasi(teks: str, rubrik: RubrikTopik) -> Tuple[float, List[Dict[str, str]]]:
    """Akurasi: 1 - proporsi klaim salah yang muncul; return (skor, temuan)."""
    t = teks.lower()
    temuan = []
    for frasa, koreksi in rubrik.klaim_salah.items():
        if frasa.lower() in t:
            temuan.append({"frasa_salah": frasa, "koreksi": koreksi})
    n = len(rubrik.klaim_salah) or 1
    skor = 1.0 - len(temuan) / n
    return skor, temuan


def skor_kesederhanaan(teks: str) -> Tuple[float, Dict[str, float]]:
    """Kesederhanaan: kalimat pendek + sedikit jargon (skor 0-1)."""
    kal = _kalimat(teks)
    if not kal:
        return 0.0, {"panjang_rata": 0.0, "jargon": 0.0}
    panjang_rata = sum(len(k.split()) for k in kal) / len(kal)
    # ideal <= 15 kata/kalimat; penalti logistik di atas itu
    s_panjang = 1.0 / (1.0 + math.exp((panjang_rata - 18.0) / 4.0))
    t = teks.lower()
    jargon = sum(t.count(k) for k in KONJUNGSI_JARGON)
    s_jargon = 1.0 / (1.0 + jargon / 3.0)
    skor = 0.6 * s_panjang + 0.4 * s_jargon
    return skor, {"panjang_rata": round(panjang_rata, 1), "jargon": jargon}


def skor_contoh(teks: str, rubrik: RubrikTopik) -> Tuple[float, List[str]]:
    """Contoh: ada kata penanda contoh atau ilustrasi konkret."""
    t = teks.lower()
    penanda = [k for k in rubrik.kata_contoh if k.lower() in t]
    skor = 1.0 if len(penanda) >= 2 else (0.5 if len(penanda) == 1 else 0.0)
    return skor, penanda


def evaluasi_feynman(topik: str, penjelasan: str) -> Dict[str, Any]:
    """Evaluasi satu penjelasan teach-back terhadap rubrik topik."""
    if topik not in RUBRIK_BANK:
        rubrik = RubrikTopik(topik, konsep_wajib=[topik], klaim_salah={},
                             kata_contoh=["misalnya", "contohnya", "seperti"])
    else:
        rubrik = RUBRIK_BANK[topik]
    k_skor, hilang = skor_kelengkapan(penjelasan, rubrik)
    a_skor, klaim = skor_akurasi(penjelasan, rubrik)
    s_skor, statistik = skor_kesederhanaan(penjelasan)
    c_skor, penanda = skor_contoh(penjelasan, rubrik)
    total = round(0.35 * k_skor + 0.30 * a_skor + 0.15 * s_skor + 0.20 * c_skor, 3)
    return {
        "topik": topik, "total": total,
        "kelengkapan": round(k_skor, 3), "konsep_hilang": hilang,
        "akurasi": round(a_skor, 3), "klaim_salah": klaim,
        "kesederhanaan": round(s_skor, 3), "statistik_kalimat": statistik,
        "contoh": round(c_skor, 3), "penanda_contoh": penanda,
    }


def umpan_balik(hasil: Dict[str, Any]) -> List[str]:
    """Umpan balik: celah + prompt tindak lanjut (gaya Feynman)."""
    pesan: List[str] = []
    if hasil["konsep_hilang"]:
        pesan.append("Konsep yang belum kamu jelaskan: "
                     + ", ".join(hasil["konsep_hilang"]) + ". "
                     "Coba jawab: apa peran masing-masing dalam proses ini?")
    for k in hasil["klaim_salah"]:
        pesan.append(f"Ada klaim yang perlu diluruskan — '{k['frasa_salah']}': "
                     f"{k['koreksi']}. Ulangi bagian itu dengan kalimat sendiri.")
    if hasil["contoh"] < 0.5:
        pesan.append("Belum ada contoh konkret. Beri satu analogi sehari-hari "
                     "seolah menjelaskan ke anak 10 tahun.")
    if hasil["kesederhanaan"] < 0.5:
        pesan.append("Kalimatmu agak panjang/jargon. Pecah menjadi kalimat "
                     "pendek; hindari kata seperti 'sebagaimana', 'adapun'.")
    if not pesan:
        pesan.append("Bagus! Penjelasanmu lengkap & sederhana. Naikkan level: "
                     "coba jelaskan kasus tepi (edge case) dari topik ini.")
    return pesan


@dataclass
class PelacakIterasi:
    """Pelacak iterasi teach-back: skor per iterasi + status konvergensi."""
    topik: str
    riwayat: List[Dict[str, Any]] = field(default_factory=list)

    def iterasi(self, penjelasan: str) -> Dict[str, Any]:
        """Catat satu iterasi evaluasi; return hasil + status perbaikan."""
        hasil = evaluasi_feynman(self.topik, penjelasan)
        naik = None
        if self.riwayat:
            naik = hasil["total"] >= self.riwayat[-1]["total"]
        self.riwayat.append({"iterasi": len(self.riwayat) + 1,
                             "total": hasil["total"], "hasil": hasil})
        hasil["naik_dari_sebelumnya"] = naik
        return hasil

    def konvergen(self, ambang: float = 0.85, stabil: int = 2) -> bool:
        """True bila skor >= ambang pada N iterasi terakhir."""
        if len(self.riwayat) < stabil:
            return False
        return all(r["total"] >= ambang for r in self.riwayat[-stabil:])

    def ringkasan(self) -> Dict[str, Any]:
        return {"topik": self.topik, "jumlah_iterasi": len(self.riwayat),
                "skor": [r["total"] for r in self.riwayat],
                "skor_akhir": self.riwayat[-1]["total"] if self.riwayat else None}


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul feynman (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    BAIK = ("Fotosintesis adalah cara tumbuhan membuat makanan. Dengan bantuan "
            "cahaya dan klorofil di kloroplas, karbon dioksida dan air diubah "
            "menjadi glukosa dan oksigen. Contohnya daun hijau di halaman.")
    BURUK = ("Sebagaimana adaptun diketahui fotosintesis merupakan proses "
             "tersebut di mana akar menyerap cahaya dan terjadi malam hari "
             "fotosintesis dengan hasilnya menghasilkan karbon dioksida.")

    def _t1():
        r = evaluasi_feynman("fotosintesis", BAIK)
        return (r["kelengkapan"] >= 0.85 and r["akurasi"] == 1.0
                and r["contoh"] >= 0.5), \
            f"total={r['total']}, lengkap={r['kelengkapan']}, akurat={r['akurasi']}"
    tambah("feynman.penjelasan_baik", _t1)

    def _t2():
        r = evaluasi_feynman("fotosintesis", BURUK)
        ok = (r["kelengkapan"] < 0.6 and len(r["klaim_salah"]) >= 2
              and len(r["konsep_hilang"]) >= 3)
        return ok, f"klaim salah={len(r['klaim_salah'])}, hilang={len(r['konsep_hilang'])}"
    tambah("feynman.deteksi_kesalahan", _t2)

    def _t3():
        r_buruk = evaluasi_feynman("fotosintesis", BURUK)
        r_baik = evaluasi_feynman("fotosintesis", BAIK)
        return r_baik["kesederhanaan"] > r_buruk["kesederhanaan"], \
            f"sederhana: baik={r_baik['kesederhanaan']} > buruk={r_buruk['kesederhanaan']}"
    tambah("feynman.kesederhanaan", _t3)

    def _t4():
        r = evaluasi_feynman("fotosintesis", BURUK)
        fb = umpan_balik(r)
        ok = (any("diluruskan" in f for f in fb)
              and any("belum kamu jelaskan" in f for f in fb)
              and len(fb) >= 3)
        return ok, f"{len(fb)} butir umpan balik"
    tambah("feynman.umpan_balik", _t4)

    def _t5():
        # penjelasan sempurna -> umpan balik positif (tanpa celah)
        r = evaluasi_feynman("fotosintesis", BAIK)
        fb = umpan_balik(r)
        return any("Bagus" in f for f in fb) and len(fb) == 1, fb[0][:50]
    tambah("feynman.umpan_balik_positif", _t5)

    def _t6():
        p = PelacakIterasi("hukum newton")
        h1 = p.iterasi("Gaya itu dorongan. Benda bergerak karena gaya menjaga "
                       "benda bergerak.")
        h2 = p.iterasi("Gaya adalah dorongan atau tarikan. Massa mengukur "
                       "seberapa sulit benda dipercepat; percepatan = gaya "
                       "per massa. Contohnya mendorong gerobak. Aksi selalu "
                       "punya reaksi yang sama besar, dan inersia membuat "
                       "benda malas berubah gerak.")
        ok = (h1["total"] < h2["total"] and h2["naik_dari_sebelumnya"]
              and len(p.riwayat) == 2)
        return ok, f"iterasi1={h1['total']} < iterasi2={h2['total']}"
    tambah("feynman.pelacak_iterasi", _t6)

    def _t7():
        p = PelacakIterasi("nilai tempat")
        for _ in range(3):
            p.iterasi("Nilai tempat: satuan, puluhan, ratusan tergantung "
                      "posisi angka. Contohnya angka 34, tiga di posisi "
                      "puluhan bernilai tiga puluh.")
        return p.konvergen(ambang=0.8) and p.ringkasan()["skor_akhir"] >= 0.8, \
            f"skor={p.ringkasan()['skor']}"
    tambah("feynman.konvergensi", _t7)
    return hasil

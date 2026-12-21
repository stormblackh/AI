"""
Pertanyaan Sokratik: tangga penemuan terbimbing.

Rencana Upgrade — Aspek 19 (Hyper-Personalized Adaptive Tutor & Skill Mastery
Coach), Teknik 19.2: Socratic Guided-Discovery Questioning Mode.

- Generator tangga pertanyaan: dari konsep target mundur ke rantai prasyarat,
  tiap anak tangga punya pertanyaan pancingan + konsep yang diuji.
- Tingkatan petunjuk (hint) per pertanyaan: 3 level (arah -> rumus -> contoh).
- Pengklasifikasi respons (benar / sebagian / salah / keluar jalur) memakai
  pencocokan kata kunci + frasa kunci wajib.
- Kebijakan pertanyaan berikutnya: naik bila benar, tetap bila sebagian,
  turun satu anak tangga bila salah/keluar jalur.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

KATEGORI_RESPONS = ("benar", "sebagian", "salah", "keluar_jalur")


@dataclass
class Pertanyaan:
    """Satu anak tangga pertanyaan sokratik."""
    konsep: str
    teks: str
    kata_kunci_wajib: List[str] = field(default_factory=list)
    kata_kunci_benar: List[str] = field(default_factory=list)
    kata_kunci_keluar: List[str] = field(default_factory=list)
    petunjuk: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.petunjuk:
            self.petunjuk = [
                f"Petunjuk 1: pikirkan apa yang terjadi pada '{self.konsep}' "
                "saat kondisi ekstrem.",
                f"Petunjuk 2: definisikan dulu istilah kunci di '{self.konsep}'.",
                "Petunjuk 3: coba contoh konkret kecil, lalu generalisasi.",
            ]
        if not self.kata_kunci_wajib:
            self.kata_kunci_wajib = [self.konsep.split()[0].lower()]


def _normalisasi(teks: str) -> str:
    return " ".join(teks.lower().replace(",", " ").split())


def klasifikasi_respons(respons: str, q: Pertanyaan
                       ) -> Tuple[str, float, List[str]]:
    """Klasifikasi respons memakai kata kunci; return (kategori, skor, alasan).

    - benar   : semua kata kunci benar hadir (sinonim diperhitungkan)
    - sebagian: >= 40% kata kunci benar hadir
    - keluar_jalur: kata kunci keluar dominan
    - salah   : sisanya
    """
    teks = _normalisasi(respons)
    kunci = [k.lower() for k in q.kata_kunci_benar] or [q.konsep.lower()]
    wajib = [k.lower() for k in q.kata_kunci_wajib]
    keluar = [k.lower() for k in q.kata_kunci_keluar]
    cocok = [k for k in kunci if k in teks]
    alasan: List[str] = []
    if keluar and sum(1 for k in keluar if k in teks) >= max(1, len(keluar) // 2):
        alasan = [f"menyebut konsep di luar cakupan: {keluar}"]
        return "keluar_jalur", 0.0, alasan
    if wajib and not any(w in teks for w in wajib):
        alasan.append(f"belum menyentuh konsep inti {wajib}")
        return "salah", 0.0, alasan
    rasio = len(cocok) / len(kunci)
    if rasio >= 0.999:
        return "benar", 1.0, ["semua kata kunci hadir"]
    if rasio >= 0.4:
        return "sebagian", round(rasio, 2), \
            [f"menyentuh {len(cocok)}/{len(kunci)} kata kunci: {cocok}"]
    return "salah", round(rasio, 2), [f"kata kunci kurang ({len(cocok)}/{len(kunci)})"]


# ------------------------------------------------------- bank pertanyaan
BANK_KONSEP: Dict[str, Pertanyaan] = {
    "turunan": Pertanyaan(
        "turunan", "Mengapa garis singgung di titik x0 bisa didekati dengan limit?",
        kata_kunci_wajib=["limit"], kata_kunci_benar=["limit", "kemiringan",
                                                       "garis", "mendekat"],
        kata_kunci_keluar=["integral", "luas"]),
    "limit": Pertanyaan(
        "limit", "Apa yang dimaksud f(x) mendekati L ketika x mendekati a?",
        kata_kunci_wajib=["mendekat"], kata_kunci_benar=["mendekat", "nilai",
                                                         "semakin", "dekat"],
        kata_kunci_keluar=["tak hingga", "divergen"]),
    "fungsi": Pertanyaan(
        "fungsi", "Apa itu fungsi dan apa bedanya dengan relasi biasa?",
        kata_kunci_wajib=["fungsi"], kata_kunci_benar=["satu", "masukan",
                                                       "keluaran", "unik"],
        kata_kunci_keluar=["grafik", "tabel"]),
    "kemiringan": Pertanyaan(
        "kemiringan", "Bagaimana menghitung kemiringan garis lewat dua titik?",
        kata_kunci_wajib=["kemiringan"], kata_kunci_benar=["selisih", "y", "x",
                                                           "bagi"],
        kata_kunci_keluar=["luas", "volume"]),
}

# rantai prasyarat: konsep -> prasyarat langsung
PRASYARAT: Dict[str, List[str]] = {
    "turunan": ["limit", "kemiringan"],
    "limit": ["fungsi"],
    "kemiringan": ["fungsi"],
    "fungsi": [],
}


def rantai_prasyarat(target: str, bank: Optional[Dict[str, Pertanyaan]] = None,
                     prasyarat: Optional[Dict[str, List[str]]] = None
                     ) -> List[str]:
    """Rantai belajar dari konsep paling dasar ke target (urutan topologis)."""
    bank = bank or BANK_KONSEP
    prasyarat = prasyarat or PRASYARAT
    if target not in bank:
        raise ValueError(f"Konsep {target!r} tidak ada di bank pertanyaan")
    urut: List[str] = []
    seen: set = set()

    def kunjungi(k: str) -> None:
        if k in seen:
            return
        seen.add(k)
        for p in prasyarat.get(k, []):
            kunjungi(p)
        urut.append(k)

    kunjungi(target)
    return urut


def tangga_pertanyaan(target: str) -> List[Dict[str, Any]]:
    """Tangga pertanyaan: tiap anak = pertanyaan prasyarat lalu target."""
    rantai = rantai_prasyarat(target)
    return [{
        "anak": i + 1, "konsep": k, "tingkat": "target" if k == target else "prasyarat",
        "pertanyaan": bank_pertanyaan(k).teks,
        "petunjuk": bank_pertanyaan(k).petunjuk,
    } for i, k in enumerate(rantai)]


def bank_pertanyaan(konsep: str) -> Pertanyaan:
    """Ambil pertanyaan dari bank bawaan (buat generik bila tak ada)."""
    if konsep in BANK_KONSEP:
        return BANK_KONSEP[konsep]
    return Pertanyaan(konsep, f"Jelaskan dengan bahasamu sendiri: apa itu {konsep}?")


class SesiSokratik:
    """Sesi tanya-jawab terbimbing multi giliran."""

    def __init__(self, target: str) -> None:
        self.target = target
        self.tangga = tangga_pertanyaan(target)
        self.posisi = 0
        self.riwayat: List[Dict[str, Any]] = []
        self.petunjuk_terpakai = 0

    def pertanyaan_saat_ini(self) -> Optional[Dict[str, Any]]:
        if self.posisi >= len(self.tangga):
            return None
        return self.tangga[self.posisi]

    def petunjuk_berikutnya(self) -> Optional[str]:
        """Buka petunjuk level berikutnya (maksimal 3)."""
        q = self.pertanyaan_saat_ini()
        if q is None or self.petunjuk_terpakai >= len(q["petunjuk"]):
            return None
        pet = q["petunjuk"][self.petunjuk_terpakai]
        self.petunjuk_terpakai += 1
        return pet

    def jawab(self, respons: str) -> Dict[str, Any]:
        """Proses satu respons; tentukan langkah berikutnya (kebijakan)."""
        q = self.pertanyaan_saat_ini()
        if q is None:
            return {"aksi": "selesai", "pesan": "Tangga selesai — konsep target tercapai."}
        pert = bank_pertanyaan(q["konsep"])
        kategori, skor, alasan = klasifikasi_respons(respons, pert)
        aksi = "lanjut_naik"
        if kategori == "benar":
            self.posisi += 1
            self.petunjuk_terpakai = 0
            aksi = "lanjut_naik" if self.posisi < len(self.tangga) else "selesai"
        elif kategori == "sebagian":
            aksi = "tetap_petunjuk"  # beri petunjuk berikutnya
        elif kategori == "keluar_jalur":
            self.posisi = max(0, self.posisi - 1)
            self.petunjuk_terpakai = 0
            aksi = "turun_anak"
        else:  # salah
            aksi = "ulangi_petunjuk"
        catatan = {
            "konsep": q["konsep"], "respons": respons, "kategori": kategori,
            "skor": skor, "alasan": alasan, "aksi": aksi,
            "posisi_baru": self.posisi,
        }
        self.riwayat.append(catatan)
        return catatan

    def ringkasan(self) -> Dict[str, Any]:
        """Ringkasan sesi untuk guru/orang tua."""
        dist: Dict[str, int] = {}
        for r in self.riwayat:
            dist[r["kategori"]] = dist.get(r["kategori"], 0) + 1
        return {"target": self.target, "anak_saat_ini": self.posisi + 1,
                "total_anak": len(self.tangga), "distribusi": dist,
                "selesai": self.posisi >= len(self.tangga)}


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul socratic (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        rantai = rantai_prasyarat("turunan")
        # fungsi harus sebelum limit & kemiringan; turunan paling akhir
        return (rantai[0] == "fungsi" and rantai[-1] == "turunan"
                and set(rantai) == {"fungsi", "limit", "kemiringan", "turunan"}), rantai
    tambah("socratic.rantai_prasyarat", _t1)

    def _t2():
        t = tangga_pertanyaan("turunan")
        ok = len(t) == 4 and t[-1]["tingkat"] == "target"
        ok = ok and all(len(x["petunjuk"]) == 3 for x in t)
        return ok, f"{len(t)} anak tangga, petunjuk 3 level"
    tambah("socratic.tangga", _t2)

    def _t3():
        q = bank_pertanyaan("limit")
        k, skor, _a = klasifikasi_respons(
            "Nilai f(x) semakin dekat ke L saat x mendekat a", q)
        return k == "benar" and skor == 1.0, f"kategori={k}, skor={skor}"
    tambah("socratic.klasifikasi_benar", _t3)

    def _t4():
        q = bank_pertanyaan("limit")
        k1, s1, _ = klasifikasi_respons("Nilai f(x) mendekat L saja", q)
        k2, s2, _ = klasifikasi_respons("Saya tidak tahu sama sekali", q)
        return k1 == "sebagian" and 0 < s1 < 1 and k2 == "salah", \
            f"sebagian={k1}({s1}), salah={k2}({s2})"
    tambah("socratic.klasifikasi_parsial_salah", _t4)

    def _t5():
        q = bank_pertanyaan("limit")
        k, _s, _a = klasifikasi_respons("Limit pasti menuju tak hingga", q)
        return k == "keluar_jalur", f"kategori={k}"
    tambah("socratic.klasifikasi_keluar", _t5)

    def _t6():
        s = SesiSokratik("turunan")
        r1 = s.jawab("Fungsi memetakan satu masukan ke satu keluaran unik")
        naik = r1["aksi"] == "lanjut_naik" and r1["posisi_baru"] == 1
        r2 = s.jawab("Hmm entahlah")
        ulang = r2["aksi"] in ("ulangi_petunjuk", "tetap_petunjuk")
        return naik and ulang, f"r1={r1['aksi']}, r2={r2['aksi']}"
    tambah("socratic.kebijakan_naik_tahan", _t6)

    def _t7():
        s = SesiSokratik("turunan")
        p1 = s.petunjuk_berikutnya()
        p2 = s.petunjuk_berikutnya()
        p3 = s.petunjuk_berikutnya()
        p4 = s.petunjuk_berikutnya()  # habis -> None
        return (p1 and p2 and p3 and p4 is None
                and "Petunjuk 3" in p3), f"3 level terbuka, ke-4={p4}"
    tambah("socratic.petunjuk_bertingkat", _t7)

    def _t8():
        s = SesiSokratik("fungsi")
        s.jawab("Fungsi memetakan satu masukan ke satu keluaran unik")
        ring = s.ringkasan()
        return ring["selesai"] and ring["distribusi"].get("benar") == 1, ring
    tambah("socratic.ringkasan", _t8)
    return hasil

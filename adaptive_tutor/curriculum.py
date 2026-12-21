"""
Kurikulum Personal + Peta Jalan Milestone + Perancang Capstone.

Rencana Upgrade — Aspek 19 (Hyper-Personalized Adaptive Tutor & Skill
Mastery Coach),
Teknik 19.10: Personalized Curriculum & Milestone Roadmap Generator
Teknik 19.13: Real-World Project-Based Capstone Designer

- ``susun_kurikulum``: dari (tujuan, tenggat minggu, latar belakang,
  jam/minggu) → DAG modul ber-estimasi jam + kriteria penerimaan
  milestone; modul yang sudah dikuasai (cocok latar belakang) ditandai
  ``diakui`` dan tidak menyita jatah jam.
- ``jalur_kritis``: lintasan terpanjang DAG (total jam maksimum) —
  rangkaian modul penentu tenggat.
- ``rencana_mingguan``: alokasi modul per minggu sesuai jam/minggu dan
  urutan topologis; tiap minggu diberi milestone penerimaan.
- ``roadmap_markdown``: ekspor peta jalan Markdown siap dibaca.
- ``rancang_capstone``: dari inventori keahlian → spesifikasi proyek
  nyata yang mewajibkan SELURUH keahlian, daftar serahan (deliverables),
  rubrik penilaian berbobot, serta penskalaan tingkat kesulitan.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["ModulKurikulum", "Kurikulum", "susun_kurikulum", "jalur_kritis",
           "rencana_mingguan", "roadmap_markdown", "RancanganCapstone",
           "rancang_capstone", "SMOKE"]


# ------------------------------------------------- Teknik 19.10: kurikulum

@dataclass
class ModulKurikulum:
    """Satu modul dalam DAG kurikulum + kriteria penerimaan milestone."""

    nama: str
    prasyarat: List[str]
    estimasi_jam: float
    tingkat: str                      # dasar | inti | lanjutan | proyek
    kriteria_lulus: List[str]
    diakui: bool = False              # dikuasai lewat latar belakang

    def kunci(self) -> str:
        """Kunci pencocokan latar belakang (huruf kecil, tanpa tanda)."""
        return re.sub(r"[^a-z0-9]+", " ", self.nama.lower()).strip()


@dataclass
class Kurikulum:
    """Rencana belajar lengkap: DAG modul + parameter pebelajar."""

    tujuan: str
    minggu: int
    jam_per_minggu: float
    domain: str
    modul: List[ModulKurikulum] = field(default_factory=list)

    def modul_aktif(self) -> List[ModulKurikulum]:
        """Modul yang benar-benar dipelajari (bukan diakui latar belakang)."""
        return [m for m in self.modul if not m.diakui]

    def total_jam(self) -> float:
        """Total jam belajar efektif (modul aktif saja)."""
        return sum(m.estimasi_jam for m in self.modul_aktif())


# katalog domain: kata kunci tujuan → modul (nama, prasyarat, jam, kriteria)
_KATALOG: Dict[str, Tuple[Tuple[str, str, float, Tuple[str, ...]], ...]] = {
    "pemrograman": (
        ("Logika dasar", "", 4.0, ("Menjelaskan notasi logika",)),
        ("Python dasar", "Logika dasar", 10.0, ("Menulis skrip 50 baris",)),
        ("Struktur data", "Python dasar", 12.0, ("Menerapkan list/dict",)),
        ("Pengujian otomatis", "Python dasar", 6.0, ("Menulis pytest",)),
        ("Pola desain", "Struktur data", 8.0, ("Memilih pola utk kasus",)),
        ("Aplikasi web", "Struktur data", 14.0, ("Rilis CRUD teruji",)),
    ),
    "data": (
        ("Statistik deskriptif", "", 6.0, ("Membaca distribusi data",)),
        ("Python untuk data", "Statistik deskriptif", 10.0,
         ("Membersihkan dataset nyata",)),
        ("Visualisasi data", "Python untuk data", 6.0,
         ("Membuat dasbor 3 grafik",)),
        ("Machine learning", "Python untuk data", 16.0,
         ("Melatih + evaluasi model",)),
        ("Penceritaan data", "Visualisasi data", 6.0, ("Narasi angka",)),
    ),
    "matematika": (
        ("Aritmetika", "", 4.0, ("Hitung pecahan cepat",)),
        ("Aljabar", "Aritmetika", 10.0, ("Selesaikan pers. linear",)),
        ("Fungsi dan grafik", "Aljabar", 8.0, ("Baca perilaku fungsi",)),
        ("Kalkulus", "Fungsi dan grafik", 16.0, ("Turunan + integral",)),
        ("Statistika", "Aljabar", 10.0, ("Uji hipotesis sederhana",)),
    ),
    "bahasa": (
        ("Kosakata inti", "", 8.0, ("500 kata aktif",)),
        ("Tata bahasa", "Kosakata inti", 10.0, ("Kalimat bebas galat",)),
        ("Menyimak", "Kosakata inti", 8.0, ("Paham percakapan",)),
        ("Percakapan", "Tata bahasa", 12.0, ("Dialog 10 menit",)),
        ("Menulis", "Tata bahasa", 10.0, ("Esai 300 kata",)),
    ),
    "umum": (
        ("Fondasi konsep", "", 6.0, ("Merangkum konsep inti",)),
        ("Praktik terbimbing", "Fondasi konsep", 10.0, ("Latihan lulus",)),
        ("Penerapan mandiri", "Praktik terbimbing", 12.0, ("Proyek mini",)),
        ("Evaluasi dan refleksi", "Penerapan mandiri", 4.0,
         ("Rubrik terpenuhi",)),
    ),
}

_KATA_DOMAIN = (
    ("pemrograman", ("kode", "coding", "pemrograman", "python", "web",
                     "software", "aplikasi", "program")),
    ("data", ("data", "analisis", "machine learning", "ai",
              "visualisasi")),
    ("matematika", ("matematika", "aljabar", "kalkulus", "statistik",
                    "geometri")),
    ("bahasa", ("bahasa", "inggris", "jepang", "mandarin", "esai")),
)


def _deteksi_domain(tujuan: str) -> str:
    """Deteksi domain tujuan dari kata kunci (fallback: umum)."""
    t = tujuan.lower()
    for domain, kunci in _KATA_DOMAIN:
        if any(k in t for k in kunci):
            return domain
    return "umum"


def susun_kurikulum(tujuan: str, minggu: int = 8,
                    latar_belakang: Optional[List[str]] = None,
                    jam_per_minggu: float = 5.0) -> Kurikulum:
    """Susun DAG modul dari tujuan/deadline/latar belakang/jam per minggu.

    Modul yang kuncinya cocok ``latar_belakang`` ditandai ``diakui``.
    Estimasi jam diskalakan proporsional bila total melebihi kapasitas
    minggu×jam/minggu (minimal 1 jam per modul)."""
    if minggu < 1 or jam_per_minggu <= 0:
        raise ValueError("minggu >= 1 dan jam_per_minggu > 0 diperlukan")
    domain = _deteksi_domain(tujuan)
    latar = {re.sub(r"[^a-z0-9]+", " ", b.lower()).strip()
             for b in (latar_belakang or [])}
    modul = [ModulKurikulum(nama, [pr] if pr else [], jam,
                            "dasar" if not pr else "inti", list(kriteria))
             for nama, pr, jam, kriteria in _KATALOG[domain]]
    for m in modul:  # keahlian latar belakang → modul diakui (jam efektif 0)
        m.diakui = m.kunci() in latar
    kapasitas = minggu * jam_per_minggu
    total = sum(m.estimasi_jam for m in modul if not m.diakui)
    if total > kapasitas:  # skala proporsional agar muat deadline
        faktor = max(kapasitas / total, 0.05)
        for m in modul:
            m.estimasi_jam = max(1.0, round(m.estimasi_jam * faktor, 1))
    kur = Kurikulum(tujuan, minggu, jam_per_minggu, domain, modul)
    urutan_topologis(kur)  # validasi: prasyarat ada & DAG bebas siklus
    return kur


def urutan_topologis(kur: Kurikulum) -> List[ModulKurikulum]:
    """Urutan modul valid (prasyarat selalu lebih dulu); sekalgus
    memvalidasi bahwa prasyarat merujuk modul yang ada dan DAG bebas
    siklus (``ValueError`` bila dilanggar)."""
    oleh_nama = {m.nama: m for m in kur.modul}
    for m in kur.modul:
        for pr in m.prasyarat:
            if pr not in oleh_nama:
                raise ValueError(f"prasyarat {pr!r} tidak ada di kurikulum")
    selesai: List[ModulKurikulum] = []
    sisa = set(oleh_nama)
    while sisa:
        # siap = seluruh prasyaratnya sudah terjadwal (keluar dari sisa)
        siap = sorted(n for n in sisa
                      if all(p not in sisa for p in oleh_nama[n].prasyarat))
        if not siap:
            raise ValueError("DAG macet — siklus prasyarat terdeteksi")
        for n in siap:
            selesai.append(oleh_nama[n])
        sisa -= set(siap)
    return selesai


def jalur_kritis(kur: Kurikulum) -> List[str]:
    """Lintasan terpanjang DAG berdasar total jam (modul penentu tenggat)."""
    oleh_nama = {m.nama: m for m in kur.modul}
    panjang: Dict[str, float] = {}

    def hitung(n: str, dikunjungi: set) -> float:
        if n in panjang:
            return panjang[n]
        if n in dikunjungi:
            raise ValueError(f"siklus di {n!r}")
        dikunjungi.add(n)
        m = oleh_nama[n]
        panjang[n] = m.estimasi_jam + max(
            (hitung(p, dikunjungi) for p in m.prasyarat), default=0.0)
        return panjang[n]

    ujung = max(kur.modul, key=lambda m: hitung(m.nama, set()))
    jalur: List[str] = []
    kini: Optional[ModulKurikulum] = ujung
    while kini is not None:
        jalur.append(kini.nama)
        # turun ke prasyarat dengan panjang (jam kumulatif) terbesar
        kini = (oleh_nama[max(kini.prasyarat, key=lambda p: panjang[p])]
                if kini.prasyarat else None)
    return jalur[::-1]


def rencana_mingguan(kur: Kurikulum) -> List[Dict[str, Any]]:
    """Alokasikan modul aktif ke minggu sesuai jam/minggu. Modul tidak
    dipecah antar minggu; minggu berisi tepat satu modul boleh melebihi
    jatah. Tiap minggu membawa milestone kriteria penerimaan."""
    rencana: List[Dict[str, Any]] = []
    antre = urutan_topologis(kur)
    tersisa = [m for m in antre if not m.diakui]
    if not tersisa:
        return rencana
    minggu_ke = 0
    while tersisa:
        minggu_ke += 1
        if minggu_ke > kur.minggu * 3 + 10:  # pengaman loop
            break
        isi, jam = [], 0.0
        while tersisa and (jam == 0 or
                           jam + tersisa[0].estimasi_jam
                           <= kur.jam_per_minggu):
            m = tersisa.pop(0)
            isi.append(m.nama)
            jam += m.estimasi_jam
        rencana.append({"minggu": minggu_ke, "modul": isi,
                        "jam": round(jam, 1),
                        "milestone": isi[-1] if isi else ""})
    return rencana


def roadmap_markdown(kur: Kurikulum) -> str:
    """Ekspor peta jalan Markdown: modul + kriteria + mingguan + kritis."""
    baris = [f"# Roadmap: {kur.tujuan}", ""]
    baris += [f"- Domain: **{kur.domain}** | Tenggat: **{kur.minggu} "
              f"minggu** | Kapasitas: **{kur.jam_per_minggu} jam/minggu**",
              f"- Total jam efektif: **{kur.total_jam():.1f} jam** "
              f"(modul diakui: {len(kur.modul) - len(kur.modul_aktif())})",
              "", "## Modul & Kriteria Milestone", ""]
    for m in urutan_topologis(kur):
        tanda = " (diakui — latar belakang)" if m.diakui else ""
        baris.append(f"### {m.nama} — {m.estimasi_jam:.0f} jam{tanda}")
        if m.prasyarat:
            baris.append(f"Prasyarat: {', '.join(m.prasyarat)}")
        baris += [f"- [ ] {k}" for k in m.kriteria_lulus] + [""]
    baris += ["## Jalur Kritis", "",
              " → ".join(jalur_kritis(kur)), "", "## Rencana Mingguan", ""]
    for r in rencana_mingguan(kur):
        baris.append(f"- **Minggu {r['minggu']}** ({r['jam']:.0f} jam): "
                     f"{', '.join(r['modul'])} — milestone: *{r['milestone']}*")
    baris.append("")
    return "\n".join(baris)


# ------------------------------------------------- Teknik 19.13: capstone

@dataclass
class RancanganCapstone:
    """Spesifikasi proyek capstone + serahan + rubrik penilaian."""

    judul: str
    ringkasan: str
    keahlian_dipakai: List[str]
    daftar_serahan: List[str]
    rubrik: List[Dict[str, Any]]
    tingkat: str


def rancang_capstone(keahlian: List[str], domain: str = "umum",
                     tingkat: str = "sedang") -> RancanganCapstone:
    """Rancang proyek nyata yang mewajibkan SELURUH keahlian tercantum.

    Penskalaan: ``mudah`` (serahan inti), ``sedang`` (+ dokumentasi),
    ``sulit`` (+ uji beban/deployment, ambang rubrik lebih ketat)."""
    if not keahlian:
        raise ValueError("inventori keahlian kosong")
    if tingkat not in ("mudah", "sedang", "sulit"):
        raise ValueError("tingkat harus mudah/sedang/sulit")
    judul = f"Proyek Capstone {domain.title()}: Integrasi {len(keahlian)} Keahlian"
    ringkasan = ("Bangun satu artefak nyata yang menggabungkan seluruh "
                 "keahlian: " + ", ".join(keahlian) + ".")
    serahan = [f"Fitur/modul yang membuktikan keahlian: {k}"
               for k in keahlian]
    serahan.append("Dokumentasi keputusan desain (1 halaman)")
    if tingkat != "mudah":
        serahan.append("Presentasi/demo 10 menit")
    if tingkat == "sulit":
        serahan += ["Pengujian beban / kinerja", "Rencana deployment"]
    bobot_inti = 0.7 if tingkat == "mudah" else 0.6
    ambang = ("semua keahlian hadir + terukur" if tingkat == "sulit"
              else "semua keahlian hadir")
    rubrik = [{"kriteria": "Kelengkapan keahlian terpakai",
               "bobot": bobot_inti, "ambang": ambang},
              {"kriteria": "Kualitas serahan", "bobot": 0.2,
                "ambang": "tanpa cacat blokir"},
              {"kriteria": "Dokumentasi & presentasi",
               "bobot": round(1.0 - bobot_inti - 0.2, 2),
               "ambang": "jelas dan ringkas"}]
    return RancanganCapstone(judul, ringkasan, list(keahlian), serahan,
                             rubrik, tingkat)


# ------------------------------------------------------------------- SMOKE

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul curriculum (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:
            hasil.append((nama, False, repr(e)))

    def _t1():
        kur = susun_kurikulum("Belajar Python dan pemrograman web",
                              minggu=8, latar_belakang=["logika dasar"],
                              jam_per_minggu=5)
        ok = (kur.domain == "pemrograman" and len(kur.modul) == 6
              and kur.modul[0].diakui and not kur.modul[1].diakui
              and kur.total_jam() < 8 * 5 + 1)
        return ok, f"domain={kur.domain}, modul={len(kur.modul)}, " \
            f"total={kur.total_jam():.0f}j, diakui=1"
    tambah("curriculum.susun_dag", _t1)

    def _t2():
        kur = susun_kurikulum("Kuasai machine learning dan data", 12, [], 6)
        jalur = jalur_kritis(kur)
        oleh = {m.nama: m for m in kur.modul}
        total = sum(oleh[n].estimasi_jam for n in jalur)
        # jalur = rantai prasyarat valid & jam kumulatif terpanjang DAG
        valid = all(oleh[jalur[i + 1]].prasyarat == [jalur[i]]
                    for i in range(len(jalur) - 1))
        kum: Dict[str, float] = {}
        for m in urutan_topologis(kur):  # DP: prasyarat dihitung lebih dulu
            kum[m.nama] = m.estimasi_jam + max(
                (kum[p] for p in m.prasyarat), default=0.0)
        terpanjang = abs(total - max(kum.values())) < 1e-9
        ok = len(jalur) >= 3 and valid and terpanjang
        return ok and total >= kur.total_jam() * 0.4, \
            f"jalur={' -> '.join(jalur)} ({total:.0f}j dari " \
            f"total {kur.total_jam():.0f}j)"
    tambah("curriculum.jalur_kritis", _t2)

    def _t3():
        kur = susun_kurikulum("Bahasa Jepang percakapan", 10, [], 15)
        rencana = rencana_mingguan(kur)
        muat = all(r["jam"] <= kur.jam_per_minggu for r in rencana)
        semua = [m for r in rencana for m in r["modul"]]
        posisi = {m: i for i, r in enumerate(rencana) for m in r["modul"]}
        urut_ok = all(posisi[pr] <= posisi[m.nama]
                      for m in kur.modul for pr in m.prasyarat)
        ok = (muat and len(semua) == len(kur.modul_aktif())
              and len(set(semua)) == len(semua) and rencana[0]["milestone"]
              and urut_ok)
        return ok, f"{len(rencana)} minggu, {len(semua)} modul, muat+urut"
    tambah("curriculum.rencana_mingguan", _t3)

    def _t4():
        md = roadmap_markdown(susun_kurikulum("Kalkulus dan statistik", 8,
                                              ["aritmetika"], 4))
        ok = ("# Roadmap: Kalkulus dan statistik" in md
              and "## Jalur Kritis" in md and "## Rencana Mingguan" in md
              and "- [ ]" in md and "(diakui" in md)
        return ok, f"markdown {len(md)} karakter, kriteria+mingguan ada"
    tambah("curriculum.roadmap_markdown", _t4)

    def _t5():
        c = rancang_capstone(["statistik", "python", "visualisasi"], "data")
        bobot = sum(r["bobot"] for r in c.rubrik)
        ok = (set(c.keahlian_dipakai) == {"statistik", "python",
                                          "visualisasi"}
              and len(c.daftar_serahan) >= 4 and abs(bobot - 1.0) < 1e-9
              and all(k in c.ringkasan for k in c.keahlian_dipakai))
        return ok, f"rubrik bobot={bobot:.2f}, serahan={len(c.daftar_serahan)}"
    tambah("curriculum.capstone_sedang", _t5)

    def _t6():
        mudah = rancang_capstone(["a", "b", "c"], "web", "mudah")
        sulit = rancang_capstone(["a", "b", "c"], "web", "sulit")
        ok = (len(sulit.daftar_serahan) > len(mudah.daftar_serahan)
              and sulit.rubrik[0]["ambang"] != mudah.rubrik[0]["ambang"]
              and mudah.tingkat == "mudah" and sulit.tingkat == "sulit")
        return ok, f"serahan mudah={len(mudah.daftar_serahan)} < " \
               f"sulit={len(sulit.daftar_serahan)}"
    tambah("curriculum.capstone_skala", _t6)
    return hasil


if __name__ == "__main__":  # python3 adaptive_tutor/curriculum.py
    for nama, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {nama} {detail}")

"""
Simulator roleplay & imersi bahasa.

Rencana Upgrade — Aspek 19 (Hyper-Personalized Adaptive Tutor & Skill Mastery
Coach), Teknik 19.9: Roleplay Scenario & Language Immersion Simulator.

- Konfigurasi skenario: wawancara kerja / negosiasi / kafe bahasa, dengan
  tingkat kesulitan dan target kosakata per level.
- Templat giliran + respons yang diharapkan per giliran.
- Rubrik evaluasi: tata bahasa ringan (kapitalisasi, daftar kesalahan umum),
  kekayaan kosakata (type-token ratio), kesantunan register (kata formal).
- State multi-giliran dengan skor kumulatif & umpan balik.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# kesalahan umum bahasa Indonesia/formal English (grammar-lite)
KESALAHAN_UMUM: List[Tuple[str, str]] = [
    (r"\bdimana\b", "di mana (pisah)"),
    (r"\b Kemarin \b", "huruf kecil setelah koma"),
    (r"\bagar agar\b", "agar (jangan dobel)"),
    (r"\bsaya2\b", "saya-saya / kami"),
    (r"\bga\b", "tidak (bakuan)"),
    (r"\bnggak\b", "tidak (bakuan)"),
    (r"\bi am agree\b", "I agree"),
    (r"\bhe don't\b", "he doesn't"),
    (r"\bmore better\b", "better"),
    (r"\bpeoples\b", "people"),
]
KATA_FORMAL = {"saya", "terima kasih", "mohon", "dengan hormat", "baik",
               "boleh", "silakan", "maaf", "kak", "bapak", "ibu", "please",
               "would", "could", "kindly", "sir", "madam"}


@dataclass
class Giliran:
    """Satu giliran skenario: pertanyaan lawan bicara + respons yang diharapkan."""
    id_giliran: int
    lawan_bicara: str            # kalimat NPC
    target_kata: List[str]       # kata/frasa yang diharapkan muncul
    contoh_benar: str


@dataclass
class Skenario:
    """Konfigurasi satu skenario roleplay."""
    kode: str
    nama: str
    deskripsi: str
    bahasa: str = "id"
    tingkat: int = 1          # 1=mudah .. 3=sulit
    giliran: List[Giliran] = field(default_factory=list)


SKENARIO_BANK: Dict[str, Skenario] = {
    "wawancara": Skenario(
        "wawancara", "Wawancara Kerja", "Latihan jawab pertanyaan HR.", "id", 2,
        [
            Giliran(1, "Ceritakan singkat tentang diri Anda.",
                    ["pengalaman", "pendidikan"],
                    "Saya lulusan informatika dengan 3 tahun pengalaman backend."),
            Giliran(2, "Apa kelebihan utama Anda?",
                    ["disiplin", "komunikasi", "belajar"],
                    "Kelebihan saya cepat belajar dan komunikasi tim yang baik."),
            Giliran(3, "Berapa ekspektasi gaji Anda?",
                    ["rentang", "negosiasi", "riset"],
                    "Berdasar riset pasar, saya mengharapkan rentang 10-12 juta."),
        ]),
    "negosiasi": Skenario(
        "negosiasi", "Negosiasi Harga Vendor", "Dorong diskon tanpa merusak relasi.",
        "id", 3,
        [
            Giliran(1, "Harga kami untuk paket ini 50 juta.",
                    ["diskon", "volume", "jangka panjang"],
                    "Untuk kontrak dua tahun, apakah diskon 15% memungkinkan?"),
            Giliran(2, "Diskon maksimal kami hanya 5%.",
                    ["nilai tambah", "termin", "fleksibel"],
                    "Bagaimana jika termin dipercepat sebagai nilai tambah?"),
            Giliran(3, "Kami butuh komitmen volume.",
                    ["komitmen", "pilot", "evaluasi"],
                    "Mari mulai pilot 3 bulan lalu evaluasi bersama."),
        ]),
    "kafe": Skenario(
        "kafe", "Kafe Bahasa Inggris", "Percakapan santai order minuman.", "en", 1,
        [
            Giliran(1, "Hi! What would you like to drink?",
                    ["coffee", "tea", "please"],
                    "I would like a cup of coffee, please."),
            Giliran(2, "Anything to eat with that?",
                    ["cake", "sandwich", "yes"],
                    "Yes, a slice of cheesecake would be great."),
            Giliran(3, "For here or to go?",
                    ["here", "go", "take"],
                    "For here, please."),
        ]),
}


def ambil_skenario(kode: str) -> Skenario:
    """Ambil skenario dari bank (error bila tak ada)."""
    if kode not in SKENARIO_BANK:
        raise ValueError(f"Skenario {kode!r} tidak ada (pilih: "
                         f"{sorted(SKENARIO_BANK)})")
    return SKENARIO_BANK[kode]


# ------------------------------------------------------------ evaluasi rubrik
def skor_grammar_lite(teks: str) -> Tuple[float, List[Dict[str, str]]]:
    """Tata bahasa ringan: kapitalisasi awal + daftar kesalahan umum."""
    temuan: List[Dict[str, str]] = []
    teks_strip = teks.strip()
    if teks_strip and not teks_strip[0].isupper():
        temuan.append({"jenis": "kapitalisasi",
                       "pesan": "Mulai kalimat dengan huruf kapital."})
    n_kata = len(teks_split := teks_strip.split())
    for pola, koreksi in KESALAHAN_UMUM:
        if re.search(pola, teks_strip, flags=re.IGNORECASE if pola.isascii() else 0):
            temuan.append({"jenis": "frasa", "pesan": f"Gunakan: {koreksi}"})
    skor = max(0.0, 1.0 - 0.2 * len(temuan))
    _ = n_kata, teks_split
    return skor, temuan


def skor_kosakata(teks: str) -> float:
    """Kekayaan kosakata: type-token ratio (kata unik / total kata)."""
    kata = [k.strip(".,!?").lower() for k in teks.split()]
    kata = [k for k in kata if k]
    if not kata:
        return 0.0
    ttr = len(set(kata)) / len(kata)
    # TTR tinggi + sedikitnya 8 kata dianggap kaya
    return round(min(1.0, ttr * min(1.0, len(kata) / 8.0)), 3)


def skor_register(teks: str) -> float:
    """Kesantunan register: proporsi kata formal/sopan yang muncul."""
    t = teks.lower()
    cocok = sum(1 for k in KATA_FORMAL if k in t)
    return min(1.0, cocok / 2.0)


def skor_giliran(teks: str, g: Giliran) -> Dict[str, Any]:
    """Evaluasi satu respons terhadap giliran: konten + rubrik bahasa."""
    t = teks.lower()
    kena = [k for k in g.target_kata if k.lower() in t]
    cakupan = len(kena) / len(g.target_kata) if g.target_kata else 1.0
    gr, temuan = skor_grammar_lite(teks)
    kv = skor_kosakata(teks)
    rg = skor_register(teks)
    total = round(0.45 * cakupan + 0.2 * gr + 0.2 * kv + 0.15 * rg, 3)
    return {"cakupan_konten": round(cakupan, 3), "kata_target": kena,
            "grammar": round(gr, 3), "temuan_grammar": temuan,
            "kosakata": kv, "register": rg, "total": total}


class SesiRoleplay:
    """Sesi multi-giliran dengan state, skor kumulatif, dan umpan balik."""

    def __init__(self, kode_skenario: str, lawan_nama: str = "Lawan") -> None:
        self.skenario = ambil_skenario(kode_skenario)
        self.lawan_nama = lawan_nama
        self.indeks = 0
        self.riwayat: List[Dict[str, Any]] = []
        self.skor_total = 0.0

    def giliran_saat_ini(self) -> Optional[Giliran]:
        """Giliran aktif (None bila skenario selesai)."""
        if self.indeks >= len(self.skenario.giliran):
            return None
        return self.skenario.giliran[self.indeks]

    def respons(self, teks: str) -> Dict[str, Any]:
        """Kirim respons untuk giliran aktif; maju ke giliran berikutnya."""
        g = self.giliran_saat_ini()
        if g is None:
            return {"selesai": True, "pesan": "Skenario selesai."}
        nilai = skor_giliran(teks, g)
        self.skor_total += nilai["total"]
        self.indeks += 1
        catatan = {"giliran": g.id_giliran, "respons": teks, **nilai,
                   "selesai": self.indeks >= len(self.skenario.giliran)}
        self.riwayat.append(catatan)
        # umpan balik ringkas
        if nilai["total"] >= 0.7:
            catatan["umpan_balik"] = "Respon bagus, natural dan sopan."
        else:
            petunjuk = (f"coba sebut kata kunci seperti "
                        f"{', '.join(g.target_kata[:2])}") \
                if nilai["cakupan_konten"] < 0.5 else "perbaiki tata bahasa/register"
            catatan["umpan_balik"] = f"Belum optimal — {petunjuk}."
        return catatan

    def laporan(self) -> Dict[str, Any]:
        """Laporan akhir sesi."""
        n = len(self.riwayat)
        return {
            "skenario": self.skenario.nama,
            "tingkat": self.skenario.tingkat,
            "giliran_selesai": n,
            "total_giliran": len(self.skenario.giliran),
            "rata_skor": round(self.skor_total / n, 3) if n else 0.0,
            "selesai": self.indeks >= len(self.skenario.giliran),
            "riwayat": [{"giliran": r["giliran"], "total": r["total"]}
                        for r in self.riwayat],
        }


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul roleplay (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        s = ambil_skenario("wawancara")
        ok = (len(s.giliran) == 3 and s.tingkat == 2
              and "diri Anda" in s.giliran[0].lawan_bicara)
        return ok, f"{s.nama}: {len(s.giliran)} giliran, tingkat {s.tingkat}"
    tambah("roleplay.bank_skenario", _t1)

    def _t2():
        skor, temuan = skor_grammar_lite("halo, saya dimana saja boleh")
        ok = skor < 1.0 and any("di mana" in t["pesan"] for t in temuan) \
            and any("kapital" in t["pesan"] for t in temuan)
        return ok, f"skor={skor}, temuan={len(temuan)}"
    tambah("roleplay.grammar_lite", _t2)

    def _t3():
        skor, temuan = skor_grammar_lite("Baik, terima kasih atas waktunya.")
        return skor == 1.0 and temuan == [], f"skor={skor}, temuan={temuan}"
    tambah("roleplay.grammar_bersih", _t3)

    def _t4():
        k1 = skor_kosakata("ya ya ya ya ya")
        k2 = skor_kosakata("Saya ingin memesan kopi manis dan roti bakar "
                           "dengan keju")
        return k1 < 0.5 < k2, f"TTR buruk={k1}, baik={k2}"
    tambah("roleplay.kosakata_ttr", _t4)

    def _t5():
        r1 = skor_register("Boleh saya minta mohon maaf?")
        r2 = skor_register("eh gimana caranya")
        return r1 > r2, f"formal={r1} > kasar={r2}"
    tambah("roleplay.register", _t5)

    def _t6():
        s = SesiRoleplay("kafe")
        g1 = s.giliran_saat_ini()
        r1 = s.respons("I would like a cup of coffee, please.")
        r2 = s.respons("Yes, a slice of cheesecake would be great, thank you.")
        r3 = s.respons("For here, please.")
        lap = s.laporan()
        ok = (g1.id_giliran == 1 and r1["cakupan_konten"] >= 0.6
              and "coffee" in r1["kata_target"]
              and lap["selesai"] and lap["rata_skor"] > 0.5
              and s.giliran_saat_ini() is None)
        return ok, f"3 giliran selesai, rata={lap['rata_skor']}"
    tambah("roleplay.sesi_multi_giliran", _t6)

    def _t7():
        # respons buruk harus mendapat skor lebih rendah + umpan balik
        s = SesiRoleplay("wawancara")
        baik = s.respons("Saya pengalaman lima tahun di bidang pendidikan "
                         "sekaligus pengembang.")
        s2 = SesiRoleplay("wawancara")
        buruk = s2.respons("ya")
        return baik["total"] > buruk["total"] and \
            "kata kunci" in buruk["umpan_balik"], \
            f"baik={baik['total']} > buruk={buruk['total']}"
    tambah("roleplay.umpan_balik", _t7)

    def _t8():
        try:
            ambil_skenario("tidak-ada")
            return False, "skenario tak dikenal seharusnya ditolak"
        except ValueError:
            return True, "skenario tak dikenal ditolak"
    tambah("roleplay.validasi", _t8)
    return hasil

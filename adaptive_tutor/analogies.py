"""
Analogi multi-modal, pembangun model-mental & jembatan antar-domain.

Rencana Upgrade — Aspek 19 (Hyper-Personalized Adaptive Tutor & Skill Mastery
Coach):
- Teknik 19.5: Multi-Modal Concept Analogy & Mental-Model Builder — bank
  templat analogi pasangan domain (listrik->air, memori->gudang), generator
  pemetaan konsep dengan pemeriksaan kelestarian relasi, spesifikasi diagram
  (mermaid).
- Teknik 19.14: Cross-Domain Concept Bridging — pencari jembatan: struktur
  relasi bersama antara domain yang dikuasai dan topik baru, tabel struktur
  isomorfik.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# relasi baku yang dipakai lintas domain (bahasa relasional)
RELASI = {
    "menekan": "mendorong/menyuburkan aliran",
    "menghambat": "mengurangi aliran",
    "menyimpan": "menampung sementara",
    "mengalir": "bergerak dari sumber ke muara",
    "sumber": "titik asal energi/materi",
    "membatasi": "menyempitkan jalur",
    "mengukur": "membaca besaran",
}

# ------------------------------------------------- bank templat analogi
# tiap domain: konsep -> (analog di domain pasangan, relasi ke konsep lain)
BANK_ANALOGI: Dict[str, Dict[str, Any]] = {
    "listrik->air": {
        "sumber": "listrik",
        "tujuan": "air",
        "pemetaan": {
            "tegangan": ("tekanan air", "menekan"),
            "arus": ("debit aliran", "mengalir"),
            "hambatan": ("penyempitan pipa", "menghambat"),
            "kapasitor": ("tangki penampung", "menyimpan"),
            "baterai": ("pompa air", "sumber"),
            "ampere meter": ("debit meter", "mengukur"),
        },
        "relasi": {
            # (konsep A, konsep B) -> relasi; dipetakan ke pasangan analognya
            ("tegangan", "arus"): "menekan",
            ("hambatan", "arus"): "menghambat",
            ("kapasitor", "arus"): "menyimpan",
            ("baterai", "arus"): "sumber",
        },
    },
    "memori->gudang": {
        "sumber": "komputer",
        "tujuan": "gudang",
        "pemetaan": {
            "ram": ("meja kerja depan pintu", "menyimpan"),
            "cache": ("rak di meja", "menyimpan"),
            "ssd": ("rak gudang utama", "menyimpan"),
            "cloud": ("gudang kota sebelah", "menyimpan"),
            "bandwidth": ("lebar pintu", "membatasi"),
            "latensi": ("waktu jalan ke rak", "menghambat"),
        },
        "relasi": {
            ("cache", "ram"): "menyimpan",
            ("ssd", "ram"): "menyimpan",
            ("bandwidth", "ram"): "membatasi",
            ("latensi", "ram"): "menghambat",
        },
    },
    "imun->tentara": {
        "sumber": "sistem imun",
        "tujuan": "pertahanan negara",
        "pemetaan": {
            "kulit": ("tembok benteng", "membatasi"),
            "sel-sarang": ("menara pengawas", "mengukur"),
            "antibodi": ("pasukan khusus", "menghambat"),
            "memori imun": ("arsip intelijen", "menyimpan"),
            "vaksin": ("latihan perang simulasi", "menyimpan"),
            "infeksi": ("serangan musuh", "mengalir"),
        },
        "relasi": {
            ("vaksin", "memori imun"): "menyimpan",
            ("antibodi", "infeksi"): "menghambat",
            ("kulit", "infeksi"): "membatasi",
        },
    },
}


@dataclass
class PemetaanAnalogi:
    """Hasil pemetaan satu konsep sumber ke domain target."""
    konsep_sumber: str
    konsep_target: str
    relasi: str
    terjaga: Optional[bool] = None  # None = belum diperiksa


def _pasangan_peta(bank: Dict[str, Any], konsep: str) -> Tuple[Optional[str], Optional[str]]:
    """Ambil (analog, relasi) sebuah konsep; nilai str tunggal ditoleransi."""
    v = bank["pemetaan"].get(konsep)
    if v is None:
        return None, None
    if isinstance(v, str):
        return v, "terkait"
    return v[0], v[1]


def buat_pemetaan(kode_domain: str) -> List[PemetaanAnalogi]:
    """Bangun seluruh pemetaan konsep untuk satu pasangan domain."""
    bank = BANK_ANALOGI[kode_domain]
    return [PemetaanAnalogi(k, v[0], v[1])
            for k, v in bank["pemetaan"].items()]


def cek_kelestarian_relasi(kode_domain: str) -> Dict[str, Any]:
    """Periksa kelestarian relasi: pasangan (A,B) di sumber harus punya
    pasangan analog (A',B') yang relasinya sama di domain target.

    Karena bank menyimpan relasi per pasangan sumber, kelestarian diuji dengan
    aturan struktural: relasi tiap pasangan harus tetap konsisten saat kedua
    konsep dipetakan (relasi tidak berubah nama).
    """
    bank = BANK_ANALOGI[kode_domain]
    peta = bank["pemetaan"]
    hasil: List[Dict[str, Any]] = []
    for (a, b), relasi in bank["relasi"].items():
        a_t, _ra = _pasangan_peta(bank, a)
        b_t, _rb = _pasangan_peta(bank, b)
        terjaga = a_t is not None and b_t is not None
        hasil.append({
            "sumber": f"{a} --{relasi}--> {b}",
            "target": f"{a_t} --{relasi}--> {b_t}" if terjaga else "PEMETAAN HILANG",
            "relasi": relasi, "terjaga": terjaga,
        })
    return {"domain": kode_domain, "jumlah_relasi": len(hasil),
            "semua_terjaga": all(h["terjaga"] for h in hasil), "relasi": hasil}


def diagram_mermaid(kode_domain: str) -> str:
    """Spesifikasi diagram analogi dalam sintaks mermaid graph LR."""
    bank = BANK_ANALOGI[kode_domain]
    baris = [f"graph LR",
             f"  subgraph {bank['sumber'].replace(' ', '_')}[{bank['sumber'].capitalize()}]"]
    for k in bank["pemetaan"]:
        baris.append(f"    {k.replace(' ', '_')}[{k}]")
    baris.append("  end")
    baris.append(f"  subgraph {bank['tujuan'].replace(' ', '_')}[{bank['tujuan'].capitalize()}]")
    for k in bank["pemetaan"]:
        analog, _r = _pasangan_peta(bank, k)
        baris.append(f"    {analog.replace(' ', '_')}[{analog}]")
    baris.append("  end")
    for k in bank["pemetaan"]:
        analog, _r = _pasangan_peta(bank, k)
        baris.append(f"  {k.replace(' ', '_')} -.->|analogi| {analog.replace(' ', '_')}")
    return "\n".join(baris)


# ------------------------------------------- Teknik 19.14: bridge finder
def struktur_domain(kode_domain: str) -> Dict[Tuple[str, str], str]:
    """Struktur relasi domain sumber: pasangan konsep -> relasi."""
    bank = BANK_ANALOGI[kode_domain]
    return dict(bank["relasi"])


def cari_jembatan(domain_dikuasai: str, topik_baru: str,
                  bank: Optional[Dict[str, Dict[str, Any]]] = None
                  ) -> Dict[str, Any]:
    """Cari struktur isomorfik bersama antara domain dikuasai & topik baru.

    Topik baru dipetakan lewat bank analogi yang menyebutnya sebagai sumber
    atau tujuan; jembatan = relasi yang muncul di kedua struktur.
    """
    bank = bank or BANK_ANALOGI
    kandidat: List[str] = []
    for kode, b in bank.items():
        if domain_dikuasai in (b["sumber"], b["tujuan"]) and \
                topik_baru in (b["sumber"], b["tujuan"]):
            kandidat.append(kode)
    if not kandidat:
        return {"ditemukan": False, "kode": None, "jembatan": [],
                "pesan": f"belum ada templat analogi {domain_dikuasai!r} <-> {topik_baru!r}"}
    kode = kandidat[0]
    cek = cek_kelestarian_relasi(kode)
    return {
        "ditemukan": True, "kode": kode,
        "domain_dikuasai": domain_dikuasai, "topik_baru": topik_baru,
        "jembatan": cek["relasi"], "semua_terjaga": cek["semua_terjaga"],
    }


def tabel_isomorfik(kode_domain: str) -> List[Dict[str, str]]:
    """Tabel struktur isomorfik: konsep sumber | relasi | konsep target."""
    bank = BANK_ANALOGI[kode_domain]
    baris = []
    for k in bank["pemetaan"]:
        analog, relasi = _pasangan_peta(bank, k)
        baris.append({"konsep_sumber": k, "relasi": relasi,
                      "konsep_target": analog})
    return baris


def model_mental(kode_domain: str, konsep: str) -> Optional[Dict[str, Any]]:
    """Bangun penjelasan model-mental untuk satu konsep via analogi."""
    bank = BANK_ANALOGI.get(kode_domain)
    if not bank or konsep not in bank["pemetaan"]:
        return None
    analog, relasi = bank["pemetaan"][konsep]
    return {
        "konsep": konsep, "domain_sumber": bank["sumber"],
        "analog": analog, "domain_analog": bank["tujuan"], "relasi": relasi,
        "narasi": (f"Pikirkan {konsep} ({bank['sumber']}) seperti {analog} "
                   f"({bank['tujuan']}): relasi '{RELASI.get(relasi, relasi)}'."),
    }


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul analogies (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        p = buat_pemetaan("listrik->air")
        return (len(p) == 6 and p[0].konsep_target == "tekanan air"
                and p[0].relasi == "menekan"), f"{len(p)} pemetaan, contoh={p[0]}"
    tambah("analogies.pemetaan", _t1)

    def _t2():
        cek = cek_kelestarian_relasi("listrik->air")
        ok = cek["semua_terjaga"] and cek["jumlah_relasi"] == 4
        # relasi tegangan->arus harus terjaga sebagai tekanan air -> debit
        r0 = cek["relasi"][0]
        ok = ok and "tekanan air" in r0["target"] and "debit" in r0["target"]
        return ok, f"{cek['jumlah_relasi']} relasi, contoh: {r0['sumber']} => {r0['target']}"
    tambah("analogies.kelestarian_relasi", _t2)

    def _t3():
        d = diagram_mermaid("memori->gudang")
        ok = (d.startswith("graph LR") and "ram[ram]" in d
              and "-.->|analogi|" in d and "subgraph" in d)
        return ok, f"mermaid {len(d)} byte, {d.count('-.->')} panah analogi"
    tambah("analogies.diagram_mermaid", _t3)

    def _t4():
        t = tabel_isomorfik("imun->tentara")
        kulit = [b for b in t if b["konsep_sumber"] == "kulit"][0]
        return (len(t) == 6 and kulit["konsep_target"] == "tembok benteng"
                and kulit["relasi"] == "membatasi"), f"{len(t)} baris isomorfik"
    tambah("analogies.tabel_isomorfik", _t4)

    def _t5():
        j = cari_jembatan("listrik", "air")
        ok = j["ditemukan"] and j["kode"] == "listrik->air" and j["semua_terjaga"]
        j2 = cari_jembatan("kuantum", "memasak")
        return ok and not j2["ditemukan"], \
            f"jembatan listrik-air={'ya' if j['ditemukan'] else 'tidak'}, "
    tambah("analogies.jembatan", _t5)

    def _t6():
        mm = model_mental("listrik->air", "kapasitor")
        mm_kosong = model_mental("listrik->air", "fusi dingin")
        ok = (mm is not None and "tangki" in mm["narasi"]
              and mm["analog"] == "tangki penampung" and mm_kosong is None)
        return ok, mm["narasi"][:60] if mm else "gagal"
    tambah("analogies.model_mental", _t6)

    def _t7():
        # seluruh bank: kelestarian relasi harus terjaga di semua templat
        cek_all = {kode: cek_kelestarian_relasi(kode)["semua_terjaga"]
                   for kode in BANK_ANALOGI}
        return all(cek_all.values()), cek_all
    tambah("analogies.bank_lengkap", _t7)
    return hasil

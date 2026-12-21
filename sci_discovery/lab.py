"""
Generator protokol lab & pemeriksa keselamatan bahan kimia (SDS/GHS).

Rencana Upgrade — Aspek 18 (Scientific Discovery, Bioinformatics & Molecular
Simulation):
- Teknik 18.6: Automated Lab Protocol & Wet-Lab SOP Generator — perhitungan
  molaritas/pengenceran (C1V1=C2V2) dengan pemeriksaan satuan, perencana
  serial dilution, generator langkah (waktu/volume/keselamatan), ekspor
  Markdown.
- Teknik 18.7: Chemical Safety & SDS Hazard Compliance Checker — dekoder
  pernyataan bahaya GHS (Hxxx), pikogram, tabel kelompok penyimpanan yang
  tidak kompatibel, generator checklist, dan rekomendasi APD berbasis aturan.

Seluruhnya murni Python (stdlib saja).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# --------------------------------------------------------- konversi satuan
FAKTOR_SATUAN: Dict[str, float] = {
    "M": 1.0, "mM": 1e-3, "uM": 1e-6, "µM": 1e-6, "nM": 1e-9,
    "L": 1.0, "mL": 1e-3, "uL": 1e-6, "µL": 1e-6,
}
SATUAN_KONSENTRASI = {"M", "mM", "uM", "µM", "nM"}
SATUAN_VOLUME = {"L", "mL", "uL", "µL"}


def _ke_satuan_dasar(nilai: float, satuan: str, keluarga: set) -> float:
    """Konversi ke satuan dasar (M atau L) dengan validasi keluarga satuan."""
    if satuan not in FAKTOR_SATUAN:
        raise ValueError(f"Satuan tidak dikenal: {satuan!r}")
    if satuan not in keluarga:
        raise ValueError(f"Satuan {satuan!r} bukan bagian keluarga {sorted(keluarga)}")
    return nilai * FAKTOR_SATUAN[satuan]


def molaritas(massa_g: float, mr: float, volume: float, satuan_vol: str = "L") -> float:
    """Molaritas (mol/L) dari massa zat, massa molar (g/mol), dan volume."""
    if mr <= 0 or volume <= 0:
        raise ValueError("Mr dan volume harus > 0")
    vol_l = _ke_satuan_dasar(volume, satuan_vol, SATUAN_VOLUME)
    return massa_g / (mr * vol_l)


def massa_untuk_molaritas(molar: float, mr: float, volume: float,
                          satuan_vol: str = "L") -> float:
    """Massa (g) yang perlu ditimbang untuk mencapai molaritas tertentu."""
    vol_l = _ke_satuan_dasar(volume, satuan_vol, SATUAN_VOLUME)
    return molar * mr * vol_l


def pengenceran(c1: float, v2: float, c2: float) -> float:
    """Volume stok V1 = C2*V2/C1 (semua satuan konsisten; C1V1=C2V2)."""
    if c1 <= 0:
        raise ValueError("C1 harus > 0")
    return (c2 * v2) / c1


@dataclass
class LangkahSerial:
    """Satu langkah serial dilution: transfer + pengencer."""
    langkah: int
    vol_ambil: float
    vol_pengencer: float
    faktor: float
    konsentrasi: float


def rencana_serial_dilution(c_stok: float, c_akhir: float, langkah: int,
                            vol_per_tabung: float = 200.0
                            ) -> Tuple[List[LangkahSerial], float]:
    """Rencanakan serial dilution seragam dari stok ke konsentrasi akhir.

    Faktor per langkah f = (c_akhir/c_stok)^(1/langkah); volume pengencer
    dihitung agar total volume per tabung = vol_per_tabung.
    Return (daftar langkah, faktor total).
    """
    if c_akhir <= 0 or c_stok <= c_akhir:
        raise ValueError("Harus 0 < c_akhir < c_stok")
    f = (c_akhir / c_stok) ** (1.0 / langkah)
    vol_ambil = vol_per_tabung * f
    vol_pengencer = vol_per_tabung - vol_ambil
    daftar: List[LangkahSerial] = []
    c = c_stok
    for i in range(1, langkah + 1):
        c = c_stok * (f ** i)
        daftar.append(LangkahSerial(i, round(vol_ambil, 2),
                                    round(vol_pengencer, 2), round(f, 4), c))
    return daftar, f


# ------------------------------------------------- GHS / SDS (Teknik 18.7)
PERNYATAAN_H: Dict[str, str] = {
    "H200": "Bahan peledak tak stabil", "H201": "Bahan peledak massa bahaya ledakan",
    "H202": "Bahan peledak, proyeksi", "H203": "Bahan peledak, bahaya kebakaran/ledakan",
    "H220": "Gas sangat mudah menyala", "H221": "Gas mudah menyala",
    "H222": "Aerosol sangat mudah menyala", "H225": "Cairan sangat mudah menyala",
    "H226": "Cairan mudah menyala", "H228": "Padatan mudah menyala",
    "H240": "Pengoksidasi: pemanasan bisa menyebabkan ledakan",
    "H272": "Pengoksidasi: memperbesar kebakaran",
    "H290": "Korosif terhadap logam",
    "H301": "Beracun bila tertelan", "H302": "Berbahaya bila tertelan",
    "H304": "Fatal bila tertelan masuk saluran napas",
    "H311": "Beracun bila kontak kulit", "H312": "Berbahaya kontak kulit",
    "H314": "Menyebabkan luka bakar kulit & mata berat",
    "H315": "Menyebabkan iritasi kulit",
    "H317": "Menyebabkan alergi kulit",
    "H318": "Menyebabkan cedera mata serius", "H319": "Menyebabkan iritasi mata",
    "H331": "Beracun bila terhirup", "H332": "Berbahaya bila terhirup",
    "H334": "Menyebabkan alergi saluran napas bila terhirup",
    "H335": "Menyebabkan iritasi saluran napas",
    "H340": "Menyebabkan mutasi genetik",
    "H341": "Diduga menyebabkan mutasi genetik",
    "H350": "Menyebabkan kanker", "H351": "Diduga menyebabkan kanker",
    "H360": "Merusak kesuburan / janin",
    "H361": "Diduga merusak kesuburan / janin",
    "H370": "Merusak organ", "H371": "Diduga merusak organ",
    "H400": "Sangat beracun bagi kehidupan air",
    "H410": "Sangat beracun bagi kehidupan air, efek berkepanjangan",
    "H411": "Beracun bagi kehidupan air",
}
PIKTOGRAM: Dict[str, Tuple[str, str]] = {
    # kode pikogram GHS -> (nama, H-code pemicu utama)
    "GHS01": ("Bahan peledak", ("H200", "H201", "H202", "H203", "H240")),
    "GHS02": ("Mudah menyala", ("H220", "H222", "H225", "H226", "H228")),
    "GHS03": ("Pengoksidasi", ("H272", "H240")),
    "GHS04": ("Gas bertekanan", ()),
    "GHS05": ("Korosif", ("H314", "H318", "H290")),
    "GHS06": ("Beracun akut", ("H301", "H311", "H331", "H304")),
    "GHS07": ("Iritan / berbahaya", ("H302", "H312", "H315", "H319",
                                      "H332", "H335", "H317")),
    "GHS08": ("Bahaya kesehatan kronis", ("H340", "H341", "H350", "H351",
                                           "H360", "H361", "H370", "H371", "H334")),
    "GHS09": ("Bahaya lingkungan", ("H400", "H410", "H411")),
}

# kelompok penyimpanan yang TIDAK BOLEH bersebelahan
KOMPATIBILITAS: List[Tuple[str, str, str]] = [
    ("asam kuat", "basa kuat", "reaksi penetralan eksotermik"),
    ("asam kuat", "sianida", "pelepasan HCN beracun"),
    ("pengoksidasi", "pelarut organik mudah menyala", "risiko kebakaran/ledakan"),
    ("pengoksidasi", "asam kuat", "pelepasan gas beracun (mis. Cl2)"),
    ("logam aktif (Na, K)", "air", "reaksi violent + H2"),
    ("hidroflourik (HF)", "kaca/silika", "korosi wadah kaca"),
]

KELOMPOK_BAHAN: Dict[str, Tuple[str, ...]] = {
    "asam kuat": ("HCl", "H2SO4", "HNO3", "HClO4", "TFA"),
    "basa kuat": ("NaOH", "KOH", "NH4OH"),
    "pengoksidasi": ("H2O2", "KMnO4", "K2S2O8", "NaOCl", "HNO3"),
    "pelarut organik mudah menyala": ("etanol", "aseton", "eter", "heksana",
                                       "etil asetat", "metanol", "THF"),
    "logam aktif (Na, K)": ("Na", "K", "Li"),
}


def dekode_h(kode: str) -> str:
    """Dekode satu kode pernyataan bahaya GHS Hxxx -> teks."""
    return PERNYATAAN_H.get(kode.upper(), f"Kode {kode} tidak ada di tabel (periksa SDS)")


def pikogram_dari_h(daftar_h: List[str]) -> List[Tuple[str, str]]:
    """Peta kode H -> daftar pikogram GHS yang relevan."""
    milik: List[Tuple[str, str]] = []
    himp = {k.upper() for k in daftar_h}
    for kode, (nama, pemicu) in PIKTOGRAM.items():
        if himp & set(pemicu):
            milik.append((kode, nama))
    return milik


def cek_kompatibilitas_penyimpanan(bahan_a: str, bahan_b: str) -> Optional[str]:
    """Return alasan ketidakkompatibel bila dua bahan tak boleh disimpan bersama."""
    def kelompok(nama: str) -> Optional[str]:
        n = nama.lower()
        for kel, anggota in KELOMPOK_BAHAN.items():
            if n in {a.lower() for a in anggota} or any(a.lower() in n for a in anggota):
                return kel
        return None
    ka, kb = kelompok(bahan_a), kelompok(bahan_b)
    if ka and kb and ka != kb:
        for x, y, alasan in KOMPATIBILITAS:
            if {x, y} == {ka, kb}:
                return f"TIDAK KOMPATIBEL ({bahan_a} vs {bahan_b}): {alasan}"
    return None


def rekomendasi_apd(daftar_h: List[str]) -> List[str]:
    """Rekomendasi alat pelindung diri (APD) berbasis kode bahaya."""
    himp = {k.upper() for k in daftar_h}
    apd: List[str] = ["Kacamata pelindung tertutup (wajib umum lab)",
                      "Sarung tangan nitril", "Mantel lab katun"]
    if himp & {"H301", "H311", "H331", "H304"}:
        apd.append("Sarung tangan dobel + kerja di fume hood (beracun akut)")
    if himp & {"H314", "H318", "H290"}:
        apd.append("Pelindung wajah + apron asam (korosif)")
    if himp & {"H225", "H226", "H220"}:
        apd.append("Jauhkan api terbuka; gunakan wadah anti-ledak")
    if himp & {"H350", "H360", "H340", "H370"}:
        apd.append("Fume hood wajib + respirator bila konsentrasi tinggi")
    return apd


def checklist_sds(daftar_h: List[str], bahan: str = "zat uji") -> List[str]:
    """Checklist kepatuhan SDS sebelum eksperimen dimulai."""
    daftar = [
        f"[ ] SDS {bahan} tersedia & masih berlaku (<5 tahun)",
        "[ ] Pernyataan bahaya (H) dan tindakan pencegahan (P) dibaca",
        "[ ] Pemadam & pancaran mata (eyewash) terverifikasi",
    ]
    pik = pikogram_dari_h(daftar_h)
    if pik:
        daftar.append("[ ] Label pikogram GHS ditempel: " + ", ".join(
            f"{k} {n}" for k, n in pik))
    if any(k in PERNYATAAN_H and PERNYATAAN_H[k].startswith("Sangat beracun")
           for k in daftar_h):
        daftar.append("[ ] Koordinasi rencana penanganan tumpahan khusus")
    return daftar


# --------------------------------------------------------- SOP generator
def generator_langkah(rencana: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Generator langkah SOP: kolom waktu, volume, dan catatan keselamatan."""
    langkah: List[Dict[str, Any]] = []
    n = 1
    for zat in rencana.get("larutan", []):
        langkah.append({
            "no": n, "waktu": "0-10 min", "aksi": (
                f"Timbang {zat['massa_g']} g {zat['nama']} (MR {zat['mr']} g/mol)"),
            "volume": "-", "keselamatan": zat.get("peringatan", "sarung tangan"),
        })
        n += 1
        langkah.append({
            "no": n, "waktu": "+5 min", "aksi": (
                f"Larutkan dalam {zat['pelarut']} hingga tanda {zat['volume']}"),
            "volume": zat["volume"], "keselamatan": "wadah kelas A, homogenkan",
        })
        n += 1
    for sd in rencana.get("serial", []):
        langkah.append({
            "no": n, "waktu": "+2 min/tabung", "aksi": (
                f"Serial dilution {sd['langkah']} langkah: ambil {sd['vol_ambil']} "
                f"dan encerkan dengan {sd['vol_pengencer']}"),
            "volume": f"{sd['vol_ambil']} + {sd['vol_pengencer']}",
            "keselamatan": "ganti tip tiap transfer (hindari kontaminasi)",
        })
        n += 1
    return langkah


def ekspor_markdown(judul: str, rencana: Dict[str, Any],
                    daftar_h: Optional[List[str]] = None) -> str:
    """Ekspor SOP lengkap (perhitungan + langkah + keselamatan) ke Markdown."""
    baris = [f"# SOP: {judul}", "",
             "## Perhitungan Larutan", "",
             "| Zat | Massa (g) | MR (g/mol) | Volume | Molaritas |",
             "|---|---|---|---|---|"]
    for z in rencana.get("larutan", []):
        mol = molaritas(z["massa_g"], z["mr"], 1.0)
        baris.append(f"| {z['nama']} | {z['massa_g']} | {z['mr']} | "
                     f"{z['volume']} | {mol:.4f} M |")
    langkah = generator_langkah(rencana)
    baris += ["", "## Langkah Kerja", "",
              "| No | Waktu | Aksi | Volume | Keselamatan |",
              "|---|---|---|---|---|"]
    for l in langkah:
        baris.append(f"| {l['no']} | {l['waktu']} | {l['aksi']} | "
                     f"{l['volume']} | {l['keselamatan']} |")
    if daftar_h:
        baris += ["", "## Keselamatan (SDS/GHS)", ""]
        for k in daftar_h:
            baris.append(f"- **{k}**: {dekode_h(k)}")
        baris.append("")
        baris += [f"- {c}" for c in checklist_sds(daftar_h)]
        baris += ["", "### APD yang direkomendasikan"]
        baris += [f"- {a}" for a in rekomendasi_apd(daftar_h)]
    return "\n".join(baris) + "\n"


# ------------------------------------------------------------------- SMOKE
def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul lab (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:  # pragma: no cover
            hasil.append((nama, False, repr(e)))

    def _t1():
        # 58.44 g NaCl dalam 1 L -> 1.0000 M (MR NaCl = 58.44)
        m = molaritas(58.44, 58.44, 1.0)
        return abs(m - 1.0) < 1e-9, f"{m:.4f} M"
    tambah("lab.molaritas", _t1)

    def _t2():
        # C1V1=C2V2: 2 M stok -> 0.5 M sebanyak 100 mL butuh V1 = 25 mL
        v1 = pengenceran(2.0, 100.0, 0.5)
        return abs(v1 - 25.0) < 1e-9, f"V1={v1} mL"
    tambah("lab.pengenceran", _t2)

    def _t3():
        # unit sanity: 100 mM + 900 uL? -> konversi satuan konsisten
        m = molaritas(5.844, 58.44, 100.0, "mL")
        ok = abs(m - 1.0) < 1e-9
        err = ""
        try:
            molaritas(1, 1, 1, "g")  # satuan salah harus ditolak
        except ValueError as e:
            err = "ditolak: " + str(e)[:40]
        return ok and bool(err), f"molaritas(mL)={m:.3f}, satuan salah {err}"
    tambah("lab.sanity_satuan", _t3)

    def _t4():
        langkah, f = rencana_serial_dilution(1.0, 0.001, 3, 200.0)
        # faktor per langkah = (1e-3)^(1/3) ~ 0.1
        ok = abs(f - 0.1) < 1e-6 and len(langkah) == 3
        ok = ok and abs(langkah[-1].konsentrasi - 0.001) < 1e-6
        return ok, f"f={f:.4f}, c_akhir={langkah[-1].konsentrasi}"
    tambah("lab.serial_dilution", _t4)

    def _t5():
        teks = dekode_h("H225")
        pik = pikogram_dari_h(["H225", "H319"])
        ok = "menyala" in teks.lower() and any(k == "GHS02" for k, _ in pik)
        return ok, f"{teks} | pikogram={[k for k, _ in pik]}"
    tambah("lab.dekode_ghs", _t5)

    def _t6():
        masalah = cek_kompatibilitas_penyimpanan("H2O2", "aseton")
        aman = cek_kompatibilitas_penyimpanan("NaOH", "KOH")
        return masalah is not None and aman is None, f"masalah={masalah}"
    tambah("lab.kompatibilitas", _t6)

    def _t7():
        apd = rekomendasi_apd(["H301", "H314"])
        md = ekspor_markdown("Uji Cek", {
            "larutan": [{"nama": "NaCl", "massa_g": 5.844, "mr": 58.44,
                         "volume": "100 mL", "pelarut": "air murni"}],
            "serial": [],
        }, daftar_h=["H315"])
        ok = any("fume hood" in a or "Pelindung wajah" in a for a in apd)
        return ok and "# SOP" in md and "58.44" in md, f"APD={len(apd)} item, md={len(md)} byte"
    tambah("lab.sop_markdown", _t7)
    return hasil

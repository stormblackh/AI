"""
Analitik Pembelajaran & Visualisator Pohon Keahlian.

Rencana Upgrade — Aspek 19 (Hyper-Personalized Adaptive Tutor & Skill
Mastery Coach), Teknik 19.15: Learning Analytics & Skill-Tree Progress
Visualizer.

- ``PohonKeahlian``: pembungkus ``GrafPenguasaan`` BKT (Teknik 19.1)
  yang menambahkan status pohon — ``mastered`` / ``learning`` /
  ``locked`` / ``ready`` — beserta persentase penguasaan per simpul.
- Analitik: ``kecepatan`` (keahlian baru dikuasai per minggu dari log
  aktivitas) dan ``ramalan_retensi`` (proyeksi retrievability memakai
  kurva-lupa power-law FSRS — Teknik 19.8 — atas stabilitas taksiran
  ``S ≈ pL × jumlah latihan``).
- Visual: ``mermaid`` (diagram status berwarna via ``classDef``) dan
  ``svg`` (perender pohon murni-string dengan warna status per simpul).
- ``aksi_berikutnya``: daftar aksi terbaik berikutnya dari penguasaan
  BKT + prasyarat (simpul terbuka dengan pL tertinggi lebih dulu).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

try:  # sebagai modul paket: python -m adaptive_tutor
    from .bkt import GrafPenguasaan, ParameterBKT, update_bkt
    from .fsrs import retrievability
except ImportError:  # eksekusi mandiri: python3 adaptive_tutor/skill_tree.py
    from bkt import GrafPenguasaan, ParameterBKT, update_bkt  # type: ignore
    from fsrs import retrievability  # type: ignore

__all__ = ["PohonKeahlian", "SMOKE"]

# warna status pohon (dipakai mermaid + svg)
WARNA = {"mastered": "#16a34a", "learning": "#d97706",
         "locked": "#6b7280", "ready": "#2563eb"}


def _id_mermaid(nama: str) -> str:
    """Id simpul mermaid: hanya alfanumerik + garis bawah."""
    return re.sub(r"\W+", "_", nama).strip("_") or "simpul"


class PohonKeahlian:
    """Pohon keahlian berstatus + analitik + visual (berbasis BKT)."""

    def __init__(self, definisi: Optional[List[Tuple]] = None,
                 ambang: float = 0.9) -> None:
        """Bangun pohon dari ``[(nama, [prasyarat], ParameterBKT?), ...]``."""
        self.graf = GrafPenguasaan(ambang=ambang)
        for nama, prasyarat, *param in (definisi or []):
            self.graf.tambah(nama, prasyarat,
                             param[0] if param else None)
        self.log: List[Tuple[float, str, bool]] = []  # (hari, keahlian, benar)

    # ----------------------------------------------------------- status
    def status_pohon(self) -> List[Dict[str, Any]]:
        """Status seluruh simpul: mastered/learning/locked/ready + %."""
        baris = []
        for laporan in self.graf.laporan():
            s = self.graf.simpul[laporan["keahlian"]]
            baris.append({"keahlian": s.nama, "status": laporan["status"],
                          "pL": round(s.pL, 4),
                          "persen": self.graf.persen_penguasaan(s.nama),
                          "prasyarat": s.prasyarat})
        return baris

    def _status(self, nama: str) -> str:
        """Status satu simpul."""
        for baris in self.status_pohon():
            if baris["keahlian"] == nama:
                return str(baris["status"])
        return "locked"

    # ----------------------------------------------------------- log BKT
    def catat(self, keahlian: str, benar: bool, hari: float) -> float:
        """Catat satu latihan (BKT update + log waktu utk analitik)."""
        pL = self.graf.jawab(keahlian, benar)
        self.log.append((hari, keahlian, benar))
        return pL

    # ----------------------------------------------------------- analitik
    def kecepatan(self, hari_ini: float) -> float:
        """Kecepatan belajar: keahlian yang BARU dikuasai per minggu.

        Transisi penguasaan direkonstruksi dari log: pL lintasan BKT
        dihitung ulang per keahlian; hari pertama pL melampaui ambang
        dihitung sebagai hari penguasaan.
        """
        if not self.log:
            return 0.0
        per_keahlian: Dict[str, List[Tuple[float, bool]]] = {}
        for hari, nama, benar in self.log:
            per_keahlian.setdefault(nama, []).append((hari, benar))
        hari_dikuasai: List[float] = []
        for nama, riwayat in per_keahlian.items():
            simpul = self.graf.simpul[nama]
            pL, penguasaan_hari = simpul.param.pL0, None
            for hari, benar in riwayat:
                pL = update_bkt(pL, benar, simpul.param)  # jalur murni
                if penguasaan_hari is None and pL >= self.graf.ambang:
                    penguasaan_hari = hari
            if penguasaan_hari is not None:
                hari_dikuasai.append(penguasaan_hari)
        if not hari_dikuasai:
            return 0.0
        awal = min(hari for hari, _n, _b in self.log)
        rentang_minggu = max((hari_ini - awal) / 7.0, 1.0 / 7.0)
        return round(len(hari_dikuasai) / rentang_minggu, 2)

    def ramalan_retensi(self, hari_depan: float = 7.0
                        ) -> Dict[str, float]:
        """Proyeksi retensi tiap keahlian berlatih (kurva FSRS).

        Stabilitas taksiran heuristik ``S ≈ pL × jumlah latihan`` hari;
        retensi = R(t+S) power-law FSRS (Teknik 19.8).
        """
        out: Dict[str, float] = {}
        for nama, simpul in self.graf.simpul.items():
            if not simpul.riwayat:
                continue
            s_taksir = max(0.1, simpul.pL * len(simpul.riwayat))
            out[nama] = round(retrievability(s_taksir, hari_depan), 4)
        return out

    # ----------------------------------------------------------- visual
    def mermaid(self) -> str:
        """Diagram Mermaid ``graph TD`` dengan pewarnaan status."""
        baris = ["graph TD"]
        baris += ["  classDef %s fill:%s,color:#fff" % (st, warna)
                  for st, warna in WARNA.items()]
        untuk_status = []
        for baris_status in self.status_pohon():
            sid = _id_mermaid(baris_status["keahlian"])
            baris.append("  %s:::%s" % (sid, baris_status["status"]))
            untuk_status.append((baris_status, sid))
        for baris_status, sid in untuk_status:
            for prasyarat in baris_status["prasyarat"]:
                if prasyarat in self.graf.simpul:
                    baris.append("  %s --> %s" % (_id_mermaid(prasyarat),
                                                  sid))
        return "\n".join(baris) + "\n"

    def _kedalaman(self) -> Dict[str, int]:
        """Kedalaman tiap simpul (prasyarat selalu lebih dangkal)."""
        kedalaman: Dict[str, int] = {}

        def hitung(nama: str) -> int:
            if nama in kedalaman:
                return kedalaman[nama]
            m = self.graf.simpul[nama]
            kedalaman[nama] = 1 + max(
                (hitung(p) for p in m.prasyarat
                 if p in self.graf.simpul), default=-1)
            return kedalaman[nama]

        for nama in self.graf.simpul:
            hitung(nama)
        return kedalaman

    def svg(self, lebar: int = 640) -> str:
        """Render pohon sebagai SVG murni-string dengan warna status."""
        status = {b["keahlian"]: b for b in self.status_pohon()}
        kedalaman = self._kedalaman()
        per_baris: Dict[int, List[str]] = {}
        for nama in sorted(self.graf.simpul, key=lambda n: kedalaman[n]):
            per_baris.setdefault(kedalaman[nama], []).append(nama)
        baris_max = max(per_baris) + 1 if per_baris else 1
        tinggi = 30 + baris_max * 70
        w_kotak = min(170, max(96, (lebar - 40) // max(
            1, max((len(v) for v in per_baris.values()), default=1))))
        bagian = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" '
                  'height="%d" font-family="sans-serif">' % (lebar, tinggi)]
        posisi: Dict[str, Tuple[int, int]] = {}
        for baris_ke, nama_list in sorted(per_baris.items()):
            for i, nama in enumerate(nama_list):
                x = 20 + i * (w_kotak + 16)
                y = 18 + baris_ke * 70
                posisi[nama] = (x + w_kotak // 2, y + 24)
        for nama, (cx, cy) in posisi.items():
            for prasyarat in self.graf.simpul[nama].prasyarat:
                if prasyarat in posisi:
                    px, py = posisi[prasyarat]
                    bagian.append('<line x1="%d" y1="%d" x2="%d" y2="%d" '
                                  'stroke="#94a3b8" stroke-width="1.5"/>'
                                  % (px, py, cx, cy))
        for baris_ke, nama_list in sorted(per_baris.items()):
            for i, nama in enumerate(nama_list):
                x = 20 + i * (w_kotak + 16)
                y = 18 + baris_ke * 70
                b = status[nama]
                bagian.append(
                    '<rect x="%d" y="%d" width="%d" height="48" rx="8" '
                    'fill="%s"/>' % (x, y, w_kotak, WARNA[b["status"]]))
                label = nama if len(nama) <= 16 else nama[:15] + "…"
                bagian.append('<text x="%d" y="%d" fill="#fff" '
                              'font-size="12" text-anchor="middle">%s</text>'
                              % (x + w_kotak // 2, y + 20, label))
                bagian.append('<text x="%d" y="%d" fill="#fff" '
                              'font-size="10" text-anchor="middle">%s %s%%'
                              '</text>' % (x + w_kotak // 2, y + 36,
                                           b["status"], b["persen"]))
        bagian.append("</svg>")
        return "".join(bagian)

    # ----------------------------------------------------------- aksi
    def aksi_berikutnya(self, k: int = 3) -> List[Dict[str, Any]]:
        """Aksi belajar terbaik berikutnya: simpul terbuka (tidak
        terkunci, belum dikuasai) diurut pL tertinggi — paling dekat
        ambang penguasaan diprioritaskan."""
        kandidat = []
        for baris in self.status_pohon():
            if baris["status"] in ("locked", "mastered"):
                continue
            kandidat.append(baris)
        kandidat.sort(key=lambda b: -b["pL"])
        hasil = []
        for b in kandidat[:k]:
            hasil.append({
                "aksi": "latih:%s" % b["keahlian"],
                "keahlian": b["keahlian"], "pL": b["pL"],
                "persen": b["persen"],
                "alasan": "prasyarat terpenuhi; penguasaan %s%% — %s"
                          % (b["persen"], "dekat ambang" if b["pL"] >= 0.5
                             else "bangun fondasi dulu")})
        return hasil


# ------------------------------------------------------------------- SMOKE

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul skill_tree (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def tambah(nama: str, fn) -> None:
        try:
            ok, det = fn()
            hasil.append((nama, bool(ok), str(det)))
        except Exception as e:
            hasil.append((nama, False, repr(e)))

    def _pohon() -> PohonKeahlian:
        cepat = ParameterBKT(pL0=0.5, pT=0.4, pG=0.1, pS=0.1)
        return PohonKeahlian([
            ("aritmetika", [], cepat),
            ("aljabar", ["aritmetika"], cepat),
            ("kalkulus", ["aljabar"], cepat),
            ("vektor", ["aritmetika"], cepat)], ambang=0.9)

    def _t1():
        p = _pohon()
        p.catat("aritmetika", True, hari=1)   # pL 0.5 -> 0.94 (mastered)
        st = {b["keahlian"]: b["status"] for b in p.status_pohon()}
        ok = (st == {"aritmetika": "mastered", "aljabar": "ready",
                     "kalkulus": "locked", "vektor": "ready"}
              and p._status("aritmetika") == "mastered")
        p.catat("aljabar", False, hari=2)     # riwayat ada → learning
        st2 = {b["keahlian"]: b["status"] for b in p.status_pohon()}
        return ok and st2["aljabar"] == "learning", \
            f"status awal={st} lalu aljabar=learning"
    tambah("skill_tree.status_pohon", _t1)

    def _t2():
        p = _pohon()
        p.catat("aritmetika", True, hari=1)
        p.catat("aljabar", False, hari=2)
        aksi = p.aksi_berikutnya(k=5)
        nama_aksi = [a["keahlian"] for a in aksi]
        ok = ("kalkulus" not in nama_aksi and "aritmetika" not in nama_aksi
              and set(nama_aksi) == {"aljabar", "vektor"}
              and aksi[0]["pL"] >= aksi[-1]["pL"] and aksi[0]["alasan"])
        return ok, f"aksi={[(a['keahlian'], a['pL']) for a in aksi]}"
    tambah("skill_tree.aksi_berikutnya", _t2)

    def _t3():
        p = _pohon()
        p.catat("aritmetika", True, hari=1)
        p.catat("aljabar", True, hari=7)      # kedua-duanya mastered
        v = p.kecepatan(hari_ini=7)
        # 2 penguasaan dalam ~0.86 minggu; pohon tanpa log → 0
        ok = 1.5 <= v <= 3.0 and _pohon().kecepatan(7) == 0.0
        return ok, f"kecepatan={v} penguasaan/minggu"
    tambah("skill_tree.kecepatan", _t3)

    def _t4():
        p = _pohon()
        p.catat("aritmetika", True, hari=1)    # 1 latihan
        p.catat("vektor", True, hari=1)
        p.catat("vektor", True, hari=2)
        p.catat("vektor", True, hari=3)        # 3 latihan
        r = p.ramalan_retensi(hari_depan=7)
        ok = (0.0 < r["vektor"] < 1.0 and 0.0 < r["aritmetika"] < 1.0
              and r["vektor"] > r["aritmetika"] and "kalkulus" not in r)
        return ok, f"R7(3 latihan)={r['vektor']} > R7(1)={r['aritmetika']}"
    tambah("skill_tree.ramalan_retensi", _t4)

    def _t5():
        p = _pohon()
        p.catat("aritmetika", True, hari=1)
        p.catat("aljabar", False, hari=2)
        md = p.mermaid()
        ok = (md.startswith("graph TD") and "classDef mastered" in md
              and ":::mastered" in md and ":::locked" in md
              and "-->" in md and "aritmetika --> aljabar" in md)
        return ok, f"mermaid {len(md.splitlines())} baris, 4 classDef"
    tambah("skill_tree.mermaid", _t5)

    def _t6():
        p = _pohon()
        p.catat("aritmetika", True, hari=1)
        svg = p.svg()
        n_rect = svg.count("<rect")
        ok = (svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
              and n_rect == 4 and WARNA["mastered"] in svg
              and WARNA["locked"] in svg and svg.count("<line") >= 3)
        return ok, f"svg {len(svg)} byte, {n_rect} kotak status"
    tambah("skill_tree.svg", _t6)
    return hasil


if __name__ == "__main__":  # python3 adaptive_tutor/skill_tree.py
    for nama, ok, detail in SMOKE():
        print(f"{'PASS' if ok else 'FAIL'} {nama} {detail}")

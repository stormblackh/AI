"""
Rencana Upgrade — Aspek 15 (Real-World Web Commerce, API Integration & Physical IoT Bridge),
Teknik 15.9: Office Pipeline (XLSX/DOCX/PPTX).

Fasad OfficePipeline dengan deteksi ketersediaan pustaka (lazy import):
- XLSX via openpyxl: penulis beris + formula + styling dasar.
- DOCX via python-docx: pengisian template {{placeholder}}.
- PPTX via python-pptx: pembangun slide + catatan pembicara.
- Fallback murni: isi template teks + ekspor CSV selalu tersedia.
Semua pustaka kantor di-import lazy; tanpa dependensi eksternal saat import modul.
"""
from __future__ import annotations

import csv
import importlib.util
import os
import re
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["OfficePipeline", "fill_template_text", "SMOKE"]


def _modul_tersedia(nama: str) -> bool:
    """Deteksi keberadaan modul tanpa mengimport (importlib.util.find_spec)."""
    try:
        return importlib.util.find_spec(nama) is not None
    except (ImportError, ValueError):
        return False


def fill_template_text(teks: str, pemetaan: Dict[str, str]) -> Dict[str, Any]:
    """Isi template teks murni: ganti {{kunci}} -> nilai; laporka kunci hilang."""
    dipakai, hilang = [], []

    def _ganti(m: "re.Match[str]") -> str:
        kunci = m.group(1).strip()
        if kunci in pemetaan:
            dipakai.append(kunci)
            return str(pemetaan[kunci])
        hilang.append(kunci)
        return m.group(0)  # biarkan placeholder utuh bila tak ada nilai

    hasil = re.sub(r"\{\{\s*([\w.\-]+)\s*\}\}", _ganti, teks)
    return {"teks": hasil, "dipakai": sorted(set(dipakai)),
            "kunci_hilang": sorted(set(hilang))}


class OfficePipeline:
    """Fasad pipeline dokumen kantor dengan degradasi anggun per format."""

    def __init__(self) -> None:
        self.tersedia = {
            "xlsx": _modul_tersedia("openpyxl"),
            "docx": _modul_tersedia("docx"),
            "pptx": _modul_tersedia("pptx"),
        }

    def laporan_ketersediaan(self) -> Dict[str, Any]:
        """Format mana saja yang bisa dipakai + hint instalasi untuk yang tidak."""
        hint = {"xlsx": "pip install openpyxl", "docx": "pip install python-docx",
                "pptx": "pip install python-pptx"}
        return {"tersedia": self.tersedia,
                "hint": {k: v for k, v in hint.items() if not self.tersedia[k]},
                "fallback": ["template_teks", "csv"]}

    # ------------------------------- XLSX ------------------------------------
    def write_xlsx(self, path: str, baris_data: List[List[Any]],
                   formula_sel: Optional[Dict[str, str]] = None,
                   gaya_header: bool = True) -> Dict[str, Any]:
        """Tulis XLSX: nilai, formula ('=SUM(...)'), styling header tebal.

        formula_sel: peta 'A5' -> '=SUM(B2:B4)'.
        """
        if not self.tersedia["xlsx"]:
            return {"error": "openpyxl tidak tersedia",
                    "hint": "pip install openpyxl (atau pakai write_csv fallback)"}
        try:
            from openpyxl import Workbook  # lazy
            from openpyxl.styles import Font, PatternFill  # lazy
            wb = Workbook()
            ws = wb.active
            ws.title = "Data"
            for r, baris in enumerate(baris_data, start=1):
                for c, nilai in enumerate(baris, start=1):
                    sel = ws.cell(row=r, column=c, value=nilai)
                    if r == 1 and gaya_header:
                        sel.font = Font(bold=True, color="FFFFFF")
                        sel.fill = PatternFill("solid", fgColor="4472C4")
            for alamat, formula in (formula_sel or {}).items():
                ws[alamat] = formula
            wb.save(path)
            return {"ok": True, "path": path, "baris": len(baris_data)}
        except Exception as exc:
            return {"error": f"gagal tulis xlsx: {exc}", "hint": "periksa path/data"}

    # ------------------------------- DOCX ------------------------------------
    def fill_docx(self, template_path: str, out_path: str,
                  pemetaan: Dict[str, str]) -> Dict[str, Any]:
        """Isi template DOCX: ganti {{kunci}} di setiap paragraf + tabel."""
        if not self.tersedia["docx"]:
            return {"error": "python-docx tidak tersedia",
                    "hint": "pip install python-docx (atau fill_template_text murni)"}
        try:
            import docx  # lazy
            dok = docx.Document(template_path)
            jumlah = 0
            for par in dok.paragraphs:
                hasil = fill_template_text(par.text, pemetaan)
                if hasil["teks"] != par.text:
                    par.text = hasil["teks"]
                    jumlah += len(hasil["dipakai"])
            for tabel in dok.tables:
                for row in tabel.rows:
                    for sel in row.cells:
                        hasil = fill_template_text(sel.text, pemetaan)
                        if hasil["teks"] != sel.text:
                            sel.text = hasil["teks"]
                            jumlah += len(hasil["dipakai"])
            dok.save(out_path)
            return {"ok": True, "path": out_path, "substitusi": jumlah}
        except Exception as exc:
            return {"error": f"gagal isi docx: {exc}", "hint": "periksa template"}

    # ------------------------------- PPTX ------------------------------------
    def build_pptx(self, path: str, slide_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Bangun PPTX: [{'judul','isi','catatan_pembicara'}] per slide."""
        if not self.tersedia["pptx"]:
            return {"error": "python-pptx tidak tersedia",
                    "hint": "pip install python-pptx"}
        try:
            from pptx import Presentation  # lazy
            prs = Presentation()
            for s in slide_list:
                slide = prs.slides.add_slide(prs.slide_layouts[1])  # judul+isi
                slide.shapes.title.text = s.get("judul", "")
                isi = s.get("isi", "")
                if isinstance(isi, (list, tuple)):
                    isi = "\n".join(str(x) for x in isi)
                slide.placeholders[1].text = str(isi)
                if s.get("catatan_pembicara"):
                    slide.notes_slide.notes_text_frame.text = s["catatan_pembicara"]
            prs.save(path)
            return {"ok": True, "path": path, "slide": len(slide_list)}
        except Exception as exc:
            return {"error": f"gagal bangun pptx: {exc}", "hint": "periksa data slide"}

    # ------------------------------ fallback ---------------------------------
    @staticmethod
    def write_csv(path: str, baris_data: List[List[Any]]) -> Dict[str, Any]:
        """Fallback murni (csv stdlib) agar pipeline selalu menghasilkan keluaran."""
        with open(path, "w", newline="", encoding="utf-8") as f:
            tulis = csv.writer(f)
            tulis.writerows(baris_data)
        return {"ok": True, "path": path, "baris": len(baris_data),
                "format": "csv"}

    @staticmethod
    def render_template(path: str, teks: str, pemetaan: Dict[str, str]) -> Dict[str, Any]:
        """Fallback murni: template teks + pemetaan -> berkas hasil."""
        hasil = fill_template_text(teks, pemetaan)
        with open(path, "w", encoding="utf-8") as f:
            f.write(hasil["teks"])
        return {"ok": True, "path": path, "kunci_hilang": hasil["kunci_hilang"]}


# ---------------------------------------------------------------------------
# SMOKE — lulus tanpa dependensi pihak ketiga
# ---------------------------------------------------------------------------

def _t_ketersediaan() -> str:
    p = OfficePipeline()
    laporan = p.laporan_ketersediaan()
    assert set(laporan["tersedia"]) == {"xlsx", "docx", "pptx"}
    for fmt, ada in laporan["tersedia"].items():
        if not ada:
            assert fmt in laporan["hint"], "format absen wajib punya hint"
    assert set(laporan["fallback"]) == {"template_teks", "csv"}
    return f"xlsx={laporan['tersedia']['xlsx']} docx={laporan['tersedia']['docx']} " \
           f"pptx={laporan['tersedia']['pptx']} (fallback selalu ada)"


def _t_template() -> str:
    hasil = fill_template_text(
        "Kepada {{nama}}, tagihan Anda {{jumlah}} jatuh tempo {{tgl}}.",
        {"nama": "Ibu Sari", "jumlah": "Rp 250.000"})
    assert "Ibu Sari" in hasil["teks"] and "Rp 250.000" in hasil["teks"]
    assert hasil["kunci_hilang"] == ["tgl"], hasil
    assert "{{tgl}}" in hasil["teks"], "placeholder tanpa nilai dibiarkan utuh"
    return f"substitusi {hasil['dipakai']}, kunci hilang terdeteksi: {hasil['kunci_hilang']}"


def _t_fallback(tmp: str) -> str:
    p = OfficePipeline()
    csv_hasil = p.write_csv(os.path.join(tmp, "data.csv"),
                            [["produk", "qty"], ["kopi", 2], ["gula", 1]])
    assert csv_hasil["ok"]
    with open(os.path.join(tmp, "data.csv"), encoding="utf-8") as f:
        isi = list(csv.reader(f))
    assert isi[1] == ["kopi", "2"]
    tpl_hasil = p.render_template(
        os.path.join(tmp, "surat.txt"), "Halo {{nama}}", {"nama": "Budi"})
    assert tpl_hasil["ok"] and tpl_hasil["kunci_hilang"] == []
    with open(os.path.join(tmp, "surat.txt"), encoding="utf-8") as f:
        assert f.read() == "Halo Budi"
    return "CSV + template teks fallback bekerja tanpa pustaka kantor"


def _t_degradasi_kantor(tmp: str) -> str:
    p = OfficePipeline()
    pola = []
    if not p.tersedia["xlsx"]:
        r = p.write_xlsx(os.path.join(tmp, "x.xlsx"), [["a"]])
        assert "error" in r and "openpyxl" in r["hint"], r
        pola.append("xlsx")
    if not p.tersedia["docx"]:
        r = p.fill_docx("t", "t", {})
        assert "error" in r and "docx" in r["hint"], r
        pola.append("docx")
    if not p.tersedia["pptx"]:
        r = p.build_pptx(os.path.join(tmp, "x.pptx"), [{"judul": "j"}])
        assert "error" in r and "pptx" in r["hint"], r
        pola.append("pptx")
    # bila pustaka ada: pastikan jalur nyata juga diuji singkat
    if p.tersedia["xlsx"]:
        r = p.write_xlsx(os.path.join(tmp, "x.xlsx"),
                         ["a", "b"], formula_sel={"A3": "=SUM(A1:A2)"})
        assert r.get("ok") and os.path.exists(os.path.join(tmp, "x.xlsx")), r
        pola.append("xlsx-nyata")
    return f"degradasi anggun: {', '.join(pola) if pola else 'semua pustaka hadir'}"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (tanpa jaringan, tanpa dependensi wajib)."""
    import tempfile
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama, fn) -> None:
        try:
            with tempfile.TemporaryDirectory() as td:
                hasil.append((nama, True, fn(td)))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("ketersediaan", lambda td: _t_ketersediaan())
    _cek("template", lambda td: _t_template())
    _cek("fallback", _t_fallback)
    _cek("degradasi_kantor", _t_degradasi_kantor)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")

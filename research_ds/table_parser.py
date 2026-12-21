"""
Rencana Upgrade — Aspek 9 (Deep Research, Fact-Verification & Data Science),
Teknik 9.14: Primary-Source Table & Financial Filing Parser.

Ekstraksi tabel presisi dari HTML/PDF laporan keuangan (murni stdlib):
- Parser HTML (html.parser) dengan penanganan rowspan/colspan -> grid
  sel tanpa pergeseran baris/kolom.
- Parsing angka financial-aware: simbol mata uang, pemisah ribuan
  (1,234.56 US & 1.234,56 EU), negatif dalam kurung, persen, em-dash N/A.
- Inferensi tipe kolom (integer/float/text) + ekspor CSV.
- Jalur camelot LAZY untuk PDF multi-kolom ('pip install camelot-py[cv]').
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import List, Optional, Sequence, Tuple

__all__ = ["Table", "Cell", "extract_tables", "parse_number", "to_csv",
           "parse_pdf", "SMOKE"]

# simbol mata uang umum yang dibuang saat parsing angka
_CURRENCY_RE = re.compile(r"(?i)\brp\b|[$€£¥₹\s]+")
_MISSING = {"", "-", "—", "–", "n/a", "na", "nil", "null", "none", "-"}


@dataclass
class Cell:
    """Satu sel grid tabel (hasil ekspansi rowspan/colspan)."""
    text: str = ""
    is_header: bool = False
    merged: bool = False  # sel lanjutan dari rowspan/colspan pemilik


@dataclass
class Table:
    """Satu tabel hasil ekstraksi: grid sel + baris header terdeteksi."""
    grid: List[List[Cell]] = field(default_factory=list)
    caption: str = ""

    @property
    def n_rows(self) -> int:
        """Jumlah baris grid."""
        return len(self.grid)

    @property
    def n_cols(self) -> int:
        """Lebar grid (maksimum kolom)."""
        return max((len(r) for r in self.grid), default=0)

    def headers(self) -> List[str]:
        """Teks baris header pertama (sel th atau baris pertama)."""
        if not self.grid:
            return []
        row = self.grid[0]
        if any(c.is_header for c in row):
            return [c.text.strip() for c in row]
        return [c.text.strip() for c in row]

    def data_rows(self) -> List[List[str]]:
        """Baris data (semua baris header di awal dilewati)."""
        grid = list(self.grid)
        while grid and any(c.is_header for c in grid[0]):
            grid = grid[1:]
        return [[c.text.strip() for c in row] for row in grid]

    def column_types(self) -> List[str]:
        """Inferensi tipe per kolom: integer/float/empty/text."""
        types: List[str] = []
        for j in range(self.n_cols):
            vals = [row[j].text.strip() for row in self.grid
                    if j < len(row) and not row[j].merged]
            nums_int = [v for v in vals if _is_int(v)]
            nums = [v for v in vals if parse_number(v) is not None]
            if not [v for v in vals if v not in _MISSING]:
                types.append("empty")
            elif nums and len(nums_int) == len([v for v in vals if v]):
                types.append("integer")
            elif nums and len(nums) >= max(1, len(vals) // 2):
                types.append("float")
            else:
                types.append("text")
        return types


class _TableHTMLParser(HTMLParser):
    """Parser HTML -> grid sel dengan ekspansi rowspan/colspan."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: List[Table] = []
        self._cur: Optional[Table] = None
        self._row: Optional[List[Cell]] = None
        self._cell: Optional[Cell] = None
        self._buf: List[str] = []
        self._span: Tuple[int, int] = (1, 1)  # (rowspan, colspan)
        self._pend_span: List[Tuple[int, int, str, bool]] = []  # placeholder
        self._caption: List[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        a = dict(attrs)
        if tag == "table":
            self._cur = Table()
            self._pend_span = []  # state bersih per tabel
        elif tag == "caption" and self._cur is not None:
            self._caption = []
        elif tag == "tr" and self._cur is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = Cell(is_header=(tag == "th"))
            self._buf = []
            self._span = (int(a.get("rowspan", 1) or 1),
                          int(a.get("colspan", 1) or 1))

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._buf.append(data)
        elif self._caption is not None and self._cur is not None:
            self._caption.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._cell is not None:
            text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            rs, cs = self._span
            self._cell.text = text
            self._row.append(self._cell)  # sel pemilik
            for c in range(1, cs):  # placeholder kolom kanan
                self._row.append(Cell(text=text, is_header=self._cell.is_header,
                                      merged=True))
            if rs > 1:  # catat placeholder baris bawah
                for r in range(1, rs):
                    for c in range(cs):
                        self._pend_span.append((len(self._cur.grid) + r,
                                              len(self._row) - cs + c, text,
                                              self._cell.is_header))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self._cur.grid.append(self._row)
            self._row = None
        elif tag == "caption":
            self._cur.caption = re.sub(r"\s+", " ",
                                       "".join(self._caption)).strip()
            self._caption = []
        elif tag == "table" and self._cur is not None:
            self._apply_pending()
            self.tables.append(self._cur)
            self._cur = None

    def _apply_pending(self) -> None:
        """Sisipkan placeholder rowspan ke grid (tanpa menggeser kolom)."""
        grid = self._cur.grid
        for row_i, col_i, text, is_header in self._pend_span:
            while len(grid) <= row_i:
                grid.append([])
            row = grid[row_i]
            # sisip pada posisi (dipatok ke panjang baris agar tak bergeser)
            row.insert(min(col_i, len(row)),
                       Cell(text=text, is_header=is_header, merged=True))
        # samakan lebar semua baris
        width = max(len(r) for r in grid) if grid else 0
        for row in grid:
            while len(row) < width:
                row.append(Cell(text="", merged=True))
        self._pend_span = []  # jangan bocor ke tabel berikutnya


def extract_tables(html: str) -> List[Table]:
    """Ekstrak semua tabel dari string HTML (rowspan/colspan ditangani)."""
    parser = _TableHTMLParser()
    parser.feed(html)
    parser.close()
    return [t for t in parser.tables if t.grid]


def _is_int(text: str) -> bool:
    """Cek integer polos (tanpa pemisah)."""
    return bool(re.fullmatch(r"-?\d+", text.strip()))


def parse_number(text: str) -> Optional[Tuple[float, bool]]:
    """Parse sel angka financial-aware -> (nilai, is_percent) atau None.

    Mendukung: "$1,234.56", "1.234,56" (EU), "(2,500)" -> -2500,
    "12.3%" -> (12.3, True), "1 234" -> 1234, em-dash/N/A -> None.
    Awalan "Rp" memakai format Indonesia (titik ribuan, koma desimal).
    """
    is_rp = bool(re.search(r"(?i)\brp\b", text or ""))
    s = _CURRENCY_RE.sub("", (text or "")).strip()
    if s.lower() in _MISSING:
        return None
    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1].strip()
    negative = False
    if s.startswith("(") and s.endswith(")"):  # kurung = negatif
        s, negative = s[1:-1].strip(), True
    s = s.replace("\u00a0", " ").replace(" ", "")  # spasi ribuan
    if is_rp:  # format Indonesia: titik ribuan, koma desimal
        if "," in s:
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(".", "")
    if not re.fullmatch(r"[\d.,\-+]+", s) or not re.search(r"\d", s):
        return None
    if "-" in s and not re.fullmatch(r"-\d+(\.\d+)?(,\d+)?", s):
        return None  # tanda minus hanya boleh di depan
    s = s.lstrip("+")
    if "," in s and "." in s:
        # pemisah terakhir = desimal, sisanya ribuan
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        # ribuan bila grup 3-digit berulang; selain itu desimal EU
        if re.fullmatch(r"-?\d{1,3}(,\d{3})+", s):
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")
    elif "." in s:
        # titik ribuan bila >= 2 grup 3-digit (mis. 1.234.567)
        if re.fullmatch(r"-?\d{1,3}(\.\d{3})+", s) and s.count(".") > 1:
            s = s.replace(".", "")
    try:
        val = float(s)
    except ValueError:
        return None
    return (-val if negative else val, is_pct)


def to_csv(table: Table, delimiter: str = ",") -> str:
    """Ekspor grid tabel ke string CSV (angka dinormalisasi)."""
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=delimiter)
    for row in table.grid:
        out: List[str] = []
        for cell in row:
            parsed = parse_number(cell.text)
            if parsed is not None:
                val = parsed[0]
                out.append(f"{val:.10g}" if val != int(val) else str(int(val)))
            elif cell.text.strip().lower() in _MISSING:
                out.append("")  # sel kosong/placeholder diekspor kosong
            else:
                out.append(cell.text)
        writer.writerow(out)
    return buf.getvalue().rstrip("\n")


def parse_pdf(path: str, pages: str = "all") -> List[Table]:
    """Ekstraksi tabel dari PDF multi-kolom (LAZY, camelot)."""
    try:
        import camelot  # lazy: hanya saat dipanggil
    except ImportError as exc:
        raise ImportError("camelot tidak tersedia — pip install "
                          "'camelot-py[cv]'") from exc
    tables = camelot.read_pdf(path, pages=pages)
    out: List[Table] = []
    for t in tables:
        grid = [[Cell(text=str(v)) for v in row] for row in t.df.values.tolist()]
        out.append(Table(grid=grid))
    return out


# ---------------------- SMOKE ----------------------

_HTML = """
<html><body>
<p>Laporan keuangan tahunan (dalam ribuan USD).</p>
<table border="1">
<caption>Tabel 1: Penjualan Regional</caption>
<tr><th rowspan="2">Region</th><th colspan="2">Penjualan</th>
    <th rowspan="2">Laba</th></tr>
<tr><th>2022</th><th>2023</th></tr>
<tr><td>Timur</td><td>$1,234.50</td><td>(2,500)</td><td>12.3%</td></tr>
<tr><td>Barat</td><td>1.234,56</td><td>&mdash;</td><td>3,000</td></tr>
</table>
<table>
<tr><td>a</td><td>b</td></tr>
</table>
</body></html>"""


def _smoke_grid() -> Tuple[bool, str]:
    """Uji grid rowspan/colspan: dimensi, penempatan, header."""
    tables = extract_tables(_HTML)
    if len(tables) != 2:
        return False, f"jumlah tabel salah: {len(tables)}"
    t = tables[0]
    if t.n_rows != 4 or t.n_cols != 4:
        return False, f"dimensi grid salah: {t.n_rows}x{t.n_cols} (harus 4x4)"
    if t.caption != "Tabel 1: Penjualan Regional":
        return False, f"caption salah: {t.caption!r}"
    r0 = [c.text for c in t.grid[0]]
    if r0 != ["Region", "Penjualan", "Penjualan", "Laba"]:
        return False, f"baris-0 salah: {r0}"
    if not t.grid[0][0].is_header or t.grid[0][2].merged is False:
        return False, "penanda header/merged colspan salah"
    # baris-1: kolom-0 placeholder rowspan Region, kolom-3 placeholder Laba
    r1 = [(c.text, c.merged) for c in t.grid[1]]
    if r1[0] != ("Region", True) or r1[3] != ("Laba", True):
        return False, f"placeholder rowspan salah: {r1}"
    if r1[1] != ("2022", False) or r1[2] != ("2023", False):
        return False, f"header sub-tabel salah: {r1}"
    if t.grid[2][0].text != "Timur" or t.grid[3][2].text != "—":
        return False, "baris data bergeser (kolom tidak sejajar)"
    hdrs = t.headers()
    if hdrs[:2] != ["Region", "Penjualan"]:
        return False, f"headers() salah: {hdrs}"
    if t.data_rows()[0][0] != "Timur":
        return False, "data_rows masih memuat header"
    if tables[1].n_rows != 1:
        return False, "tabel kedua salah"
    return True, "grid 4x4: rowspan/colspan benar, tanpa pergeseran kolom"


def _smoke_numbers() -> Tuple[bool, str]:
    """Uji parsing angka financial-aware terhadap kasus manual."""
    cases = [
        ("$1,234.50", 1234.5, False),
        ("(2,500)", -2500.0, False),
        ("12.3%", 12.3, True),
        ("1.234,56", 1234.56, False),      # format Eropa
        ("3,000", 3000.0, False),
        ("1,234,567.89", 1234567.89, False),
        ("1.234.567", 1234567.0, False),   # titik ribuan >= 2 grup
        ("1 234", 1234.0, False),          # spasi ribuan
        ("Rp 250.000", 250000.0, False),
        ("€42", 42.0, False),
        ("-17.5", -17.5, False),
        ("42", 42.0, False),
    ]
    for text, expected, pct in cases:
        got = parse_number(text)
        if got is None or abs(got[0] - expected) > 1e-9 or got[1] != pct:
            return False, f"parse {text!r} -> {got} (harus {expected}, pct={pct})"
    for missing in ("—", "-", "N/A", "n/a", "", "Nil", "text biasa", "1-2"):
        if parse_number(missing) is not None:
            return False, f"{missing!r} seharusnya None"
    return True, "12 kasus angka (US/EU/kurung/persen/ribu) + 8 non-angka ok"


def _smoke_types_csv() -> Tuple[bool, str]:
    """Uji inferensi tipe kolom + ekspor CSV roundtrip."""
    tables = extract_tables(_HTML)
    t = tables[0]
    types = t.column_types()
    # kolom: Region=text, Penjualan 2022=float, Penjualan 2023=float,
    # Laba=float (12.3% dan 3,000 numerik)
    if types != ["text", "float", "float", "float"]:
        return False, f"tipe kolom salah: {types}"
    csv_text = to_csv(t)
    lines = [ln for ln in csv_text.splitlines()]
    if lines[2].split(",")[1] != "1234.5" or lines[2].split(",")[2] != "-2500":
        return False, f"CSV baris Timur salah: {lines[2]}"
    if lines[3].split(",")[1] != "1234.56" or lines[3].split(",")[2] != "":
        return False, f"CSV baris Barat salah: {lines[3]}"
    # roundtrip: CSV bisa dibaca csv stdlib dgn 4 kolom per baris
    rows = list(csv.reader(io.StringIO(csv_text)))
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        return False, f"roundtrip CSV rusak: {rows}"
    # tabel header-deteksi: baris tanpa th -> data_rows memuat semua
    t2 = extract_tables("<table><tr><td>x</td><td>1</td></tr>"
                        "<tr><td>y</td><td>2</td></tr></table>")[0]
    if len(t2.data_rows()) != 2 or t2.column_types() != ["text", "integer"]:
        return False, f"tabel tanpa th salah: {t2.data_rows()} {t2.column_types()}"
    return True, "inferensi tipe (int/float/text) + ekspor CSV roundtrip ok"


def _smoke_pdf() -> Tuple[bool, str]:
    """Uji jalur camelot LAZY (hint pip install bila tidak ada)."""
    try:
        parse_pdf("contoh.pdf")
        return True, "camelot aktif — jalur PDF tersedia"
    except ImportError as exc:
        if "camelot-py[cv]" not in str(exc):
            return False, f"hint camelot salah: {exc}"
        return True, "camelot lazy ok (hint pip install 'camelot-py[cv]')"
    except Exception:
        return True, "camelot aktif, path dummy ditolak (wajar)"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Smoke test modul; kembalikan list (nama, ok, detail)."""
    tests = [
        ("table_parser.grid_rowspan_colspan", _smoke_grid()),
        ("table_parser.number_parsing", _smoke_numbers()),
        ("table_parser.types_and_csv", _smoke_types_csv()),
        ("table_parser.pdf_lazy", _smoke_pdf()),
    ]
    return [(name, ok, detail) for name, (ok, detail) in tests]

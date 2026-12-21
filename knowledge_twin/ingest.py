"""
Pipeline Ingesti Dokumen Multi-Format → Markdown Ternormalisasi.

Rencana Upgrade — Aspek 13 (Personal Knowledge Twin & Cross-App Ecosystem
Sync), Teknik 13.1: Automated Multi-Format Document Ingestion Pipeline

- txt/md/csv/json/html → Markdown ternormalisasi murni stdlib (html
  via ``html.parser``: heading, paragraf, tautan, list, tabel pipe).
- pdf/docx/epub → pustaka pihak-ketiga MALAS (pypdf/python-docx/
  EbookLib); bila tak terpasang → ``RuntimeError`` berpetunjuk ``pip``.
- ``IngestionRegistry``: ekstensi → handler + manifes checksum agar
  ingesti ulang bisa dilewati (dukungan watcher Teknik 13.13).
- Keluaran: Markdown + metadata frontmatter. Tanpa jaringan saat import.
"""
from __future__ import annotations

import csv, hashlib, json, re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["HtmlToMarkdown", "html_to_markdown", "ingest_text",
           "ingest_markdown", "ingest_csv", "ingest_json", "ingest_html",
           "ingest_pdf", "ingest_docx", "ingest_epub", "render_frontmatter",
           "IngestionRegistry", "ingest_file"]

# ------------------------------------------------ ekstraktor HTML→Markdown

_HEADING_LEVEL = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

def _collapse(text: str) -> str:
    """Rapatkan spasi/ganti baris berlebih dalam satu baris teks."""
    return re.sub(r"\s+", " ", text).strip()

class HtmlToMarkdown(HTMLParser):
    """Ekstraktor HTML → Markdown stdlib: heading, list bersarang,
    tabel pipe, tautan, penekanan, dan blok ``pre``/``code``."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: List[str] = []
        self._skip = 0                       # kedalaman script/style
        self._lists: List[str] = []          # tumpukan "ul"/"ol:n"
        self._pre, self._pre_buf = False, []  # status blok <pre>
        self._cell: Optional[List[str]] = None
        self._row: List[str] = []
        self._rows: List[List[str]] = []
        self._header_done = False
        self._href: Optional[str] = None
        self._link_text: List[str] = []

    def _emit(self, text: str) -> None:
        """Arahkan teks ke penampung aktif (sel tabel / tautan / pre / body)."""
        if self._cell is not None:
            self._cell.append(text)
        elif self._href is not None:
            self._link_text.append(text)
        elif self._pre:
            self._pre_buf.append(text)
        else:
            self.out.append(text)

    def _newline(self, n: int = 2) -> None:
        """Pastikan akhiran baris kosong (pemisah blok Markdown)."""
        if self._cell is not None or self._pre or self._href is not None:
            return
        while self.out and not self.out[-1].endswith("\n" * n):
            last = self.out[-1]
            nl = len(last) - len(last.rstrip("\n"))
            self.out[-1] = last.rstrip("\n") + "\n" * min(nl + 1, n)

    def handle_starttag(self, tag: str, attrs) -> None:
        """Handler tag pembuka."""
        if tag in ("script", "style", "noscript"):
            self._skip += 1
        elif not self._skip:
            if tag in _HEADING_LEVEL:
                self._newline()
                self._emit("#" * _HEADING_LEVEL[tag] + " ")
            elif tag in ("p", "div", "section", "article", "header",
                         "footer", "main"):  # blok level-atas
                self._newline()
            elif tag == "br":
                self._emit("\n")
            elif tag in ("strong", "b"):
                self._emit("**")
            elif tag in ("em", "i"):
                self._emit("*")
            elif tag == "code" and not self._pre:
                self._emit("`")
            elif tag == "pre":
                self._newline()
                self._pre, self._pre_buf = True, []
                self._emit("```\n")
            elif tag == "a":
                self._href = dict(attrs).get("href")
                self._link_text = []
            elif tag in ("ul", "ol"):
                self._lists.append("ol:0" if tag == "ol" else "ul")
                self._newline()
            elif tag == "li":
                marker = "-"
                if self._lists and self._lists[-1].startswith("ol"):
                    n = int(self._lists[-1].split(":")[1]) + 1
                    self._lists[-1], marker = "ol:%d" % n, "%d." % n
                self._newline(1)
                self._emit("  " * max(0, len(self._lists) - 1) + marker + " ")
            elif tag == "table":
                self._rows, self._row, self._header_done = [], [], False
                self._newline()
            elif tag == "tr":
                self._row = []
            elif tag in ("td", "th"):
                self._cell = []

    def handle_endtag(self, tag: str) -> None:
        """Handler tag penutup."""
        if tag in ("script", "style", "noscript"):
            self._skip = max(0, self._skip - 1)
        elif not self._skip:
            if tag in _HEADING_LEVEL or tag in (
                    "p", "div", "section", "article", "header", "footer",
                    "main"):
                self._newline()
            elif tag in ("strong", "b"):
                self._emit("**")
            elif tag in ("em", "i"):
                self._emit("*")
            elif tag == "code" and not self._pre:
                self._emit("`")
            elif tag == "pre":
                self._emit("".join(self._pre_buf) + "\n```")
                self._pre, self._pre_buf = False, []
                self._newline()
            elif tag == "a":
                text = _collapse("".join(self._link_text))
                href, self._href, self._link_text = self._href or "", None, []
                self._emit("[%s](%s)" % (text or href, href) if href
                           else text)
            elif tag in ("ul", "ol"):
                if self._lists:
                    self._lists.pop()
                self._newline()
            elif tag == "li":
                self._newline(1)
            elif tag in ("td", "th"):
                if self._cell is not None:
                    self._row.append(_collapse(
                        "".join(self._cell)).replace("|", "\\|"))
                self._cell = None
            elif tag == "tr":
                self._rows.append(list(self._row))
            elif tag == "table":
                self._flush_table()
                self._newline()

    def handle_data(self, data: str) -> None:
        """Handler isi teks."""
        if not self._skip:
            self._emit(data)

    def _flush_table(self) -> None:
        """Tulis baris tabel pipe + garis pemisah header."""
        rows = [r for r in self._rows if r]
        if not rows:
            return
        width = max(len(r) for r in rows)
        for r in rows:
            r.extend([""] * (width - len(r)))
        for i, r in enumerate(rows):
            self.out.append("| " + " | ".join(r) + " |\n")
            if i == 0 and not self._header_done:  # garis pemisah header
                self.out.append("|" + "---|" * width + "\n")
                self._header_done = True

    def markdown(self) -> str:
        """Rakit hasil ekstraksi menjadi Markdown bersih."""
        text = re.sub(r"[ \t]+\n", "\n", "".join(self.out))
        return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"

def html_to_markdown(html_text: str) -> str:
    """Konversi satu dokumen HTML menjadi Markdown (murni stdlib)."""
    parser = HtmlToMarkdown()
    parser.feed(html_text)
    parser.close()
    return parser.markdown()


# -------------------------------------------------------------- ingesti inti

def _meta(source: Path, fmt: str, markdown: str,
          **extra: Any) -> Dict[str, Any]:
    """Metadata standar untuk frontmatter."""
    meta = {"source": str(source), "format": fmt,
            "title": extra.get("title") or
            source.stem.replace("-", " ").title(),
            "size_bytes": source.stat().st_size,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest()[:16],
            "word_count": len(markdown.split())}
    meta.update({k: v for k, v in extra.items() if k != "title"})
    return meta

def render_frontmatter(meta: Dict[str, Any], body: str) -> str:
    """Gabungkan metadata (frontmatter YAML ringkas) + isi Markdown."""
    lines = ["---"]
    for k, v in meta.items():
        val = ("true" if v else "false") if isinstance(v, bool) else (
            str(v) if isinstance(v, (int, float))
            else '"%s"' % str(v).replace('"', "'"))
        lines.append("%s: %s" % (k, val))
    return "\n".join(lines + ["---"]) + "\n\n" + body

def ingest_text(path: Path | str) -> Tuple[str, Dict[str, Any]]:
    """Ingesti .txt → Markdown dengan normalisasi baris kosong."""
    p = Path(path)
    md = re.sub(r"\n{3,}", "\n\n", p.read_text(encoding="utf-8",
                errors="replace")).strip() + "\n"
    return md, _meta(p, "txt", md)

def ingest_markdown(path: Path | str) -> Tuple[str, Dict[str, Any]]:
    """Ingesti .md → dinormalisasi (heading berurutan tanpa loncat level)."""
    p = Path(path)
    lines, last = [], 0
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^(#{1,6})\s", line)
        if m:
            level = len(m.group(1))
            if last and level > last + 1:  # heading melompat → rapatkan
                line, level = "#" * (last + 1) + line[level:], last + 1
            last = level
        lines.append(line)
    md = "\n".join(lines).strip() + "\n"
    return md, _meta(p, "markdown", md)

def ingest_csv(path: Path | str) -> Tuple[str, Dict[str, Any]]:
    """Ingesti .csv → tabel Markdown + ringkasan baris/kolom."""
    p = Path(path)
    with p.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f)]
    if not rows:
        return "_(tabel kosong)_\n", _meta(p, "csv", "_(tabel kosong)_\n")
    width = max(len(r) for r in rows)
    norm = [r + [""] * (width - len(r)) for r in rows]
    md = "\n".join(["| " + " | ".join(norm[0]) + " |", "|" + "---|" * width]
                   + ["| " + " | ".join(r) + " |" for r in norm[1:]]) + "\n"
    return md, _meta(p, "csv", md, rows=len(norm) - 1, columns=width)

def ingest_json(path: Path | str) -> Tuple[str, Dict[str, Any]]:
    """Ingesti .json → blok kode terformat (+ tabel bila list-of-dict)."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    parts = ["```json", json.dumps(data, indent=2, ensure_ascii=False), "```"]
    if (isinstance(data, list) and data
            and all(isinstance(x, dict) for x in data)):
        cols = list(dict.fromkeys(k for d in data for k in d))
        parts += ["", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        parts += ["| " + " | ".join(str(d.get(c, "")) for c in cols) + " |"
                  for d in data]
    md = "\n".join(parts) + "\n"
    return md, _meta(p, "json", md)

def ingest_html(path: Path | str) -> Tuple[str, Dict[str, Any]]:
    """Ingesti .html/.htm → Markdown via ``html_to_markdown``."""
    p = Path(path)
    md = html_to_markdown(p.read_text(encoding="utf-8", errors="replace"))
    judul = re.search(r"^#\s+(.+)$", md, re.MULTILINE)
    return md, _meta(p, "html", md,
                     title=judul.group(1).strip() if judul else p.stem)


# -------------------------------------- format pihak-ketiga (lazy import)

def _lazy_import(modul: str, paket: str) -> Any:
    """Impor malas pustaka pihak-ketiga dengan petunjuk instalasi."""
    try:
        return __import__(modul, fromlist=["*"])
    except ImportError as e:
        raise RuntimeError("pip install %s (perlu utk format ini): %s"
                           % (paket, e)) from e

def ingest_pdf(path: Path | str) -> Tuple[str, Dict[str, Any]]:
    """Ingesti .pdf via pypdf (lazy) → Markdown per halaman."""
    p = Path(path)
    reader = _lazy_import("pypdf", "pypdf").PdfReader(str(p))
    pages = ["## Halaman %d\n\n%s\n" % (i, (pg.extract_text() or "").strip())
             for i, pg in enumerate(reader.pages, 1)
             if (pg.extract_text() or "").strip()]
    md = "\n".join(pages) or "_(PDF tanpa lapisan teks)_\n"
    return md, _meta(p, "pdf", md, pages=len(reader.pages))

def ingest_docx(path: Path | str) -> Tuple[str, Dict[str, Any]]:
    """Ingesti .docx via python-docx (lazy) → Markdown paragraf + heading."""
    p = Path(path)
    doc = _lazy_import("docx", "python-docx").Document(str(p))
    lines = []
    for para in doc.paragraphs:
        teks = para.text.strip()
        if not teks:
            continue
        gaya = (para.style.name or "").lower()
        if gaya.startswith("heading"):
            level = int(gaya.split()[-1]) if gaya.split()[-1].isdigit() else 2
            lines.append("#" * min(6, max(1, level)) + " " + teks)
        else:
            lines.append(teks)
    md = "\n".join(lines) + "\n" if lines else "_(dokumen kosong)_\n"
    return md, _meta(p, "docx", md)

def ingest_epub(path: Path | str) -> Tuple[str, Dict[str, Any]]:
    """Ingesti .epub via EbookLib + BeautifulSoup (lazy) → Markdown bab."""
    p = Path(path)
    epub = _lazy_import("ebooklib", "EbookLib")
    bs4 = _lazy_import("bs4", "beautifulsoup4")
    book = epub.read_epub(str(p))
    bagian = [md for md in (html_to_markdown(str(bs4.BeautifulSoup(
        it.get_content(), "html.parser")))
        for it in book.get_items_of_type(epub.ITEM_DOCUMENT)) if md.strip()]
    body = "\n\n".join(bagian) or "_(epub kosong)_\n"
    return body, _meta(p, "epub", body)


# ----------------------------------------------------------------- registry

class IngestionRegistry:
    """Registry ekstensi → handler ingesti + manifes hasil (JSON).

    Handler menerima path dan mengembalikan ``(markdown, metadata)``.
    Manifes menyimpan checksum penuh sehingga ingesti ulang berkas yang
    tak berubah bisa dilewati (dukungan Teknik 13.13).
    """

    def __init__(self, manifest_path: Optional[Path | str] = None) -> None:
        self.handlers: Dict[str, Callable[[Path], Tuple[str, Dict[str, Any]]]] = {
            ".txt": ingest_text, ".md": ingest_markdown, ".csv": ingest_csv,
            ".json": ingest_json, ".html": ingest_html, ".htm": ingest_html,
            ".pdf": ingest_pdf, ".docx": ingest_docx, ".epub": ingest_epub}
        self.manifest_path = Path(manifest_path) if manifest_path else None

    def register(self, ext: str, handler: Callable) -> None:
        """Daftarkan handler untuk ekstensi baru (mis. ``'.pptx'``)."""
        self.handlers[ext.lower()] = handler

    def supports(self, ext: str) -> bool:
        """Apakah ekstensi punya handler terdaftar?"""
        return ext.lower() in self.handlers

    def ingest_file(self, path: Path | str, force: bool = False
                    ) -> Tuple[str, Dict[str, Any], bool]:
        """Ingesti satu berkas sesuai ekstensinya.

        :return: (markdown, metadata, baru?) — ``baru=False`` bila checksum
            sama dengan manifes (dan ``force`` tidak disetel).
        """
        p = Path(path)
        ext = p.suffix.lower()
        if ext not in self.handlers:
            raise ValueError("format tidak didukung: %r (daftar: %s)"
                             % (ext, sorted(self.handlers)))
        checksum = hashlib.sha256(p.read_bytes()).hexdigest()
        manifest = self._load_manifest()
        key = str(p)
        if (not force and key in manifest
                and manifest[key].get("sha256_full") == checksum):
            lama = p.with_suffix(p.suffix + ".md")
            if lama.exists():  # hasil lama masih ada — pakai ulang
                return lama.read_text(encoding="utf-8"), manifest[key], False
        md, meta = self.handlers[ext](p)
        meta["sha256_full"] = checksum
        manifest[key] = meta
        self._save_manifest(manifest)
        p.with_suffix(p.suffix + ".md").write_text(
            render_frontmatter(meta, md), encoding="utf-8")
        return md, meta, True

    def ingest_tree(self, root: Path | str, force: bool = False
                    ) -> List[Tuple[str, Optional[bool]]]:
        """Ingesti seluruh berkas didukung di bawah ``root``."""
        hasil: List[Tuple[str, Optional[bool]]] = []
        for p in sorted(Path(root).rglob("*")):
            if p.is_file() and p.suffix.lower() in self.handlers:
                try:
                    _, _, baru = self.ingest_file(p, force=force)
                    hasil.append((str(p), baru))
                except (RuntimeError, ValueError) as e:
                    hasil.append((str(p), None))
                    print("lewati %s: %s" % (p, e))
        return hasil

    def _load_manifest(self) -> Dict[str, Any]:
        if self.manifest_path and self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text("utf-8"))
        return {}

    def _save_manifest(self, manifest: Dict[str, Any]) -> None:
        if self.manifest_path:
            self.manifest_path.write_text(
                json.dumps(manifest, indent=1, ensure_ascii=False), "utf-8")

def ingest_file(path: Path | str) -> Tuple[str, Dict[str, Any], bool]:
    """Kenyamanan: ingesti satu berkas dengan registry default."""
    return IngestionRegistry().ingest_file(path)

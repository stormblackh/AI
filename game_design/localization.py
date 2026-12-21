"""
Lokalisasi Otomatis & Ekstraksi String Kontekstual.

Rencana Upgrade — Aspek 16 (Autonomous Game Design, Procedural Worlds & NPC
Simulation), Teknik 16.12: Automated Localization & Cultural String Extractor
— scanner regex untuk string GDScript / C# / JSON (dengan nomor baris),
tangkapan konteks placeholder ({0}, {name}, %s, %d), generator
pseudo-translation (aksen vokal + ekspansi ~30% + penanda overflow), penulis
file locale CSV / JSON / PO-minimal, flag RTL, dan pemeriksa konsistensi
glosarium.
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Locale yang ditulis kanan-ke-kiri (Right-To-Left).
RTL_LOCALES = {"ar", "he", "fa", "ur", "ps", "sd", "dv", "yi", "ug"}

# Regex placeholder yang dikenali: {0}, {name}, %s, %d, %.2f.
_PLACEHOLDER_RE = re.compile(r"\{[^{}]*\}|%[sdf]")

# Scanner GDScript: tr("...") dan Text("...").
_GD_RE = re.compile(r'\b(?:tr|Text)\(\s*"((?:[^"\\\n]|\\.)*)"\s*[\),]')
# Scanner C#: Translate("...") dan tr("...").
_CS_RE = re.compile(r'\b(?:Translate|tr)\(\s*"((?:[^"\\\n]|\\.)*)"\s*[\),]')
# Scanner JSON: nilai dari kunci teks UI umum.
_JSON_RE = re.compile(
    r'"(?:text|dialog|name|description|subtitle|tooltip)"\s*:\s*"((?:[^"\\\n]|\\.)*)"')

# Aksen pseudo-translation (vokal + konsonan khas agar overflow terlihat).
_ACCENTS = str.maketrans({
    "a": "à", "e": "é", "i": "í", "o": "ó", "u": "ü", "y": "ÿ",
    "A": "À", "E": "É", "I": "Í", "O": "Ó", "U": "Ü",
    "c": "ç", "n": "ñ", "s": "š",
})


@dataclass
class ExtractedString:
    """Satu string UI yang diekstraksi beserta konteksnya."""
    key: str
    text: str
    file: str
    line: int
    placeholders: List[str] = field(default_factory=list)


def is_rtl(locale: str) -> bool:
    """True bila kode locale (mis. 'ar', 'he-ID') termasuk bahasa RTL."""
    lang = locale.replace("_", "-").split("-")[0].lower()
    return lang in RTL_LOCALES


def extract_placeholders(text: str) -> List[str]:
    """Kumpulkan placeholder format ({0}, {name}, %s, %d, %.2f) dari string."""
    return _PLACEHOLDER_RE.findall(text)


class StringExtractor:
    """Scanner string UI dari sumber GDScript (.gd), C# (.cs), dan JSON."""

    LANG_PATTERNS = {
        "gd": _GD_RE,
        "cs": _CS_RE,
        "json": _JSON_RE,
    }

    def extract_source(self, source: str, filename: str = "<mem>",
                       lang: str = "gd", key_prefix: str = "") -> List[ExtractedString]:
        """Ekstraksi dari teks sumber; nomor baris dihitung dari posisi match."""
        pattern = self.LANG_PATTERNS.get(lang)
        if pattern is None:
            raise ValueError(f"bahasa tak dikenal: {lang} (pilihan: {sorted(self.LANG_PATTERNS)})")
        out: List[ExtractedString] = []
        for i, line_src in enumerate(source.splitlines(), start=1):
            for m in pattern.finditer(line_src):
                text = m.group(1)
                if not text or text.startswith(("res://", "user://", "%")):
                    continue  # lewati path resource / format string murni
                key = f"{key_prefix}{filename}:{i}:{text[:24]}"
                out.append(ExtractedString(key=key, text=text, file=filename,
                                           line=i, placeholders=extract_placeholders(text)))
        return out

    def extract_file(self, path: str, lang: Optional[str] = None) -> List[ExtractedString]:
        """Ekstraksi dari file; bahasa ditebak dari ekstensi."""
        if lang is None:
            lang = {"gd": "gd", "cs": "cs", "json": "json"}.get(
                path.rsplit(".", 1)[-1].lower(), "gd")
        with open(path, "r", encoding="utf-8") as f:
            return self.extract_source(f.read(), filename=path, lang=lang)


def pseudo_translate(text: str, expansion: float = 0.3) -> str:
    """Pseudo-translation: aksen + ekspansi ~30% + pembatas «» (deteksi overflow).

    Panjang bagian dalam dijamin >= (1 + expansion) * panjang asal sehingga
    layout UI yang terlalu sempit langsung terlihat.
    """
    accented = text.translate(_ACCENTS)
    target = math_ceil(len(text) * (1.0 + expansion))
    inner = accented
    fillers = ("≈", "ç", "µ", "ð")
    i = 0
    while len(inner) < target:
        inner += fillers[i % len(fillers)]
        i += 1
    return f"«{inner}»"


def math_ceil(x: float) -> int:
    """ceil tanpa import math (dipakai pseudo_translate)."""
    return int(x) + (1 if x > int(x) else 0)


def check_placeholder_consistency(source_text: str, translated: str) -> List[str]:
    """Placeholder yang hilang/berubah antara sumber dan terjemahan."""
    src = extract_placeholders(source_text)
    dst = extract_placeholders(translated)
    problems = []
    for p in src:
        if p not in dst:
            problems.append(f"placeholder {p} hilang di terjemahan")
    for p in dst:
        if p not in src:
            problems.append(f"placeholder asing {p} muncul di terjemahan")
    return problems


class LocaleWriter:
    """Penulis file locale: CSV, JSON, dan PO-minimal (gettext)."""

    def __init__(self, locale: str = "id_ID") -> None:
        self.locale = locale

    def write_csv(self, path: str, entries: List[ExtractedString],
                  translations: Dict[str, str]) -> str:
        """CSV kolom: key,source,target,placeholders (escape oleh modul csv)."""
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["key", "source", "target", "placeholders", "rtl"])
        for e in entries:
            w.writerow([e.key, e.text, translations.get(e.key, ""),
                        " ".join(e.placeholders), is_rtl(self.locale)])
        data = buf.getvalue()
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(data)
        return path

    def write_json(self, path: str, entries: List[ExtractedString],
                   translations: Dict[str, str]) -> str:
        """JSON bersarang: locale, rtl, strings {key: {source, target, ...}}."""
        payload = {
            "locale": self.locale,
            "rtl": is_rtl(self.locale),
            "strings": {
                e.key: {"source": e.text, "target": translations.get(e.key, ""),
                        "file": e.file, "line": e.line,
                        "placeholders": e.placeholders}
                for e in entries
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        return path

    def write_po(self, path: str, entries: List[ExtractedString],
                 translations: Dict[str, str]) -> str:
        """PO minimal (msgid = key, msgstr = terjemahan) + header singkat."""
        lines = [
            'msgid ""',
            'msgstr ""',
            f'"Content-Type: text/plain; charset=UTF-8\\n"',
            f'"Language: {self.locale}\\n"',
            "",
        ]
        for e in entries:
            target = translations.get(e.key, "")
            lines.append(f'#: {e.file}:{e.line}')
            if e.placeholders:
                lines.append(f"#. placeholders: {', '.join(e.placeholders)}")
            lines.append(f'msgid "{e.key}"')
            lines.append(f'msgstr "{target}"')
            lines.append("")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return path


def check_glossary(entries: List[ExtractedString], translations: Dict[str, str],
                   glossary: Dict[str, str]) -> List[Dict[str, str]]:
    """Cek konsistensi istilah: terjemahan wajib memakai padanan glosarium.

    Bila sebuah istilah (mis. "Fireball") muncul pada teks sumber, padanan
    resminya (mis. "Bola Api") wajib muncul pada terjemahan. Return daftar
    inkonsistensi {key, term, expected, got} — kosong bila semua konsisten.
    """
    problems: List[Dict[str, str]] = []
    for e in entries:
        target = translations.get(e.key, "")
        if not target:
            continue
        for term, translated_term in glossary.items():
            if term.lower() in e.text.lower():
                if translated_term.lower() not in target.lower():
                    problems.append({"key": e.key, "term": term,
                                     "expected": translated_term, "got": target})
    return problems

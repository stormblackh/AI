"""
Rencana Upgrade — Aspek 8 (Autonomous Software Engineering & DevOps Lifecycle),
Teknik 8.5: Dependency Graph & Impact Radius Analysis

Analisis graf dependensi antar-modul Python berbasis AST:
- parse Import/ImportFrom + defs/classes top-level tiap modul,
- peta dependensi terbalik (siapa mengimpor saya),
- impact radius: modul downstream transitif + simbol yang dipakai,
- blast-radius score + saran seleksi test (pencocokan nama file test),
- laporan markdown.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

__all__ = ["ModuleInfo", "ImportGraph", "build_import_graph", "impact_radius", "blast_radius_score",
           "suggest_tests", "impact_markdown"]


@dataclass
class ModuleInfo:
    """Metadata satu modul hasil parsing AST."""
    name: str
    path: str
    imports: Set[str] = field(default_factory=set)      # modul lokal yang diimpor
    imported_symbols: Dict[str, Set[str]] = field(default_factory=dict)  # modul -> simbol
    public_defs: Set[str] = field(default_factory=set)  # fungsi/kelas public top-level


def _module_name(path: Path, root: Path) -> str:
    """Nama modul relatif terhadap root (tanpa .py)."""
    rel = path.relative_to(root)
    return ".".join(rel.with_suffix("").parts)


def _parse_module(path: Path, root: Path, local_names: Set[str]) -> ModuleInfo:
    """Parse satu file python: impor, simbol impor, defs public."""
    info = ModuleInfo(name=_module_name(path, root), path=str(path))
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError:
        return info  # modul rusak: tetap masuk graf tanpa detail

    # pemetaan nama pendek -> nama modul lokal penuh (untuk relatif & absolut)
    short_map: Dict[str, str] = {n.split(".")[-1]: n for n in local_names}

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                target = _resolve(alias.name, short_map)
                if target:
                    info.imports.add(target)
                    info.imported_symbols.setdefault(target, set()).update(
                        a.asname or a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                # impor relatif: naik `level-1` tingkat dari paket modul
                base_parts = info.name.split(".")
                for _ in range(node.level - 1):
                    if base_parts:
                        base_parts.pop()
                mod = ".".join(base_parts)
                if node.module:
                    mod = f"{mod}.{node.module}" if mod else node.module
            else:
                mod = node.module or ""
            target = _resolve(mod, short_map)
            if target:
                info.imports.add(target)
                info.imported_symbols.setdefault(target, set()).update(
                    alias.name for alias in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_"):
                info.public_defs.add(node.name)
    return info


def _resolve(candidate: str, short_map: Dict[str, str]) -> Optional[str]:
    """Cocokkan target impor ke nama modul lokal yang diketahui."""
    if not candidate:
        return None
    if candidate in short_map.values():
        return candidate
    # cek nama pendek atau prefiks paket (a.b -> paket a)
    parts = candidate.split(".")
    for i in range(len(parts), 0, -1):
        prefix = ".".join(parts[:i])
        if prefix in short_map.values():
            return prefix
    return short_map.get(candidate.split(".")[0])


def build_import_graph(root: str) -> ImportGraph:
    """
    Bangun graf impor untuk seluruh file .py di direktori root.

    Returns:
        ImportGraph berisi ModuleInfo tiap modul + peta terbalik.
    """
    rootp = Path(root)
    files = sorted(p for p in rootp.rglob("*.py") if "__pycache__" not in p.parts)
    local_names: Set[str] = set()
    for p in files:
        local_names.add(_module_name(p, rootp))

    graph = ImportGraph()
    for p in files:
        info = _parse_module(p, rootp, local_names)
        graph.modules[info.name] = info

    # peta terbalik: modul -> himpunan modul yang mengimpornya
    for name, info in graph.modules.items():
        for dep in info.imports:
            graph.reverse.setdefault(dep, set()).add(name)
    return graph


class ImportGraph:
    """Graf dependensi antar modul + peta terbalik."""

    def __init__(self) -> None:
        self.modules: Dict[str, ModuleInfo] = {}
        self.reverse: Dict[str, Set[str]] = {}

    def downstream(self, module: str) -> Dict[str, Set[str]]:
        """Semua modul yang bergantung (transitif) pada `module`, plus simbol yang dipakai."""
        result: Dict[str, Set[str]] = {}
        queue: List[str] = [module]
        while queue:
            cur = queue.pop(0)
            for dependent in sorted(self.reverse.get(cur, ())):
                if dependent not in result:
                    result[dependent] = set(self.modules[dependent].imported_symbols.get(cur, set()))
                    queue.append(dependent)
                else:
                    result[dependent] |= self.modules[dependent].imported_symbols.get(cur, set())
        return result


def impact_radius(graph: ImportGraph, changed: str) -> Dict[str, Set[str]]:
    """Radius dampak perubahan satu modul: downstream + simbol terpakai."""
    return graph.downstream(changed)


def blast_radius_score(graph: ImportGraph, changed: str) -> float:
    """
    Skor blast-radius 0..1: proporsi modul lain yang terdampak
    (bobot simbol terpakai menambah skor).
    """
    others = [m for m in graph.modules if m != changed]
    if not others:
        return 0.0
    impacted = impact_radius(graph, changed)
    sym_total = sum(len(s) for s in impacted.values()) if impacted else 0
    raw = len(impacted) / len(others)
    # bonus kecil dari jumlah simbol lintas modul yang dipakai (capped 0.3)
    bonus = min(0.3, sym_total * 0.02)
    return min(1.0, raw + bonus)


def suggest_tests(graph: ImportGraph, changed: str, test_dirs: Optional[List[str]] = None) -> List[str]:
    """
    Saran file test yang kemungkinan terdampak: file test yang namanya
    cocok dengan modul terdampak (test_<mod>.py / <mod>_test.py / berisi nama modul).
    """
    candidates: Set[str] = set()
    names = {changed, *impact_radius(graph, changed).keys()}
    for name in names:
        base = name.split(".")[-1]
        candidates.update({f"test_{base}.py", f"{base}_test.py"})
    roots = [Path(d) for d in (test_dirs or ["tests", "test"])]
    hits: List[str] = []
    for root in roots:
        rp = Path(root)
        if not rp.is_dir():
            continue
        for p in rp.rglob("*.py"):
            stem = p.stem
            # cocokkan test_<modul>, <modul>_test, atau nama modul disebut di stem
            if stem in candidates or any(
                f"_{n.split('.')[-1]}_" in f"_{stem}_" or stem.endswith(n.split(".")[-1])
                for n in names
            ):
                hits.append(str(p))
    return sorted(set(hits))


def impact_markdown(graph: ImportGraph, changed: str) -> str:
    """Laporan markdown radius dampak untuk satu modul yang berubah."""
    impacted = impact_radius(graph, changed)
    lines = [
        f"# Impact Radius Report — `{changed}`",
        "",
        f"- Blast radius score: **{blast_radius_score(graph, changed):.2f}**",
        f"- Modul downstream terdampak: **{len(impacted)}**",
        "",
        "| Modul terdampak | Simbol yang dipakai |",
        "|---|---|",
    ]
    for mod in sorted(impacted):
        syms = ", ".join(f"`{s}`" for s in sorted(impacted[mod])) or "—"
        lines.append(f"| `{mod}` | {syms} |")
    tests = suggest_tests(graph, changed)
    if tests:
        lines += ["", "## Test yang disarankan dijalankan", ""]
        lines += [f"- `{t}`" for t in tests]
    else:
        lines += ["", "_Tidak ada file test yang cocok ditemukan._"]
    return "\n".join(lines) + "\n"

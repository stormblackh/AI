"""
Rencana Upgrade — Aspek 8 (Autonomous Software Engineering & DevOps Lifecycle),
Teknik 8.10: Documentation & OpenAPI Sync

Penjaga sinkronisasi dokumentasi:
- cek coverage docstring untuk fungsi/kelas public (berbasis AST),
- deteksi drift: API public (nama + signature) vs tabel/nama yang didokumentasikan
  di README.md / APIDOC.md,
- sinkron OpenAPI: bandingkan paths pada openapi.json vs string route yang
  ditemukan via regex di kode,
- laporan sync + auto-generate referensi API markdown.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

__all__ = ["ApiSymbol", "extract_public_api", "docstring_coverage", "detect_doc_drift",
           "sync_openapi", "generate_api_reference", "SyncReport", "run_sync_check"]


@dataclass
class ApiSymbol:
    """Satu simbol API public dengan signature."""
    name: str
    kind: str            # "function" | "class" | "method"
    signature: str
    docstring: bool
    lineno: int = 0


def _format_signature(node) -> str:  # type: ignore[no-untyped-def]
    """Signature ringkas dari FunctionDef/ClassDef via ast.unparse."""
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        return f"class {node.name}({bases})" if bases else f"class {node.name}"
    args = [ast.unparse(a) for a in node.args.args]
    defaults_offset = len(node.args.args) - len(node.args.defaults)
    for i, d in enumerate(node.args.defaults):
        args[defaults_offset + i] = f"{args[defaults_offset + i]}={ast.unparse(d)}"
    if node.args.vararg:
        args.append(f"*{node.args.vararg.arg}")
    if node.args.kwarg:
        args.append(f"**{node.args.kwarg.arg}")
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{prefix} {node.name}({', '.join(args)}){ret}"


def extract_public_api(path: Path) -> List[ApiSymbol]:
    """Ekstrak simbol public (fungsi/kelas/method) dari file python."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    symbols: List[ApiSymbol] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_"):
                continue
            symbols.append(ApiSymbol(node.name, "function", _format_signature(node),
                                     bool(ast.get_docstring(node)), node.lineno))
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            symbols.append(ApiSymbol(node.name, "class", _format_signature(node),
                                     bool(ast.get_docstring(node)), node.lineno))
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not sub.name.startswith("_") and sub.name != "__init__":
                        symbols.append(ApiSymbol(sub.name, "method",
                                                 _format_signature(sub),
                                                 bool(ast.get_docstring(sub)), sub.lineno))
    return symbols


def docstring_coverage(symbols: List[ApiSymbol]) -> Dict[str, object]:
    """Statistik coverage docstring simbol public."""
    missing = [s.name for s in symbols if not s.docstring]
    return {
        "total": len(symbols),
        "documented": len(symbols) - len(missing),
        "missing": missing,
        "coverage_pct": round(100 * (len(symbols) - len(missing)) / len(symbols), 1)
        if symbols else 100.0,
    }


def detect_doc_drift(symbols: List[ApiSymbol], doc_files: List[Path]) -> Dict[str, object]:
    """Drift: simbol public yang tidak disebut di file dokumentasi mana pun."""
    doc_text = ""
    for df in doc_files:
        if Path(df).exists():
            doc_text += Path(df).read_text(encoding="utf-8") + "\n"
    documented: Set[str] = set()
    # deteksi entri tabel markdown | `name` | dan backtick umum
    for match in re.findall(r"\|\s*`?([A-Za-z_][A-Za-z0-9_]*)`?\s*\|", doc_text):
        documented.add(match)
    for match in re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", doc_text):
        documented.add(match)
    # judul heading markdown juga dihitung (### ClassName)
    for match in re.findall(r"^#+\s+`?([A-Za-z_][A-Za-z0-9_]*)`?", doc_text, re.M):
        documented.add(match)

    drift = [
        {"name": s.name, "kind": s.kind, "signature": s.signature}
        for s in symbols if s.name not in documented
    ]
    return {"documented_count": len(documented & {s.name for s in symbols}),
            "undocumented": drift, "doc_files": [str(d) for d in doc_files]}


# route regex: cocok untuk @app.get("/x"), router.post('/y'), app.route("/z")
_ROUTE_RE = re.compile(
    r"""(?:@\w[\w.]*\.(?:get|post|put|delete|patch|route)\(\s*|["'](?:path|url)\s*[:=]\s*)["']([^"']+)["']""",  # noqa: E501
    re.VERBOSE,
)


def sync_openapi(openapi_path: Path, code_paths: List[Path]) -> Dict[str, object]:
    """Bandingkan paths openapi.json vs route strings di kode."""
    spec = json.loads(Path(openapi_path).read_text(encoding="utf-8"))
    spec_paths: Set[str] = set(spec.get("paths", {}).keys())
    code_paths_set: Set[str] = set()
    for cp in code_paths:
        if not Path(cp).exists():
            continue
        code_paths_set.update(_ROUTE_RE.findall(Path(cp).read_text(encoding="utf-8")))
    return {
        "openapi": str(openapi_path),
        "spec_paths": sorted(spec_paths),
        "code_routes": sorted(code_paths_set),
        "missing_in_spec": sorted(code_paths_set - spec_paths),
        "stale_in_spec": sorted(spec_paths - code_paths_set),
        "in_sync": spec_paths == code_paths_set,
    }


def generate_api_reference(module_name: str, symbols: List[ApiSymbol]) -> str:
    """Auto-generate referensi API markdown dari simbol public."""
    lines = [f"# API Reference — `{module_name}`", ""]
    for sym in symbols:
        lines.append(f"### `{sym.name}`")
        lines.append("")
        lines.append(f"```python\n{sym.signature}\n```")
        lines.append("")
        lines.append(f"- kind: `{sym.kind}`" + (", docstring: ✅" if sym.docstring
                                                else ", docstring: ❌ **perlu docstring**"))
        lines.append("")
    return "\n".join(lines)


@dataclass
class SyncReport:
    """Laporan gabungan sinkronisasi dokumentasi."""
    module: str
    coverage: Dict[str, object] = field(default_factory=dict)
    drift: Dict[str, object] = field(default_factory=dict)
    openapi: Dict[str, object] = field(default_factory=dict)

    def markdown(self) -> str:
        """Render laporan markdown."""
        cov = self.coverage
        lines = [f"# Doc Sync Report — `{self.module}`", ""]
        if cov:
            lines += [
                "## Docstring coverage",
                "",
                f"- total simbol public: **{cov['total']}**",
                f"- terdokumentasi: **{cov['documented']}** ({cov['coverage_pct']}%)",
                f"- hilang: {', '.join(cov['missing']) or '—'}", "",
            ]
        if self.drift:
            lines += ["## Drift API vs dokumentasi", ""]
            for item in self.drift["undocumented"]:
                lines.append(f"- ❌ `{item['name']}` ({item['kind']}) tidak disebut di "
                             f"{', '.join(self.drift['doc_files'])}")
            if not self.drift["undocumented"]:
                lines.append("- ✅ semua simbol public terdokumentasi")
            lines.append("")
        if self.openapi:
            lines += ["## OpenAPI sync", "",
                      f"- spec: `{self.openapi['openapi']}`",
                      f"- route di kode tapi hilang di spec: "
                      f"{', '.join(self.openapi['missing_in_spec']) or '—'}",
                      f"- route basi di spec: {', '.join(self.openapi['stale_in_spec']) or '—'}",
                      f"- status: {'✅ IN SYNC' if self.openapi['in_sync'] else '⚠️ DRIFT'}", ""]
        return "\n".join(lines)


def run_sync_check(module_path: Path, doc_files: Optional[List[Path]] = None,
                   openapi_path: Optional[Path] = None,
                   code_paths: Optional[List[Path]] = None) -> SyncReport:
    """Jalankan seluruh pemeriksaan sync untuk satu modul."""
    symbols = extract_public_api(module_path)
    report = SyncReport(module=module_path.stem, coverage=docstring_coverage(symbols))
    if doc_files:
        report.drift = detect_doc_drift(symbols, doc_files)
    if openapi_path and openapi_path.exists():
        report.openapi = sync_openapi(openapi_path, code_paths or [module_path])
    return report

"""
Rencana Upgrade — Aspek 10 (Security & Governance Ops),
Teknik 10.12: Cryptographic File-Integrity & Tamper Detection

Integritas file kriptografis:
- baca/tulis MANIFEST.sha256 dengan format '<sha256>  <path>'
  (kompatibel sha256sum dan MANIFEST.sha256 repo ini),
- verify: deteksi file berubah / hilang / ditambah,
- kebijakan critical-files (config/rule dilindungi keras),
- mode self-check untuk aturan agent,
- rantai tanda tangan opsional berbasis HMAC-SHA256,
- laporan tamper.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

__all__ = ["hash_file", "generate_manifest", "write_manifest", "read_manifest",
           "IntegrityReport", "verify_manifest", "sign_manifest", "verify_signature",
           "self_check_rules"]

# baris manifest valid: 64 hex + dua spasi + path
_MANIFEST_LINE = re.compile(r"^([0-9a-f]{64})  (.+)$")


def hash_file(path: Path) -> str:
    """Hitung sha256 file (chunk 64 KiB)."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_manifest(root: Path, skip_dirs: Optional[List[str]] = None,
                     exclude: Optional[set] = None) -> List[Tuple[str, str]]:
    """
    Bangun entri manifest untuk semua file di bawah root (rekursif),
    diurutkan menurut path agar deterministik. `exclude` = set path absolut
    yang dilewati (mis. file manifest sendiri).
    """
    skip = set(skip_dirs or [])
    exclude = {Path(e).resolve() for e in (exclude or set())}
    entries: List[Tuple[str, str]] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and not (set(p.parts) & skip) and p.resolve() not in exclude:
            entries.append((hash_file(p), str(p.relative_to(root))))
    return entries


def write_manifest(root: Path, out_path: Path,
                   skip_dirs: Optional[List[str]] = None) -> int:
    """Tulis file manifest format sha256sum; return jumlah entri.
    File manifest sendiri tidak diikutkan."""
    out_path = Path(out_path)
    entries = generate_manifest(root, skip_dirs, exclude={out_path})
    text = "\n".join(f"{h}  {p}" for h, p in entries)
    out_path.write_text(text + ("\n" if text else ""), encoding="utf-8")
    return len(entries)


def read_manifest(manifest_path: Path) -> Dict[str, str]:
    """Baca manifest → {path: sha256}; baris tak valid dilewati."""
    result: Dict[str, str] = {}
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        m = _MANIFEST_LINE.match(line.strip())
        if m:
            result[m.group(2)] = m.group(1)
    return result


@dataclass
class IntegrityReport:
    """Laporan verifikasi integritas."""
    changed: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    added: List[str] = field(default_factory=list)
    critical_violations: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True bila tidak ada perubahan apapun."""
        return not (self.changed or self.missing or self.added)

    def summary(self) -> str:
        """Ringkasan satu baris."""
        if self.ok:
            return "INTEGRITY OK — tidak ada perubahan terdeteksi"
        parts = []
        if self.changed:
            parts.append(f"{len(self.changed)} berubah")
        if self.missing:
            parts.append(f"{len(self.missing)} hilang")
        if self.added:
            parts.append(f"{len(self.added)} ditambahkan")
        base = "TAMPER: " + ", ".join(parts)
        if self.critical_violations:
            base += " | CRITICAL: " + ", ".join(self.critical_violations[:5])
        return base


def verify_manifest(root: Path, manifest_path: Path,
                    critical_globs: Optional[List[str]] = None) -> IntegrityReport:
    """
    Verifikasi root terhadap manifest:
    - changed: hash beda,
    - missing: ada di manifest tapi filenya hilang,
    - added: file baru tidak ada di manifest,
    - critical_violations: perubahan pada file critical.
    """
    import fnmatch

    critical_globs = critical_globs or []
    expected = read_manifest(manifest_path)
    report = IntegrityReport()

    for rel_path, expected_hash in expected.items():
        f = root / rel_path
        if not f.exists():
            report.missing.append(rel_path)
            continue
        if hash_file(f) != expected_hash:
            report.changed.append(rel_path)

    # file manifest sendiri dikecualikan dari deteksi "ditambahkan"
    current = {p for _, p in generate_manifest(root, exclude={manifest_path})}
    report.added = sorted(current - set(expected.keys()))
    report.changed.sort(); report.missing.sort()

    for rel in report.changed + report.missing:
        if any(fnmatch.fnmatch(rel, g) for g in critical_globs):
            report.critical_violations.append(rel)
    return report


# ---------------- HMAC signing chain (opsional) ----------------

def sign_manifest(manifest_path: Path, key: bytes) -> str:
    """Tanda tangani isi manifest dengan HMAC-SHA256 → hex digest."""
    content = Path(manifest_path).read_bytes()
    return hmac.new(key, content, hashlib.sha256).hexdigest()


def verify_signature(manifest_path: Path, key: bytes, signature: str) -> bool:
    """Verifikasi HMAC manifest (compare time-constant)."""
    expected = sign_manifest(manifest_path, key)
    return hmac.compare_digest(expected, signature)


# ---------------- self-check aturan agent ----------------

_DEFAULT_RULE_GLOBS = [
    "*.rules", "rules/**", "*.policy", "guardrails.py", "config/*.yaml",
    ".kilo/**/*.md", "mcp_config.yaml",
]


def self_check_rules(root: Path, manifest_path: Path) -> IntegrityReport:
    """Mode self-check: verifikasi hanya file aturan/config agent."""
    return verify_manifest(root, manifest_path, critical_globs=_DEFAULT_RULE_GLOBS)

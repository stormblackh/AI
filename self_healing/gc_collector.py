"""
Rencana Upgrade — Aspek 3 (Self-Healing & Resilience),
Teknik 3.13: Automated Resource & Disk Quota GC

GC resource & kuota disk otomatis:
- scanner: direktori dengan pola (logs/*.log, images/*, __pycache__, mcp_run,
  backups/ lebih tua dari N hari, *.tmp, core dumps),
- akuntasi ukuran per temuan,
- tabel kebijakan: delete / archive / keep (+ max_age hari),
- dry-run plan dengan estimasi ruang yang bisa direbut,
- eksekusi aman: pindah ke trash-dir (bukan langsung hapus),
- monitor ambang kuota disk.
"""

from __future__ import annotations

import fnmatch
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

__all__ = ["GCPolicy", "DEFAULT_POLICY", "Finding", "scan_root", "plan_gc", "execute_plan",
           "quota_check", "format_size"]


@dataclass
class GCPolicy:
    """Satu aturan GC: pola target + aksi + umur maksimum."""
    pattern: str            # glob terhadap path relatif (mis. "logs/*.log")
    action: str             # "delete" | "archive" | "keep"
    max_age_days: float = float("inf")   # hanya berlaku bila file lebih tua


# tabel kebijakan default (dievaluasi berurutan; kecocokan pertama menang)
DEFAULT_POLICY: List[GCPolicy] = [
    GCPolicy("__pycache__/*", "delete", 0),
    GCPolicy("logs/*.log", "archive", 7),
    GCPolicy("images/*", "archive", 14),
    GCPolicy("mcp_run/*", "archive", 3),
    GCPolicy("backups/*", "archive", 30),
    GCPolicy("*.tmp", "delete", 0),
    GCPolicy("core", "delete", 0),
    GCPolicy("core.*", "delete", 0),
]


@dataclass
class Finding:
    """Satu temuan scan."""
    path: Path
    size: int
    age_days: float
    action: str
    reason: str


def format_size(n: int) -> str:
    """Format ukuran byte → human readable."""
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024  # type: ignore[assignment]
    return f"{n} B"


def _matches(rel_path: str, pattern: str) -> bool:
    """Cocokkan path relatif terhadap pola (dukung dir/** dan *).

    Pola "dir/*" mencocokkan file langsung di bawah `dir` MAUPUN lebih
    dalam (mis. anysub/dir/a/b) agar pola seperti __pycache__/* menangkap
    cache bersarang.
    """
    if fnmatch.fnmatch(rel_path, pattern):
        return True
    if pattern.endswith("/*"):
        base = pattern[:-2]
        return (rel_path == base or rel_path.startswith(base + "/")
                or ("/" + base + "/") in rel_path)
    return False


def scan_root(root: Path, policies: Optional[List[GCPolicy]] = None,
              now: Optional[float] = None) -> List[Finding]:
    """
    Scan root (rekursif) dan terapkan kebijakan pada tiap file.
    File tanpa kebijakan yang cocok tidak dilaporkan (keep implisit).
    """
    policies = policies or DEFAULT_POLICY
    now = now or time.time()
    findings: List[Finding] = []

    for dirpath, dirnames, filenames in os.walk(root):
        # jangan masuk trash-dir
        dirnames[:] = [d for d in dirnames if d != ".trash-gc"]
        for name in filenames:
            fpath = Path(dirpath) / name
            try:
                stat = fpath.stat()
            except OSError:
                continue
            rel = str(fpath.relative_to(root))
            age_days = max(0.0, (now - stat.st_mtime) / 86400.0)
            for pol in policies:
                if not _matches(rel, pol.pattern):
                    continue
                if age_days < pol.max_age_days:
                    continue  # terlalu muda untuk aksi ini
                reason = (f"match {pol.pattern} (umur {age_days:.1f}d ≥ "
                          f"{pol.max_age_days}d)" if pol.max_age_days != float("inf")
                          else f"match {pol.pattern}")
                findings.append(Finding(path=fpath, size=stat.st_size,
                                        age_days=round(age_days, 2),
                                        action=pol.action, reason=reason))
                break
    return findings


def plan_gc(findings: List[Finding]) -> Dict[str, object]:
    """Susun rencana GC + estimasi ruang yang bisa direbut."""
    by_action: Dict[str, List[Finding]] = {"delete": [], "archive": [], "keep": []}
    for f in findings:
        by_action.setdefault(f.action, []).append(f)
    reclaim = sum(f.size for fs in by_action.values() for f in fs)
    return {
        "findings": findings,
        "counts": {a: len(fs) for a, fs in by_action.items()},
        "reclaim_bytes": reclaim,
        "reclaim_human": format_size(reclaim),
        "by_action": {a: [str(f.path) for f in fs] for a, fs in by_action.items()},
    }


def execute_plan(plan: Dict[str, object], trash_dir: Optional[Path] = None,
                 really_delete: bool = False) -> Dict[str, int]:
    """
    Eksekusi rencana GC dengan pengaman:
    - archive  → pindah ke trash-dir (struktur relatif dipertahankan),
    - delete   → default pindah ke trash juga; hapus permanen hanya bila
      really_delete=True,
    - keep     → tidak disentuh.
    """
    trash = Path(trash_dir) if trash_dir else Path(".trash-gc")
    trash.mkdir(parents=True, exist_ok=True)
    stats = {"archived": 0, "deleted": 0, "failed": 0, "reclaimed": 0}

    findings: List[Finding] = plan["findings"]  # type: ignore[assignment]
    for f in findings:
        try:
            if f.action == "keep":
                continue
            if f.action == "archive" or not really_delete:
                target = trash / f.path.name
                i = 1
                while target.exists():  # hindari tabrakan nama
                    target = trash / f"{f.path.stem}.{i}{f.path.suffix}"
                    i += 1
                shutil.move(str(f.path), str(target))
                stats["archived" if f.action == "archive" else "deleted"] += 1
            else:
                f.path.unlink()
                stats["deleted"] += 1
            stats["reclaimed"] += f.size
        except (OSError, shutil.Error):
            stats["failed"] += 1
    return stats


def quota_check(usage_bytes: int, quota_bytes: int,
                warn_pct: float = 80.0) -> Dict[str, object]:
    """Cek kuota disk: return status ok/warn/critical + saran GC."""
    pct = (usage_bytes / quota_bytes * 100) if quota_bytes else 0.0
    if pct >= 90:
        status, advice = "critical", "jalankan GC segera (archive lama + hapus tmp)"
    elif pct >= warn_pct:
        status, advice = "warn", "jadwalkan GC pada jendela idle berikutnya"
    else:
        status, advice = "ok", "tidak perlu tindakan"
    return {"usage_bytes": usage_bytes, "quota_bytes": quota_bytes,
            "usage_pct": round(pct, 1), "status": status, "advice": advice}

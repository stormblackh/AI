"""
Rencana Upgrade — Aspek 10 (Security & Governance Ops),
Teknik 10.6: Failure-Mode Taxonomy & Self-Patching Rules

Taksonomi kegagalan + aturan self-patch:
- classifier: string error → kategori (network/auth/rate-limit/logic/timeout/
  resource/tool-misuse) + confidence berbasis skor pola,
- pohon taksonomi tersimpan/dimuat sebagai JSON,
- rule updater: pola kegagalan berulang → usulan patch aturan system-prompt
  (diff teks),
- lessons learned store JSONL kompatibel format lessons/agent_lessons.jsonl
  (id les-<hex>, ts, created ISO-Z, kind, title, content, tags, rule_worthy).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

__all__ = ["FailureCategory", "classify_failure", "TAXONOMY_TREE", "FailurePatternTracker",
           "propose_rule_patch", "LessonStore"]


# ---------------- taxonomy ----------------

TAXONOMY_TREE: Dict = {
    "name": "failure",
    "children": [
        {"name": "network", "patterns": [
            r"connection\s*(error|refused|reset)", r"timeout", r"dns",
            r"name or service not known", r"temporarily unavailable",
            r"max retries exceeded", r"network", r"urlopen error", r"ssl",
        ]},
        {"name": "auth", "patterns": [
            r"(?i)\b40[13]\b", r"unauthorized", r"forbidden", r"invalid api key",
            r"authentication", r"permission denied", r"credential",
        ]},
        {"name": "rate-limit", "patterns": [
            r"(?i)\b429\b", r"rate.?limit", r"too many requests", r"quota exceeded",
            r"throttl",
        ]},
        {"name": "logic", "patterns": [
            r"assertionerror", r"valueerror", r"indexerror", r"keyerror",
            r"typeerror", r"attributeerror", r"unexpected", r"invalid (input|argument|format)",
        ]},
        {"name": "timeout", "patterns": [
            r"timeout", r"timed out", r"deadline", r"expired",
        ]},
        {"name": "resource", "patterns": [
            r"out of memory", r"oom", r"no space left", r"disk full",
            r"memoryerror", r"too many open files", r"resource",
        ]},
        {"name": "tool-misuse", "patterns": [
            r"command not found", r"no such file or directory", r"usage:", r"invalid option",
            r"exit code", r"tool .*(fail|error)", r"argument",
        ]},
    ],
}


@dataclass
class FailureCategory:
    """Hasil klasifikasi satu error."""
    category: str
    confidence: float
    matched_patterns: List[str] = field(default_factory=list)
    is_traceback: bool = False


def classify_failure(error_text: str, tree: Optional[Dict] = None) -> FailureCategory:
    """
    Klasifikasi string error → kategori + confidence.
    Confidence = skor kategori menang / total skor semua kategori.
    """
    tree = tree or TAXONOMY_TREE
    text = error_text.lower()
    is_traceback = "traceback" in text
    scores: Dict[str, Tuple[float, List[str]]] = {}
    for child in tree["children"]:
        score = 0.0
        hits: List[str] = []
        for pattern in child["patterns"]:
            if re.search(pattern, text):
                # traceback menaikkan bobot kategori logik (exception python)
                w = 1.0 + (0.3 if is_traceback and child["name"] == "logic" else 0.0)
                score += w
                hits.append(pattern)
        if score > 0:
            scores[child["name"]] = (score, hits)

    if not scores:
        return FailureCategory("unknown", 0.0, [], is_traceback)

    best = max(scores.items(), key=lambda kv: kv[1][0])
    total = sum(v[0] for v in scores.values())
    confidence = round(best[1][0] / total, 3) if total else 0.0
    return FailureCategory(best[0], confidence, best[1][1], is_traceback)


def load_taxonomy(path: Path) -> Dict:
    """Muat pohon taksonomi dari file JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_taxonomy(tree: Dict, path: Path) -> None:
    """Simpan pohon taksonomi ke file JSON."""
    Path(path).write_text(json.dumps(tree, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------- pattern tracker + rule patch ----------------

class FailurePatternTracker:
    """Catat kegagalan berulang; usulkan patch aturan bila melewati ambang."""

    def __init__(self, repeat_threshold: int = 3) -> None:
        self.repeat_threshold = repeat_threshold
        self.counts: Dict[str, int] = {}

    def record(self, error_text: str) -> Optional[FailureCategory]:
        """Catat satu kegagalan; return kategorinya."""
        cat = classify_failure(error_text)
        self.counts[cat.category] = self.counts.get(cat.category, 0) + 1
        return cat

    def recurring(self) -> Dict[str, int]:
        """Kategori yang terulang >= ambang."""
        return {k: v for k, v in self.counts.items() if v >= self.repeat_threshold}


RULE_PATCH_TEMPLATE = """### Aturan Pencegahan (auto-generated): {category}
Kegagalan berulang terdeteksi ({count}x, confidence contoh {confidence}).

Jika error serupa muncul lagi:
1. HENTI dan jangan ulangi langkah yang sama lebih dari 1x.
2. Terapkan mitigasi: {mitigation}
3. Catat konteks lengkap ke lessons sebelum lanjut.
"""


_MITIGATION = {
    "network": "cek koneksi/DNS, gunakan backoff eksponensial + jitter, fallback offline",
    "auth": "validasi kredensial/secret sebelum mulai, jangan hardcode token",
    "rate-limit": "turunkan RPM, hormati header Retry-After, gunakan quota scheduler",
    "logic": "tambahkan pre-check input & unit test pada jalur yang gagal",
    "timeout": "perbesar timeout bertahap, pecah tugas jadi tahapan lebih kecil",
    "resource": "bebaskan resource, turunkan paralelisme, jalankan GC disk",
    "tool-misuse": "verifikasi keberadaan biner/argumen sebelum eksekusi (which/cmd --help)",
    "unknown": "investigasi manual; tambahkan pola ke taksonomi",
}


def propose_rule_patch(category: str, count: int,
                       confidence: float) -> Tuple[str, str]:
    """Usulkan patch aturan system-prompt; return (patch_text, diff_text)."""
    patch = RULE_PATCH_TEMPLATE.format(
        category=category, count=count, confidence=confidence,
        mitigation=_MITIGATION.get(category, _MITIGATION["unknown"]))
    # diff ala unified sederhana: sisipkan sebelum "## Aturan" pada prompt
    diff = (
        "--- system_prompt.md (sebelum)\n"
        "+++ system_prompt.md (sesudah)\n"
        "@@ -1,1 +1,{n} @@\n"
    ).format(n=len(patch.splitlines()) + 1)
    diff += "\n".join(f"+{line}" for line in patch.splitlines())
    return patch, diff


# ---------------- lessons store (kompatibel agent_lessons.jsonl) ----------------

class LessonStore:
    """Store JSONL kompatibel format lessons/agent_lessons.jsonl repo."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def add(self, title: str, content: str, tags: Optional[List[str]] = None,
            rule_worthy: bool = False) -> Dict:
        """Tambah satu lesson; id deterministik dari konten (les-<12hex>)."""
        now = time.time()
        digest = hashlib.sha256(f"{title}|{content}".encode()).hexdigest()[:12]
        entry = {
            "id": f"les-{digest}",
            "ts": now,
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "kind": "lesson",
            "title": title,
            "content": content,
            "tags": tags or [],
            "rule_worthy": rule_worthy,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def load(self) -> List[Dict]:
        """Muat semua lesson (baris rusak dilewati)."""
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def recent(self, n: int = 5) -> List[Dict]:
        """N lesson terbaru berdasarkan ts."""
        return sorted(self.load(), key=lambda e: e.get("ts", 0), reverse=True)[:n]

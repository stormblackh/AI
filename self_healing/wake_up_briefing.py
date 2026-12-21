"""
Rencana Upgrade — Aspek 3 (Self-Healing & Resilience),
Teknik 3.14: Cross-Session Semantic Wake-Up Briefing

Briefing orientasi antar-sesi:
- kumpulkan: state.json/checkpoint terakhir + lessons terbaru + task terbuka
  + git log sejak sesi terakhir,
- susun briefing markdown orientasi: apa yang sedang berjalan, next best
  actions, pitfall dari lessons,
- simpan marker last-seen (timestamp) untuk sesi berikutnya.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

__all__ = ["SessionState", "load_state", "load_lessons", "git_log_since",
           "compose_briefing", "save_marker", "load_marker"]


@dataclass
class SessionState:
    """Cuplikan state yang dikumpulkan untuk briefing."""
    state: Dict[str, Any] = field(default_factory=dict)
    lessons: List[Dict[str, Any]] = field(default_factory=list)
    git_commits: List[str] = field(default_factory=list)
    marker_ts: Optional[float] = None


def load_state(workspace: Path) -> Dict[str, Any]:
    """
    Muat state terakhir: cari state.json, checkpoints/state.json,
    atau file status JSON lain di workspace.
    """
    candidates = [
        workspace / "state.json",
        workspace / "checkpoints" / "state.json",
        workspace / "router_status.json",
    ]
    for cand in candidates:
        if cand.exists():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
    return {}


def load_lessons(workspace: Path, limit: int = 5) -> List[Dict[str, Any]]:
    """
    Muat lesson terbaru dari lessons/agent_lessons.jsonl
    (format: id, ts, created, kind, title, content, tags, rule_worthy).
    """
    path = workspace / "lessons" / "agent_lessons.jsonl"
    if not path.exists():
        return []
    entries: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    entries.sort(key=lambda e: e.get("ts", 0), reverse=True)
    return entries[:limit]


def git_log_since(repo: Path, since_ts: Optional[float] = None,
                  max_commits: int = 10) -> List[str]:
    """
    Git log sejak timestamp marker (subprocess; skip anggun bila git
    tidak ada / bukan repo).
    """
    import shutil
    if shutil.which("git") is None or not (repo / ".git").exists():
        return []
    args = ["git", "-C", str(repo), "log", "--pretty=format:%h %ad %s",
            "--date=short", f"-{max_commits}"]
    if since_ts is not None:
        date_str = datetime.fromtimestamp(since_ts, tz=timezone.utc).strftime("%Y-%m-%d")
        args.insert(-1, f"--since={date_str}")
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=15)
    except (subprocess.TimeoutExpired, OSError):
        return []
    if proc.returncode != 0:
        return []
    return [ln for ln in proc.stdout.splitlines() if ln.strip()]


def _open_tasks(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Ekstrak task terbuka dari state (mendukung beberapa bentuk umum)."""
    tasks = state.get("tasks") or state.get("open_tasks") or []
    out: List[Dict[str, Any]] = []
    for t in tasks:
        if isinstance(t, dict):
            status = str(t.get("status", "")).lower()
            if status in ("done", "completed", "cancelled"):
                continue
            out.append(t)
        elif isinstance(t, str):
            out.append({"title": t, "status": "open"})
    return out


def _pitfalls_from_lessons(lessons: List[Dict[str, Any]]) -> List[str]:
    """Pitfall = lesson yang rule_worthy atau bertag pitfall/error."""
    out: List[str] = []
    for l in lessons:
        tags = {str(t).lower() for t in l.get("tags", [])}
        if l.get("rule_worthy") or tags & {"pitfall", "error", "lesson", "jangan"}:
            title = l.get("title", "")
            content = l.get("content", "")
            out.append(f"{title}: {content}".strip(": "))
    return out


def compose_briefing(workspace: Path, now: Optional[float] = None) -> str:
    """
    Susun briefing orientasi markdown untuk sesi baru.
    """
    import time as _t
    now = now or _t.time()
    state = load_state(workspace)
    lessons = load_lessons(workspace)
    marker = load_marker(workspace)
    commits = git_log_since(workspace, since_ts=marker.get("ts"))

    tasks = _open_tasks(state)
    pitfalls = _pitfalls_from_lessons(lessons)
    in_progress = [t for t in tasks if str(t.get("status", "")).lower() == "in_progress"]
    pending = [t for t in tasks if t not in in_progress]

    lines = ["# Wake-Up Briefing", ""]
    stamp = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines.append(f"_disusun {stamp} untuk workspace `{workspace}`_")
    lines.append("")

    # 1) apa yang sedang berjalan
    lines.append("## Sedang Berjalan")
    if in_progress:
        for t in in_progress:
            title = t.get("title") or t.get("id") or "(tanpa judul)"
            lines.append(f"- 🔄 **{title}** — lanjutkan dari sini "
                         f"(step: {t.get('step', '?')})")
    else:
        lines.append("- tidak ada task berstatus in_progress")
    lines.append("")

    # 2) next best actions
    lines.append("## Next Best Actions")
    for t in (in_progress + pending)[:5]:
        title = t.get("title") or t.get("id") or "(tanpa judul)"
        lines.append(f"1. Selesaikan: **{title}**"
                     + (f" (prioritas {t['priority']})" if t.get("priority") else ""))
    if not tasks:
        lines.append("1. Tidak ada task terbuka — pertimbangkan merencanakan sprint baru.")
    lines.append("")

    # 3) pitfall dari lessons
    lines.append("## Pitfall yang Diketahui (dari lessons)")
    if pitfalls:
        for p in pitfalls[:5]:
            lines.append(f"- ⚠️ {p}")
    else:
        lines.append("- belum ada lesson bertanda pitfall")
    lines.append("")

    # 4) git log sejak marker
    lines.append("## Commit Sejak Sesi Terakhir")
    if commits:
        for c in commits:
            lines.append(f"- `{c}`")
    else:
        lines.append("- tidak ada commit baru (atau marker/bukan repo git)")
    lines.append("")
    return "\n".join(lines)


def save_marker(workspace: Path, ts: Optional[float] = None) -> Path:
    """Simpan marker last-seen (dibaca sesi berikutnya)."""
    import time as _t
    marker_path = workspace / ".last_session_marker.json"
    marker_path.write_text(json.dumps({
        "ts": ts or _t.time(),
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }), encoding="utf-8")
    return marker_path


def load_marker(workspace: Path) -> Dict[str, Any]:
    """Muat marker last-seen (kosong bila belum ada)."""
    marker_path = workspace / ".last_session_marker.json"
    if not marker_path.exists():
        return {}
    try:
        return json.loads(marker_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}

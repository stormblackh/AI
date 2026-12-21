"""
Rencana Upgrade — Aspek 4 (OS-Level Control & Laptop Integration),
Teknik 4.13: Dynamic Modal & Dialog Blocker Dismissal
Teknik 4.14: UI Trajectory Recording & Replay Caching

Penanganan modal/dialog + rekam-replay trayektori UI:
- detektor modal: tabel class dialog (gtk-dialog, Qt dialog, #32770) +
  pola teks ("Are you sure", banner cookie/update) dari input aksesibilitas,
- kebijakan safe-dismiss: konfirmasi kerja-belum-disimpan TIDAK ditutup
  otomatis tanpa flag,
- perintah dismissal per tipe dialog (Escape / klik tombol No/Close),
- perekam trayektori: urutan (state_hash, action, outcome),
  cache rantai aksi sukses ber-key (goal, app),
  replay dengan verifikasi state + early-abort saat drift.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

__all__ = ["ModalInfo", "detect_modal", "dismissal_plan", "TrajectoryRecorder",
           "TrajectoryReplayer"]


# ---------------- Teknik 4.13: modal detector ----------------

# class/role dialog yang dikenal
DIALOG_CLASSES = {
    "gtk-dialog", "gtk messagedialog", "dialog", "modal", "qt dialog",
    "alert", "alert-dialog", "#32770", "window:dialog", "popup menu",
}

# pola teks → kategori modal
TEXT_PATTERNS = {
    "confirm_close": ["are you sure", "yakin ingin", "tutup aplikasi",
                      "close window", "keluar aplikasi"],
    "unsaved_work": ["unsaved", "belum disimpan", "save changes",
                     "simpan perubahan", "perubahan belum"],
    "update_banner": ["update available", "pembaruan tersedia",
                      "new version", "upgrade now"],
    "cookie_banner": ["accept cookies", "cookie consent", "kami menggunakan cookie",
                      "privacy policy", "we use cookies"],
    "error_dialog": ["error", "kesalahan", "failed", "gagal", "crash"],
    "notification": ["notification", "notifikasi", "reminders"],
}

# kategori yang aman ditutup otomatis
SAFE_DISMISS = {"update_banner", "cookie_banner", "notification"}
# kategori yang MENGAZASI otomatis (perlu flag eksplisit)
DANGEROUS_DISMISS = {"unsaved_work", "confirm_close", "error_dialog"}


@dataclass
class ModalInfo:
    """Hasil deteksi satu modal/dialog."""
    is_modal: bool
    category: Optional[str] = None
    matched_class: Optional[str] = None
    matched_text: Optional[str] = None
    safe_to_dismiss: bool = False
    reason: str = ""

    @property
    def requires_confirmation(self) -> bool:
        """True bila dismissal butuh konfirmasi manusia/flag."""
        return self.is_modal and not self.safe_to_dismiss


def detect_modal(role: str = "", name: str = "", text: str = "") -> ModalInfo:
    """
    Deteksi modal dari input aksesibilitas (role/class, name, teks isi).
    Prioritas: teks unsaved > class dialog > pola teks lain.
    """
    role_l = (role or "").lower()
    name_l = (name or "").lower()
    text_l = (text or "").lower()
    hay = f"{name_l} {text_l}"

    matched_class = next((c for c in DIALOG_CLASSES if c in role_l), None)

    category = None
    matched_text = None
    for cat, patterns in TEXT_PATTERNS.items():
        for p in patterns:
            if p in hay:
                category = cat
                matched_text = p
                break
        if category:
            break

    if category is None and matched_class is None:
        return ModalInfo(False, reason="bukan dialog & tanpa pola teks modal")

    # unsaved_work selalu menang meski class bukan dialog (safety first)
    if category is None:
        category = "generic_dialog"

    safe = category in SAFE_DISMISS
    reason = (f"class={matched_class or '-'} kategori={category} "
              f"(pola: {matched_text or '-'})")
    return ModalInfo(True, category=category, matched_class=matched_class,
                     matched_text=matched_text, safe_to_dismiss=safe, reason=reason)


def dismissal_plan(modal: ModalInfo, force: bool = False) -> Dict[str, Any]:
    """
    Rencana dismissal untuk modal terdeteksi.
    Return dict: {action, commands, requires_confirmation}.
    Bukan safe-dismiss dan tanpa force → hanya rencana konfirmasi.
    """
    if not modal.is_modal:
        return {"action": "none", "commands": [],
                "requires_confirmation": False}
    if not modal.safe_to_dismiss and not force:
        return {"action": "ask_user",
                "commands": [],
                "requires_confirmation": True,
                "reason": f"kategori {modal.category} tidak aman "
                          f"di-dismiss otomatis"}
    # perintah dismissal per kategori (xdotool, TIDAK dieksekusi di modul ini)
    if modal.category == "cookie_banner":
        cmds = [["xdotool", "key", "Tab"], ["xdotool", "key", "Return"]]
    elif modal.category == "update_banner":
        cmds = [["xdotool", "key", "Escape"], ["xdotool", "sleep", "0.2"],
                ["xdotool", "key", "Tab"], ["xdotool", "key", "Return"]]
    else:
        cmds = [["xdotool", "key", "Escape"]]
    return {"action": "dismiss", "commands": cmds,
            "requires_confirmation": False, "reason": modal.reason}


# ---------------- Teknik 4.14: trajectory recorder/replayer ----------------

def state_hash(state: Dict[str, Any]) -> str:
    """Hash status UI (kanonik) untuk verifikasi replay."""
    payload = json.dumps(state, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class TrajectoryStep:
    """Satu langkah trayektori: status, aksi, hasil."""
    state_hash: str
    action: Dict[str, Any]
    outcome: str = "ok"          # ok | fail


@dataclass
class Trajectory:
    """Rantai langkah untuk satu (goal, app)."""
    goal: str
    app: str
    steps: List[TrajectoryStep] = field(default_factory=list)
    success: bool = False
    created_ts: float = field(default_factory=time.time)


class TrajectoryRecorder:
    """Rekam trayektori + cache rantai sukses ber-key (goal, app)."""

    def __init__(self, cache_path: Optional[Path] = None) -> None:
        self.cache_path = cache_path
        self._current: Optional[Trajectory] = None
        self.cache: Dict[str, Trajectory] = {}
        if cache_path and Path(cache_path).exists():
            self._load()

    def _key(self, goal: str, app: str) -> str:
        return f"{app}::{goal}"

    def begin(self, goal: str, app: str) -> Trajectory:
        """Mulai rekaman trayektori baru."""
        self._current = Trajectory(goal=goal, app=app)
        return self._current

    def record(self, state: Dict[str, Any], action: Dict[str, Any],
               outcome: str = "ok") -> TrajectoryStep:
        """Catat satu langkah."""
        if self._current is None:
            self._current = Trajectory(goal="default", app="unknown")
        step = TrajectoryStep(state_hash=state_hash(state), action=action,
                              outcome=outcome)
        self._current.steps.append(step)
        return step

    def finish(self, success: bool) -> Optional[Trajectory]:
        """Akhiri rekaman; simpan ke cache bila sukses."""
        if self._current is None:
            return None
        self._current.success = success
        if success:
            self.cache[self._key(self._current.goal, self._current.app)] = self._current
            self._save()
        traj = self._current
        self._current = None
        return traj

    # ---------------- persistence ----------------
    def _save(self) -> None:
        if not self.cache_path:
            return
        data = {}
        for key, t in self.cache.items():
            data[key] = {"goal": t.goal, "app": t.app, "success": t.success,
                         "created_ts": t.created_ts,
                         "steps": [{"state_hash": s.state_hash,
                                    "action": s.action, "outcome": s.outcome}
                                   for s in t.steps]}
        Path(self.cache_path).write_text(json.dumps(data, indent=1), encoding="utf-8")

    def _load(self) -> None:
        try:
            data = json.loads(Path(self.cache_path).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        for key, d in data.items():
            traj = Trajectory(goal=d["goal"], app=d["app"],
                              success=d.get("success", False),
                              created_ts=d.get("created_ts", 0))
            traj.steps = [TrajectoryStep(**s) for s in d.get("steps", [])]
            self.cache[key] = traj

    def get_cached(self, goal: str, app: str) -> Optional[Trajectory]:
        """Ambil trayektori sukses yang dicache untuk (goal, app)."""
        return self.cache.get(self._key(goal, app))


@dataclass
class ReplayResult:
    """Hasil replay trayektori."""
    executed: int = 0
    verified: int = 0
    aborted_at: Optional[int] = None   # index langkah saat drift terdeteksi
    completed: bool = False
    reason: str = ""


class TrajectoryReplayer:
    """
    Replay trayektori tercatat dengan verifikasi state per langkah:
    early-abort saat state menyimpang (drift) dari rekaman.
    """

    def __init__(self, recorder: TrajectoryRecorder) -> None:
        self.recorder = recorder

    def replay(self, goal: str, app: str,
               observe_state: Any = None,
               dispatch: Any = None) -> ReplayResult:
        """
        Args:
            observe_state: callable() -> Dict status UI saat ini.
            dispatch: callable(action_dict) -> outcome str.
        """
        traj = self.recorder.get_cached(goal, app)
        if traj is None:
            return ReplayResult(reason="trayektori tidak ada di cache")
        result = ReplayResult()
        for i, step in enumerate(traj.steps):
            if observe_state is not None:
                current = state_hash(observe_state())
                if current != step.state_hash:
                    result.aborted_at = i
                    result.reason = (f"drift state pada langkah {i}: "
                                     f"{current} != {step.state_hash}")
                    return result
                result.verified += 1
            if dispatch is not None:
                outcome = dispatch(step.action)
                if outcome not in ("ok", None):
                    result.aborted_at = i
                    result.reason = f"aksi gagal pada langkah {i}: {outcome}"
                    return result
            result.executed += 1
        result.completed = True
        result.reason = f"replay {result.executed} langkah sukses"
        return result

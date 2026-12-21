"""
Rencana Upgrade — Aspek 4 (OS-Level Control & Laptop Integration),
Teknik 4.7: Macro-Action Batching
Teknik 4.12: Keyboard-Shortcut-First Action Policy

Batching aksi makro + kebijakan shortcut-first:
- ActionBatch: urutan aksi (type, params) → satu rencana dispatch dengan
  delay antar aksi + pengaman atomicity (validasi semua sebelum eksekusi),
- kebijakan shortcut-first: tabel intent → shortcut (save→Ctrl+S, ...),
  override per aplikasi, rantai fallback shortcut → klik koordinat,
- emit string perintah xdotool (tidak dieksekusi dalam smoke).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

__all__ = ["ActionBatch", "SHORTCUT_TABLE", "APP_OVERRIDES", "resolve_shortcut",
           "shortcut_or_click_cmd", "key_to_xdotool"]


# ---------------- Teknik 4.12: shortcut table ----------------

# tabel intent → shortcut default (modifier+key)
SHORTCUT_TABLE: Dict[str, str] = {
    "save": "ctrl+s",
    "save_as": "ctrl+shift+s",
    "copy": "ctrl+c",
    "paste": "ctrl+v",
    "cut": "ctrl+x",
    "undo": "ctrl+z",
    "redo": "ctrl+y",
    "find": "ctrl+f",
    "command_palette": "ctrl+shift+p",
    "close_tab": "ctrl+w",
    "new_tab": "ctrl+t",
    "switch_app": "alt+tab",
    "terminal": "ctrl+alt+t",
    "refresh": "ctrl+r",
    "select_all": "ctrl+a",
    "screenshot": "ctrl+shift+4",
}

# override per aplikasi (app → intent → shortcut)
APP_OVERRIDES: Dict[str, Dict[str, str]] = {
    "vscode": {"command_palette": "ctrl+shift+p", "terminal": "ctrl+`",
               "find": "ctrl+shift+f"},
    "firefox": {"find": "ctrl+f", "refresh": "f5", "close_tab": "ctrl+w"},
    "chrome": {"refresh": "ctrl+r", "command_palette": "ctrl+shift+a"},
    "terminal": {"copy": "ctrl+shift+c", "paste": "ctrl+shift+v"},
}


def resolve_shortcut(intent: str, app: Optional[str] = None) -> Optional[str]:
    """Shortcut untuk intent (override aplikasi didahulukan)."""
    if app:
        override = APP_OVERRIDES.get(app.lower(), {}).get(intent)
        if override:
            return override
    return SHORTCUT_TABLE.get(intent)


def key_to_xdotool(key: str) -> str:
    """
    Ubah notasi 'ctrl+shift+p' → argumen xdotool key 'ctrl+shift+p'
    (xdotool sudah memakai format ini; fungsi jadi tempat normalisasi).
    """
    parts = [p.strip().lower() for p in key.split("+") if p.strip()]
    if not parts:
        raise ValueError(f"shortcut kosong: {key!r}")
    return "+".join(parts)


def shortcut_or_click_cmd(intent: str, app: Optional[str] = None,
                          click_xy: Optional[Tuple[int, int]] = None,
                          button: int = 1) -> List[str]:
    """
    Rantai fallback: shortcut (bila ada) → klik koordinat.
    Return list argv xdotool (tidak dieksekusi).
    """
    shortcut = resolve_shortcut(intent, app)
    if shortcut:
        return ["xdotool", "key", key_to_xdotool(shortcut)]
    if click_xy is not None:
        return ["xdotool", "mousemove", str(click_xy[0]), str(click_xy[1]),
                "click", str(button)]
    raise ValueError(f"intent {intent!r} tanpa shortcut dan tanpa koordinat klik")


# ---------------- Teknik 4.7: action batch ----------------

VALID_ACTIONS = {"key", "type", "click", "move", "wait", "shortcut", "scroll"}


@dataclass
class PlannedAction:
    """Satu aksi dalam rencana batch."""
    index: int
    type: str
    params: Dict[str, Union[str, int]]
    cmd: Optional[List[str]] = None
    delay_after_ms: int = 50
    note: str = ""


@dataclass
class ActionBatch:
    """
    Batch aksi makro dengan pengaman atomicity.

    Usage:
        batch = ActionBatch()
        batch.shortcut("save", app="vscode")
        batch.click(500, 300)
        batch.type_text("hello world")
        plan = batch.plan()          # semua divalidasi dulu (atomic)
        for step in plan: dispatch(step)   # eksekusi oleh caller
    """
    actions: List[Tuple[str, Dict]] = field(default_factory=list)
    default_delay_ms: int = 50

    # ---- builder API ----
    def key(self, combo: str, delay_ms: Optional[int] = None) -> "ActionBatch":
        """Tekan kombinasi tombol."""
        self.actions.append(("key", {"combo": combo, "delay_ms": delay_ms}))
        return self

    def shortcut(self, intent: str, app: Optional[str] = None,
                 delay_ms: Optional[int] = None) -> "ActionBatch":
        """Aksi intent via shortcut-first (fallback click bila ada koordinat)."""
        self.actions.append(("shortcut", {"intent": intent, "app": app,
                                          "delay_ms": delay_ms}))
        return self

    def type_text(self, text: str, delay_ms: Optional[int] = None) -> "ActionBatch":
        """Ketik teks."""
        self.actions.append(("type", {"text": text, "delay_ms": delay_ms}))
        return self

    def click(self, x: int, y: int, button: int = 1,
              delay_ms: Optional[int] = None) -> "ActionBatch":
        """Klik koordinat."""
        self.actions.append(("click", {"x": x, "y": y, "button": button,
                                       "delay_ms": delay_ms}))
        return self

    def move(self, x: int, y: int, delay_ms: Optional[int] = None) -> "ActionBatch":
        """Gerakkan mouse."""
        self.actions.append(("move", {"x": x, "y": y, "delay_ms": delay_ms}))
        return self

    def scroll(self, clicks: int, delay_ms: Optional[int] = None) -> "ActionBatch":
        """Scroll (negatif = ke bawah)."""
        self.actions.append(("scroll", {"clicks": clicks, "delay_ms": delay_ms}))
        return self

    def wait(self, ms: int) -> "ActionBatch":
        """Jeda eksplisit."""
        self.actions.append(("wait", {"ms": ms}))
        return self

    # ---- planning ----
    def plan(self) -> List[PlannedAction]:
        """
        Susun rencana dispatch; ATOMIC: seluruh aksi divalidasi dulu —
        satu aksi invalid → seluruh batch ditolak (raise sebelum eksekusi).
        """
        # pass 1: validasi semua
        for i, (atype, params) in enumerate(self.actions):
            if atype not in VALID_ACTIONS:
                raise ValueError(f"aksi #{i}: tipe tidak dikenal {atype!r}")
            need = {"key": ("combo",), "type": ("text",), "click": ("x", "y"),
                    "move": ("x", "y"), "scroll": ("clicks",),
                    "shortcut": ("intent",), "wait": ("ms",)}[atype]
            for k in need:
                if k not in params:
                    raise ValueError(f"aksi #{i} ({atype}): parameter {k!r} wajib")

        # pass 2: bangun rencana
        planned: List[PlannedAction] = []
        for i, (atype, params) in enumerate(self.actions):
            delay = params.get("delay_ms", self.default_delay_ms)  # type: ignore[arg-type]
            cmd: Optional[List[str]] = None
            note = ""
            if atype == "key":
                cmd = ["xdotool", "key", key_to_xdotool(str(params["combo"]))]
            elif atype == "type":
                cmd = ["xdotool", "type", "--", str(params["text"])]
            elif atype == "click":
                cmd = ["xdotool", "mousemove", str(params["x"]), str(params["y"]),
                       "click", str(params.get("button", 1))]
            elif atype == "move":
                cmd = ["xdotool", "mousemove", str(params["x"]), str(params["y"])]
            elif atype == "scroll":
                clicks = int(params["clicks"])
                btn = 4 if clicks > 0 else 5
                cmd = ["xdotool", "click", "--repeat", str(abs(clicks)), str(btn)]
            elif atype == "shortcut":
                cmd = shortcut_or_click_cmd(str(params["intent"]),
                                            app=params.get("app"))  # type: ignore[arg-type]
                note = f"shortcut-first untuk intent {params['intent']}"
            elif atype == "wait":
                delay = int(params["ms"])  # wait: delay = durasi jeda itu sendiri
                note = "jeda eksplisit"
            planned.append(PlannedAction(index=i, type=atype,
                                         params=dict(params), cmd=cmd,
                                         delay_after_ms=int(delay or 0), note=note))
        return planned

    def describe(self) -> str:
        """Deskripsi rencana (aman untuk log)."""
        steps = self.plan()
        out = [f"batch {len(steps)} aksi (atomic-validated):"]
        for s in steps:
            cmd = " ".join(s.cmd) if s.cmd else "(no-op wait)"
            out.append(f"  {s.index}. [{s.type}] {cmd} (+{s.delay_after_ms}ms)")
        return "\n".join(out)

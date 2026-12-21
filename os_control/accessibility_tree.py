"""
Rencana Upgrade — Aspek 4 (OS-Level Control & Laptop Integration),
Teknik 4.1: OS Accessibility Tree Introspection

Introspeksi pohon aksesibilitas (a11y) Linux:
- AT-SPI2 via bus: pembangun perintah `busctl`/`gdbus` introspection
  (subprocess) + python-atspi lazy (pip install pyatspi),
- parser pohon a11y dari JSON yang kita bangun (role, name, states, bounds),
- fallback: parse keluaran `xwininfo -tree` dan `wmctrl -l` (fixture offline),
- tree diff + pencari elemen by name/role,
- action dispatcher: builder perintah klik `xdotool` (tidak dieksekusi
  di smoke).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["A11yNode", "A11yTree", "parse_busctl_tree", "parse_xwininfo_tree",
           "parse_wmctrl_list", "build_busctl_cmd", "build_gdbus_cmd",
           "tree_diff", "find_elements", "build_click_cmd", "snapshot_tree"]


@dataclass
class A11yNode:
    """Satu node aksesibilitas."""
    role: str                 # "button", "dialog", "text", ...
    name: str                 # label/accessible name
    states: List[str] = field(default_factory=list)   # ["focused","enabled"]
    bounds: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h
    children: List["A11yNode"] = field(default_factory=list)

    def walk(self):
        """Iterasi depth-first seluruh node."""
        yield self
        for child in self.children:
            yield from child.walk()


class A11yTree:
    """Pohon a11y + utilitas pencarian/diff."""

    def __init__(self, root: A11yNode) -> None:
        self.root = root

    def find(self, name: Optional[str] = None, role: Optional[str] = None,
             state: Optional[str] = None,
             name_contains: Optional[str] = None) -> List[A11yNode]:
        """Cari node berdasar name/role/state (kombinasi AND)."""
        out = []
        for node in self.root.walk():
            if role is not None and node.role != role:
                continue
            if name is not None and node.name != name:
                continue
            if name_contains is not None and name_contains.lower() not in node.name.lower():
                continue
            if state is not None and state not in node.states:
                continue
            out.append(node)
        return out

    def to_json(self) -> str:
        """Serialisasi ke JSON (dipakai fixture/persistence)."""
        def enc(node: A11yNode) -> Dict[str, Any]:
            return {"role": node.role, "name": node.name, "states": node.states,
                    "bounds": list(node.bounds) if node.bounds else None,
                    "children": [enc(c) for c in node.children]}
        return json.dumps(enc(self.root), ensure_ascii=False, indent=1)

    @classmethod
    def from_json(cls, text: str) -> "A11yTree":
        """Muat dari JSON (format to_json)."""
        def dec(d: Dict[str, Any]) -> A11yNode:
            return A11yNode(
                role=d["role"], name=d.get("name", ""),
                states=list(d.get("states", [])),
                bounds=tuple(d["bounds"]) if d.get("bounds") else None,
                children=[dec(c) for c in d.get("children", [])])
        return cls(dec(json.loads(text)))


# ---------------- AT-SPI2 via bus (subprocess builders) ----------------

def build_busctl_cmd(bus: str = "session", path: str = "/org/a11y/atspi/accessible") -> List[str]:
    """Perintah busctl introspect untuk bus AT-SPI."""
    return ["busctl", "--user" if bus == "session" else "--system",
            "tree", "--json=short", path]


def build_gdbus_cmd(service: str = "org.a11y.atspi.Registry",
                    path: str = "/org/a11y/atspi/accessible/root",
                    method: str = "GetChildren") -> List[str]:
    """Perintah gdbus call ke registry AT-SPI."""
    return ["gdbus", "call", "--session", "--dest", service,
            "--object-path", path, "--method", method]


def parse_busctl_tree(json_text: str) -> List[str]:
    """Parse keluaran `busctl tree --json` → daftar path object."""
    try:
        data = json.loads(json_text)
    except json.JSONDecodeError:
        return []
    # busctl: {"data": [...]} berisi path string
    return [str(p) for p in data.get("data", []) if isinstance(p, str)]


def snapshot_tree(cmd: Optional[List[str]] = None,
                  timeout: float = 5.0) -> Optional[str]:
    """Jalankan perintah snapshot (stdout mentah); None bila biner tak ada."""
    if cmd is None:
        cmd = build_busctl_cmd()
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        proc = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True,
                              timeout=timeout)
        return proc.stdout if proc.returncode == 0 else None
    except (subprocess.TimeoutExpired, OSError):
        return None


def try_pyatspi() -> Optional["A11yTree"]:  # pragma: no cover - butuh X session
    """Path python-atspi (lazy import; pip install pyatspi bila perlu)."""
    try:
        import pyatspi  # type: ignore[import-not-found]
    except ImportError:
        return None

    def conv(acc) -> A11yNode:  # type: ignore[no-untyped-def]
        try:
            states = [pyatspi.stateToString(s) for s in acc.getState().getStates()]
        except Exception:
            states = []
        try:
            ext = acc.getExtents(0)  # coord type screen
            bounds = (ext.x, ext.y, ext.width, ext.height)
        except Exception:
            bounds = None
        return A11yNode(role=acc.getRoleName(), name=acc.name or "",
                        states=states, bounds=bounds,
                        children=[conv(c) for c in acc])
    return A11yTree(conv(pyatspi.getDesktop(0)))


# ---------------- fallback parser X11 ----------------

def parse_xwininfo_tree(text: str) -> A11yTree:
    """
    Parse keluaran `xwininfo -tree`: baris berindentasi berisi
    `0x600002 "Nama Jendela": ("class" "Role")` + geometry.
    """
    lines = text.splitlines()
    root = A11yNode(role="root", name="root")
    stack: List[Tuple[int, A11yNode]] = [(-1, root)]
    # "Nama": ("instance" "class") — role = class (string kedua)
    pat = re.compile(r'(0x[0-9a-f]+)\s+"([^"]*)":\s+\("([^"]*)"\s+"([^"]*)"\)')
    geom = re.compile(r"(\d+)x(\d+)\+(-?\d+)\+(-?\d+)")
    for line in lines:
        indent = len(line) - len(line.lstrip(" "))
        m = pat.search(line)
        if not m:
            continue
        _wid, name, inst, cls = m.groups()
        g = geom.search(line)
        bounds = (int(g.group(3)), int(g.group(4)),
                  int(g.group(1)), int(g.group(2))) if g else None
        node = A11yNode(role=cls or inst or "window", name=name, bounds=bounds)
        while stack and indent <= stack[-1][0]:
            stack.pop()
        stack[-1][1].children.append(node)
        stack.append((indent, node))
    return A11yTree(root)


def parse_wmctrl_list(text: str) -> List[Dict[str, Any]]:
    """Parse keluaran `wmctrl -l`: `0x0a00003  0 hostname  Judul Jendela`."""
    out = []
    for line in text.splitlines():
        parts = line.split(None, 3)
        if len(parts) >= 4 and parts[0].startswith("0x"):
            out.append({"win_id": parts[0], "desktop": int(parts[1]),
                        "host": parts[2], "title": parts[3]})
    return out


# ---------------- diff & actions ----------------

def tree_diff(a: A11yTree, b: A11yTree) -> Dict[str, List[str]]:
    """Diff dua pohon berdasarkan kunci (role, name)."""
    keys_a = {(n.role, n.name) for n in a.root.walk()}
    keys_b = {(n.role, n.name) for n in b.root.walk()}
    return {
        "added": sorted(f"{r}:{n}" for r, n in (keys_b - keys_a)),
        "removed": sorted(f"{r}:{n}" for r, n in (keys_a - keys_b)),
    }


def find_elements(tree: A11yTree, **kwargs) -> List[A11yNode]:
    """Pencarian ringkas (delegasi ke tree.find)."""
    return tree.find(**kwargs)


def build_click_cmd(node: A11yNode, button: int = 1,
                    display: str = ":0") -> Optional[List[str]]:
    """
    Builder perintah klik xdotool pada pusat node (perlu bounds).
    Mengembalikan list argv; TIDAK mengeksekusi (aman untuk smoke).
    """
    if node.bounds is None:
        return None
    x, y, w, h = node.bounds
    cx, cy = x + w // 2, y + h // 2
    return ["xdotool", f"DISPLAY={display}", "mousemove", str(cx), str(cy),
            "click", str(button)]

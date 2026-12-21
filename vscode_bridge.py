#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vscode_bridge.py — tampilkan halaman web DI DALAM VS Code (ala Copilot).

Tiga lapis strategi supaya hasil kerja agent (web/servis lokal) bisa dilihat
tanpa keluar dari VS Code:
  1. Simple Browser bawaan VS Code (panel embedded) lewat URI
     vscode://vscode.simple-browser?url=... via `code --open-url`.
  2. Ekstensi Live Preview (ms-vscode.livepreview) untuk file HTML proyek —
     server + preview embedded otomatis.
  3. Fallback: browser eksternal + link yang bisa diklik di chat.

Juga: buka file/folder/diff, dan pasang task VS Code (mis. jalankan server
dev lalu buka preview) supaya agent bisa "nyalakan & tunjukkan".

CLI:
  python3 vscode_bridge.py preview --port 3000
  python3 vscode_bridge.py preview --url http://localhost:5173
  python3 vscode_bridge.py open --path hasil.glb
  python3 vscode_bridge.py task --name "swarm preview" --command "python -m http.server 3000"
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import urllib.parse
from typing import Any, Dict, Optional

CODE_BIN = os.environ.get("SWARM_VSCODE_BIN", "code")
LIVE_PREVIEW_EXT = "ms-vscode.livepreview"


def _code_cli(args: list, timeout: float = 30.0) -> tuple[bool, str]:
    exe = shutil.which(CODE_BIN)
    if not exe:
        return False, f"CLI '{CODE_BIN}' tidak ditemukan di PATH"
    try:
        r = subprocess.run([exe] + args, capture_output=True, text=True,
                           timeout=timeout)
        return r.returncode == 0, (r.stdout or r.stderr or "").strip()[:400]
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _port_listening(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except Exception:
        return False


def simple_browser_uri(url: str) -> str:
    return "vscode://vscode.simple-browser?url=" + urllib.parse.quote(url, safe="")


# ------------------------------------------------------------------ preview
def preview(url: Optional[str] = None, port: Optional[int] = None,
            file: Optional[str] = None) -> Dict[str, Any]:
    """Buka halaman web di dalam VS Code (Simple Browser)."""
    if not url and port:
        url = f"http://localhost:{int(port)}"
    if not url and file:
        file = os.path.abspath(file)
        url = "file://" + file
    if not url:
        return {"ok": False, "error": "berikan url, port, atau file"}

    notes: list[str] = []
    port_from_url = None
    try:
        u = urllib.parse.urlparse(url)
        if u.hostname in ("localhost", "127.0.0.1") and u.port:
            port_from_url = u.port
    except Exception:
        pass

    if port_from_url and not _port_listening(port_from_url):
        notes.append(f"PERINGATAN: port {port_from_url} belum mendengar — "
                     "pastikan server/dev-server sudah jalan.")

    strategies: list[str] = []

    # Strategi 1: Simple Browser (panel embedded VS Code)
    ok1, out1 = _code_cli(["--open-url", simple_browser_uri(url)])
    strategies.append(f"simple-browser URI: {'OK' if ok1 else 'gagal'}"
                      + (f" ({out1})" if not ok1 and out1 else ""))

    # Strategi 2: Live Preview utk file HTML proyek
    if file and str(file).lower().endswith((".html", ".htm")):
        _code_cli(["--install-extension", LIVE_PREVIEW_EXT])
        ok2, _ = _code_cli([os.path.abspath(file)])
        strategies.append("live preview: ekstensi dipastikan terpasang; "
                          "klik kanan file -> 'Show Preview' (atau Ctrl+Shift+V)")
        notes.append("Live Preview menyalakan server lokal otomatis — "
                     "tanpa perintah `python -m http.server` manual.")

    # Strategi 3: fallback browser eksternal
    if not ok1:
        ok3, out3 = _code_cli(["--open-url", url])
        strategies.append(f"browser eksternal: {'OK' if ok3 else 'gagal'}")

    manual = ("Kalau panel belum terbuka otomatis: Ctrl+Shift+P -> "
              "'Simple Browser: Show' -> tempel URL: " + url)
    return {
        "ok": True,
        "url": url,
        "strategies": strategies,
        "note": " | ".join(notes) if notes else "",
        "manual": manual,
        "chat_link": f"[Buka di VS Code Simple Browser]({simple_browser_uri(url)})",
    }


# ------------------------------------------------------------------ open / task
def open_path(path: str, diff_with: Optional[str] = None) -> Dict[str, Any]:
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(path):
        return {"ok": False, "error": f"path tidak ada: {path}"}
    if diff_with:
        d = os.path.abspath(os.path.expanduser(diff_with))
        ok, out = _code_cli(["--diff", path, d])
    else:
        ok, out = _code_cli([path])
    return {"ok": ok, "path": path, "detail": out}


def add_task(name: str, command: str, group: str = "swarm") -> Dict[str, Any]:
    """Tambah task ke .vscode/tasks.json (jalankan dari Terminal > Run Task)."""
    tasks_path = os.path.join(os.getcwd(), ".vscode", "tasks.json")
    os.makedirs(os.path.dirname(tasks_path), exist_ok=True)
    data: Dict[str, Any] = {"version": "2.0.0", "tasks": []}
    if os.path.isfile(tasks_path):
        try:
            with open(tasks_path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            pass
    label = f"{group}: {name}"
    tasks = data.setdefault("tasks", [])
    tasks = [t for t in tasks if t.get("label") != label]
    tasks.append({
        "label": label,
        "type": "shell",
        "command": command,
        "problemMatcher": [],
        "isBackground": True,
        "presentation": {"reveal": "always", "panel": "dedicated"},
    })
    data["tasks"] = tasks
    with open(tasks_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return {"ok": True, "task": label,
            "note": f"jalankan via Terminal > Run Task... -> '{label}'"}


def ensure_extensions(exts: Optional[list] = None) -> Dict[str, Any]:
    exts = exts or [LIVE_PREVIEW_EXT, "ms-toolsai.jupyter"]
    results = {}
    for e in exts:
        ok, out = _code_cli(["--install-extension", e], timeout=120)
        results[e] = "terpasang" if ok else f"gagal: {out}"
    return {"ok": all("terpasang" in v for v in results.values()), "detail": results}


# ------------------------------------------------------------------ CLI
def main(argv: Optional[list] = None) -> None:
    argv = argv or sys.argv[1:]
    if not argv or argv[0] == "preview":
        a = argv[1:] if argv else []
        url = port = file = None
        it = iter(a)
        for flag in it:
            if flag == "--url":
                url = next(it, None)
            elif flag == "--port":
                port = int(next(it, "0") or 0)
            elif flag == "--file":
                file = next(it, None)
        print(json.dumps(preview(url, port, file), ensure_ascii=False, indent=2))
    elif argv[0] == "open":
        path = argv[argv.index("--path") + 1] if "--path" in argv else argv[1]
        diff = argv[argv.index("--diff-with") + 1] if "--diff-with" in argv else None
        print(json.dumps(open_path(path, diff), ensure_ascii=False, indent=2))
    elif argv[0] == "task":
        name = argv[argv.index("--name") + 1]
        command = argv[argv.index("--command") + 1]
        print(json.dumps(add_task(name, command), ensure_ascii=False, indent=2))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()

"""
Rencana Upgrade — Aspek 4 (OS-Level Control & Laptop Integration),
Teknik 4.4: Headless Virtual Display Isolation

Isolasi display virtual headless:
- wrapper Xvfb: cek biner, alokasi display :N bebas (deteksi socket
  /tmp/.X11-univ/X<N> + lock), argumen resolusi/depth,
- start/stop dengan pelacakan pid,
- injeksi env DISPLAY untuk subprocess,
- bridge opsional x11vnc,
- laporan isolasi; sepenuhnya tersimulasi saat biner absen.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

__all__ = ["XvfbDisplay", "find_free_display", "xvfb_available", "DISPLAY_DIR"]


DISPLAY_DIR = Path("/tmp/.X11-unix")
_DISPLAY_RANGE = (20, 99)   # hindari :0-:19 yang biasa dipakai desktop


def xvfb_available() -> bool:
    """Cek biner Xvfb."""
    return shutil.which("Xvfb") is not None


def find_free_display(start: int = 20, end: int = 99,
                      check_socket: bool = True) -> int:
    """
    Cari nomor display bebas: socket /tmp/.X11-unix/X<N> tidak ada,
    port 6000+N tidak terpakai, dan file lock /tmp/.X<N>-lock tidak ada.
    """
    for n in range(start, end + 1):
        sock = DISPLAY_DIR / f"X{n}"
        lock = Path(f"/tmp/.X{n}-lock")
        if sock.exists() or lock.exists():
            continue
        if check_socket:
            # uji port TCP 6000+N (protokol X)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.1)
                if s.connect_ex(("127.0.0.1", 6000 + n)) == 0:
                    continue
        return n
    raise RuntimeError(f"tidak ada display bebas di {start}..{end}")


@dataclass
class XvfbDisplay:
    """
    Satu sesi Xvfb.

    Usage:
        disp = XvfbDisplay(width=1280, height=800, depth=24)
        disp.start()                      # atau auto-simulasi bila biner absen
        env = disp.env_for_subprocess()   # DISPLAY=:N
        ...
        disp.stop()
    """
    width: int = 1280
    height: int = 800
    depth: int = 24
    display_num: Optional[int] = None
    extra_args: List[str] = field(default_factory=list)
    vnc_bridge: bool = False            # jalankan x11vnc tambahan
    simulated: bool = False
    pid: Optional[int] = None
    vnc_pid: Optional[int] = None
    started_ts: Optional[float] = None

    # ---------------- lifecycle ----------------
    def start(self, timeout: float = 8.0) -> Dict[str, object]:
        """
        Mulai Xvfb (dan x11vnc opsional). Bila biner absen → mode simulasi
        (laporan saja, tanpa proses).
        """
        if self.pid is not None:
            return self.report(status="already-running")
        if self.display_num is None:
            self.display_num = find_free_display(*_DISPLAY_RANGE)
        if not xvfb_available():
            self.simulated = True
            self.started_ts = time.time()
            return self.report(status="simulated")
        cmd = ["Xvfb", f":{self.display_num}",
               "-screen", "0", f"{self.width}x{self.height}x{self.depth}",
               "-nolisten", "tcp", "-ac", *self.extra_args]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        self.pid = proc.pid
        self.started_ts = time.time()
        # tunggu socket siap
        deadline = time.time() + timeout
        sock_path = DISPLAY_DIR / f"X{self.display_num}"
        while time.time() < deadline:
            if sock_path.exists():
                break
            if proc.poll() is not None:
                self.pid = None
                return self.report(status="failed",
                                   error=f"Xvfb mati dini (rc={proc.returncode})")
            time.sleep(0.05)
        if self.vnc_bridge and shutil.which("x11vnc"):
            vnc = subprocess.Popen(
                ["x11vnc", "-display", f":{self.display_num}", "-nopw",
                 "-forever", "-quiet"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.vnc_pid = vnc.pid
        return self.report(status="running")

    def stop(self, timeout: float = 5.0) -> Dict[str, object]:
        """Hentikan Xvfb (+x11vnc) dan bersihkan state."""
        for attr in ("vnc_pid", "pid"):
            pid = getattr(self, attr)
            if pid is None:
                continue
            try:
                os.kill(pid, 15)  # SIGTERM
                deadline = time.time() + timeout
                while time.time() < deadline:
                    try:
                        os.kill(pid, 0)
                        time.sleep(0.05)
                    except OSError:
                        break
                else:
                    os.kill(pid, 9)  # SIGKILL fallback
            except OSError:
                pass  # proses sudah mati
            setattr(self, attr, None)
        status = "stopped"
        self.started_ts = None
        if self.simulated:
            self.simulated = False
            status = "stopped-simulated"
        return self.report(status=status)

    # ---------------- helpers ----------------
    @property
    def display(self) -> str:
        """String DISPLAY, mis. ':42'."""
        return f":{self.display_num if self.display_num is not None else 0}"

    def env_for_subprocess(self, base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """Env dengan DISPLAY ter-inject untuk subprocess grafis."""
        env = dict(base if base is not None else os.environ)
        env["DISPLAY"] = self.display
        return env

    def is_alive(self) -> bool:
        """True bila proses Xvfb masih hidup (simulasi dianggap hidup)."""
        if self.simulated:
            return self.started_ts is not None
        if self.pid is None:
            return False
        try:
            os.kill(self.pid, 0)
            return True
        except OSError:
            return False

    def report(self, status: str = "unknown",
               error: Optional[str] = None) -> Dict[str, object]:
        """Laporan isolasi display."""
        return {
            "status": status,
            "display": self.display,
            "resolution": f"{self.width}x{self.height}x{self.depth}",
            "pid": self.pid,
            "vnc_pid": self.vnc_pid,
            "simulated": self.simulated,
            "alive": self.is_alive(),
            "started_ts": self.started_ts,
            "error": error,
        }

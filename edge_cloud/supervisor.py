"""
Rencana Upgrade — Aspek 20 (Edge-Cloud Hybrid Optimization, Hardware
Acceleration & Self-Hosting), Teknik 20.12: Lightweight Process Supervisor.

Supervisor proses ringan (tanpa systemd root):
- Spec layanan: cmd, cwd, env, kebijakan restart always/on-failure/no,
  backoff dasar, maks restart.
- Spawn via subprocess; loop monitor thread; restart dengan backoff + jitter.
- status() JSON per layanan; generator unit systemd + ecosystem PM2.
Murni Python; proses nyata hanya di-spawn saat start() dipanggil.
"""
from __future__ import annotations

import json
import os
import random
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["ServiceSpec", "Supervisor", "unit_systemd", "ecosystem_pm2", "SMOKE"]


@dataclass
class ServiceSpec:
    """Spesifikasi satu layanan yang diawasi."""
    nama: str
    cmd: List[str]
    cwd: str = ""
    env: Dict[str, str] = field(default_factory=dict)
    restart: str = "on-failure"      # always | on-failure | no
    backoff_dasar: float = 0.2      # detik, digandakan tiap restart
    backoff_maks: float = 5.0
    maks_restart: int = 3


class _LayananState:
    """State runtime satu layanan."""

    def __init__(self, spec: ServiceSpec) -> None:
        self.spec = spec
        self.proc: Optional[subprocess.Popen] = None
        self.restart_ke = 0
        self.mulai_pada = 0.0
        self.exit_code: Optional[int] = None
        self.error: str = ""
        self.status = "stopped"      # running | stopped | failed | backoff


class Supervisor:
    """Supervisor: spawn + monitor + restart backoff + status JSON."""

    def __init__(self, layanan: Optional[List[ServiceSpec]] = None) -> None:
        self.layanan: Dict[str, _LayananState] = {}
        for s in layanan or []:
            self.layanan[s.nama] = _LayananState(s)
        self._berhenti = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._kunci = threading.Lock()

    def tambah(self, spec: ServiceSpec) -> Dict[str, Any]:
        with self._kunci:
            self.layanan[spec.nama] = _LayananState(spec)
        return {"ok": True, "layanan": spec.nama, "total": len(self.layanan)}

    # ------------------------------ spawn -----------------------------------
    def _spawn(self, st: _LayananState) -> None:
        env = {**os.environ, **st.spec.env}
        try:
            st.proc = subprocess.Popen(
                st.spec.cmd, cwd=st.spec.cwd or None, env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            st.mulai_pada = time.time()
            st.exit_code = None
            st.status = "running"
        except OSError as exc:
            st.status = "failed"
            st.exit_code = -1
            st.error = str(exc)

    def start(self, nama: str) -> Dict[str, Any]:
        """Jalankan satu layanan sekarang."""
        with self._kunci:
            st = self.layanan.get(nama)
            if st is None:
                return {"error": f"layanan {nama} tidak terdaftar"}
            if st.proc and st.proc.poll() is None:
                return {"ok": True, "catatan": "sudah berjalan"}
            self._spawn(st)
            return {"ok": st.status == "running", "pid": st.proc.pid
                    if st.proc else None, "status": st.status}

    def stop(self, nama: str) -> Dict[str, Any]:
        """Hentikan layanan + larang restart (kebijakan 'no')."""
        with self._kunci:
            st = self.layanan.get(nama)
            if st is None:
                return {"error": f"layanan {nama} tidak terdaftar"}
            if st.proc and st.proc.poll() is None:
                st.proc.terminate()
                try:
                    st.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    st.proc.kill()
            st.proc = None  # proses sudah mati: lepas pegangan
            st.status = "stopped"
            return {"ok": True, "layanan": nama}

    # ------------------------------ monitor ---------------------------------
    def _pantau_sekali(self) -> List[Dict[str, Any]]:
        """Satu putaran monitor: deteksi exit + jadwalkan restart."""
        kejadian: List[Dict[str, Any]] = []
        with self._kunci:
            for nama, st in self.layanan.items():
                if st.status != "running" or st.proc is None:
                    continue
                rc = st.proc.poll()
                if rc is None:
                    continue  # masih hidup
                st.exit_code = rc
                spec = st.spec
                if spec.restart == "no":
                    st.status = "stopped"
                elif spec.restart == "always" or rc != 0:
                    if st.restart_ke >= spec.maks_restart:
                        st.status = "failed"  # batas restart tercapai
                    else:
                        jeda = min(spec.backoff_dasar * (2 ** st.restart_ke),
                                   spec.backoff_maks) \
                            + random.uniform(0, 0.1)
                        st.status = "backoff"  # cegah monitor menjadwalkan ganda
                        kejadian.append({"layanan": nama, "aksi": "restart",
                                         "jeda_s": round(jeda, 2),
                                         "ke": st.restart_ke + 1})
                        # jalankan restart tanpa menahan lock lama
                        def _restart(st=st, jeda=jeda) -> None:
                            time.sleep(jeda)
                            with self._kunci:
                                if st.status == "stopped":
                                    return  # dihentikan manusia saat menunggu
                                st.restart_ke += 1
                                self._spawn(st)
                        threading.Thread(target=_restart, daemon=True).start()
                else:
                    st.status = "stopped"  # exit 0 + on-failure: biarkan
        return kejadian

    def start_monitor(self, interval: float = 0.2) -> Dict[str, Any]:
        """Loop monitor di thread daemon."""
        if self._thread and self._thread.is_alive():
            return {"ok": True, "catatan": "monitor sudah berjalan"}
        self._berhenti.clear()

        def loop() -> None:
            while not self._berhenti.wait(interval):
                try:
                    self._pantau_sekali()
                except Exception:
                    pass  # monitor tidak boleh mati

        self._thread = threading.Thread(target=loop, daemon=True,
                                        name="kilo-supervisor")
        self._thread.start()
        return {"ok": True, "interval": interval}

    def stop_monitor(self) -> Dict[str, Any]:
        self._berhenti.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        return {"ok": True}

    def status(self) -> Dict[str, Any]:
        """Status JSON semua layanan."""
        with self._kunci:
            return {"layanan": [
                {"nama": nama,
                 "status": st.status,
                 "pid": st.proc.pid if st.proc else None,
                 "exit_code": st.exit_code,
                 "restart": st.restart_ke,
                 "hidup_s": round(time.time() - st.mulai_pada, 1)
                 if st.status == "running" else None}
                for nama, st in self.layanan.items()]}


# ------------------------- generator unit eksternal --------------------------

def unit_systemd(spec: ServiceSpec, user: str = "kilo") -> str:
    """Buat berkas unit systemd untuk satu layanan."""
    cmd = " ".join(shlex.quote(c) for c in spec.cmd)
    baris_env = "".join(f"Environment={k}={v}\n" for k, v in spec.env.items())
    restart = {"always": "always", "on-failure": "on-failure", "no": "no"}[
        spec.restart]
    return (
        f"[Unit]\nDescription=kilo-swarm {spec.nama}\nAfter=network.target\n\n"
        f"[Service]\nType=simple\nUser={user}\n"
        + (f"WorkingDirectory={spec.cwd}\n" if spec.cwd else "")
        + baris_env
        + f"ExecStart={cmd}\nRestart={restart}\n"
        f"RestartSec={spec.backoff_dasar}\nStartLimitBurst={spec.maks_restart}\n\n"
        f"[Install]\nWantedBy=multi-user.target\n")


def ecosystem_pm2(specs: List[ServiceSpec]) -> str:
    """Buat berkas ecosystem.config.js untuk PM2."""
    entri = []
    for s in specs:
        entri.append(json.dumps({
            "name": s.nama, "script": s.cmd[0],
            "args": s.cmd[1:], "cwd": s.cwd or "./",
            "env": s.env, "autorestart": s.restart != "no",
            "max_restarts": s.maks_restart,
            "restart_delay": int(s.backoff_dasar * 1000),
        }, indent=2))
    isi = ",\n".join(entri)
    return f"module.exports = {{\n  apps: [\n{isi}\n  ]\n}};\n"


# ---------------------------------------------------------------------------
# SMOKE — spawn proses python kecil yang cepat selesai (aman & cepat)
# ---------------------------------------------------------------------------

def _cmd_kode(kode: str) -> List[str]:
    import sys
    return [sys.executable, "-c", kode]


def _t_restart_on_failure() -> str:
    sup = Supervisor([ServiceSpec("gagal", _cmd_kode("raise SystemExit(3)"),
                                  restart="on-failure", backoff_dasar=0.05,
                                  maks_restart=2)])
    sup.start("gagal")
    sup.start_monitor(interval=0.05)
    try:
        batas = time.time() + 5.0
        while time.time() < batas:
            st = {l["nama"]: l for l in sup.status()["layanan"]}["gagal"]
            if st["status"] == "failed":
                break
            time.sleep(0.05)
        akhir = {l["nama"]: l for l in sup.status()["layanan"]}["gagal"]
        assert akhir["status"] == "failed", akhir
        assert akhir["restart"] == 2, "tepat maks_restart kali restart"
        assert akhir["exit_code"] == 3
    finally:
        sup.stop_monitor()
        sup.stop("gagal")
    return "proses exit-3 direstart 2x lalu status failed (batas tercapai)"


def _t_restart_always_sukses() -> str:
    # layanan exit 0 dengan restart=always harus tetap direstart
    sup = Supervisor([ServiceSpec("ticker", _cmd_kode("print('tik')"),
                                  restart="always", backoff_dasar=0.05,
                                  maks_restart=3)])
    sup.start("ticker")
    sup.start_monitor(interval=0.05)
    try:
        batas = time.time() + 4.0
        while time.time() < batas:
            st = {l["nama"]: l for l in sup.status()["layanan"]}["ticker"]
            if st["restart"] >= 2:
                break
            time.sleep(0.05)
        akhir = {l["nama"]: l for l in sup.status()["layanan"]}["ticker"]
        assert akhir["restart"] >= 2, akhir
    finally:
        sup.stop_monitor()
        sup.stop("ticker")
    return "exit-0 + always tetap direstart (>=2 kali)"


def _t_hentikan() -> str:
    kode_tidur = "import time\ntime.sleep(30)"
    sup = Supervisor([ServiceSpec("panjang", _cmd_kode(kode_tidur),
                                  restart="always", maks_restart=9)])
    mulai = sup.start("panjang")
    assert mulai.get("ok") and mulai.get("pid")
    assert sup.start("panjang")["catatan"] == "sudah berjalan"
    henti = sup.stop("panjang")
    assert henti["ok"]
    st = {l["nama"]: l for l in sup.status()["layanan"]}["panjang"]
    assert st["status"] == "stopped" and st["pid"] is None
    return "layanan tidur dihentikan bersih; start ganda idempoten"


def _t_generator_unit() -> str:
    spec = ServiceSpec("embed-svc", ["/usr/bin/python3", "-m", "edge_cloud"],
                       cwd="/home/kilo", env={"PORT": "8090"},
                       restart="on-failure", backoff_dasar=1.5, maks_restart=5)
    unit = unit_systemd(spec)
    assert "[Unit]" in unit and "Restart=on-failure" in unit
    assert "Environment=PORT=8090" in unit and "RestartSec=1.5" in unit
    assert "WorkingDirectory=/home/kilo" in unit
    assert "StartLimitBurst=5" in unit
    pm2 = ecosystem_pm2([spec])
    assert "module.exports" in pm2 and '"name": "embed-svc"' in pm2
    assert '"max_restarts": 5' in pm2
    return "unit systemd + ecosystem PM2 terbangkit lengkap"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (proses python pendek, <10 detik total)."""
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama: str, fn) -> None:
        try:
            hasil.append((nama, True, fn()))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("restart_on_failure", _t_restart_on_failure)
    _cek("restart_always", _t_restart_always_sukses)
    _cek("hentikan", _t_hentikan)
    _cek("generator_unit", _t_generator_unit)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")

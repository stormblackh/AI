"""
Rencana Upgrade — Aspek 20 (Edge-Cloud Hybrid Optimization, Hardware
Acceleration & Self-Hosting), Teknik 20.6: Dynamic Model Hot-Swap & Memory Unloading.

ModelManager: pergantian model panas (hot-swap) hemat memori:
- load/unload diserialisasi dengan lock (operasi atomik, tidak tumpang tindih).
- Refcount pengguna: acquire/release; model yang dipakai tidak boleh dimuat turun.
- Bongkar otomatis setelah idle TTL (thread janitor).
- Preempt prioritas: saat anggaran RAM penuh, model prioritas terendah tanpa
  pemakai dimuat turun lebih dulu.
- Backend: SimulatedBackend (uji murni) dan OllamaBackend (server nyata).
Murni Python; server nyata hanya dihubungi saat backend Ollama dipakai.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

__all__ = ["SimulatedBackend", "OllamaBackend", "ModelManager", "SMOKE"]


class SimulatedBackend:
    """Backend tiruan: peta model termuat + jejak operasi (uji murni)."""

    def __init__(self, delay: float = 0.0) -> None:
        self.termuat: Dict[str, bool] = {}
        self.jejak: List[str] = []
        self.delay = delay

    def load(self, nama: str) -> bool:
        time.sleep(self.delay)
        self.termuat[nama] = True
        self.jejak.append(f"load:{nama}")
        return True

    def unload(self, nama: str) -> bool:
        time.sleep(self.delay)
        self.termuat.pop(nama, None)
        self.jejak.append(f"unload:{nama}")
        return True

    def loaded_list(self) -> List[str]:
        return sorted(self.termuat)


class OllamaBackend:
    """Backend Ollama nyata: generate untuk memuat, stop untuk membongkar."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434") -> None:
        self.base_url = base_url.rstrip("/")

    def load(self, nama: str) -> bool:
        import urllib.request  # stdlib, dipakai saat dibutuhkan saja
        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=f'{{"model": "{nama}", "keep_alive": "30m"}}'.encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=300) as resp:
                resp.read(1)
            return True
        except Exception:
            return False

    def unload(self, nama: str) -> bool:
        import urllib.request
        try:
            req = urllib.request.Request(
                f"{self.base_url}/api/generate",
                data=f'{{"model": "{nama}", "keep_alive": 0}}'.encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp.read(1)
            return True
        except Exception:
            return False

    def loaded_list(self) -> List[str]:
        import json
        import urllib.request
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/ps", timeout=5) as resp:
                data = json.loads(resp.read().decode())
            return [m.get("name", "") for m in data.get("models", [])]
        except Exception:
            return []


@dataclass
class ModelSlot:
    """Slot model termuat: refcount, prioritas, ukuran, waktu muat."""
    nama: str
    ukuran_gb: float = 4.0
    prioritas: int = 0          # lebih tinggi = lebih dipertahankan
    refcount: int = 0
    dimuat_pada: float = field(default_factory=time.time)
    dipakai_terakhir: float = field(default_factory=time.time)


class ModelManager:
    """Manajer model panas: load/unload atomik + TTL + preempt prioritas."""

    def __init__(self, backend: Any = None, ram_anggaran_gb: float = 16.0,
                 ttl_idle_s: float = 60.0) -> None:
        self.backend = backend if backend is not None else SimulatedBackend()
        self.ram_anggaran_gb = ram_anggaran_gb
        self.ttl_idle_s = ttl_idle_s
        self.slots: Dict[str, ModelSlot] = {}
        self._lock = threading.Lock()  # serialisasi load/unload (semaphore tunggal)
        self._berhenti = threading.Event()
        self._janitor: Optional[threading.Thread] = None

    # ------------------------------ inti ------------------------------------
    def _terpakai_gb(self) -> float:
        return sum(s.ukuran_gb for s in self.slots.values())

    def load(self, nama: str, ukuran_gb: float = 4.0, prioritas: int = 0
             ) -> Dict[str, Any]:
        """Muat model (anggaran RAM dijaga dengan preempt bila perlu)."""
        with self._lock:
            if nama in self.slots:  # sudah termuat: refresh TTL
                self.slots[nama].dipakai_terakhir = time.time()
                return {"ok": True, "nama": nama, "catatan": "sudah termuat"}
            bebas = self.ram_anggaran_gb - self._terpakai_gb()
            dilepas: List[str] = []
            if ukuran_gb > bebas:
                # preempt: buang model prioritas terendah tanpa pemakai
                kandidat = sorted(
                    [s for s in self.slots.values() if s.refcount == 0],
                    key=lambda s: (s.prioritas, s.dipakai_terakhir))
                for s in kandidat:
                    if bebas >= ukuran_gb:
                        break
                    if self._unload_terkunci(s.nama):
                        bebas += s.ukuran_gb
                        dilepas.append(s.nama)
                if bebas < ukuran_gb:
                    return {"error": f"RAM tidak cukup untuk {nama} "
                                     f"({ukuran_gb} GB > {bebas:.1f} GB bebas)",
                            "hint": "turunkan ukuran model atau naikkan anggaran",
                            "dilepas": dilepas}
            if not self.backend.load(nama):
                return {"error": f"backend gagal memuat {nama}",
                        "hint": "periksa server backend", "dilepas": dilepas}
            self.slots[nama] = ModelSlot(nama, ukuran_gb, prioritas)
            return {"ok": True, "nama": nama,
                    "terpakai_gb": round(self._terpakai_gb(), 2),
                    "dilepas_untuk_jalan": dilepas}

    def _unload_terkunci(self, nama: str) -> bool:
        """Bongkar model (harus dipanggil di dalam lock)."""
        slot = self.slots.pop(nama, None)
        if slot is None:
            return False
        if slot.refcount > 0:
            self.slots[nama] = slot  # kembalikan: masih ada pemakai
            return False
        self.backend.unload(nama)
        return True

    def unload(self, nama: str, paksa: bool = False) -> Dict[str, Any]:
        """Bongkar model; ditolak bila masih ada pemakai (kecuali paksa)."""
        with self._lock:
            slot = self.slots.get(nama)
            if slot is None:
                return {"error": f"model {nama} tidak termuat"}
            if slot.refcount > 0 and not paksa:
                return {"error": f"{nama} masih dipakai ({slot.refcount} pemakai)",
                        "hint": "release() dulu atau paksa=True"}
            self.slots.pop(nama, None)
            self.backend.unload(nama)
            return {"ok": True, "nama": nama}

    # ---------------------------- refcount ----------------------------------
    @contextmanager
    def acquire(self, nama: str) -> Iterator[Optional[ModelSlot]]:
        """Konteks pemakaian model: refcount naik, bongkar dicegah selama dipakai."""
        with self._lock:
            slot = self.slots.get(nama)
            if slot is not None:
                slot.refcount += 1
                slot.dipakai_terakhir = time.time()
        try:
            yield slot
        finally:
            with self._lock:
                slot = self.slots.get(nama)
                if slot is not None and slot.refcount > 0:
                    slot.refcount -= 1
                    slot.dipakai_terakhir = time.time()

    # ------------------------------ janitor ---------------------------------
    def _sapu_idle(self) -> List[str]:
        """Bongkar slot idle melewati TTL (dipanggil janitor / manual)."""
        dibongkar: List[str] = []
        with self._lock:
            now = time.time()
            for nama in list(self.slots):
                s = self.slots[nama]
                if s.refcount == 0 and now - s.dipakai_terakhir > self.ttl_idle_s:
                    if self._unload_terkunci(nama):
                        dibongkar.append(nama)
        return dibongkar

    def start(self, interval: float = 5.0) -> Dict[str, Any]:
        """Jalankan thread janitor pembersih idle."""
        if self._janitor and self._janitor.is_alive():
            return {"ok": True, "catatan": "sudah berjalan"}
        self._berhenti.clear()

        def loop() -> None:
            while not self._berhenti.wait(interval):
                try:
                    self._sapu_idle()
                except Exception:
                    pass  # janitor kebal gangguan

        self._janitor = threading.Thread(target=loop, daemon=True,
                                         name="kilo-hotswap")
        self._janitor.start()
        return {"ok": True, "interval": interval}

    def stop(self) -> Dict[str, Any]:
        self._berhenti.set()
        if self._janitor:
            self._janitor.join(timeout=3.0)
        return {"ok": True}

    def status(self) -> Dict[str, Any]:
        """Snapshot slot termuat + anggaran RAM."""
        return {"termuat": [
            {"nama": s.nama, "ukuran_gb": s.ukuran_gb, "prioritas": s.prioritas,
             "refcount": s.refcount,
             "idle_s": round(time.time() - s.dipakai_terakhir, 1)}
            for s in self.slots.values()],
            "terpakai_gb": round(self._terpakai_gb(), 2),
            "anggaran_gb": self.ram_anggaran_gb}


# ---------------------------------------------------------------------------
# SMOKE — murni dengan SimulatedBackend
# ---------------------------------------------------------------------------

def _t_dasar() -> str:
    be = SimulatedBackend()
    mm = ModelManager(be, ram_anggaran_gb=16.0)
    assert mm.load("llama3.2:3b", 3.0, prioritas=2)["ok"]
    assert mm.load("qwen2.5:7b", 7.0, prioritas=1)["ok"]
    st = mm.status()
    assert st["terpakai_gb"] == 10.0 and len(st["termuat"]) == 2
    assert be.jejak == ["load:llama3.2:3b", "load:qwen2.5:7b"]
    # muat ulang model sama: idempoten
    assert mm.load("llama3.2:3b")["ok"] and len(be.jejak) == 2
    # bongkar biasa
    assert mm.unload("qwen2.5:7b")["ok"]
    assert mm.unload("qwen2.5:7b")["error"], "bongkar dua kali -> error"
    return "load 2 model (10 GB), idempoten, unload bersih"


def _t_refcount() -> str:
    be = SimulatedBackend()
    mm = ModelManager(be)
    mm.load("qwen2.5:7b", 7.0)
    with mm.acquire("qwen2.5:7b") as slot:
        assert slot is not None and slot.refcount == 1
        tolak = mm.unload("qwen2.5:7b")
        assert "error" in tolak and "dipakai" in tolak["error"], tolak
    assert mm.slots["qwen2.5:7b"].refcount == 0
    assert mm.unload("qwen2.5:7b")["ok"], "setelah release boleh dibongkar"
    return "refcount mencegah bongkar saat dipakai, lolos setelah release"


def _t_ttl() -> str:
    be = SimulatedBackend()
    mm = ModelManager(be, ttl_idle_s=0.05)
    mm.load("draft:0.5b", 0.5)
    time.sleep(0.12)
    dibongkar = mm._sapu_idle()
    assert dibongkar == ["draft:0.5b"], dibongkar
    assert "draft:0.5b" not in mm.slots
    # model yang baru saja dipakai tidak dibongkar
    mm.load("draft:0.5b", 0.5)
    with mm.acquire("draft:0.5b"):
        pass  # sentuh dipakai_terakhir
    time.sleep(0.01)
    assert mm._sapu_idle() == []
    return "janitor TTL membongkar idle 0.05s, model segar selamat"


def _t_preempt() -> str:
    be = SimulatedBackend()
    mm = ModelManager(be, ram_anggaran_gb=9.0)
    mm.load("kecil:1b", 1.0, prioritas=5)    # prioritas tinggi
    mm.load("tua:2b", 2.0, prioritas=0)      # prioritas rendah, idle lama
    mm.slots["tua:2b"].dipakai_terakhir = time.time() - 999
    # muat model besar: harus preempt 'tua' (prioritas rendah), bukan 'kecil'
    hasil = mm.load("besar:7b", 7.0, prioritas=3)
    assert hasil["ok"], hasil
    assert "besar:7b" in mm.slots and "tua:2b" not in mm.slots
    assert "kecil:1b" in mm.slots, "prioritas tinggi dipertahankan"
    # anggaran benar-benar tidak cukup -> error informatif
    gagal = mm.load("raksasa:30b", 30.0)
    assert "error" in gagal and "RAM" in gagal["error"]
    return "preempt prioritas-rendah dulu; kekurangan RAM dilaporkan jelas"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (backend simulasi murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama: str, fn) -> None:
        try:
            hasil.append((nama, True, fn()))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("dasar", _t_dasar)
    _cek("refcount", _t_refcount)
    _cek("ttl", _t_ttl)
    _cek("preempt", _t_preempt)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")

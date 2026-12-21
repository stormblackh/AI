"""
Rencana Upgrade — Aspek 20 (Edge-Cloud Hybrid Optimization, Hardware
Acceleration & Self-Hosting), Teknik 20.14: Multi-Account NIM Endpoint Health
& Latency Prober.

Prober kesehatan endpoint NIM (multi-akun):
- Probe: GET {base}/models via urllib (+ opsional chat mini POST) dengan
  transport yang dapat diinjeksi untuk pengujian.
- Latency EWMA + jendela laju kesalahan (deque).
- Status kesehatan UP / DEGRADED / DOWN dari laju kesalahan jendela bergulir.
- Circuit-breaker cooldown HANYA setelah kegagalan KONEKSI beruntun
  (transport melempar exception: host tak terjangkau/timeout — probe
  dilewati sampai cooldown habis agar host mati tidak dihujani permintaan).
  Respons HTTP >= 400 (host HIDUP namun sakit) tetap diprobe normal dan
  hanya mengisi jendela laju kesalahan -> status DEGRADED/DOWN tanpa
  cooldown.
- Ekspor status JSON yang kompatibel dengan OffloadRouter (edge_cloud).
Murni Python; jaringan hanya saat probe() dipanggil.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Endpoint", "EndpointProber", "SMOKE"]

UP, DEGRADED, DOWN = "UP", "DEGRADED", "DOWN"


@dataclass
class Endpoint:
    """Satu endpoint NIM (satu akun)."""
    nama: str
    base_url: str
    api_key: str = ""
    bobot: int = 1            # untuk pemilihan round-robin berbobot
    ewma_ms: Optional[float] = None
    status: str = DOWN
    error_beruntun: int = 0
    gagal_koneksi_beruntun: int = 0   # streak kegagalan KONEKSI (circuit breaker)
    error_terakhir: str = ""
    cooldown_hingga: float = 0.0
    jendela: deque = field(default_factory=lambda: deque(maxlen=20))
    probe_ke: int = 0


# transport default: (metode, url, headers, body, timeout) -> (status, body)
Transport = Callable[[str, str, Dict[str, str], Optional[bytes], float],
                     Tuple[int, str]]


def _transport_urllib(metode: str, url: str, headers: Dict[str, str],
                      body: Optional[bytes], timeout: float) -> Tuple[int, str]:
    """Transport nyata via urllib (dipakai bila tidak diinjeksi)."""
    req = urllib.request.Request(url, data=body, headers=headers, method=metode)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read(1 << 20).decode("utf-8", "replace")


class EndpointProber:
    """Prober multi-endpoint dengan EWMA, laju error, cooldown, ekspor JSON."""

    def __init__(self, endpoints: Optional[List[Endpoint]] = None,
                 alpha: float = 0.35, cooldown_s: float = 30.0,
                 gagal_cooldown: int = 3,
                 ambang_degraded: float = 0.3, ambang_down: float = 0.7,
                 timeout: float = 5.0) -> None:
        self.endpoints: Dict[str, Endpoint] = {e.nama: e for e in (endpoints or [])}
        self.alpha = alpha
        self.cooldown_s = cooldown_s
        self.gagal_cooldown = gagal_cooldown
        self.ambang_degraded = ambang_degraded
        self.ambang_down = ambang_down
        self.timeout = timeout
        self.transport: Transport = _transport_urllib

    def tambah(self, ep: Endpoint) -> Dict[str, Any]:
        self.endpoints[ep.nama] = ep
        return {"ok": True, "total": len(self.endpoints)}

    # ------------------------------ probe -----------------------------------
    def probe(self, nama: str, chat_mini: bool = False) -> Dict[str, Any]:
        """Probe satu endpoint; hormati cooldown; kembalikan hasil ringkas."""
        ep = self.endpoints.get(nama)
        if ep is None:
            return {"error": f"endpoint {nama} tidak terdaftar"}
        now = time.time()
        if now < ep.cooldown_hingga:
            return {"ok": False, "status": ep.status, "catatan": "cooldown",
                    "sisa_cooldown_s": round(ep.cooldown_hingga - now, 1)}
        ep.probe_ke += 1
        headers = {"Content-Type": "application/json"}
        if ep.api_key:
            headers["Authorization"] = f"Bearer {ep.api_key}"
        mulai = time.perf_counter()
        ok = False
        gagal_koneksi = False
        try:
            status, _ = self.transport("GET", f"{ep.base_url}/models",
                                       headers, None, self.timeout)
            if chat_mini:  # chat kecil untuk mengukur latensi inferensi
                body = json.dumps({"messages": [{"role": "user",
                                                 "content": "ping"}],
                                   "max_tokens": 1}).encode()
                status, _ = self.transport("POST", f"{ep.base_url}/chat",
                                           headers, body, self.timeout)
            if status >= 400:
                # host menjawab HTTP -> HIDUP namun sakit: catat sebagai
                # kesalahan layanan, JANGAN picu circuit-breaker cooldown.
                ep.error_terakhir = f"HTTP {status}"[:120]
            else:
                ok = True
        except Exception as exc:  # koneksi ditolak / timeout / transport mati
            ok = False
            gagal_koneksi = True
            ep.error_terakhir = str(exc)[:120]
        latensi = (time.perf_counter() - mulai) * 1000.0
        # EWMA + jendela error
        ep.ewma_ms = latensi if ep.ewma_ms is None else \
            self.alpha * latensi + (1 - self.alpha) * ep.ewma_ms
        ep.jendela.append(1 if ok else 0)
        ep.error_beruntun = 0 if ok else ep.error_beruntun + 1
        # circuit breaker: hanya streak kegagalan KONEKSI yang membelakangi
        # host; respons apa pun (200/4xx/5xx) membuktikan host terjangkau
        # sehingga streak koneksi direset.
        ep.gagal_koneksi_beruntun = (ep.gagal_koneksi_beruntun + 1
                                     if gagal_koneksi else 0)
        # status kesehatan dari laju kesalahan jendela
        laju_error = 1.0 - (sum(ep.jendela) / len(ep.jendela))
        if laju_error >= self.ambang_down:
            ep.status = DOWN
        elif laju_error >= self.ambang_degraded:
            ep.status = DEGRADED
        else:
            ep.status = UP
        # cooldown (circuit breaker) hanya setelah kegagalan KONEKSI beruntun
        if ep.gagal_koneksi_beruntun >= self.gagal_cooldown:
            ep.cooldown_hingga = now + self.cooldown_s
        return {"ok": ok, "status": ep.status, "latency_ms": round(latensi, 1),
                "ewma_ms": round(ep.ewma_ms, 1),
                "error_rate": round(laju_error, 2)}

    def probe_semua(self, chat_mini: bool = False) -> List[Dict[str, Any]]:
        return [dict(self.probe(nama, chat_mini), endpoint=nama)
                for nama in self.endpoints]

    # ------------------------------ ekspor ----------------------------------
    def status_json(self) -> Dict[str, Any]:
        """Ekspor status kompatibel OffloadRouter: {'endpoints': {...}}."""
        keluar: Dict[str, Any] = {"ts": round(time.time(), 3), "endpoints": {}}
        for nama, ep in self.endpoints.items():
            laju = 1.0 - (sum(ep.jendela) / len(ep.jendela)
                          if ep.jendela else 0.0)
            keluar["endpoints"][nama] = {
                "status": ep.status, "ewma_ms": round(ep.ewma_ms, 1)
                if ep.ewma_ms is not None else None,
                "error_rate": round(laju, 2), "bobot": ep.bobot,
                "cooldown_aktif": time.time() < ep.cooldown_hingga,
                "gagal_koneksi_beruntun": ep.gagal_koneksi_beruntun,
                "probe_ke": ep.probe_ke,
            }
        return keluar

    def pilih_sehat(self) -> Optional[str]:
        """Endpoint sehat dengan EWMA terbaik (untuk routing)."""
        kandidat = [(ep.ewma_ms if ep.ewma_ms is not None else 1e9, nama)
                    for nama, ep in self.endpoints.items() if ep.status == UP]
        if not kandidat:
            return None
        return min(kandidat)[1]


# ---------------------------------------------------------------------------
# SMOKE — transport diinjeksi (tanpa jaringan) + jalur nyata degrade
# ---------------------------------------------------------------------------

def _t_ewma_status() -> str:
    panggilan = {"n": 0}

    def transport_sehat(metode, url, headers, body, timeout):
        panggilan["n"] += 1
        return 200, '{"data": []}'

    p = EndpointProber([Endpoint("nim-1", "http://x", "kunci-1"),
                        Endpoint("nim-2", "http://y")])
    p.transport = transport_sehat
    for _ in range(4):
        hasil = p.probe("nim-1")
        assert hasil["ok"] and hasil["status"] == UP, hasil
    assert abs(p.endpoints["nim-1"].ewma_ms - 0.0) < 50  # transport instan
    assert p.pilih_sehat() == "nim-1"
    # nim-2 belum diprobe -> tidak dipilih
    assert p.endpoints["nim-2"].status == DOWN
    return "endpoint sehat -> UP, EWMA tercatat, pilih_sehat akurat"


def _t_degraded_down() -> str:
    hitung = {"n": 0}

    def transport_flaky(metode, url, headers, body, timeout):
        hitung["n"] += 1
        if url.startswith("http://a"):
            # gagal 6 dari 10 -> error rate 0.6 (DEGRADED, di bawah 0.7)
            return (200, "{}") if hitung["n"] % 10 >= 6 else (500, "err")
        if url.startswith("http://b"):  # selalu gagal -> DOWN + cooldown
            raise RuntimeError("koneksi ditolak")
        return 200, "{}"

    p = EndpointProber([Endpoint("nim-a", "http://a"), Endpoint("nim-b", "http://b")],
                       ambang_degraded=0.3, ambang_down=0.7,
                       gagal_cooldown=3, cooldown_s=60.0)
    p.transport = transport_flaky

    def probe_banyak(nama, kali):
        for _ in range(kali):
            p.probe(nama)

    probe_banyak("nim-a", 10)
    assert p.endpoints["nim-a"].status == DEGRADED, p.status_json()
    probe_banyak("nim-b", 3)
    ep_b = p.endpoints["nim-b"]
    assert ep_b.status == DOWN
    assert ep_b.error_beruntun >= 3
    assert ep_b.cooldown_hingga > time.time(), "cooldown aktif setelah 3 gagal"
    # saat cooldown, probe dilewati tanpa menyentuh transport
    sebelum = hitung["n"]
    hasil_dingin = p.probe("nim-b")
    assert hasil_dingin["catatan"] == "cooldown" and hitung["n"] == sebelum
    assert p.pilih_sehat() is None, "tidak ada endpoint UP"
    return "flaky 60% -> DEGRADED; mati total -> DOWN + cooldown aktif"


def _t_ekspor_router() -> str:
    """Status JSON harus kompatibel dengan OffloadRouter (offloader)."""
    from . import offloader

    def transport_ok(metode, url, headers, body, timeout):
        return 200, "{}"

    p = EndpointProber([Endpoint("nim-1", "http://x", bobot=3)])
    p.transport = transport_ok
    p.probe("nim-1")
    status = p.status_json()
    assert status["endpoints"]["nim-1"]["status"] == UP
    # feed ke router: status peta {nama: status}
    router = offloader.OffloadRouter(
        cloud_status={n: d["status"] for n, d in status["endpoints"].items()})
    t = offloader.TaskDescriptor(kind="reasoning", token_size=4000,
                                 max_cost_usd=1.0)
    assert router.route(t)["target"] == "cloud"
    # satu endpoint DOWN -> failover
    router.cloud_status = {"nim-1": DOWN}
    assert router.route(t)["target"] == "edge"
    return "status_json terintegrasi OffloadRouter (UP->cloud, DOWN->edge)"


def _t_transport_nyata_degrade() -> str:
    p = EndpointProber([Endpoint("mati", "http://127.0.0.1:1")],
                       timeout=0.5, cooldown_s=0.0)
    hasil = p.probe("mati")  # transport urllib nyata, server absen
    assert hasil["ok"] is False and hasil["status"] == DOWN, hasil
    assert hasattr(p.endpoints["mati"], "error_terakhir")
    return f"probe nyata gagal anggun: {p.endpoints['mati'].error_terakhir[:40]}"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (transport injeksi + satu jalur nyata gagal)."""
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama: str, fn) -> None:
        try:
            hasil.append((nama, True, fn()))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("ewma_status", _t_ewma_status)
    _cek("degraded_down", _t_degraded_down)
    _cek("ekspor_router", _t_ekspor_router)
    _cek("transport_nyata_degrade", _t_transport_nyata_degrade)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")

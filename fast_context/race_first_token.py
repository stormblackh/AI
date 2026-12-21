"""
Rencana Upgrade — Aspek 5 (Fast Mode & Extended Context Memory),
Teknik 5.10: Multi-Provider Race-to-First-Token Routing.

Kirim satu prompt ke beberapa endpoint sekaligus; endpoint pertama yang
menghasilkan chunk pertama menang, sisanya dibatalkan — memangkas waktu
tunggu "first token" ke penyedia tercepat saat itu.

Isi modul:
- ``RaceEndpoint``: endpoint dengan nama + async-generator stream_fn
  (``async def fn(prompt)`` yang ``yield`` chunk token).
- ``EndpointStats``: statistik per endpoint — jumlah panggilan, kemenangan,
  error, dan EWMA latensi first-token (untuk pemilihan kandidat berikutnya).
- ``FirstTokenRace``: mesin lomba asyncio — deteksi chunk pertama via
  ``__anext__``, batalkan yang kalah, catat statistik, toleran endpoint
  error/timeout.
- ``race_demo``: demo dengan endpoint palsu berdelay (5/50/200 ms).

Murni-python (asyncio stdlib); tanpa jaringan — endpoint disuntik sebagai
callable sehingga SMOKE deterministik.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Dict, List, Optional, Tuple

__all__ = ["RaceEndpoint", "EndpointStats", "FirstTokenRace", "race_demo"]


@dataclass
class RaceEndpoint:
    """Satu endpoint peserta lomba first-token.

    Attributes:
        name: nama endpoint (kunci statistik).
        stream_fn: async generator function ``fn(prompt)`` yang me-yield
            chunk token; chunk pertama = tanda "endpoint siap".
        weight: prior kecepatan opsional (1.0 netral).
    """
    name: str
    stream_fn: Callable[[str], AsyncIterator[str]]
    weight: float = 1.0


@dataclass
class EndpointStats:
    """Statistik kinerja per endpoint (EWMA latensi first-token)."""
    name: str
    calls: int = 0
    wins: int = 0
    errors: int = 0
    _ewma_ms: float = 0.0
    ema_alpha: float = 0.4
    _init: bool = field(default=False, repr=False)

    def record_latency(self, ms: float) -> None:
        """Catat satu observasi latensi first-token; perbarui EWMA."""
        self.calls += 1
        if not self._init:
            self._ewma_ms, self._init = ms, True
        else:
            a = self.ema_alpha
            self._ewma_ms = a * ms + (1.0 - a) * self._ewma_ms

    def record_win(self) -> None:
        """Catat satu kemenangan lomba."""
        self.wins += 1

    def record_error(self) -> None:
        """Catat satu kegagalan (exception / stream kosong / timeout)."""
        self.errors += 1

    @property
    def first_token_ewma_ms(self) -> float:
        """EWMA latensi first-token (ms)."""
        return self._ewma_ms

    @property
    def win_rate(self) -> float:
        """Rasio kemenangan terhadap panggilan yang menghasilkan token."""
        return self.wins / self.calls if self.calls else 0.0

    def snapshot(self) -> Dict[str, float]:
        """Dict statistik siap-serialisasi."""
        return {"calls": self.calls, "wins": self.wins, "errors": self.errors,
                "first_token_ewma_ms": round(self._ewma_ms, 3),
                "win_rate": round(self.win_rate, 3)}


class FirstTokenRace:
    """Mesin lomba first-token lintas penyedia.

    Semua endpoint dijalankan paralel; tugas masing-masing menunggu satu
    ``__anext__`` dari stream-nya. Endpoint pertama yang menghasilkan
    chunk menang — seluruh pesaing dibatalkan (cancel) dan statistik
    diperbarui. Endpoint yang error tidak mematikan lomba; bila semua
    gagal atau timeout, hasil ``winner=None`` dengan daftar kegagalan.
    """

    def __init__(self, endpoints: List[RaceEndpoint],
                 ema_alpha: float = 0.4) -> None:
        """Konfigurasi lomba (endpoints: peserta; ema_alpha: laju EWMA)."""
        self.endpoints = list(endpoints)
        self.stats: Dict[str, EndpointStats] = {
            e.name: EndpointStats(e.name, ema_alpha=ema_alpha) for e in self.endpoints}

    async def _first_chunk(self, ep: RaceEndpoint, prompt: str,
                           t0: float) -> Tuple[str, str, float, Optional[str]]:
        """Ambil chunk pertama satu endpoint → (nama, chunk, ms, error)."""
        agen = ep.stream_fn(prompt)
        try:
            chunk = await agen.__anext__()
        except StopAsyncIteration:
            return ep.name, "", (time.perf_counter() - t0) * 1000.0, "stream_kosong"
        except Exception as exc:  # endpoint gagal → bukan CancelledError
            return ep.name, "", (time.perf_counter() - t0) * 1000.0, repr(exc)
        return ep.name, chunk, (time.perf_counter() - t0) * 1000.0, None

    async def race(self, prompt: str,
                   timeout: Optional[float] = 5.0) -> Dict[str, object]:
        """Lombakan prompt ke semua endpoint; kembalikan hasil + statistik.

        Pemenang = endpoint berlatensi first-token terkecil di antara yang
        selesai di batch ``asyncio.wait`` pertama; seluruh pesaing yang
        masih berjalan langsung dibatalkan.

        Returns:
            Dict ``{"winner", "first_chunk", "latency_ms", "cancelled",
            "failed", "stats"}``.
        """
        t0 = time.perf_counter()
        tugas = {asyncio.ensure_future(self._first_chunk(e, prompt, t0)): e.name
                 for e in self.endpoints}
        pending: set = set(tugas)
        hasil: Dict[str, object] = {"winner": None, "first_chunk": "",
                                    "latency_ms": 0.0, "cancelled": [],
                                    "failed": []}
        while pending:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED, timeout=timeout)
            if not done:  # timeout tanpa first-token baru sama sekali
                for t in pending:
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for t in pending:
                    self.stats[tugas[t]].record_error()
                    hasil["failed"].append(tugas[t])  # type: ignore[union-attr]
                break
            sukses = []  # (latency, nama, chunk) batch ini
            for t in done:
                nama, chunk, ms, err = t.result()
                if err is not None:
                    self.stats[nama].record_error()
                    hasil["failed"].append(nama)  # type: ignore[union-attr]
                    continue
                self.stats[nama].record_latency(ms)
                sukses.append((ms, nama, chunk))
            if sukses and hasil["winner"] is None:
                ms, nama, chunk = min(sukses)  # batch bisa >1: ambil tercepat
                hasil.update(winner=nama, first_chunk=chunk,
                             latency_ms=round(ms, 3))
                self.stats[nama].record_win()
            if hasil["winner"] is not None and pending:
                for t in pending:  # batalkan semua pesaing yang kalah
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for t in pending:
                    if t.cancelled():
                        hasil["cancelled"].append(tugas[t])  # type: ignore[union-attr]
                break
        hasil["stats"] = {n: s.snapshot() for n, s in self.stats.items()}
        return hasil


# ---------------------------------------------------------------------------
# Demo endpoint palsu (delay deterministik, tanpa jaringan)
# ---------------------------------------------------------------------------
def _fake_endpoint(nama: str, delay_s: float, flags: Optional[Dict[str, bool]] = None
                   ) -> RaceEndpoint:
    """Buat endpoint palsu: tidur ``delay_s`` lalu yield token pertama.

    Args:
        nama: nama endpoint.
        delay_s: jeda sebelum chunk pertama.
        flags: dict penanda — di-set True saat generator ditutup/dibatalkan
            (membuktikan cancel benar-benar terjadi).
    """

    async def _gen(prompt: str) -> AsyncIterator[str]:
        try:
            await asyncio.sleep(delay_s)
            yield f"{nama}:{prompt}:tok-1"
            await asyncio.sleep(999.0)  # stream panjang; menunggu dibatalkan
        except asyncio.CancelledError:
            if flags is not None:  # bukti cancel sungguhan (bukan close normal)
                flags[nama] = "cancelled"
            raise

    return RaceEndpoint(name=nama, stream_fn=_gen)


def race_demo() -> Dict[str, object]:
    """Demo dua lomba: (1) tiga endpoint — tercepat menang; (2) dua
    endpoint lambat — pemenang berbeda sehingga EWMA tiap endpoint
    terisi. Mengembalikan dict hasil kedua lomba + statistik gabungan."""
    flags1: Dict[str, bool] = {}
    cepat = _fake_endpoint("cepat", 0.005, flags1)
    sedang = _fake_endpoint("sedang", 0.05, flags1)
    lambat = _fake_endpoint("lambat", 0.2, flags1)

    async def _demo() -> Dict[str, object]:
        lomba1 = FirstTokenRace([cepat, sedang, lambat])
        r1 = await lomba1.race("demo")
        flags2: Dict[str, bool] = {}
        lomba2 = FirstTokenRace([_fake_endpoint("sedang", 0.02, flags2),
                                 _fake_endpoint("lambat", 0.1, flags2)])
        r2 = await lomba2.race("demo2")
        return {"race1": r1, "race2": r2, "cancel_flags": flags1,
                "stats1": r1["stats"], "stats2": r2["stats"]}

    return asyncio.run(_demo())


# ---------------------------------------------------------------------------
# SMOKE
# ---------------------------------------------------------------------------
def SMOKE() -> List[Tuple[str, bool, str]]:
    hasil: List[Tuple[str, bool, str]] = []

    demo = race_demo()
    r1 = demo["race1"]
    ok = (r1["winner"] == "cepat" and str(r1["first_chunk"]).startswith("cepat:")
          and 0.0 < float(r1["latency_ms"]) < 45.0)
    hasil.append(("race.pemenang_cepat", ok,
                  f"winner={r1['winner']}, first-token={r1['latency_ms']:.1f} ms"))

    batal = sorted(r1["cancelled"])
    ok = batal == ["lambat", "sedang"] and r1["failed"] == []
    hasil.append(("race.pesaing_dibatalkan", ok, f"cancelled={batal}"))

    flags = demo["cancel_flags"]
    ok = flags.get("sedang") == "cancelled" and flags.get("lambat") == "cancelled" \
        and "cepat" not in flags
    hasil.append(("race.cancel_nyata", ok,
                  f"CancelledError: {sorted(flags)}"))

    r2 = demo["race2"]
    ok = r2["winner"] == "sedang" and 10.0 < float(r2["latency_ms"]) < 95.0
    hasil.append(("race.pemenang_kedua", ok,
                  f"winner={r2['winner']}, {r2['latency_ms']:.1f} ms"))

    s1, s2 = demo["stats1"], demo["stats2"]
    ok = (s1["cepat"]["wins"] == 1 and s1["cepat"]["errors"] == 0
          and s2["sedang"]["wins"] == 1 and s1["lambat"]["wins"] == 0
          and s1["cepat"]["first_token_ewma_ms"] < s2["sedang"]["first_token_ewma_ms"])
    hasil.append(("race.ewma_stats", ok,
                  f"cepat={s1['cepat']['first_token_ewma_ms']:.1f} ms (win), "
                  f"sedang={s2['sedang']['first_token_ewma_ms']:.1f} ms (win), "
                  f"lambat tanpa observasi (selalu dibatalkan)"))

    # endpoint error tidak mematikan lomba; pemenang tetap ditentukan
    async def _gen_error(prompt: str) -> AsyncIterator[str]:
        raise RuntimeError("endpoint meledak")
        yield ""  # pragma: no cover - tak pernah tercapai

    async def _lomba_error() -> Dict[str, object]:
        lomba = FirstTokenRace([RaceEndpoint("meledak", _gen_error),
                                _fake_endpoint("selamat", 0.005)])
        return await lomba.race("uji-error")

    r3 = asyncio.run(_lomba_error())
    ok = (r3["winner"] == "selamat" and r3["failed"] == ["meledak"]
          and r3["stats"]["meledak"]["errors"] == 1)  # type: ignore[index]
    hasil.append(("race.toleran_error", ok,
                  f"winner={r3['winner']}, failed={r3['failed']}"))

    st = EndpointStats("x")
    for ms in (100.0, 200.0, 300.0):
        st.record_latency(ms)
    ok = (st.calls == 3 and 180.0 < st.first_token_ewma_ms < 300.0
          and st.win_rate == 0.0)
    hasil.append(("race.endpoint_stats", ok,
                  f"ewma={st.first_token_ewma_ms:.1f} ms dari [100,200,300]"))
    return hasil

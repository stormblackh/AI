"""
live_assistant — Rencana Upgrade Aspek 12 (Live Real-Time Voice &
Proactive Ambient Assistant)

Paket asisten suara real-time & ambient proaktif untuk kilo-swarm. Semua
murni python (stdlib saja), tanpa jaringan saat import, tanpa model
eksternal — komponen berat (RNNoise, webrtcvad, openwakeword, websockets)
dibungkus lazy dengan hint 'pip install ...' sehingga SMOKE lulus tanpa
dependensi pihak-ketiga.

Teknik yang dicakup (lihat modul terkait):
- Teknik 12.1  transport.py      : Full-Duplex WebSocket Audio Transport
- Teknik 12.2  barge_in.py       : Sub-Second VAD & Barge-In Handler
- Teknik 12.3  speech.py         : Sentence-Level Streaming TTS Chunking
- Teknik 12.6  speech.py         : Emotion & Speech-Rate Mirroring
- Teknik 12.14 speech.py         : Low-Latency Speculative Filler Phrases
- Teknik 12.4  context_buffer.py : Continuous Screen-Diff Context Buffer
- Teknik 12.15 context_buffer.py : Context-Aware DND & Focus Mode
- Teknik 12.5  triggers.py       : Event-Driven OS Watcher & Triggers
- Teknik 12.12 triggers.py       : Turn-Taking & Backchanneling Predictor
- Teknik 12.13 triggers.py       : Ambient Clipboard Intelligence
- Teknik 12.8  dual_brain.py     : Dual-Brain Fast-Talker/Slow-Thinker
- Teknik 12.9  dual_brain.py     : Real-Time Meeting Co-Pilot
- Teknik 12.10 dual_brain.py     : Multimodal Gaze & Pointer Highlighting
- Teknik 12.11 audio_chain.py    : AEC & Noise Suppression
- Teknik 12.7  audio_chain.py    : Wake-Word & Push-to-Talk Listener

Pola API: tiap modul punya SMOKE() -> List[(nama, lulus, detail)]; modul
transport/barge_in (prasejahtera, tanpa SMOKE sendiri) diuji lewat smoke
inline di paket ini. Paket mengekspor SMOKE() gabungan + _cli() untuk
`python3 -m live_assistant`.
"""
from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, List, Tuple, TypeVar

from . import audio_chain, barge_in, context_buffer, dual_brain
from . import speech, transport, triggers

__all__ = ["SMOKE", "_cli", "transport", "barge_in", "speech",
           "context_buffer", "triggers", "dual_brain", "audio_chain"]

_T = TypeVar("_T")


# ---------------------------------------------------------------------------
# Smoke inline untuk modul prasejahtera (transport & barge_in tidak
# memiliki SMOKE sendiri; diuji di sini tanpa memodifikasi filenya).
# ---------------------------------------------------------------------------
def _run_async(coro: Awaitable[_T]) -> _T:
    """Jalankan koroutin dengan event loop baru (aman dari loop aktif)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # sudah ada loop (mis. notebook): jalankan di thread terpisah
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(asyncio.run, coro).result()


def _smoke_transport() -> List[Tuple[str, bool, str]]:
    """Uji transport: FrameChunker, LoopbackTransport, hint websocket."""
    hasil: List[Tuple[str, bool, str]] = []

    # FrameChunker: 16 kHz mono 16-bit → frame 20 ms = 640 bytes
    chunker = transport.FrameChunker(sample_rate=16000, channels=1, frame_ms=20.0)
    pcm = bytes(range(256)) * 10  # 2560 bytes PCM
    frames = chunker.chunk(pcm, ts_start=1.0)
    ok = (len(frames) == 4 and all(len(f.pcm) == 640 for f in frames[:3])
          and frames[1].ts == 1.02 and chunker.reassemble(frames) == pcm)
    hasil.append(("transport.frame_chunker", ok,
                  f"{len(frames)} frame ({frames[0].duration_ms:.0f} ms)"))

    # AudioFrame: durasi & jumlah sampel
    frame = transport.AudioFrame(pcm=b"\x00\x01" * 160, sample_rate=16000)
    ok = frame.n_samples == 160 and abs(frame.duration_ms - 10.0) < 1e-6
    hasil.append(("transport.audio_frame", ok,
                  f"n={frame.n_samples}, {frame.duration_ms:.1f} ms"))

    # LoopbackTransport: pasangan A→B dua arah async
    async def _uji_loopback() -> Tuple[bool, str]:
        a, b = transport.LoopbackTransport.pair()
        await a.open()
        await a.send_frame(transport.AudioFrame(b"\x01\x02" * 320, ts=0.0))
        diterima = await b.recv_frame()
        return (diterima.pcm == b"\x01\x02" * 320 and a.sent == 1
                and b.received == 1), f"{len(diterima.pcm)} bytes"

    ok, detail = _run_async(_uji_loopback())
    hasil.append(("transport.loopback", ok, detail))

    # WebSocketTransport: cek ketersediaan lazy tanpa koneksi jaringan
    av = transport.WebSocketTransport.availability()
    ok = isinstance(av, dict) and "ok" in av and ("hint" in av or av["ok"])
    hasil.append(("transport.ws_lazy_hint", ok,
                  f"ok={av.get('ok')}" + (f", hint: {av['hint']}"
                                          if not av.get("ok") else "")))
    return hasil


def _smoke_barge_in() -> List[Tuple[str, bool, str]]:
    """Uji VAD energi & mesin status barge-in dengan PCM sintetis."""
    hasil: List[Tuple[str, bool, str]] = []
    keras = b"\x40\x7f" * 320   # ~0 dBFS (bicara keras)
    hening = b"\x00\x00" * 320  # hening absolut

    vad = barge_in.EnergyVAD(adaptive=True)
    d_keras = vad.process(keras)
    d_hening = vad.process(hening)
    ok = d_keras["speech"] == 1 and d_hening["speech"] == 0
    hasil.append(("barge_in.energy_vad", ok,
                  f"keras={d_keras['rms_db']:.1f} dBFS, "
                  f"hening={d_hening['rms_db']:.1f} dBFS"))

    interupsi: List[dict] = []
    handler = barge_in.BargeInHandler(
        min_speech_ms=140.0, echo_guard_ms=250.0, hangover_ms=400.0,
        interrupt_cb=lambda d: interupsi.append(d))

    d0 = handler.feed_user(hening, now=0.0)
    handler.start_ai_speaking(now=0.0)
    d_guard = handler.feed_user(keras, now=0.10)  # dalam jendela echo guard
    # 7 x 20 ms = 140 ms bicara (di luar guard) → barge-in sah
    d_suara = [handler.feed_user(keras, now=0.30 + i * 0.02) for i in range(7)]
    kena = [d for d in d_suara if d["interrupted"]]
    # 21 frame hening (420 ms) > hangover 400 ms → kembali ke IDLE
    d_jeda = [handler.feed_user(hening, now=0.5 + i * 0.02) for i in range(21)]
    ok = (d0["state"] == barge_in.VADState.IDLE
          and d_guard["reason"] == "echo_guard"
          and len(kena) == 1 and kena[0]["state"] == barge_in.VADState.INTERRUPTED
          and d_suara[-1]["state"] == barge_in.VADState.INTERRUPTED
          and interupsi and d_jeda[-1]["state"] == barge_in.VADState.IDLE)
    hasil.append(("barge_in.interrupt", ok,
                  f"guard ok, interupsi={len(interupsi)}, "
                  f"akhir={d_jeda[-1]['state'].value}"))

    ringkas = handler.summary()
    ok = ringkas["events"] >= 3 and "interrupted" in ringkas["transitions"]
    hasil.append(("barge_in.summary", ok, f"transisi={ringkas['transitions']}"))
    return hasil


# ---------------------------------------------------------------------------
# SMOKE gabungan seluruh 7 modul
# ---------------------------------------------------------------------------
_MODULE_SMOKES: Tuple[Tuple[str, Callable[[], List[Tuple[str, bool, str]]]], ...] = (
    ("transport", _smoke_transport),
    ("barge_in", _smoke_barge_in),
    ("speech", speech.SMOKE),
    ("context_buffer", context_buffer.SMOKE),
    ("triggers", triggers.SMOKE),
    ("dual_brain", dual_brain.SMOKE),
    ("audio_chain", audio_chain.SMOKE),
)


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri gabungan 7 modul; jaring pengaman crash per modul."""
    hasil: List[Tuple[str, bool, str]] = []
    for nama_modul, smoke in _MODULE_SMOKES:
        try:
            hasil.extend(smoke())
        except Exception as exc:  # pragma: no cover - pengaman saja
            hasil.append((f"{nama_modul}.CRASH", False, repr(exc)))
    return hasil


def _cli() -> int:
    """Entry `python3 -m live_assistant`: cetak PASS/FAIL lalu ringkasan."""
    baris = SMOKE()
    lolos = sum(1 for _, ok, _ in baris if ok)
    for nama, ok, detail in baris:
        status = "PASS" if ok else "FAIL"
        print(f"{status} {nama} {detail}")
    print(f"SMOKE: {lolos}/{len(baris)} PASS")
    return 0 if lolos == len(baris) else 1


__version__ = "1.0.0"

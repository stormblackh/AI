"""
Transport Audio Full-Duplex WebRTC/WebSocket.

Rencana Upgrade — Aspek 12 (Live Real-Time Voice & Proactive Ambient
Assistant), Teknik 12.1: Full-Duplex WebRTC / WebSocket Audio Transport.

Isi modul:
- ``AudioFrame``: wadah frame PCM (bytes + sample_rate + channels + ts).
- ``TransportBase``: antarmuka async ``send_frame``/``recv_frame``/
  ``open``/``close`` untuk semua transport audio dua arah.
- ``WebSocketTransport``: transport WebSocket nyata (lazy import
  ``websockets``; RuntimeError dengan hint 'pip install ...' bila absen).
- ``LoopbackTransport``: transport loopback murni-Python untuk pengujian
  (pasangan peer via ``LoopbackTransport.pair()`` atau echo diri).
- ``FrameChunker``: pemotong aliran PCM menjadi frame 20 ms (dan penyusun
  ulang dari frame ke bytes) sesuai laju sampel/channel/lebar sampel.

Tidak ada koneksi jaringan saat import; ``websockets`` hanya diimpor saat
``connect()`` dipanggil.
"""
from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

__all__ = ["AudioFrame", "TransportBase", "WebSocketTransport",
           "LoopbackTransport", "FrameChunker"]


@dataclass
class AudioFrame:
    """Satu frame audio PCM 16-bit beserta parameternya.

    Attributes:
        pcm: bytes sampel PCM little-endian.
        sample_rate: laju sampel (default 16000 Hz).
        channels: jumlah channel (default 1).
        sample_width: lebar sampel byte (default 2).
        ts: stempel waktu frame (detik monotonik, opsional).
    """
    pcm: bytes
    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2
    ts: float = 0.0

    @property
    def duration_ms(self) -> float:
        """Durasi frame dalam milidetik."""
        bytes_per_frame = self.sample_rate * self.channels * self.sample_width
        return 1000.0 * len(self.pcm) / max(1, bytes_per_frame)

    @property
    def n_samples(self) -> int:
        """Jumlah sampel (per semua channel) dalam frame."""
        return len(self.pcm) // max(1, self.sample_width)


class TransportBase(ABC):
    """Antarmuka dasar transport audio full-duplex (async)."""

    @abstractmethod
    async def open(self) -> None:
        """Buka koneksi transport (idempoten)."""

    @abstractmethod
    async def close(self) -> None:
        """Tutup koneksi transport dan bebaskan sumber daya."""

    @abstractmethod
    async def send_frame(self, frame: AudioFrame) -> None:
        """Kirim satu frame audio ke sisi jaringan.

        Args:
            frame: frame PCM siap kirim.
        """

    @abstractmethod
    async def recv_frame(self) -> AudioFrame:
        """Terima satu frame audio (blokir hingga tersedia).

        Returns:
            Frame PCM yang diterima.
        """

    async def send(self, pcm: bytes, sample_rate: int = 16000, channels: int = 1,
                   frame_ms: float = 20.0, ts_start: float = 0.0) -> int:
        """Kirim aliran PCM panjang sebagai deretan frame 20 ms.

        Args:
            pcm: bytes PCM lengkap.
            sample_rate, channels: parameter audio.
            frame_ms: durasi per frame.
            ts_start: stempel waktu awal.

        Returns:
            Jumlah frame yang dikirim.
        """
        chunker = FrameChunker(sample_rate, channels=channels, frame_ms=frame_ms)
        n = 0
        for frame in chunker.chunk(pcm, ts_start=ts_start):
            await self.send_frame(frame)
            n += 1
        return n

    async def __aenter__(self) -> "TransportBase":
        """Dukungan ``async with``: buka koneksi otomatis."""
        await self.open()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Dukungan ``async with``: tutup koneksi otomatis."""
        await self.close()


class WebSocketTransport(TransportBase):
    """Transport WebSocket biner untuk audio dua arah (lazy ``websockets``).

    Usage:
        transport = WebSocketTransport("ws://127.0.0.1:8765/audio")
        await transport.open()
        await transport.send_frame(frame)
        frame = await transport.recv_frame()
    """

    def __init__(self, url: str = "ws://127.0.0.1:8765/audio", sample_rate: int = 16000,
                 channels: int = 1, open_timeout: float = 10.0) -> None:
        """Simpan konfigurasi URL dan format audio (tanpa koneksi).

        Args:
            url: URL WebSocket server audio.
            sample_rate, channels: format PCM yang dinegosiasikan.
            open_timeout: timeout koneksi detik.
        """
        self.url = url
        self.sample_rate = sample_rate
        self.channels = channels
        self.open_timeout = open_timeout
        self._ws = None  # objek websockets; hanya ada setelah open()

    @staticmethod
    def _import_websockets():
        """Import ``websockets`` secara lazy dengan pesan instal jelas.

        Raises:
            RuntimeError: bila paket ``websockets`` tidak terpasang.
        """
        try:
            import websockets  # type: ignore
            return websockets
        except ImportError as exc:  # pragma: no cover - tergantung lingkungan
            raise RuntimeError("paket 'websockets' tidak terpasang; "
                               "jalankan: pip install websockets") from exc

    @staticmethod
    def availability() -> dict:
        """Cek ketersediaan dependensi tanpa membuka koneksi."""
        try:
            WebSocketTransport._import_websockets()
            return {"ok": True, "transport": "websocket"}
        except RuntimeError as exc:
            return {"ok": False, "error": str(exc), "hint": "pip install websockets"}

    async def open(self) -> None:
        """Hubungkan ke server WebSocket (lazy import websockets).

        Raises:
            RuntimeError: bila ``websockets`` tidak terpasang.
        """
        if self._ws is not None:
            return
        websockets = self._import_websockets()
        self._ws = await asyncio.wait_for(
            websockets.connect(self.url), timeout=self.open_timeout)

    async def close(self) -> None:
        """Tutup koneksi WebSocket bila terbuka."""
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def send_frame(self, frame: AudioFrame) -> None:
        """Kirim bytes PCM frame sebagai pesan biner WebSocket."""
        if self._ws is None:
            raise RuntimeError("transport belum dibuka; panggil open() dulu")
        await self._ws.send(frame.pcm)

    async def recv_frame(self) -> AudioFrame:
        """Terima pesan biner dan bungkus sebagai ``AudioFrame``."""
        if self._ws is None:
            raise RuntimeError("transport belum dibuka; panggil open() dulu")
        data = await self._ws.recv()
        return AudioFrame(bytes(data), sample_rate=self.sample_rate, channels=self.channels,
                          ts=time.monotonic())


class LoopbackTransport(TransportBase):
    """Transport loopback murni-Python untuk pengujian tanpa jaringan.

    Frame yang dikirim diteruskan ke antrean penerima (peer) sehingga alur
    async ``send_frame``/``recv_frame`` dapat diuji deterministik. Buat
    pasangan dua arah dengan ``LoopbackTransport.pair()``.
    """

    def __init__(self, name: str = "loopback", echo: bool = False) -> None:
        """Buat transport loopback.

        Args:
            name: label transport (untuk log/debug).
            echo: bila True, frame yang dikirim juga kembali ke antrean
                sendiri (mensimulasikan echo akustik untuk uji AEC).
        """
        self.name = name
        self.echo = echo
        self.peer: Optional["LoopbackTransport"] = None
        self.inbox: "asyncio.Queue[AudioFrame]" = asyncio.Queue()
        self.sent = 0
        self.received = 0

    @classmethod
    def pair(cls) -> Tuple["LoopbackTransport", "LoopbackTransport"]:
        """Buat pasangan loopback dua arah (A.send -> B.recv, B.send -> A.recv).

        Returns:
            Tuple dua transport yang saling terhubung.
        """
        a, b = cls("A"), cls("B")
        a.peer, b.peer = b, a
        return a, b

    async def open(self) -> None:
        """Tidak ada koneksi nyata; idempoten."""

    async def close(self) -> None:
        """Kosongkan antrean masuk (simulasi pemutusan)."""
        while not self.inbox.empty():
            self.inbox.get_nowait()

    async def send_frame(self, frame: AudioFrame) -> None:
        """Teruskan frame ke inbox peer (atau diri bila echo)."""
        target = self if self.echo else (self.peer or self)
        await target.inbox.put(frame)
        self.sent += 1

    async def recv_frame(self) -> AudioFrame:
        """Ambil frame berikutnya dari inbox (blokir async)."""
        frame = await self.inbox.get()
        self.received += 1
        return frame


class FrameChunker:
    """Pemotong aliran PCM menjadi frame berdurasi tetap (default 20 ms).

    20 ms pada 16 kHz mono 16-bit = 320 sampel = 640 bytes, ukuran frame
    standar pipeline VAD/WebRTC.
    """

    def __init__(self, sample_rate: int = 16000, channels: int = 1,
                 sample_width: int = 2, frame_ms: float = 20.0) -> None:
        """Konfigurasi pemotongan frame.

        Args:
            sample_rate: laju sampel Hz.
            channels: jumlah channel.
            sample_width: lebar sampel byte.
            frame_ms: durasi per frame ms (default 20).
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.sample_width = sample_width
        self.frame_ms = frame_ms

    @property
    def frame_bytes(self) -> int:
        """Ukuran satu frame dalam bytes."""
        samples = int(self.sample_rate * self.frame_ms / 1000.0)
        return samples * self.channels * self.sample_width

    def chunk(self, pcm: bytes, ts_start: float = 0.0) -> List[AudioFrame]:
        """Potong PCM menjadi list frame berdurasi ``frame_ms``.

        Args:
            pcm: bytes PCM lengkap.
            ts_start: stempel waktu detik untuk frame pertama.

        Returns:
            List ``AudioFrame``; potongan terakhir boleh lebih pendek.
        """
        size = self.frame_bytes
        frames: List[AudioFrame] = []
        step_s = self.frame_ms / 1000.0
        for i in range(0, len(pcm), size):
            frames.append(AudioFrame(
                pcm[i:i + size], sample_rate=self.sample_rate, channels=self.channels,
                sample_width=self.sample_width))
        for j, frame in enumerate(frames):  # stempel waktu linear per frame
            frame.ts = ts_start + j * step_s
        return frames

    def reassemble(self, frames: List[AudioFrame]) -> bytes:
        """Gabungkan kembali list frame menjadi satu bytes PCM."""
        return b"".join(frame.pcm for frame in frames)

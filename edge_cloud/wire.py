"""
Rencana Upgrade — Aspek 20 (Edge-Cloud Hybrid Optimization, Hardware
Acceleration & Self-Hosting), Teknik 20.13: Network Compression & Binary Serialization.

Kodek biner ringkas 'Swire' (pure Python):
- Enkode/dekode varint (LEB128) dan struktur tag-length-value bertipe:
  none / bool / int (zigzag) / float (double) / str / bytes / list / dict.
- Roundtrip penuh untuk struktur bersarang; framing zlib (magic 'SWR1').
- Benchmark ukuran vs json (dan msgpack opsional lazy).
Murni Python; tanpa jaringan.
"""
from __future__ import annotations

import json
import struct
import time
import zlib
from typing import Any, Dict, List, Tuple

__all__ = ["encode", "decode", "frame", "unframe", "benchmark", "SMOKE"]

# tag tipe
T_NONE, T_BOOL, T_INT, T_FLOAT = 0x00, 0x01, 0x02, 0x03
T_STR, T_BYTES, T_LIST, T_DICT = 0x04, 0x05, 0x06, 0x07
MAGIC = b"SWR1"


def varint_encode(n: int) -> bytes:
    """Varint LEB128 tanpa tanda (little-endian base-128)."""
    if n < 0:
        raise ValueError("varint butuh bilangan non-negatif")
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def varint_decode(data: bytes, offset: int) -> Tuple[int, int]:
    """Dekode varint -> (nilai, offset_akhir)."""
    hasil, geser = 0, 0
    while True:
        if offset >= len(data):
            raise ValueError("varint terpotong")
        b = data[offset]
        offset += 1
        hasil |= (b & 0x7F) << geser
        if not b & 0x80:
            return hasil, offset
        geser += 7
        if geser > 63:
            raise ValueError("varint terlalu panjang")


def zigzag_encode(n: int) -> int:
    """Int -> varint-friendly: 0,1,-1,2,-2 -> 0,2,1,4,3."""
    return (n << 1) if n >= 0 else (-n << 1) - 1


def zigzag_decode(v: int) -> int:
    return (v >> 1) if v % 2 == 0 else -((v + 1) >> 1)


def encode(nilai: Any) -> bytes:
    """Serialisasi nilai Python -> bytes Swire (TLV rekursif)."""
    if nilai is None:
        return bytes([T_NONE])
    if isinstance(nilai, bool):
        return bytes([T_BOOL, 1 if nilai else 0])
    if isinstance(nilai, int):
        return bytes([T_INT]) + varint_encode(zigzag_encode(nilai))
    if isinstance(nilai, float):
        return bytes([T_FLOAT]) + struct.pack(">d", nilai)
    if isinstance(nilai, str):
        raw = nilai.encode("utf-8")
        return bytes([T_STR]) + varint_encode(len(raw)) + raw
    if isinstance(nilai, (bytes, bytearray)):
        raw = bytes(nilai)
        return bytes([T_BYTES]) + varint_encode(len(raw)) + raw
    if isinstance(nilai, (list, tuple)):
        badan = varint_encode(len(nilai))
        for item in nilai:
            badan += encode(item)
        return bytes([T_LIST]) + badan
    if isinstance(nilai, dict):
        badan = varint_encode(len(nilai))
        for kunci, v in nilai.items():
            kraw = str(kunci).encode("utf-8")
            badan += varint_encode(len(kraw)) + kraw + encode(v)
        return bytes([T_DICT]) + badan
    raise TypeError(f"tipe tidak didukung Swire: {type(nilai).__name__}")


def decode(data: bytes, offset: int = 0) -> Tuple[Any, int]:
    """Dekode bytes Swire -> (nilai, offset_akhir)."""
    if offset >= len(data):
        raise ValueError("data terpotong")
    tag = data[offset]
    offset += 1
    if tag == T_NONE:
        return None, offset
    if tag == T_BOOL:
        return bool(data[offset]), offset + 1
    if tag == T_INT:
        v, offset = varint_decode(data, offset)
        return zigzag_decode(v), offset
    if tag == T_FLOAT:
        return struct.unpack(">d", data[offset:offset + 8])[0], offset + 8
    if tag == T_STR:
        n, offset = varint_decode(data, offset)
        return data[offset:offset + n].decode("utf-8"), offset + n
    if tag == T_BYTES:
        n, offset = varint_decode(data, offset)
        return bytes(data[offset:offset + n]), offset + n
    if tag == T_LIST:
        n, offset = varint_decode(data, offset)
        keluar: List[Any] = []
        for _ in range(n):
            nilai, offset = decode(data, offset)
            keluar.append(nilai)
        return keluar, offset
    if tag == T_DICT:
        n, offset = varint_decode(data, offset)
        keluar_d: Dict[str, Any] = {}
        for _ in range(n):
            klen, offset = varint_decode(data, offset)
            kunci = data[offset:offset + klen].decode("utf-8")
            offset += klen
            nilai, offset = decode(data, offset)
            keluar_d[kunci] = nilai
        return keluar_d, offset
    raise ValueError(f"tag tidak dikenal: {tag:#x}")


def frame(nilai: Any) -> bytes:
    """Bingkai SWR1: magic + varint panjang + payload zlib(termampat)."""
    payload = encode(nilai)
    padat = zlib.compress(payload, level=6)
    return MAGIC + varint_encode(len(padat)) + padat


def unframe(bingkai: bytes) -> Any:
    """Urai bingkai SWR1 -> nilai asli."""
    if not bingkai.startswith(MAGIC):
        raise ValueError("magic SWR1 tidak cocok")
    n, offset = varint_decode(bingkai, len(MAGIC))
    padat = bingkai[offset:offset + n]
    nilai, _ = decode(zlib.decompress(padat))
    return nilai


def benchmark(payload: Any, putaran: int = 50) -> Dict[str, Any]:
    """Bandingkan ukuran & kecepatan Swire vs json (msgpack bila ada)."""
    swire = encode(payload)
    bingkai = frame(payload)
    js = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    t0 = time.perf_counter()
    for _ in range(putaran):
        decode(encode(payload))
    t_sw = (time.perf_counter() - t0) / putaran * 1000
    t0 = time.perf_counter()
    for _ in range(putaran):
        json.loads(js.decode("utf-8"))
    t_js = (time.perf_counter() - t0) / putaran * 1000
    hasil: Dict[str, Any] = {
        "swire_bytes": len(swire), "swire_framed_bytes": len(bingkai),
        "json_bytes": len(js),
        "rasio_vs_json": round(len(swire) / max(1, len(js)), 3),
        "swire_ms": round(t_sw, 3), "json_ms": round(t_js, 3),
    }
    try:  # msgpack opsional (lazy)
        import msgpack  # type: ignore
        mp = msgpack.packb(payload, use_bin_type=True)
        hasil["msgpack_bytes"] = len(mp)
        assert msgpack.unpackb(mp, raw=False) == payload
    except ImportError:
        hasil["msgpack_bytes"] = None  # opsional, absen tak masalah
    return hasil


# ---------------------------------------------------------------------------
# SMOKE — roundtrip murni + benchmark
# ---------------------------------------------------------------------------

def _t_varint() -> str:
    for n in (0, 1, 127, 128, 300, 2 ** 20, 2 ** 40 - 1):
        enc = varint_encode(n)
        dec, ofs = varint_decode(enc, 0)
        assert dec == n and ofs == len(enc), (n, dec)
    assert len(varint_encode(0)) == 1
    assert len(varint_encode(127)) == 1
    assert len(varint_encode(128)) == 2
    assert zigzag_decode(zigzag_encode(-12345)) == -12345
    for v in (5, -3, 2 ** 40, -(2 ** 40)):
        assert zigzag_decode(zigzag_encode(v)) == v
    return "varint 0..2^40 roundtrip; zigzag int negatif aman"


def _t_roundtrip() -> str:
    kasus: List[Any] = [
        None, True, False, 0, -1, 42, -(2 ** 33), 3.14159, -0.001,
        "", "halo dunia", "émoji 🚀 json", b"\x00\x01\xff", bytes(0),
        [], [1, "dua", None, [3.5, b"empat"]], {},
        {"nama": "kilo", "n": -7, "lst": [1, [2, [3]]], "kosong": None},
        {"bersarang": {"dalam": {"sangat": [True, False]}}},
    ]
    for k in kasus:
        hasil, ofs = decode(encode(k), 0)
        assert hasil == k, (k, hasil)
        assert ofs == len(encode(k)), "offset harus habis tepat"
    # tipe asli terjaga: bytes tetap bytes, float tetap float
    assert isinstance(decode(encode(b"xy"))[0], bytes)
    assert isinstance(decode(encode(1.5))[0], float)
    # tipe tak didukung ditolak keras
    try:
        encode(object())
        raise AssertionError("tipe asing seharusnya ditolak")
    except TypeError:
        pass
    # data rusak terdeteksi
    try:
        decode(b"\xff\x00")
        raise AssertionError("tag asing seharusnya ditolak")
    except ValueError:
        pass
    return f"{len(kasus)} kasus roundtrip, bytes/float utuh, rusak terdeteksi"


def _t_framing() -> str:
    payload = {"pesan": "komputasi tepi" * 200, "angka": list(range(100))}
    bingkai = frame(payload)
    assert bingkai.startswith(MAGIC)
    assert unframe(bingkai) == payload
    # bingkai zlib umumnya lebih kecil untuk data berulang
    assert len(bingkai) < len(encode(payload)) * 0.6, (
        len(bingkai), len(encode(payload)))
    try:
        unframe(b"BUKAN" + bingkai[4:])
        raise AssertionError("magic salah seharusnya ditolak")
    except ValueError:
        pass
    return (f"framing zlib: {len(encode(payload))} -> {len(bingkai)} byte "
            f"({100 - len(bingkai) * 100 // len(encode(payload))}% hemat)")


def _t_benchmark() -> str:
    payload = {
        "sesi": [{"id": i, "teks": "payload uji kompresi jaringan",
                  "skor": i * 0.5, "aktif": i % 2 == 0} for i in range(50)]
    }
    b = benchmark(payload)
    assert b["swire_bytes"] > 0 and b["json_bytes"] > 0
    assert b["rasio_vs_json"] < 1.05, f"Swire harusnya <= json: {b}"
    assert b["swire_ms"] >= 0 and b["json_ms"] >= 0
    # struktur bersarang besar tetap lebih ramping dari json
    assert b["swire_bytes"] < b["json_bytes"], b
    return (f"swire={b['swire_bytes']}B vs json={b['json_bytes']}B "
            f"(rasio {b['rasio_vs_json']}); msgpack="
            f"{b['msgpack_bytes'] if b['msgpack_bytes'] is not None else 'absen'}")


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (murni)."""
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama: str, fn) -> None:
        try:
            hasil.append((nama, True, fn()))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("varint", _t_varint)
    _cek("roundtrip", _t_roundtrip)
    _cek("framing", _t_framing)
    _cek("benchmark", _t_benchmark)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")

"""
Rencana Upgrade — Aspek 20 (Edge-Cloud Hybrid Optimization, Hardware
Acceleration & Self-Hosting), Teknik 20.9: Zero-Copy Shared Memory IPC.

Segmen ring memori-bersama (multiprocessing.shared_memory) untuk payload bytes:
- Layout: header (write_seq, read_seq) + slot-sen tetap berisi [seq][len][data].
- Penulis/ pembaca zero-copy dengan nomor urut; deteksi slot terlewati
  (drop) saat pembaca tertinggal.
- Kebijakan backpressure: DROP_OLDEST (timpa slot tertua) atau DROP_NEWEST
  (tolak tulis baru); pembaca skip slot yang terlewat otomatis.
- Dapat dipasang (attach) lewat nama segmen yang sama lintas proses;
  diuji in-process dengan dua objek atas nama segmen sama.
Catatan: desain satu-penulis-satu-pembaca; sinkronisasi antar-proses memakai
urutan slot (seq) yang ditulis atomik via struct.
"""
from __future__ import annotations

import struct
import time
from multiprocessing import shared_memory
from typing import List, Optional, Tuple

__all__ = ["RingWriter", "RingReader", "DROP_OLDEST", "DROP_NEWEST", "SMOKE"]

DROP_OLDEST = "drop_oldest"
DROP_NEWEST = "drop_newest"

_HDR = struct.Struct("<QQ")          # write_seq, read_seq
_SLOT = struct.Struct("<QI")         # seq+1 (0 = slot kosong), len


def _hitung_kapasitas(ukuran_total: int, slot_size: int) -> int:
    """Jumlah slot yang muat setelah header."""
    if slot_size <= _SLOT.size:
        raise ValueError("slot_size harus > ukuran header slot")
    return max(1, (ukuran_total - _HDR.size) // slot_size)


class RingWriter:
    """Penulis ring shm: menulis record bytes ke slot berurutan."""

    def __init__(self, nama: str, ukuran_total: int = 64 * 1024,
                 slot_size: int = 1024, kebijakan: str = DROP_OLDEST,
                 buat: bool = True) -> None:
        self.nama = nama
        self.slot_size = slot_size
        self.kebijakan = kebijakan
        self.kapasitas = _hitung_kapasitas(ukuran_total, slot_size)
        self.dibuat = buat
        if buat:
            # pastikan segmen lama dengan nama sama dibersihkan dulu
            try:
                lama = shared_memory.SharedMemory(name=nama)
                lama.close()
                lama.unlink()
            except (FileNotFoundError, OSError):
                pass
            self.shm = shared_memory.SharedMemory(
                name=nama, create=True, size=ukuran_total)
            _HDR.pack_into(self.shm.buf, 0, 0, 0)  # reset header
        else:
            self.shm = shared_memory.SharedMemory(name=nama)
        # baca write_seq yang tersimpan agar attach lanjut tak menimpa
        self._seq = _HDR.unpack_from(self.shm.buf, 0)[0]

    def _offset(self, slot_idx: int) -> int:
        return _HDR.size + slot_idx * self.slot_size

    def tulis(self, data: bytes) -> bool:
        """Tulis record; False bila ditolak (DROP_NEWEST saat ring penuh)."""
        if len(data) > self.slot_size - _SLOT.size:
            raise ValueError(
                f"payload {len(data)} > kapasitas slot {self.slot_size - _SLOT.size}")
        slot_idx = self._seq % self.kapasitas
        ofs = self._offset(slot_idx)
        tersimpan = _SLOT.unpack_from(self.shm.buf, ofs)[0]
        # slot masih berisi record yang belum dibaca pembaca?
        # (seq disimpan +1; record satu putaran penuh lalu = tertua yang belum dibaca)
        tertinggal = tersimpan != 0 and (tersimpan - 1) >= self._seq - self.kapasitas
        if tertinggal and self.kebijakan == DROP_NEWEST:
            return False  # pembaca tertinggal: tolak record baru
        # DROP_OLDEST: timpa; pembaca akan mendeteksi lompatan seq
        _SLOT.pack_into(self.shm.buf, ofs, self._seq + 1, len(data))
        self.shm.buf[ofs + _SLOT.size:ofs + _SLOT.size + len(data)] = data
        self._seq += 1
        _HDR.pack_into(self.shm.buf, 0, self._seq,
                       _HDR.unpack_from(self.shm.buf, 0)[1])
        return True

    def tertulis(self) -> int:
        """Jumlah record tertulis sejak awal (write_seq)."""
        return self._seq

    def close(self) -> None:
        self.shm.close()

    def unlink(self) -> None:
        """Lepaskan segmen dari OS (dipanggil pemilik terakhir)."""
        self.shm.close()
        try:
            self.shm.unlink()
        except (FileNotFoundError, OSError):
            pass


class RingReader:
    """Pembaca ring shm: baca record berurutan, skip slot yang terlewat."""

    def __init__(self, nama: str, ukuran_total: int = 64 * 1024,
                 slot_size: int = 1024) -> None:
        self.nama = nama
        self.slot_size = slot_size
        self.kapasitas = _hitung_kapasitas(ukuran_total, slot_size)
        self.shm = shared_memory.SharedMemory(name=nama)  # attach by name
        self._seq = _HDR.unpack_from(self.shm.buf, 0)[1]  # mulai dari read_seq

    def _offset(self, slot_idx: int) -> int:
        return _HDR.size + slot_idx * self.slot_size

    def baca(self) -> Optional[Tuple[int, bytes]]:
        """Baca record berikutnya -> (seq, payload); None bila kosong.

        Slot yang tertimpa (penulis drop-oldest) dilewati otomatis dengan
        mendeteksi ketidakcocokan seq lalu maju.
        """
        write_seq = _HDR.unpack_from(self.shm.buf, 0)[0]
        for _ in range(self.kapasitas + 1):  # batas pencegahan putar penuh
            if self._seq >= write_seq:
                return None  # tidak ada record baru
            slot_idx = self._seq % self.kapasitas
            ofs = self._offset(slot_idx)
            tersimpan, panjang = _SLOT.unpack_from(self.shm.buf, ofs)
            if tersimpan != self._seq + 1:
                # slot kosong / tertimpa record lebih baru: lewati
                self._seq += 1
                continue
            data = bytes(self.shm.buf[ofs + _SLOT.size:
                                      ofs + _SLOT.size + panjang])
            self._seq += 1
            _HDR.pack_into(self.shm.buf, 0,
                           _HDR.unpack_from(self.shm.buf, 0)[0], self._seq)
            return tersimpan - 1, data
        return None

    def baca_semua(self) -> List[Tuple[int, bytes]]:
        """Kuras semua record yang tersedia."""
        keluar: List[Tuple[int, bytes]] = []
        while True:
            r = self.baca()
            if r is None:
                return keluar
            keluar.append(r)

    def close(self) -> None:
        self.shm.close()


# ---------------------------------------------------------------------------
# SMOKE — in-process: dua objek atas nama segmen shm yang sama
# ---------------------------------------------------------------------------

def _t_dasar() -> str:
    w = RingWriter("kilo-smoke-ring", ukuran_total=8192, slot_size=256)
    try:
        r = RingReader("kilo-smoke-ring", ukuran_total=8192, slot_size=256)
        try:
            assert w.tulis(b"halo") and w.tulis(b"dunia") and w.tulis(b"shm")
            assert w.tertulis() == 3
            s1, d1 = r.baca()
            s2, d2 = r.baca()
            s3, d3 = r.baca()
            assert (d1, d2, d3) == (b"halo", b"dunia", b"shm")
            assert (s1, s2, s3) == (0, 1, 2), "seq monoton"
            assert r.baca() is None, "kosong setelah terkuras"
        finally:
            r.close()
    finally:
        w.unlink()
    return "3 record terbaca berurutan (seq 0,1,2), lalu kosong"


def _t_payload_nol_dan_besar() -> str:
    w = RingWriter("kilo-smoke-ring2", ukuran_total=4096, slot_size=128)
    try:
        r = RingReader("kilo-smoke-ring2", ukuran_total=4096, slot_size=128)
        try:
            assert w.tulis(b"")  # payload kosong valid
            assert w.tulis(b"\x00" * 100)
            rec = r.baca_semua()
            assert rec[0][1] == b"" and rec[1][1] == b"\x00" * 100, rec
            try:
                w.tulis(b"x" * 1000)  # melebihi kapasitas slot
                raise AssertionError("payload besar seharusnya ditolak")
            except ValueError:
                pass
        finally:
            r.close()
    finally:
        w.unlink()
    return "payload kosong & biner 0x00 ok; payload >slot ditolak keras"


def _t_backpressure() -> str:
    # ring kecil: 4 slot; DROP_OLDEST menimpa, DROP_NEWEST menolak
    ukuran = _HDR.size + 4 * 64
    w = RingWriter("kilo-smoke-ring3", ukuran_total=ukuran, slot_size=64,
                   kebijakan=DROP_OLDEST)
    try:
        r = RingReader("kilo-smoke-ring3", ukuran_total=ukuran, slot_size=64)
        try:
            for i in range(6):  # tulis 6 ke 4 slot -> 2 tertua tertimpa
                assert w.tulis(f"rec-{i}".encode())
            rec = r.baca_semua()
            isi = [d.decode() for _, d in rec]
            assert isi == ["rec-2", "rec-3", "rec-4", "rec-5"], isi
            assert [s for s, _ in rec] == [2, 3, 4, 5], "seq menandai yang hilang"
        finally:
            r.close()
        # DROP_NEWEST: tulis penuh -> tolak tanpa merusak data lama
        w2 = RingWriter("kilo-smoke-ring4", ukuran_total=ukuran, slot_size=64,
                        kebijakan=DROP_NEWEST)
        try:
            r2 = RingReader("kilo-smoke-ring4", ukuran_total=ukuran, slot_size=64)
            try:
                for i in range(4):
                    assert w2.tulis(f"n-{i}".encode())
                assert not w2.tulis(b"ke-lima"), "DROP_NEWEST harus menolak"
                assert r2.baca_semua() == [(0, b"n-0"), (1, b"n-1"),
                                           (2, b"n-2"), (3, b"n-3")]
            finally:
                r2.close()
        finally:
            w2.unlink()
    finally:
        w.unlink()
    return "DROP_OLDEST menimpa 2 tertua (seq lompat); DROP_NEWEST menolak"


def _t_attach_lanjut() -> str:
    """Penulis kedua attach by-name dan melanjutkan urutan."""
    w = RingWriter("kilo-smoke-ring5", ukuran_total=4096, slot_size=128)
    try:
        w.tulis(b"satu")
        w.close()  # penulis awal menutup attach (segmen tetap hidup)
        w2 = RingWriter("kilo-smoke-ring5", ukuran_total=4096, slot_size=128,
                        buat=False)
        try:
            w2.tulis(b"dua")  # lanjut dari seq 1, bukan menimpa slot 0
            r = RingReader("kilo-smoke-ring5", ukuran_total=4096, slot_size=128)
            try:
                isi = r.baca_semua()
                assert isi == [(0, b"satu"), (1, b"dua")], isi
            finally:
                r.close()
        finally:
            w2.unlink()
    except Exception:
        try:  # bersihkan bila gagal di tengah
            shared_memory.SharedMemory(name="kilo-smoke-ring5").unlink()
        except Exception:
            pass
        raise
    return "attach by-name lanjut seq tanpa menimpa record lama"


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji mandiri modul (shm in-process)."""
    hasil: List[Tuple[str, bool, str]] = []

    def _cek(nama: str, fn) -> None:
        try:
            hasil.append((nama, True, fn()))
        except Exception as exc:
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    _cek("dasar", _t_dasar)
    _cek("payload", _t_payload_nol_dan_besar)
    _cek("backpressure", _t_backpressure)
    _cek("attach_lanjut", _t_attach_lanjut)
    return hasil


if __name__ == "__main__":
    for nama, ok, detail in SMOKE():
        print(("PASS" if ok else "FAIL") + f" {nama} {detail}")

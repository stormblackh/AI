"""
Rencana Upgrade — Aspek 7 (Audio & Video Multimodal Intelligence), Teknik 7.3: Scene-Change Keyframe Extraction

Teknik yang diimplementasikan:
- Teknik 7.3 : Scene-Change Keyframe Extraction — pembungkus filter scene FFmpeg
  (subprocess, graceful) + detektor perubahan adegan murni Python (jarak
  histogram keabuan).
- Teknik 7.4 : Temporal Video Grid Stitching — kolase N frame jadi contact
  sheet berstempel waktu; penulis PNG minimalis murni stdlib (zlib+struct),
  jalur PIL opsional (lazy).
- Teknik 7.5 : Adaptive Frame-Rate Sampling — pengendali interval sampling
  (rapat saat gerak cepat, jarang saat statis) dengan EMA + histeresis.
- Teknik 7.12: Video-OCR & Slide-Deck Change Extractor — dedup frame (hash
  grid 8x8) + pembungkus tesseract (lazy) + detektor perubahan slide (Jaccard).

Frame = matriks keabuan List[List[int]] (0..255). Algoritma inti murni
Python; ffmpeg/tesseract/PIL hanya opsional (lazy, degradasi anggun).
"""

from __future__ import annotations

import math
import re
import shutil
import struct
import subprocess
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = ["solid_frame", "checker_frame", "moving_square_frame", "write_png",
           "SceneChangeDetector", "GridStitcher", "AdaptiveSampler", "OcrEngine",
           "SlideChangeExtractor"]

# ==================== frame sintetis (untuk uji/demo) ====================

def solid_frame(w: int, h: int, val: int) -> List[List[int]]:
    """Frame keabuan seragam (util uji)."""
    return [[val & 255] * w for _ in range(h)]


def checker_frame(w: int, h: int, a: int, b: int, cell: int = 4) -> List[List[int]]:
    """Frame pola papan catur (util uji deteksi adegan)."""
    return [[a if ((x // cell + y // cell) % 2 == 0) else b for x in range(w)]
            for y in range(h)]


def moving_square_frame(w: int, h: int, x: int, y: int, size: int = 10,
                        val: int = 220, bg: int = 10) -> List[List[int]]:
    """Frame latar gelap dengan kotak terang di (x, y) (util uji optical flow)."""
    return [[val if (x <= cx < x + size and y <= cy < y + size) else bg
             for cx in range(w)] for cy in range(h)]


# ==================== Teknik 7.4: penulis PNG stdlib ====================

def _png_chunk(tag: bytes, data: bytes) -> bytes:
    """Buat satu chunk PNG: panjang + tag + data + CRC32."""
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def write_png(path, width: int, height: int,
              rgb_rows: Sequence[Sequence[Tuple[int, int, int]]]) -> str:
    """Tulis PNG RGB 8-bit tanpa dependensi (zlib + struct saja)."""
    raw = bytearray()
    for row in rgb_rows:
        raw.append(0)  # byte filter tipe 0 (None) per baris scanline
        for (r, g, b) in row:
            raw.extend((r & 255, g & 255, b & 255))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    blob = (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
            + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
            + _png_chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(blob)
    return str(path)


# font bitmap 3x5 untuk stempel waktu (digit, ':', '.', '-', spasi)
_FONT3X5 = {
    "0": "111 101 101 101 111", "1": "010 110 010 010 111",
    "2": "111 001 111 100 111", "3": "111 001 111 001 111",
    "4": "101 101 111 001 001", "5": "111 100 111 001 111",
    "6": "111 100 111 101 111", "7": "111 001 001 010 010",
    "8": "111 101 111 101 111", "9": "111 101 111 001 111",
    ":": "000 010 000 010 000", ".": "000 000 000 000 010",
    "-": "000 000 111 000 000", " ": "000 000 000 000 000",
}


def draw_text(canvas: List[List[Tuple[int, int, int]]], x0: int, y0: int,
              text: str, scale: int = 1,
              color: Tuple[int, int, int] = (255, 255, 0)) -> None:
    """Gambar teks (font bitmap 3x5) ke kanvas RGB — untuk stempel waktu."""
    cx = x0
    for ch in text:
        for gy, line in enumerate(_FONT3X5.get(ch, _FONT3X5[" "]).split()):
            for gx, px in enumerate(line):
                if px == "1":
                    for sy in range(scale):
                        for sx in range(scale):
                            yy, xx = y0 + gy * scale + sy, cx + gx * scale + sx
                            if 0 <= yy < len(canvas) and 0 <= xx < len(canvas[0]):
                                canvas[yy][xx] = color
        cx += 4 * scale


# ============== Teknik 7.3: deteksi perubahan adegan ==============

class SceneChangeDetector:
    """Deteksi perubahan adegan: histogram murni Python + pembungkus FFmpeg (Teknik 7.3)."""

    def __init__(self, threshold: float = 0.35, bins: int = 16):
        self.threshold = threshold
        self.bins = bins

    def histogram(self, frame: Sequence[Sequence[int]]) -> List[float]:
        """Histogram keabuan ternormalisasi (jumlah semua bin = 1)."""
        h = [0] * self.bins
        for row in frame:
            for v in row:
                h[min(self.bins - 1, (v & 255) * self.bins // 256)] += 1
        total = sum(h) or 1
        return [x / total for x in h]

    @staticmethod
    def hist_distance(h1: Sequence[float], h2: Sequence[float]) -> float:
        """Jarak total-variasi dua histogram (0 identik, 1 beda total)."""
        return 0.5 * sum(abs(a - b) for a, b in zip(h1, h2))

    def detect(self, frames: Sequence[Sequence[Sequence[int]]]) -> List[int]:
        """Indeks keyframe: frame pertama + frame yang jarak histogramnya dari
        keyframe terakhir melewati ambang."""
        if not frames:
            return []
        keys, last = [0], self.histogram(frames[0])
        for i in range(1, len(frames)):
            h = self.histogram(frames[i])
            if self.hist_distance(h, last) > self.threshold:
                keys.append(i)
                last = h
        return keys

    @staticmethod
    def build_ffmpeg_command(input_path, output_pattern: str = "key_%04d.png",
                             threshold: float = 0.35) -> List[str]:
        """Susun perintah ffmpeg ekstraksi keyframe berbasis filter scene."""
        return ["ffmpeg", "-hide_banner", "-nostdin", "-i", str(input_path),
                "-vf", f"select='gt(scene,{threshold})',showinfo",
                "-vsync", "vfr", str(output_pattern)]

    def extract(self, input_path=None, frames=None,
                output_pattern: str = "key_%04d.png") -> Dict[str, Any]:
        """Ekstraksi keyframe: coba ffmpeg bila ada; jika tidak, fallback
        deteksi histogram murni pada daftar frame (degradasi anggun)."""
        exe = shutil.which("ffmpeg")
        if exe and input_path:
            cmd = [exe] + self.build_ffmpeg_command(input_path, output_pattern)[1:]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                times = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", proc.stderr)]
                if proc.returncode == 0 or times:
                    return {"source": "ffmpeg", "keyframe_times": times, "command": cmd}
            except (OSError, subprocess.SubprocessError):
                pass  # jatuh ke jalur murni Python
        if frames is None:
            return {"source": "simulation", "keyframes": [], "keyframe_times": [],
                    "hint": "ffmpeg tidak ditemukan & frames kosong — jalur simulasi"}
        return {"source": "fallback-histogram", "keyframes": self.detect(frames),
                "hint": "ffmpeg absen → deteksi histogram murni Python"}


# ==================== Teknik 7.4: grid stitching ====================

class GridStitcher:
    """Kolase N frame menjadi grid contact sheet berstempel waktu (Teknik 7.4)."""

    def __init__(self, cols: int = 3, cell_w: int = 64, cell_h: int = 48,
                 pad: int = 2, label: bool = True, bg: Tuple[int, int, int] = (16, 16, 16)):
        self.cols, self.cell_w, self.cell_h = max(1, cols), cell_w, cell_h
        self.pad, self.label, self.bg = pad, label, bg

    def _scale(self, frame: Sequence[Sequence[int]]) -> List[List[Tuple[int, int, int]]]:
        """Skala frame keabuan ke ukuran sel (nearest neighbor) sebagai RGB."""
        fh, fw = len(frame), len(frame[0])
        out = []
        for y in range(self.cell_h):
            sy = min(fh - 1, y * fh // self.cell_h)
            out.append([(frame[sy][min(fw - 1, x * fw // self.cell_w)] & 255,) * 3
                        for x in range(self.cell_w)])
        return out

    def _ukuran(self, n: int) -> Tuple[int, int]:
        """Hitung (lebar, tinggi) sheet untuk n frame."""
        rows = max(1, math.ceil(n / self.cols)) if n else 1
        return (self.cols * self.cell_w + (self.cols + 1) * self.pad,
                rows * self.cell_h + (rows + 1) * self.pad)

    def _label(self, i: int, timestamps) -> str:
        """Teks stempel waktu untuk sel ke-i (digit, '.', '-')."""
        ts = timestamps[i] if timestamps and i < len(timestamps) else float(i)
        return f"{ts:.1f}"[:6]

    def stitch(self, frames, timestamps=None, out_path: str = "grid.png") -> Dict[str, Any]:
        """Susun grid PNG murni stdlib; return info sheet (path, lebar, tinggi)."""
        W, H = self._ukuran(len(frames))
        canvas: List[List[Tuple[int, int, int]]] = [[self.bg] * W for _ in range(H)]
        for i, fr in enumerate(frames):
            r, c = divmod(i, self.cols)
            ox = self.pad + c * (self.cell_w + self.pad)
            oy = self.pad + r * (self.cell_h + self.pad)
            cell = self._scale(fr)
            for y in range(self.cell_h):
                canvas[oy + y][ox:ox + self.cell_w] = cell[y]
            if self.label:
                draw_text(canvas, ox + 1, oy + 1, self._label(i, timestamps))
        write_png(out_path, W, H, canvas)
        return {"path": out_path, "width": W, "height": H,
                "n_frames": len(frames), "format": "png (stdlib)"}

    def stitch_pil(self, frames, timestamps=None, out_path: str = "grid_pil.png") -> Dict[str, Any]:
        """Jalur PIL opsional (lazy); otomatis fallback ke stitch() bila PIL absen."""
        try:
            from PIL import Image, ImageDraw  # lazy
        except ImportError:
            return self.stitch(frames, timestamps, out_path)
        W, H = self._ukuran(len(frames))
        sheet = Image.new("RGB", (W, H), self.bg)
        d = ImageDraw.Draw(sheet)
        for i, fr in enumerate(frames):
            r, c = divmod(i, self.cols)
            img = Image.new("L", (len(fr[0]), len(fr)))
            img.putdata([v & 255 for row in fr for v in row])
            ox = self.pad + c * (self.cell_w + self.pad)
            oy = self.pad + r * (self.cell_h + self.pad)
            sheet.paste(img.resize((self.cell_w, self.cell_h)), (ox, oy))
            if self.label:
                d.text((ox + 2, oy + 1), self._label(i, timestamps), fill=(255, 255, 0))
        sheet.save(out_path)
        return {"path": out_path, "width": W, "height": H,
                "n_frames": len(frames), "format": "png (PIL)"}


# ==================== Teknik 7.5: sampling adaptif ====================

class AdaptiveSampler:
    """Pengendali interval sampling adaptif (Teknik 7.5).

    Skor gerak dihaluskan EMA; interval = interpolasi linear dari max_interval
    (statis) ke min_interval (gerak penuh); state HIGH/MED/LOW memakai
    histeresis dua ambang + cooldown anti-flapping.
    """

    def __init__(self, min_interval: float = 0.1, max_interval: float = 2.0,
                 high_motion: float = 0.55, low_motion: float = 0.15,
                 alpha: float = 0.35, cooldown: int = 3):
        self.min_interval, self.max_interval = min_interval, max_interval
        self.high_motion, self.low_motion = high_motion, low_motion
        self.alpha, self.cooldown = alpha, cooldown
        self.state, self.interval = "LOW", max_interval
        self._ema, self._since_change = 0.0, cooldown

    def update(self, motion_score: float) -> float:
        """Umpan skor gerak [0..1]; return interval sampling berikutnya (detik)."""
        self._ema = (self.alpha * max(0.0, min(1.0, motion_score))
                     + (1.0 - self.alpha) * self._ema)
        self._since_change += 1
        target = ("HIGH" if self._ema > self.high_motion
                  else "LOW" if self._ema < self.low_motion else "MED")
        if target != self.state and self._since_change >= self.cooldown:
            self.state, self._since_change = target, 0
        self.interval = self.max_interval - (self.max_interval - self.min_interval) * self._ema
        return round(self.interval, 4)


# ============== Teknik 7.12: OCR & perubahan slide ==============

class OcrEngine:
    """Pembungkus binary tesseract (lazy) untuk Video-OCR (Teknik 7.12)."""

    def __init__(self, lang: str = "eng", psm: int = 6, timeout: int = 30):
        self.lang, self.psm, self.timeout = lang, psm, timeout

    def is_available(self) -> bool:
        """True bila binary tesseract ada di PATH."""
        return shutil.which("tesseract") is not None

    def build_command(self, image_path) -> List[str]:
        """Susun perintah tesseract (tidak dieksekusi di sini)."""
        return ["tesseract", str(image_path), "stdout", "-l", self.lang, "--psm", str(self.psm)]

    def read(self, image_path) -> Dict[str, Any]:
        """Baca teks dari gambar; dict error+hint bila binary absen/gagal."""
        if not self.is_available():
            return {"error": "tesseract tidak ditemukan di PATH",
                    "hint": "apt-get install tesseract-ocr", "text": ""}
        try:
            proc = subprocess.run(self.build_command(image_path), capture_output=True,
                                  text=True, timeout=self.timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            return {"error": f"gagal menjalankan tesseract: {exc}", "text": ""}
        if proc.returncode != 0:
            return {"error": f"tesseract exit {proc.returncode}: {proc.stderr.strip()[:200]}",
                    "text": ""}
        return {"text": proc.stdout.strip()}


class SlideChangeExtractor:
    """Deteksi perubahan slide: dedup frame (hash grid) + diff teks OCR (Teknik 7.12)."""

    def __init__(self, sim_threshold: float = 0.65, grid: int = 8):
        self.sim_threshold, self.grid = sim_threshold, grid

    def frame_signature(self, frame: Sequence[Sequence[int]]) -> str:
        """Hash stabil (CRC32) dari grid 8x8 rata-rata keabuan."""
        fh, fw = len(frame), len(frame[0])
        acc = []
        for gy in range(self.grid):
            for gx in range(self.grid):
                y0 = fh * gy // self.grid
                y1 = max(y0 + 1, fh * (gy + 1) // self.grid)
                x0 = fw * gx // self.grid
                x1 = max(x0 + 1, fw * (gx + 1) // self.grid)
                s = c = 0
                for y in range(y0, min(y1, fh)):
                    for x in range(x0, min(x1, fw)):
                        s += frame[y][x]
                        c += 1
                acc.append(s // c if c else 0)
        return f"{zlib.crc32(bytes(acc)):08x}"

    def dedup(self, frames) -> List[int]:
        """Return indeks frame unik (signature pertama kali muncul)."""
        seen: set = set()
        unik = []
        for i, f in enumerate(frames):
            sig = self.frame_signature(f)
            if sig not in seen:
                seen.add(sig)
                unik.append(i)
        return unik

    @staticmethod
    def text_similarity(a: str, b: str) -> float:
        """Kemiripan Jaccard token (murni Python)."""
        ta, tb = set(a.lower().split()), set(b.lower().split())
        uni = ta | tb
        return len(ta & tb) / len(uni) if uni else 1.0

    def detect_changes(self, texts: Sequence[str]) -> Dict[str, Any]:
        """Deteksi indeks perubahan slide dari daftar teks OCR berurutan."""
        changes = [0] if texts else []
        sims: List[float] = []
        for i in range(1, len(texts)):
            sim = self.text_similarity(texts[i - 1], texts[i])
            sims.append(round(sim, 3))
            if sim < self.sim_threshold:
                changes.append(i)
        return {"changes": changes, "similarities": sims, "n_slides": len(changes)}


# ============================ SMOKE ============================

def _smoke() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul ini (murni Python, tanpa dependensi eksternal)."""
    import os
    import tempfile

    hasil: List[Tuple[str, bool, str]] = []

    def catat(nama: str, fn) -> None:
        try:
            ok, detail = fn()
        except Exception as exc:  # pragma: no cover
            ok, detail = False, f"exception: {exc!r}"
        hasil.append((nama, bool(ok), str(detail)))

    def t_scene() -> Tuple[bool, str]:
        # seragam -> seragam-mirip -> seragam-terang -> papan catur
        frames = [solid_frame(24, 18, 20), solid_frame(24, 18, 25),
                  solid_frame(24, 18, 220), checker_frame(24, 18, 10, 200)]
        det = SceneChangeDetector(threshold=0.35)
        keys = det.detect(frames)
        ekstrak = det.extract(None, frames=frames)
        ok = (2 in keys and 3 in keys and 1 not in keys
              and ekstrak["source"] in ("fallback-histogram", "ffmpeg")
              and "showinfo" in " ".join(det.build_ffmpeg_command("uji.mp4")))
        return ok, f"keyframe={keys} sumber={ekstrak['source']}"

    def t_grid() -> Tuple[bool, str]:
        frames = [moving_square_frame(12, 9, 1 + 2 * i, 3) for i in range(4)]
        gs = GridStitcher(cols=2, cell_w=16, cell_h=12)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "grid.png")
            info = gs.stitch(frames, timestamps=[0.0, 0.5, 1.0, 1.5], out_path=p)
            with open(p, "rb") as f:
                blob = f.read()
        W, H = struct.unpack(">II", blob[16:24])
        idx = blob.find(b"IDAT")
        panjang = struct.unpack(">I", blob[idx - 4:idx])[0]
        idat = zlib.decompress(blob[idx + 4: idx + 4 + panjang])
        ok = (blob[:8] == b"\x89PNG\r\n\x1a\n" and (W, H) == (info["width"], info["height"])
              and len(idat) == H * (1 + W * 3))
        return ok, f"PNG {W}x{H} valid, IDAT {len(idat)} byte"

    def t_sampler() -> Tuple[bool, str]:
        hi = AdaptiveSampler(min_interval=0.1, max_interval=2.0)
        lo = AdaptiveSampler(min_interval=0.1, max_interval=2.0)
        for _ in range(10):
            hi_v, lo_v = hi.update(1.0), lo.update(0.0)
        ok = hi_v < 0.5 and lo_v > 1.5 and hi.state == "HIGH" and lo.state == "LOW"
        return ok, f"gerak tinggi → {hi_v}s ({hi.state}), statis → {lo_v}s ({lo.state})"

    def t_slide() -> Tuple[bool, str]:
        a = solid_frame(20, 16, 50)
        b = [row[:] for row in a]
        b[0][0] = b[0][1] = b[1][0] = b[1][1] = 255  # sedikit beda → signature beda
        unik = SlideChangeExtractor().dedup([a, a, b, b, solid_frame(20, 16, 200)])
        teks = ["Slide 1 Arsitektur", "Slide 1 Arsitektur lanjutan",
                "Slide 2 Database Index", "Slide 2 Database Index", "Slide 3 Kesimpulan"]
        det = SlideChangeExtractor().detect_changes(teks)
        return (unik == [0, 2, 4] and det["changes"] == [0, 2, 4]), \
            f"dedup={unik} perubahan_slide={det['changes']}"

    def t_ocr() -> Tuple[bool, str]:
        eng = OcrEngine()
        cmd_ok = eng.build_command("x.png")[:3] == ["tesseract", "x.png", "stdout"]
        if eng.is_available():
            return cmd_ok, "binary tesseract ada — perintah valid, uji baca dilewati"
        r = eng.read("x.png")
        return (cmd_ok and "error" in r and "hint" in r), f"fallback: {r.get('error', '')[:40]}"

    catat("video_frames.SceneChangeDetector", t_scene)
    catat("video_frames.GridStitcher.png", t_grid)
    catat("video_frames.AdaptiveSampler", t_sampler)
    catat("video_frames.SlideChangeExtractor", t_slide)
    catat("video_frames.OcrEngine.fallback", t_ocr)
    return hasil

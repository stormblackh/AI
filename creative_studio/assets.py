"""
Brand Token Enforcement, Versioning Aset & Upscaling AI.

Rencana Upgrade — Aspek 11 (Creative Studio: Image, Video & Audio Synthesis),
Teknik 11.9: Brand & Style-Guide Token Enforcement; Teknik 11.10: Visual
Asset Versioning & Side-by-Side Diff Grid; Teknik 11.11: AI Image Upscaling
& Restoration (Real-ESRGAN + fallback). StyleGuide: validasi palet hex/token
font/aturan do-don't + ``enforce()`` penulis-ulang prompt. AssetVersionStore:
versi aset di disk (v001.. + sidecar meta JSON). ContactSheetBuilder: grid
diff murni-Python (writer BMP/PPM stdlib). RealESRGANUpscaler: CLI Real-ESRGAN
-> ffmpeg lanczos -> nearest-neighbor BMP. IO disk hanya saat metode dipanggil.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "StyleGuide",
    "AssetVersionStore",
    "ContactSheetBuilder",
    "RealESRGANUpscaler",
    "validate_hex",
    "hex_to_rgb",
    "write_bmp",
    "write_ppm",
    "resize_nearest",
]

_HEX_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def validate_hex(value: str) -> bool:
    """Validasi string warna hex (``#RGB`` atau ``#RRGGBB``)."""
    return bool(_HEX_RE.match(value or ""))


def hex_to_rgb(value: str) -> Tuple[int, int, int]:
    """Konversi hex ke tuple RGB 0-255; menerima bentuk 3/6 digit.

    Raises:
        ValueError: bila hex tidak valid.
    """
    if not validate_hex(value):
        raise ValueError(f"Hex tidak valid: {value!r}")
    digits = value[1:]
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return tuple(int(digits[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def write_bmp(path: str, width: int, height: int, rgb: Sequence[int]) -> str:
    """Tulis BMP 24-bit bottom-up dari RGB flat; return path.

    Args: path output; width/height; rgb list R,G,B flat per piksel.
    """
    rowsize = (width * 3 + 3) & ~3
    data_size = rowsize * height
    header = struct.pack("<2sIHHI", b"BM", 54 + data_size, 0, 0, 54)
    dib = struct.pack("<IiiHHIIiiII", 40, width, height, 1, 24, 0, data_size, 2835, 2835, 0, 0)
    rows = bytearray()
    for y in range(height - 1, -1, -1):  # BMP disimpan bottom-up
        row = bytearray()
        for x in range(width):
            i = (y * width + x) * 3
            row += bytes((rgb[i + 2], rgb[i + 1], rgb[i]))  # BGR
        row += b"\x00" * (rowsize - len(row))
        rows += row
    with open(path, "wb") as fh:
        fh.write(header + dib + bytes(rows))
    return path


def write_ppm(path: str, width: int, height: int, rgb: Sequence[int]) -> str:
    """Tulis PPM biner P6 dari piksel RGB flat."""
    with open(path, "wb") as fh:
        fh.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        fh.write(bytes(rgb[:width * height * 3]))
    return path


def resize_nearest(rgb: Sequence[int], width: int, height: int,
                   new_w: int, new_h: int) -> List[int]:
    """Resize nearest-neighbor murni-Python (fallback upscaling).

    Args: rgb flat sumber; width/height sumber; new_w/new_h tujuan.
    Return: list RGB flat hasil resize.
    """
    out: List[int] = [0] * (new_w * new_h * 3)
    for y in range(new_h):
        sy = min(height - 1, y * height // new_h)
        for x in range(new_w):
            sx = min(width - 1, x * width // new_w)
            si, di = (sy * width + sx) * 3, (y * new_w + x) * 3
            out[di], out[di + 1], out[di + 2] = rgb[si], rgb[si + 1], rgb[si + 2]
    return out


@dataclass
class StyleGuide:
    """Panduan gaya merek untuk penegakan token otomatis (Teknik 11.9).

    Attributes:
        name: nama merek/panduan.
        palette: list warna hex valid (3/6 digit).
        fonts: token font ``{"heading": "..", "body": ".."}``.
        rules_do: praktik yang wajib disuntikkan ke prompt.
        rules_dont: praktik terlarang (teks bebas).
        banned_tokens: map token prompt terlarang -> pengganti resmi.
    """
    name: str
    palette: List[str] = field(default_factory=list)
    fonts: Dict[str, str] = field(default_factory=dict)
    rules_do: List[str] = field(default_factory=list)
    rules_dont: List[str] = field(default_factory=list)
    banned_tokens: Dict[str, str] = field(default_factory=dict)

    def validate(self) -> List[str]:
        """Periksa konsistensi panduan; kembalikan list pesan galat (kosong = valid)."""
        errors: List[str] = []
        for color in self.palette:
            if not validate_hex(color):
                errors.append(f"palet hex tidak valid: {color!r}")
        if not self.palette:
            errors.append("palet kosong: minimal satu warna merek")
        if not self.fonts.get("heading") or not self.fonts.get("body"):
            errors.append("token font 'heading' dan 'body' wajib diisi")
        for bad, good in self.banned_tokens.items():
            if bad.lower() == good.lower():
                errors.append(f"token pengganti sama dengan yang dilarang: {bad!r}")
        return errors

    def nearest_palette_color(self, r: int, g: int, b: int) -> str:
        """Cari warna palet terdekat (jarak Euclidean RGB) dari RGB input."""
        if not self.palette:
            raise ValueError("palet kosong; tidak bisa mencari warna terdekat")
        best, best_d = self.palette[0], float("inf")
        for color in self.palette:
            pr, pg, pb = hex_to_rgb(color)
            d = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
            if d < best_d:
                best, best_d = color, d
        return best

    def enforce(self, prompt: str) -> Dict[str, Any]:
        """Tulis-ulang prompt agar patuh panduan mereh (token enforcement).

        Args:
            prompt: prompt visual bebas dari pengguna.

        Returns:
            Dict ``{"prompt", "applied", "violations"}``: prompt hasil
            penulisan-ulang, daftar aturan yang diterapkan, dan daftar token
            terlarang yang ditemukan.
        """
        applied: List[str] = []
        violations: List[str] = []
        text = prompt
        for bad, good in sorted(self.banned_tokens.items(), key=lambda kv: -len(kv[0])):
            pattern = re.compile(re.escape(bad), re.IGNORECASE)
            if pattern.search(text):
                text = pattern.sub(good, text)
                violations.append(bad)
                applied.append(f"ganti '{bad}' -> '{good}'")
        palette_tokens = ", ".join(self.palette)
        text += f", brand palette ({palette_tokens})"
        applied.append(f"suntik palet merek: {palette_tokens}")
        if self.fonts:
            text += f", typography: heading={self.fonts.get('heading')}, body={self.fonts.get('body')}"
            applied.append("suntik token tipografi merek")
        for rule in self.rules_do:
            if rule.lower() not in text.lower():
                text += f", {rule}"
                applied.append(f"suntik aturan do: {rule}")
        return {"prompt": text.strip(), "applied": applied, "violations": violations}


class AssetVersionStore:
    """Penyimpanan versi aset visual di disk dengan sidecar meta (Teknik 11.10).

    Struktur: ``root/<asset_name>/v001.<ext>`` + ``v001.meta.json``.
    """

    def __init__(self, root: str) -> None:
        """Buka (atau siapkan) penyimpanan pada folder root.

        Args:
            root: folder dasar penyimpanan versi.
        """
        self.root = root

    def _asset_dir(self, asset_name: str) -> str:
        """Path folder satu aset (dibuat bila belum ada)."""
        path = os.path.join(self.root, asset_name)
        os.makedirs(path, exist_ok=True)
        return path

    def save_version(self, asset_name: str, src_path: Optional[str] = None,
                     data: Optional[bytes] = None, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Simpan versi baru aset dari file sumber atau bytes.

        Args:
            asset_name: nama aset (jadi subfolder).
            src_path: path file aset sumber (opsional bila ``data`` diberi).
            data: bytes aset (opsional bila ``src_path`` diberi).
            meta: metadata tambahan (prompt, parameter, skor).

        Returns:
            Dict ``{"asset", "version", "path", "meta_path"}``.
        """
        if not src_path and data is None:
            raise ValueError("berikan src_path atau data")
        folder = self._asset_dir(asset_name)
        version = len(self.list_versions(asset_name)) + 1
        ext = os.path.splitext(src_path)[1] if src_path else ".png"
        dest = os.path.join(folder, f"v{version:03d}{ext}")
        if src_path:
            shutil.copyfile(src_path, dest)
        else:
            with open(dest, "wb") as fh:
                fh.write(data or b"")
        meta_path = os.path.join(folder, f"v{version:03d}.meta.json")
        full_meta = {"asset": asset_name, "version": version, **(meta or {})}
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(full_meta, fh, ensure_ascii=False, indent=2)
        return {"asset": asset_name, "version": version, "path": dest, "meta_path": meta_path}

    def list_versions(self, asset_name: str) -> List[Dict[str, Any]]:
        """Daftar versi terurut beserta meta-nya untuk satu aset."""
        folder = os.path.join(self.root, asset_name)
        if not os.path.isdir(folder):
            return []
        out: List[Dict[str, Any]] = []
        for fname in sorted(os.listdir(folder)):
            if fname.endswith(".meta.json"):
                with open(os.path.join(folder, fname), "r", encoding="utf-8") as fh:
                    out.append(json.load(fh))
        return out

    def latest(self, asset_name: str) -> Optional[Dict[str, Any]]:
        """Info versi terbaru (None bila aset belum ada)."""
        versions = self.list_versions(asset_name)
        return versions[-1] if versions else None

    def load_bytes(self, asset_name: str, version: int) -> bytes:
        """Muat bytes satu versi aset.

        Raises:
            FileNotFoundError: bila versi tidak ada.
        """
        folder = os.path.join(self.root, asset_name)
        for fname in os.listdir(folder) if os.path.isdir(folder) else []:
            if fname.startswith(f"v{version:03d}") and not fname.endswith(".json"):
                with open(os.path.join(folder, fname), "rb") as fh:
                    return fh.read()
        raise FileNotFoundError(f"Versi {version} aset {asset_name!r} tidak ditemukan")


class ContactSheetBuilder:
    """Pembangun contact sheet (grid diff side-by-side) murni-Python (Teknik 11.10).

    Menulis BMP/PPM tanpa dependensi eksternal; pembacaan sumber memakai
    ``prompt_scoring.read_image_pixels`` (PNG/BMP/PPM).
    """

    def __init__(self, cell_w: int = 96, cell_h: int = 96, gap: int = 8,
                 background: Tuple[int, int, int] = (24, 26, 34)) -> None:
        """Konfigurasi grid lembar kontak.

        Args:
            cell_w, cell_h: ukuran sel tiap aset.
            gap: jarak antar sel piksel.
            background: warna latar RGB.
        """
        self.cell_w, self.cell_h, self.gap = cell_w, cell_h, gap
        self.background = background

    def build(self, image_paths: Sequence[str], out_path: str, cols: int = 3) -> Dict[str, Any]:
        """Bangun lembar kontak dari daftar path gambar.

        Args:
            image_paths: list path gambar (PNG/BMP/PPM).
            out_path: path output (ekstensi .bmp/.ppm menentukan format).
            cols: jumlah kolom grid.

        Returns:
            Dict ``{"path", "grid", "cells", "canvas_w", "canvas_h"}``.
        """
        from .prompt_scoring import read_image_pixels  # lazy, hindari siklus
        if not image_paths:
            raise ValueError("tidak ada gambar untuk lembar kontak")
        cols = max(1, min(cols, len(image_paths)))
        rows = (len(image_paths) + cols - 1) // cols
        cw, ch = self.cell_w, self.cell_h
        canvas_w = cols * cw + (cols + 1) * self.gap
        canvas_h = rows * (ch + 18) + (rows + 1) * self.gap  + 18  # strip label per sel
        canvas = [0] * (canvas_w * canvas_h * 3)
        for y in range(canvas_h):  # latar belakang
            for x in range(canvas_w):
                i = (y * canvas_w + x) * 3
                canvas[i], canvas[i + 1], canvas[i + 2] = self.background
        for idx, path in enumerate(image_paths):
            w, h, rgb = read_image_pixels(path)
            cell = resize_nearest(rgb, w, h, cw, ch)
            r, c = divmod(idx, cols)
            ox = self.gap + c * (cw + self.gap)
            oy = self.gap + r * (ch + 18 + self.gap)
            for y in range(ch):
                for x in range(cw):
                    si = (y * cw + x) * 3
                    di = ((oy + y) * canvas_w + (ox + x)) * 3
                    canvas[di], canvas[di + 1], canvas[di + 2] = cell[si], cell[si + 1], cell[si + 2]
            for x in range(cw):  # strip label: nuansa warna per indeks sel
                shade = 40 + (idx * 29) % 180
                di = ((oy + ch) * canvas_w + (ox + x)) * 3
                canvas[di], canvas[di + 1], canvas[di + 2] = shade, shade, shade
        if out_path.lower().endswith(".ppm"):
            write_ppm(out_path, canvas_w, canvas_h, canvas)
        else:
            write_bmp(out_path, canvas_w, canvas_h, canvas)
        return {"path": out_path, "grid": [cols, rows], "cells": len(image_paths),
                "canvas_w": canvas_w, "canvas_h": canvas_h}


class RealESRGANUpscaler:
    """Wrapper Real-ESRGAN dengan fallback ffmpeg lanczos & murni-Python (Teknik 11.11)."""

    def __init__(self, binary: str = "realesrgan-ncnn-vulkan", model: str = "realesrgan-x4plus",
                 timeout: float = 3600.0) -> None:
        """Konfigurasi upscaler.

        Args:
            binary: nama biner Real-ESRGAN di PATH.
            model: nama model (x4plus/x2 dsb.).
            timeout: batas waktu subprocess.
        """
        self.binary = binary
        self.model = model
        self.timeout = timeout

    def available(self) -> bool:
        """True bila biner Real-ESRGAN ditemukan di PATH."""
        return shutil.which(self.binary) is not None

    def build_cmd(self, input_path: str, output_path: str, scale: int = 4) -> List[str]:
        """Bangun argumen CLI Real-ESRGAN untuk target skala."""
        return [self.binary, "-i", input_path, "-o", output_path,
                "-s", str(scale), "-n", self.model]

    def upscale(self, input_path: str, output_path: str, scale: int = 4,
                allow_binaries: bool = True) -> Dict[str, Any]:
        """Upscale aset: Real-ESRGAN -> ffmpeg lanczos -> nearest BMP (fallback).

        Args:
            input_path: gambar sumber (PNG/BMP/PPM).
            output_path: gambar hasil (gunakan .png untuk jalur biner,
                .bmp/.ppm untuk fallback murni-Python).
            scale: faktor skala (2/3/4).
            allow_binaries: False untuk memaksa jalur murni-Python (uji/SMOKE).

        Returns:
            Dict ``{"ok", "method", "path", ...}`` dengan ``method`` salah
            satu dari ``realesrgan``/``ffmpeg``/``python``.
        """
        if allow_binaries and self.available():
            proc = subprocess.run(self.build_cmd(input_path, output_path, scale),
                                  capture_output=True, text=True, timeout=self.timeout)
            if proc.returncode == 0 and os.path.exists(output_path):
                return {"ok": True, "method": "realesrgan", "path": output_path}
        if allow_binaries and shutil.which("ffmpeg"):
            w_flag = f"iw*{scale}"
            cmd = ["ffmpeg", "-y", "-i", input_path, "-vf", f"scale={w_flag}:-2:flags=lanczos",
                   output_path]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
            if proc.returncode == 0:
                return {"ok": True, "method": "ffmpeg", "path": output_path}
        # Fallback murni-Python: nearest-neighbor -> BMP/PPM (selalu tersedia).
        from .prompt_scoring import read_image_pixels
        w, h, rgb = read_image_pixels(input_path)
        up = resize_nearest(rgb, w, h, w * scale, h * scale)
        if output_path.lower().endswith(".ppm"):
            write_ppm(output_path, w * scale, h * scale, up)
        else:
            write_bmp(output_path, w * scale, h * scale, up)
        return {"ok": True, "method": "python", "path": output_path,
                "dims": [w * scale, h * scale],
                "hint": "fallback nearest-neighbor; instal Real-ESRGAN untuk kualitas detail"}

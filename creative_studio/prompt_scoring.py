"""
Ekspansi Prompt Otomatis & Skor Estetika Gambar.

Rencana Upgrade — Aspek 11 (Creative Studio: Image, Video & Audio Synthesis),
Teknik 11.3: Automated Prompt-Expansion & Aesthetic Scoring. PromptExpander:
ekspansi prompt berbasis aturan (gaya/pencahayaan/kamera/kualitas/mood) dengan
RNG deterministik seedable. AestheticScorer: skor 0-10 heuristik murni-Python
(kecerahan/kontras/warna/tepi/clipping) + jalur CLIP opsional (lazy import,
dict error+hint bila absen). Pembaca gambar minimal stdlib: PNG 8-bit (ctype
0/2/6, filter 0-4), BMP 24-bit, PPM P6 — tanpa Pillow.
"""
from __future__ import annotations

import math
import random
import struct
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "PromptExpander",
    "AestheticScorer",
    "read_image_pixels",
    "read_png",
    "read_bmp",
    "read_ppm",
    "image_stats",
    "heuristic_score",
    "score_histogram",
]

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# Pembaca gambar minimal (stdlib murni)
# ---------------------------------------------------------------------------

def read_png(path: str) -> Tuple[int, int, List[int]]:
    """Baca PNG 8-bit non-interlaced (gray/RGB/RGBA) -> ``(w, h, rgb_flat)``.

    Raises: ValueError bila bukan PNG / varian tak didukung.
    """
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] != PNG_SIGNATURE:
        raise ValueError(f"{path}: bukan file PNG (signature tidak cocok)")
    pos, idat, ihdr = 8, bytearray(), None
    while pos + 8 <= len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        tag, chunk = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", chunk)
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    if ihdr is None:
        raise ValueError(f"{path}: PNG tanpa chunk IHDR")
    width, height, depth, ctype, _comp, _filt, interlace = ihdr
    if depth != 8 or interlace != 0 or ctype not in (0, 2, 6):
        raise ValueError(f"{path}: varian PNG tidak didukung (depth={depth}, ctype={ctype}, interlace={interlace})")
    channels = {0: 1, 2: 3, 6: 4}[ctype]
    raw = zlib.decompress(bytes(idat))
    stride, bpp = width * channels, channels
    out: List[int] = [0] * (width * height * 3)
    prev = bytes(stride)
    p = 0
    for y in range(height):
        ft = raw[p]
        p += 1
        line = bytearray(raw[p:p + stride])
        p += stride
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if ft == 1:
                line[i] = (line[i] + a) & 0xFF
            elif ft == 2:
                line[i] = (line[i] + b) & 0xFF
            elif ft == 3:
                line[i] = (line[i] + (a + b) // 2) & 0xFF
            elif ft == 4:
                pp = a + b - c
                pa, pb, pc = abs(pp - a), abs(pp - b), abs(pp - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 0xFF
        for x in range(width):
            i = (y * width + x) * 3
            j = x * channels
            if channels == 1:
                out[i] = out[i + 1] = out[i + 2] = line[j]
            else:
                out[i], out[i + 1], out[i + 2] = line[j], line[j + 1], line[j + 2]
        prev = bytes(line)
    return width, height, out


def read_bmp(path: str) -> Tuple[int, int, List[int]]:
    """Baca BMP 24-bit non-kompresi -> ``(w, h, rgb_flat)`` (BGR bottom-up).

    Raises: ValueError bila bukan BMP 24-bit.
    """
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:2] != b"BM":
        raise ValueError(f"{path}: bukan file BMP")
    (offset,) = struct.unpack("<I", data[10:14])
    width, height = struct.unpack("<ii", data[18:26])
    (bpp,) = struct.unpack("<H", data[28:30])
    if bpp != 24:
        raise ValueError(f"{path}: hanya BMP 24-bit yang didukung (bpp={bpp})")
    top_down = height < 0
    height = abs(height)
    rowsize = (width * 3 + 3) & ~3
    out: List[int] = [0] * (width * height * 3)
    for y in range(height):
        yy = y if top_down else height - 1 - y
        base = offset + y * rowsize
        for x in range(width):
            b_, g_, r_ = data[base + x * 3], data[base + x * 3 + 1], data[base + x * 3 + 2]
            i = (yy * width + x) * 3
            out[i], out[i + 1], out[i + 2] = r_, g_, b_
    return width, height, out


def read_ppm(path: str) -> Tuple[int, int, List[int]]:
    """Baca PPM biner P6 -> ``(w, h, rgb_flat)`` (header ASCII + payload)."""
    with open(path, "rb") as fh:
        data = fh.read()
    if not data.startswith(b"P6"):
        raise ValueError(f"{path}: bukan PPM P6")
    fields, pos = [], 2
    while len(fields) < 4 and pos < len(data):  # magic, w, h, maxval
        while pos < len(data) and data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while pos < len(data) and data[pos:pos + 1] != b"\n":
                pos += 1
            continue
        start = pos
        while pos < len(data) and not data[pos:pos + 1].isspace():
            pos += 1
        fields.append(data[start:pos])
    pos += 1  # satu whitespace setelah maxval
    width, height = int(fields[1]), int(fields[2])
    return width, height, list(data[pos:pos + width * height * 3])


def read_image_pixels(path: str) -> Tuple[int, int, List[int]]:
    """Deteksi format (PNG/BMP/PPM) lalu dekode -> ``(w, h, rgb_flat)``.

    Raises: ValueError bila format tidak dikenali.
    """
    with open(path, "rb") as fh:
        head = fh.read(8)
    if head.startswith(PNG_SIGNATURE):
        return read_png(path)
    if head.startswith(b"BM"):
        return read_bmp(path)
    if head.startswith(b"P6"):
        return read_ppm(path)
    raise ValueError(f"{path}: format gambar tidak didukung (PNG/BMP/PPM saja)")


# ---------------------------------------------------------------------------
# Statistik & skor heuristik
# ---------------------------------------------------------------------------

def image_stats(width: int, height: int, rgb: Sequence[int], max_samples: int = 4096) -> Dict[str, float]:
    """Hitung statistik piksel untuk skor estetika (murni-Python).

    Args: width/height dimensi; rgb flat; max_samples batas sampel.
    Return: dict ``brightness/contrast/colorfulness/edge_energy/
    clip_shadow/clip_high`` (ternormalisasi).
    """
    total = width * height
    step = max(1, total // max_samples)
    luma: List[float] = []
    sat_sum = n = 0
    for idx in range(0, total, step):
        i = idx * 3
        r, g, b = rgb[i], rgb[i + 1], rgb[i + 2]
        luma.append(0.299 * r + 0.587 * g + 0.114 * b)
        mx, mn = max(r, g, b), min(r, g, b)
        sat_sum += (0 if mx == 0 else (mx - mn) / mx)
        n += 1
    mean = sum(luma) / max(1, n)
    var = sum((v - mean) ** 2 for v in luma) / max(1, n)
    clip_lo = sum(1 for v in luma if v < 8) / max(1, n)
    clip_hi = sum(1 for v in luma if v > 247) / max(1, n)
    # Energi tepi: rata-rata |grad| luma pada baris sampel (proxy ketajaman).
    edge = 0.0
    edge_n = 0
    row_len = max(2, int(math.sqrt(n)))  # grid kasar ~ sqrt sampel per sisi
    for i in range(1, len(luma)):
        if i % row_len != 0:
            edge += abs(luma[i] - luma[i - 1])
            edge_n += 1
    return {
        "brightness": mean / 255.0,
        "contrast": math.sqrt(var) / 128.0,
        "colorfulness": sat_sum / max(1, n),
        "edge_energy": (edge / max(1, edge_n)) / 64.0,
        "clip_shadow": clip_lo,
        "clip_high": clip_hi,
    }


def heuristic_score(stats: Dict[str, float]) -> float:
    """Gabungkan statistik menjadi skor estetika 0..10 (makin tinggi makin baik)."""
    bright = 2.5 * (1.0 - min(1.0, abs(stats["brightness"] - 0.5) * 2.0))
    contrast = 2.0 * min(1.0, stats["contrast"] / 0.55)
    color = 2.5 * min(1.0, stats["colorfulness"] / 0.40)
    edge = 2.0 * min(1.0, stats["edge_energy"] / 0.35)
    clip_pen = 1.8 * min(1.0, stats["clip_shadow"] + stats["clip_high"])
    return round(max(0.0, min(10.0, bright + contrast + color + edge - clip_pen)), 3)


def score_histogram(hist: Sequence[float]) -> Dict[str, Any]:
    """Skor estetika dari histogram luma 256-bin -> ``{"score","components"}``."""
    total = float(sum(hist)) or 1.0
    mean = sum(i * h for i, h in enumerate(hist)) / total / 255.0
    var = sum(h * (i / 255.0 - mean) ** 2 for i, h in enumerate(hist)) / total
    clip_lo = sum(hist[:8]) / total
    clip_hi = sum(hist[248:]) / total
    stats = {"brightness": mean, "contrast": math.sqrt(var) / 0.5, "colorfulness": 0.0,
             "edge_energy": 0.0, "clip_shadow": clip_lo, "clip_high": clip_hi}
    return {"score": heuristic_score(stats), "components": stats}


# ---------------------------------------------------------------------------
# PromptExpander (Teknik 11.3)
# ---------------------------------------------------------------------------

class PromptExpander:
    """Ekspansi prompt berbasis aturan dengan RNG deterministik (seedable).

    Bank modifier: style/lighting/camera/quality/mood; seed sama menghasilkan
    ekspansi identik (reproducible).
    """

    MODIFIERS: Dict[str, List[str]] = {
        "style": ["cinematic still", "flat vector illustration", "oil painting texture",
                  "3d render octane", "watercolor wash", "isometric diorama", "cyberpunk neon"],
        "lighting": ["golden hour rim light", "soft studio softbox", "dramatic chiaroscuro",
                     "volumetric god rays", "moody overcast diffusion", "neon Practical lights"],
        "camera": ["35mm wide angle", "85mm portrait lens bokeh", "top-down drone shot",
                   "low angle hero shot", "macro depth of field", "rule of thirds composition"],
        "quality": ["ultra detailed", "8k, sharp focus", "photorealistic", "masterpiece quality"],
        "mood": ["epic and vast", "cozy and intimate", "tense and mysterious", "playful and bright"],
    }

    def __init__(self, seed: Optional[int] = None) -> None:
        """Buat ekspander dengan seed deterministik.

        Args:
            seed: seed RNG (``None`` = non-deterministik per instance).
        """
        self.seed = seed

    def _rng(self, base_prompt: str, salt: int = 0) -> random.Random:
        """Buat RNG yang stabil dari seed + hash prompt + salt."""
        base = self.seed if self.seed is not None else 0
        return random.Random(f"{base}:{base_prompt}:{salt}")

    def expand(self, base_prompt: str, categories: Sequence[str] = ("style", "lighting", "camera"),
               max_modifiers: int = 4) -> str:
        """Perluas prompt dasar dengan modifier deterministik.

        Args: base_prompt inti; categories modifier diizinkan; max_modifiers
        jumlah sisipan. Return: prompt base + modifier unik + quality.
        """
        rng = self._rng(base_prompt)
        pool: List[str] = []
        for cat in categories:
            pool.extend(self.MODIFIERS.get(cat, []))
        picked: List[str] = []
        while pool and len(picked) < max_modifiers:
            choice = rng.choice(pool)
            pool.remove(choice)
            if choice.lower() not in base_prompt.lower():
                picked.append(choice)
        quality = ", ".join(self.MODIFIERS["quality"][:2])
        parts = [base_prompt.strip()] + picked + ([quality] if quality else [])
        return ", ".join(p for p in parts if p)

    def expand_batch(self, base_prompt: str, variants: int = 4,
                     categories: Sequence[str] = ("style", "lighting", "camera")) -> List[str]:
        """Buat N varian ekspansi (salt RNG berbeda per varian; list unik)."""
        results: List[str] = []
        for i in range(variants):
            rng = self._rng(base_prompt, salt=i)
            cats = list(categories)
            rng.shuffle(cats)
            text = self.expand(base_prompt, tuple(cats[:max(1, len(cats) - (i % 2))]))
            if text in results:  # jaga keunikan antar varian
                text = self.expand(base_prompt, tuple(cats), max_modifiers=3 + (i % 2))
            results.append(text)
        return results


# ---------------------------------------------------------------------------
# AestheticScorer (Teknik 11.3)
# ---------------------------------------------------------------------------

class AestheticScorer:
    """Penilai estetika: heuristik murni-Python + jalur CLIP opsional."""

    def __init__(self, max_samples: int = 4096) -> None:
        """Simpan konfigurasi sampler statistik.

        Args:
            max_samples: batas sampel piksel per gambar untuk heuristik.
        """
        self.max_samples = max_samples

    def score(self, path: str) -> Dict[str, Any]:
        """Skor heuristik file gambar (PNG/BMP/PPM) -> ``{"score",...}``.

        Raises: ValueError bila file tidak dapat dibaca.
        """
        w, h, rgb = read_image_pixels(path)
        stats = image_stats(w, h, rgb, max_samples=self.max_samples)
        return {"score": heuristic_score(stats), "components": stats, "source": "heuristic"}

    def rank(self, paths: Sequence[str]) -> List[Dict[str, Any]]:
        """Urutkan gambar berdasarkan skor (tertinggi -> terendah)."""
        scored = [{"path": p, "score": self.score(p)["score"]} for p in paths]
        return sorted(scored, key=lambda item: item["score"], reverse=True)

    def score_clip(self, path: str, text: str, strict: bool = False) -> Dict[str, Any]:
        """Skor kesesuaian gambar-teks via CLIP (lazy import, opsional).

        Args: path gambar; text referensi; strict=True -> RuntimeError saat
        CLIP absen. Return: ``{"score","source":"clip"}`` atau dict
        ``{"error","hint"}`` (graceful).
        """
        try:
            import open_clip  # type: ignore
            import torch  # type: ignore
        except ImportError:
            hint = "pip install open_clip_torch torch"
            if strict:
                raise RuntimeError(f"CLIP tidak tersedia; instal dengan: {hint}")
            return {"error": "open_clip/torch tidak terpasang", "hint": hint}
        try:
            model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
            from PIL import Image  # bagian dari dependensi open_clip
            tokenizer = open_clip.get_tokenizer("ViT-B-32")
            with torch.no_grad():
                img = preprocess(Image.open(path)).unsqueeze(0)
                tok = tokenizer([text])
                emb_img = model.encode_image(img)
                emb_txt = model.encode_text(tok)
                emb_img = emb_img / emb_img.norm(dim=-1, keepdim=True)
                emb_txt = emb_txt / emb_txt.norm(dim=-1, keepdim=True)
                sim = (emb_img @ emb_txt.T).item()
            return {"score": round(sim, 4), "source": "clip"}
        except Exception as exc:  # model gagal dimuat dsb. -> degradasi
            if strict:
                raise
            return {"error": f"Gagal menjalankan CLIP: {exc}", "hint": "periksa bobot/preset open_clip"}

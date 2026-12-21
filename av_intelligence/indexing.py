"""
Rencana Upgrade — Aspek 7 (Audio & Video Multimodal Intelligence), Teknik 7.8: Multimodal Embedding Video Indexing

Modul indeks & pipeline ffmpeg. Teknik yang diimplementasikan:
- Teknik 7.8 : Multimodal Embedding Video Indexing — penyimpanan segmen
  audio/visual/teks + pencarian cosine atas embedding; fungsi embedding
  pluggable, default HashedBagEmbedder murni Python (hash FNV-1a stabil
  antar-proses, vektor L2-ternormalisasi), dengan persistensi JSON.
- Teknik 7.9 : Hardware-Accelerated FFmpeg Pipeline — penyusun perintah
  ffmpeg dengan seleksi hwaccel (vaapi / nvdec / qsv) berdasarkan probe
  perangkat lokal (tanpa jaringan) dan degradasi anggun ke software,
  lengkap dengan penjelasan pilihan.

Seluruh algoritma inti murni Python (stdlib saja); subprocess hanya dipakai
untuk biner lokal (ffmpeg, nvidia-smi) di dalam metode, bukan saat import.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "HashedBagEmbedder", "SegmentRecord", "MultimodalVideoIndex", "FFmpegHWAccel",
]


# ==================== Teknik 7.8: embedding & indeks ====================

class HashedBagEmbedder:
    """Embedder hashed-bag-of-words murni Python (Teknik 7.8).

    Token di-hash dengan FNV-1a 32-bit (deterministik antar-proses, tidak
    seperti hash() bawaan yang diacak) lalu diakumulasikan ke vektor
    berdimensi tetap dan dinormalisasi L2. Tag diberi prefiks 'tag:' agar
    modalitas visual/teks tetap terpisah dari kata biasa.
    """

    def __init__(self, dim: int = 64):
        self.dim = dim

    @staticmethod
    def _fnv1a(text: str) -> int:
        """Hash FNV-1a 32-bit (stabil antar-proses)."""
        h = 0x811C9DC5
        for ch in text.encode("utf-8"):
            h ^= ch
            h = (h * 0x01000193) & 0xFFFFFFFF
        return h

    def embed(self, text: str, tags: Optional[Sequence[str]] = None) -> List[float]:
        """Vektor L2-ternormalisasi dari teks + tag opsional."""
        vec = [0.0] * self.dim
        toks = re.findall(r"[a-z0-9]+", text.lower())
        toks += [f"tag:{t.lower()}" for t in (tags or [])]
        for t in toks:
            vec[self._fnv1a(t) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


@dataclass
class SegmentRecord:
    """Satu segmen multimodal yang terindeks (Teknik 7.8)."""

    seg_id: str
    start: float
    end: float
    text: str
    modality: str
    tags: List[str] = field(default_factory=list)
    embedding: List[float] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        """Serialisasi ke dict polos (untuk JSON)."""
        return {"seg_id": self.seg_id, "start": self.start, "end": self.end,
                "text": self.text, "modality": self.modality, "tags": self.tags,
                "embedding": self.embedding}


class MultimodalVideoIndex:
    """Indeks segmen multimodal + pencarian cosine (Teknik 7.8)."""

    def __init__(self, embedder: Optional[HashedBagEmbedder] = None):
        self.embedder = embedder or HashedBagEmbedder()
        self.segments: List[SegmentRecord] = []

    def add(self, text: str, start: float, end: float, modality: str = "audio",
            tags: Optional[Sequence[str]] = None, seg_id: Optional[str] = None) -> str:
        """Indeks satu segmen; return seg_id."""
        emb = self.embedder.embed(text, tags)
        rec = SegmentRecord(seg_id or f"seg-{len(self.segments) + 1:04d}",
                            float(start), float(end), text, modality,
                            list(tags or []), emb)
        self.segments.append(rec)
        return rec.seg_id

    def add_timeline(self, events: Sequence[Dict[str, Any]]) -> List[str]:
        """Impor event linimasa (keluaran timeline.align) menjadi segmen."""
        ids = []
        for ev in events:
            ids.append(self.add(ev.get("text") or ev.get("kind", ""),
                                ev.get("start", 0.0), ev.get("end", 0.0),
                                modality=ev.get("modality", "visual"),
                                tags=[ev.get("kind", "event")]))
        return ids

    @staticmethod
    def cosine(a: Sequence[float], b: Sequence[float]) -> float:
        """Kemiripan cosine dua vektor (0 bila ada yang nol)."""
        num = sum(x * y for x, y in zip(a, b))
        da = math.sqrt(sum(x * x for x in a))
        db = math.sqrt(sum(y * y for y in b))
        return num / (da * db) if da > 0 and db > 0 else 0.0

    def search(self, query: str, top_k: int = 5,
               tags: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
        """Cari segmen paling mirip dengan query teks (+ tag opsional)."""
        if not self.segments:
            return []
        q = self.embedder.embed(query, tags)
        scored = sorted(((self.cosine(q, s.embedding), s) for s in self.segments),
                        key=lambda t: -t[0])
        return [{"seg_id": s.seg_id, "start": s.start, "end": s.end,
                 "score": round(sc, 4), "text": s.text, "modality": s.modality}
                for sc, s in scored[:top_k]]

    def save(self, path) -> None:
        """Simpan indeks ke file JSON."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump([s.as_dict() for s in self.segments], f, ensure_ascii=False)

    def load(self, path) -> int:
        """Muat indeks dari file JSON (menimpa isi saat ini); return jumlah segmen."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.segments = [SegmentRecord(**d) for d in data]
        return len(self.segments)

    def __len__(self) -> int:
        """Jumlah segmen terindeks."""
        return len(self.segments)


# ============ Teknik 7.9: pipeline ffmpeg berakselerasi ============

class FFmpegHWAccel:
    """Penyusun pipeline ffmpeg dengan akselerasi perangkat keras (Teknik 7.9).

    Urutan preferensi: vaapi -> nvdec -> qsv -> software. Probe dilakukan
    lokal (keberadaan ffmpeg/nvidia-smi/vainfo dan device node DRI) tanpa
    akses jaringan; bila tidak ada hwaccel, perintah tetap disusun dalam
    mode software (degradasi anggun) beserta alasannya.
    """

    ORDER = ["vaapi", "nvdec", "qsv", "software"]

    def __init__(self, ffmpeg_path: Optional[str] = None):
        self.ffmpeg_path = ffmpeg_path or shutil.which("ffmpeg") or "ffmpeg"
        self.last_selection: Tuple[str, str] = ("belum", "belum ada perintah disusun")

    def probe(self) -> Dict[str, bool]:
        """Probe ketersediaan tiap metode hwaccel (lokal, tanpa jaringan)."""
        status = {"vaapi": os.path.exists("/dev/dri/renderD128"),
                  "nvdec": False, "qsv": False, "software": True}
        smi = shutil.which("nvidia-smi")
        if smi:  # nvdec: GPU NVIDIA sehat?
            try:
                p = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=10)
                status["nvdec"] = p.returncode == 0 and "GPU" in p.stdout
            except (OSError, subprocess.SubprocessError):
                status["nvdec"] = False
        # qsv: vainfo terpasang (Intel Media Driver terpasang di sistem)
        status["qsv"] = shutil.which("vainfo") is not None
        return status

    def select(self, method: Optional[str] = None) -> Tuple[str, str]:
        """Pilih metode akselerasi; return (metode, alasan)."""
        if method in self.ORDER:
            return method, f"metode '{method}' diminta eksplisit"
        status = self.probe()
        for m in self.ORDER[:-1]:
            if status.get(m):
                return m, f"hwaccel '{m}' terdeteksi tersedia di sistem"
        return "software", "tidak ada hwaccel terdeteksi → degradasi ke software (libx264)"

    def build_decode_command(self, input_path, method: Optional[str] = None) -> List[str]:
        """Susun perintah dekode berakselerasi (output -f null untuk benchmark)."""
        chosen, why = self.select(method)
        self.last_selection = (chosen, why)
        cmd = [self.ffmpeg_path, "-hide_banner", "-nostdin"]
        if chosen == "vaapi":
            cmd += ["-hwaccel", "vaapi", "-hwaccel_device", "/dev/dri/renderD128"]
        elif chosen == "nvdec":
            cmd += ["-hwaccel", "cuda"]
        elif chosen == "qsv":
            cmd += ["-hwaccel", "qsv"]
        cmd += ["-i", str(input_path), "-f", "null", "-"]
        return cmd

    def build_transcode_command(self, input_path, output_path,
                                method: Optional[str] = None,
                                crf: int = 23) -> List[str]:
        """Susun perintah transkode h264 berakselerasi dengan fallback software."""
        chosen, why = self.select(method)
        self.last_selection = (chosen, why)
        cmd = [self.ffmpeg_path, "-hide_banner", "-nostdin"]
        if chosen == "vaapi":
            cmd += ["-vaapi_device", "/dev/dri/renderD128", "-i", str(input_path),
                    "-vf", "format=nv12,hwupload", "-c:v", "h264_vaapi", "-qp", str(crf)]
        elif chosen == "nvdec":
            cmd += ["-hwaccel", "cuda", "-i", str(input_path),
                    "-c:v", "h264_nvenc", "-cq", str(crf)]
        elif chosen == "qsv":
            cmd += ["-hwaccel", "qsv", "-i", str(input_path),
                    "-c:v", "h264_qsv", "-global_quality", str(crf)]
        else:
            cmd += ["-i", str(input_path), "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", str(crf)]
        cmd += ["-c:a", "aac", "-y", str(output_path)]
        return cmd

    def explain(self) -> str:
        """Penjelasan pilihan akselerasi saat ini (untuk audit/transparansi)."""
        status = self.probe()
        metode, alasan = self.last_selection
        tersedia = ", ".join(k for k, v in status.items() if v) or "tidak ada"
        return (f"ffmpeg: {self.ffmpeg_path} | hwaccel tersedia: {tersedia} | "
                f"pilihan terakhir: {metode} ({alasan})")


# ============================ SMOKE ============================

def _smoke() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul ini (murni Python, tanpa dependensi eksternal)."""
    import tempfile

    hasil: List[Tuple[str, bool, str]] = []

    def catat(nama: str, fn) -> None:
        try:
            ok, detail = fn()
        except Exception as exc:  # pragma: no cover
            ok, detail = False, f"exception: {exc!r}"
        hasil.append((nama, bool(ok), str(detail)))

    def t_search() -> Tuple[bool, str]:
        idx = MultimodalVideoIndex()
        idx.add("kucing hitam tidur di sofa ruang tamu", 0.0, 5.0,
                modality="audio", tags=["transkrip"])
        idx.add("konfigurasi server nginx dan load balancer", 6.0, 12.0)
        idx.add("resep rendang daging santan pedas", 13.0, 20.0,
                modality="visual", tags=["slide"])
        r = idx.search("kucing", top_k=3)
        ok = (len(idx) == 3 and r[0]["score"] > 0.2
              and r[0]["text"].startswith("kucing")
              and r[0]["score"] > r[1]["score"])
        return ok, f"top='{r[0]['text'][:24]}' skor={r[0]['score']}"

    def t_persist() -> Tuple[bool, str]:
        idx = MultimodalVideoIndex()
        idx.add("sistem database indexing", 0.0, 4.0)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "idx.json")
            idx.save(p)
            idx2 = MultimodalVideoIndex()
            n = idx2.load(p)
            r = idx2.search("database indexing", top_k=1)
        ok = n == 1 and len(idx2) == 1 and r[0]["score"] > 0.5
        return ok, f"muat={n} segmen, skor={r[0]['score']}"

    def t_embedder() -> Tuple[bool, str]:
        emb = HashedBagEmbedder(dim=64)
        v1 = emb.embed("kucing tidur", tags=["audio"])
        v2 = emb.embed("kucing tidur", tags=["audio"])
        v3 = emb.embed("server nginx", tags=["audio"])
        stabil = v1 == v2
        beda = MultimodalVideoIndex.cosine(v1, v3) < MultimodalVideoIndex.cosine(v1, v2)
        norm_ok = abs(math.sqrt(sum(v * v for v in v1)) - 1.0) < 1e-9
        return stabil and beda and norm_ok, f"stabil={stabil} beda_topik={beda} L2={norm_ok}"

    def t_hwaccel() -> Tuple[bool, str]:
        hw = FFmpegHWAccel()
        dec = hw.build_decode_command("uji.mp4")
        tr = hw.build_transcode_command("uji.mp4", "uji_out.mp4")
        metode, _alasan = hw.last_selection
        st = hw.probe()
        ok = (isinstance(dec, list) and "-i" in dec and "-f" in dec
              and isinstance(tr, list) and "-c:v" in tr and "-y" in tr
              and metode in FFmpegHWAccel.ORDER and st["software"] is True
              and isinstance(hw.explain(), str) and len(hw.explain()) > 10)
        return ok, f"metode={metode} dekode={len(dec)} arg transkode={len(tr)} arg"

    catat("indexing.MultimodalVideoIndex.search", t_search)
    catat("indexing.MultimodalVideoIndex.persist", t_persist)
    catat("indexing.HashedBagEmbedder", t_embedder)
    catat("indexing.FFmpegHWAccel", t_hwaccel)
    return hasil

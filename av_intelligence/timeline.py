"""
Rencana Upgrade — Aspek 7 (Audio & Video Multimodal Intelligence), Teknik 7.6: Audio-Visual Timestamp Alignment

Modul linimasa terpadu audio-video. Teknik yang diimplementasikan:
- Teknik 7.6 : Audio-Visual Timestamp Alignment — penggabungan transkrip suara
  dan event visual menjadi satu linimasa terpadu dengan resolusi celah
  (linking berbasis jarak temporal + deteksi celah hening besar).
- Teknik 7.14: Highlight & Chapter Boundary Segmentation — segmentasi bab
  topik berdasarkan skor pergeseran topik (1 - Jaccard kemiripan leksikal
  jendela bergerak) + ringkasan ekstraktif dan kata kunci per bab.
- Teknik 7.11: Optical Flow Motion Vector Summarization — block matching
  murni Python pada frame kecil grayscale (SAD + pencarian ±search) yang
  menghasilkan deret magnitudo/arah gerak; jalur cv2 Farneback opsional
  (lazy import).

Seluruh algoritma inti murni Python (stdlib saja).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "TimelineEvent", "AVTimelineAligner", "ChapterSegmenter",
    "OpticalFlowSummarizer",
]


# ==================== Teknik 7.6: linimasa terpadu ====================

@dataclass
class TimelineEvent:
    """Satu event linimasa multimodal (audio / visual / teks)."""

    start: float
    end: float
    modality: str  # 'audio' | 'visual' | 'text'
    kind: str      # mis. 'transkrip', 'scene', 'slide', 'gerak'
    text: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        """Serialisasi ke dict polos (untuk JSON/tampilan)."""
        return {"start": round(self.start, 3), "end": round(self.end, 3),
                "modality": self.modality, "kind": self.kind,
                "text": self.text, "meta": self.meta}


class AVTimelineAligner:
    """Gabungkan transkrip audio & event visual ke satu linimasa (Teknik 7.6)."""

    def __init__(self, merge_gap: float = 1.0):
        self.merge_gap = merge_gap

    def align(self, transcript: Sequence[Dict[str, Any]],
              visual_events: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Satukan transkrip [{start,end,text,speaker}] dan visual
        [{time,kind,desc}] menjadi linimasa terurut + tautan + celah hening.

        Event visual ditautkan ke segmen audio terdekat bila jarak temporalnya
        < merge_gap (resolusi celah); sisanya ditandai tidak berpasangan.
        """
        evs: List[TimelineEvent] = []
        for t in transcript:
            evs.append(TimelineEvent(float(t.get("start", 0.0)), float(t.get("end", 0.0)),
                                     "audio", "transkrip", str(t.get("text", "")),
                                     {"speaker": t.get("speaker", 0)}))
        for v in visual_events:
            t0 = float(v.get("time", v.get("start", 0.0)))
            t1 = float(v.get("end", t0 + 0.05))
            evs.append(TimelineEvent(t0, t1, "visual", str(v.get("kind", "scene")),
                                     str(v.get("desc", v.get("text", "")))))
        evs.sort(key=lambda e: (e.start, e.end))
        audio_idx = [i for i, e in enumerate(evs) if e.modality == "audio"]
        links: List[Tuple[int, int]] = []
        unmatched: List[int] = []
        for i, e in enumerate(evs):
            if e.modality != "visual":
                continue
            best, best_d = None, self.merge_gap
            for j in audio_idx:
                # jarak temporal event visual ke segmen audio (0 bila bertumpuk)
                d = max(0.0, max(evs[j].start - e.end, e.start - evs[j].end))
                if d < best_d:
                    best, best_d = j, d
            if best is not None:
                links.append((best, i))
                e.meta["linked_audio"] = best
            else:
                unmatched.append(i)
                e.meta["linked_audio"] = None
        # celah hening besar antar segmen audio
        gaps = []
        for a, b in zip(audio_idx, audio_idx[1:]):
            g = evs[b].start - evs[a].end
            if g > self.merge_gap:
                gaps.append((round(evs[a].end, 3), round(evs[b].start, 3), round(g, 3)))
        merged = []
        for j in audio_idx:
            vis = [evs[vi].text for (ai, vi) in links if ai == j]
            merged.append({"audio_index": j, "audio_text": evs[j].text,
                           "visual_texts": vis})
        return {"events": [e.as_dict() for e in evs], "links": links,
                "unmatched_visual": unmatched, "silence_gaps": gaps,
                "audio_visual": merged, "n_audio": len(audio_idx),
                "n_visual": len(evs) - len(audio_idx)}


# ============ Teknik 7.14: segmentasi bab topik ============

_STOPWORDS_ID = {"yang", "dan", "di", "ini", "itu", "dengan", "untuk", "pada",
                 "dari", "adalah", "akan", "atau", "ke", "the", "of", "to",
                 "a", "an", "is", "are"}


class ChapterSegmenter:
    """Segmentasi bab topik via kemiripan leksikal jendela bergerak (Teknik 7.14)."""

    def __init__(self, window: int = 2, sim_threshold: float = 0.12,
                 min_chapter: int = 3, n_keywords: int = 5):
        self.window = window
        self.sim_threshold = sim_threshold
        self.min_chapter = min_chapter
        self.n_keywords = n_keywords

    @staticmethod
    def _tokens(text: str) -> List[str]:
        """Tokenisasi sederhana + buang stopword umum."""
        return [t for t in re.findall(r"[a-z0-9]+", text.lower())
                if t not in _STOPWORDS_ID]

    @staticmethod
    def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
        """Kemiripan Jaccard dua daftar token."""
        sa, sb = set(a), set(b)
        uni = sa | sb
        if not uni:
            return 1.0
        return len(sa & sb) / len(uni)

    def boundary_scores(self, segments: Sequence[Dict[str, Any]]) -> List[float]:
        """Skor pergeseran topik tiap batas i (antara segmen i-1 dan i)."""
        toks = [self._tokens(s.get("text", "")) for s in segments]
        scores = []
        for i in range(1, len(segments)):
            left = [t for ts in toks[max(0, i - self.window):i] for t in ts]
            right = [t for ts in toks[i:i + self.window] for t in ts]
            scores.append(round(1.0 - self._jaccard(left, right), 3))
        return scores

    def segment(self, segments: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Potong menjadi bab topik; tiap bab punya ringkasan + kata kunci."""
        if not segments:
            return []
        scores = self.boundary_scores(segments)
        bounds = [0]
        last = 0
        for i, sc in enumerate(scores, start=1):
            if sc >= (1.0 - self.sim_threshold) and (i - last) >= self.min_chapter:
                bounds.append(i)
                last = i
        if bounds[-1] != len(segments):
            bounds.append(len(segments))
        return [self._summarize(segments[b0:b1]) for b0, b1 in zip(bounds, bounds[1:])]

    def _summarize(self, chunk: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Ringkasan ekstraktif per bab: 2 segmen paling padat informasi + kata kunci."""
        toks = [self._tokens(s.get("text", "")) for s in chunk]
        tf = Counter(w for ts in toks for w in ts)
        keywords = [w for w, _ in tf.most_common(self.n_keywords)]
        skor = [sum(tf[w] for w in set(ts)) for ts in toks]
        best = sorted(sorted(range(len(chunk)), key=lambda i: -skor[i])[:min(2, len(chunk))])
        ringkasan = " ".join(chunk[i].get("text", "") for i in best)
        start = float(chunk[0].get("start", 0.0))
        end = float(chunk[-1].get("end", start))
        return {"start": round(start, 3), "end": round(end, 3),
                "n_segments": len(chunk), "summary": ringkasan,
                "keywords": keywords}


# ====== Teknik 7.11: ringkasan optical flow (block matching) ======

class OpticalFlowSummarizer:
    """Ringkasan optical flow via block matching murni Python (Teknik 7.11)."""

    def __init__(self, block: int = 8, search: int = 5):
        self.block = block
        self.search = search
        # urutan offset pencarian: (0,0) dulu lalu makin jauh — bila SAD seri,
        # displacement terkecil yang menang (blok seragam → tak bergerak)
        self._offsets = sorted(
            ((dx, dy) for dy in range(-search, search + 1)
             for dx in range(-search, search + 1)),
            key=lambda o: (o[0] * o[0] + o[1] * o[1], abs(o[0]), abs(o[1]), o[0], o[1]))

    def block_match(self, prev: Sequence[Sequence[int]],
                    cur: Sequence[Sequence[int]]) -> Dict[str, Any]:
        """Cari displacement terbaik tiap blok (SAD, pencarian penuh ±search).

        Vektor gerak dilaporkan sebagai perpindahan OBJEK dari prev ke cur
        (kebalikan displacement pencocokan blok).
        """
        H, W = len(cur), len(cur[0])
        vecs: List[Tuple[int, int]] = []
        for by in range(0, H - self.block + 1, self.block):
            for bx in range(0, W - self.block + 1, self.block):
                best = (0, 0)
                best_sad: Optional[int] = None
                for dx, dy in self._offsets:
                    py = by + dy
                    if py < 0 or py + self.block > H:
                        continue
                    px = bx + dx
                    if px < 0 or px + self.block > W:
                        continue
                    sad = 0
                    for yy in range(self.block):
                        rc = cur[by + yy][bx:bx + self.block]
                        rp = prev[py + yy][px:px + self.block]
                        for p, q in zip(rc, rp):
                            sad += abs(p - q)
                        if best_sad is not None and sad >= best_sad:
                            break
                    if best_sad is None or sad < best_sad:
                        best_sad, best = sad, (dx, dy)
                vecs.append((-best[0], -best[1]))  # arah gerak objek
        mags = [math.hypot(dx, dy) for dx, dy in vecs]
        moving = [(dx, dy) for dx, dy in vecs if math.hypot(dx, dy) >= 0.5]
        return {"vectors": vecs,
                "mean_magnitude": round(sum(mags) / len(mags), 3) if mags else 0.0,
                "motion_ratio": round(len(moving) / len(vecs), 3) if vecs else 0.0,
                "dominant_direction": self._direction(moving)}

    @staticmethod
    def _direction(moving: Sequence[Tuple[int, int]]) -> str:
        """Arah dominan dari histogram sudut 8-bin (y positif ke bawah)."""
        if not moving:
            return "statis"
        bins = [0] * 8
        for dx, dy in moving:
            ang = math.atan2(-dy, dx)  # konvensi matematis (atas = +)
            bins[int((ang + math.pi) / (2 * math.pi) * 8) % 8] += 1
        # indeks 0..8 memetakan sudut -π..π; ang=0 (kanan) jatuh di bin 4
        nama = ["kiri", "kiri-bawah", "bawah", "kanan-bawah",
                "kanan", "kanan-atas", "atas", "kiri-atas"]
        return nama[max(range(8), key=lambda k: bins[k])]

    def summarize(self, frames: Sequence[Sequence[Sequence[int]]]) -> List[Dict[str, Any]]:
        """Deret waktu ringkasan gerak antar frame berurutan (Teknik 7.11)."""
        out = []
        for i in range(1, len(frames)):
            st = self.block_match(frames[i - 1], frames[i])
            out.append({"index": i,
                        "mean_magnitude": st["mean_magnitude"],
                        "motion_ratio": st["motion_ratio"],
                        "dominant_direction": st["dominant_direction"]})
        return out

    @staticmethod
    def cv2_flow(prev_rgb, cur_rgb) -> Dict[str, Any]:
        """Jalur OpenCV Farneback (lazy); RuntimeError berisi hint bila cv2 absen."""
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError(
                f"cv2/numpy tidak terpasang ({exc}). Jalankan: "
                "pip install opencv-python-headless numpy") from exc
        p = cv2.cvtColor(np.array(prev_rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        c = cv2.cvtColor(np.array(cur_rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(p, c, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        return {"mean_magnitude": float(mag.mean()),
                "mean_angle_deg": float(math.degrees(float(ang.mean())))}


# ============================ SMOKE ============================

def _smoke() -> List[Tuple[str, bool, str]]:
    """Uji cepat modul ini (murni Python, tanpa dependensi eksternal)."""
    hasil: List[Tuple[str, bool, str]] = []

    def catat(nama: str, fn) -> None:
        try:
            ok, detail = fn()
        except Exception as exc:  # pragma: no cover
            ok, detail = False, f"exception: {exc!r}"
        hasil.append((nama, bool(ok), str(detail)))

    def t_align() -> Tuple[bool, str]:
        transkrip = [{"start": 0.0, "end": 2.0, "text": "halo dunia", "speaker": 0},
                     {"start": 3.0, "end": 5.0, "text": "apa kabar", "speaker": 1}]
        visual = [{"time": 0.5, "kind": "scene", "desc": "wajah muncul"},
                  {"time": 2.6, "kind": "scene", "desc": "papan tulis"},
                  {"time": 3.1, "kind": "slide", "desc": "slide pembuka"}]
        r = AVTimelineAligner(merge_gap=0.3).align(transkrip, visual)
        ok = (len(r["links"]) == 2 and len(r["unmatched_visual"]) == 1
              and r["silence_gaps"] == [(2.0, 3.0, 1.0)]
              and len(r["events"]) == 5
              and all(r["events"][i]["start"] <= r["events"][i + 1]["start"]
                      for i in range(4)))
        return ok, (f"tautan={len(r['links'])} tak-tertaut={len(r['unmatched_visual'])} "
                    f"celah={r['silence_gaps']}")

    def t_chapter() -> Tuple[bool, str]:
        topik = {
            "db": ["database indexing query performa", "database indexing sql tabel",
                   "query performa database sql", "indexing tabel database query"],
            "pol": ["pemilu partai suara kampanye", "pemilu partai politik pemilih",
                    "suara kampanye pemilu partai", "politik pemilih pemilu suara"],
            "masak": ["resep masak bumbu dapur", "resep masak santan ayam",
                      "bumbu dapur resep masak", "masak ayam santan bumbu"],
        }
        segs = []
        t = 0.0
        for blok in (topik["db"], topik["pol"], topik["masak"]):
            for teks in blok:
                segs.append({"start": t, "end": t + 4.0, "text": teks})
                t += 4.0
        bab = ChapterSegmenter(window=2, sim_threshold=0.12, min_chapter=3).segment(segs)
        ok = (len(bab) == 3 and all(b["n_segments"] == 4 for b in bab)
              and all(b["summary"] for b in bab)
              and "database" in bab[0]["keywords"])
        return ok, (f"{len(bab)} bab: {[b['keywords'][:2] for b in bab]}")

    def t_flow() -> Tuple[bool, str]:
        def buat_frame(x: int) -> List[List[int]]:
            return [[220 if (x <= cx < x + 10 and 11 <= cy < 21) else 10
                     for cx in range(32)] for cy in range(32)]
        frames = [buat_frame(6 + 4 * k) for k in range(4)]  # kotak bergerak ke kanan
        seri = OpticalFlowSummarizer(block=8, search=5).summarize(frames)
        ok = (len(seri) == 3
              and all(s["dominant_direction"] == "kanan" for s in seri)
              and all(0.2 < s["mean_magnitude"] < 4.5 for s in seri)
              and all(0.05 < s["motion_ratio"] < 0.7 for s in seri))
        return ok, (f"arah={seri[0]['dominant_direction']} "
                    f"magnitudo={seri[0]['mean_magnitude']} rasio={seri[0]['motion_ratio']}")

    def t_cv2_fallback() -> Tuple[bool, str]:
        try:
            import cv2  # noqa: F401 — cek keberadaan saja
            return True, "cv2 terpasang — jalur Farneback aktif"
        except ImportError:
            try:
                OpticalFlowSummarizer.cv2_flow([[[0, 0, 0]]], [[[0, 0, 0]]])
                return False, "seharusnya RuntimeError"
            except RuntimeError as exc:
                return ("pip install opencv-python-headless" in str(exc)), "hint pip tersedia"

    catat("timeline.AVTimelineAligner", t_align)
    catat("timeline.ChapterSegmenter", t_chapter)
    catat("timeline.OpticalFlowSummarizer", t_flow)
    catat("timeline.OpticalFlowSummarizer.cv2_fallback", t_cv2_fallback)
    return hasil

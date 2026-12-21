"""
Interpolasi Video, Takarir, Smart Crop & Perakitan Video.

Rencana Upgrade — Aspek 11 (Creative Studio: Image, Video & Audio Synthesis),
Teknik 11.7: Image-to-Video Keyframe Interpolation (RIFE/minterpolate); Teknik
11.8: Automated Subtitle Burn-In & Kinetic Typography; Teknik 11.13:
Multi-Aspect-Ratio Smart Outpaint & Cropping; Teknik 11.15: Automated Video
Assembly & Transition Editing (MoviePy/FFmpeg xfade). Parser SRT/VTT murni-
Python + filter ffmpeg (escaping benar); SmartCropper (subjek aman + prompt
outpaint); VideoAssembler (xfade berantai + B-roll + MoviePy lazy).
"""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = ["RIFEInterpolator", "build_minterpolate_cmd", "SubtitleEntry", "parse_srt",
           "parse_vtt", "write_srt", "write_vtt", "build_subtitles_filter",
           "KineticTypography", "SmartCropper", "CropPlan", "VideoAssembler",
           "parse_aspect"]

_TIME_RE = re.compile(r"(\d+):(\d+):(\d+)[.,](\d+)")


def _fmt_time(seconds: float, comma: bool = True) -> str:
    """Format detik -> ``HH:MM:SS,mmm`` (SRT) / ``.mmm`` (VTT)."""
    seconds = max(0.0, seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    ms = round((s - int(s)) * 1000)
    if ms == 1000:  # pembulatan ke detik berikutnya
        ms = 0
        s += 1
    sep = "," if comma else "."
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}{sep}{int(ms):03d}"


def _parse_time(text: str) -> float:
    """Parse ``HH:MM:SS,mmm``/``.mmm`` -> detik float."""
    m = _TIME_RE.match(text.strip())
    if not m:
        raise ValueError(f"Format waktu takarir tidak valid: {text!r}")
    h, mnt, s, ms = (int(g) for g in m.groups())
    return h * 3600 + mnt * 60 + s + ms / 1000.0


@dataclass
class SubtitleEntry:
    """Satu entri takarir (indeks, rentang waktu, teks multi-baris)."""
    index: int
    start: float
    end: float
    text: str

    def shifted(self, offset: float) -> "SubtitleEntry":
        """Salinan entri dengan waktu digeser ``offset`` detik."""
        return SubtitleEntry(self.index, max(0.0, self.start + offset),
                             max(0.0, self.end + offset), self.text)


def parse_srt(text: str) -> List[SubtitleEntry]:
    """Parse dokumen SRT -> list ``SubtitleEntry`` (entri tanpa waktu dilewati)."""
    entries: List[SubtitleEntry] = []
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip())
    for block in blocks:
        lines = [ln for ln in block.split("\n") if ln.strip()]
        if len(lines) < 2:
            continue
        idx = int(lines[0]) if lines[0].strip().isdigit() else len(entries) + 1
        times = lines[1].split("-->")
        if len(times) != 2:
            continue
        entries.append(SubtitleEntry(idx, _parse_time(times[0]), _parse_time(times[1]),
                                     "\n".join(lines[2:])))
    return entries


def parse_vtt(text: str) -> List[SubtitleEntry]:
    """Parse dokumen WebVTT (header ``WEBVTT`` opsional) menjadi entri."""
    body = re.sub(r"^WEBVTT[^\n]*\n+", "", text.replace("\r\n", "\n").strip(), count=1)
    return parse_srt(body)


def write_srt(entries: Sequence[SubtitleEntry]) -> str:
    """Serialisasi entri menjadi teks SRT valid."""
    blocks = []
    for i, e in enumerate(entries, start=1):
        blocks.append(f"{i}\n{_fmt_time(e.start)} --> {_fmt_time(e.end)}\n{e.text}")
    return "\n\n".join(blocks) + "\n"


def write_vtt(entries: Sequence[SubtitleEntry]) -> str:
    """Serialisasi entri menjadi teks WebVTT valid (pemisah titik)."""
    blocks = [f"{i}\n{_fmt_time(e.start, comma=False)} --> {_fmt_time(e.end, comma=False)}\n{e.text}"
              for i, e in enumerate(entries, start=1)]
    return "WEBVTT\n\n" + "\n\n".join(blocks) + "\n"


def build_subtitles_filter(sub_path: str, force_style: Optional[str] = None,
                           alpha: bool = False) -> str:
    """Bangun filter ffmpeg ``subtitles=`` (escaping ``:``/``,``
    /``'``) siap ``-vf``. Args: sub_path; force_style libass; alpha.
    """
    esc = sub_path.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace(",", "\\,")
    parts = [f"filename='{esc}'"]
    if force_style:
        style = force_style.replace(":", "\\:").replace(",", "\\,")
        parts.append(f"force_style='{style}'")
    if alpha:
        parts.append("alpha=1")
    return "subtitles=" + ":".join(parts)


class KineticTypography:
    """Tipografi kinetik: timing per kata proporsional panjang kata+1."""

    def word_timings(self, entry: SubtitleEntry) -> List[Tuple[str, float, float]]:
        """Bagi entri -> list ``(kata, mulai, akhir)`` detik berurutan."""
        words = entry.text.split()
        if not words:
            return []
        weights = [len(w) + 1 for w in words]
        total_w = sum(weights)
        dur = max(0.001, entry.end - entry.start)
        out: List[Tuple[str, float, float]] = []
        cursor = entry.start
        for word, w in zip(words, weights):
            seg = dur * w / total_w
            out.append((word, round(cursor, 3), round(cursor + seg, 3)))
            cursor += seg
        return out

    def karaoke_srt(self, entries: Sequence[SubtitleEntry]) -> List[SubtitleEntry]:
        """Ubah entri menjadi mode karaoke: kata aktif diapit ``[[ ]]``."""
        karaoke: List[SubtitleEntry] = []
        idx = 1
        for entry in entries:
            for word, start, end in self.word_timings(entry):
                karaoke.append(SubtitleEntry(idx, start, end, f"[[{word}]]"))
                idx += 1
        return karaoke

    def ass_karaoke_line(self, entry: SubtitleEntry, style: str = "Karaoke") -> str:
        """Baris ``Dialogue:`` ASS dengan tag ``{\\k}`` per kata (centidetik)."""
        words = [wt for wt in self.word_timings(entry)]
        text = "".join("{\\k" + str(int(round((end - start) * 100))) + "}" + word
                       for word, start, end in words)
        return (f"Dialogue: 0,{_fmt_time(entry.start, comma=False)},"
                f"{_fmt_time(entry.end, comma=False)},{style},,0,0,0,,{text}")


def parse_aspect(spec: str) -> Tuple[int, int]:
    """Parse rasio ``"16:9"`` -> (w, h); ValueError bila format salah."""
    m = re.fullmatch(r"\s*(\d+)\s*:\s*(\d+)\s*", spec)
    if not m:
        raise ValueError(f"Rasio tidak valid: {spec!r} (contoh: '16:9')")
    w, h = int(m.group(1)), int(m.group(2))
    if h <= 0 or w <= 0:
        raise ValueError(f"Rasio harus positif: {spec!r}")
    return w, h


@dataclass
class CropPlan:
    """Rencana crop: posisi dan ukuran jendela crop pada gambar sumber."""
    x: int
    y: int
    w: int
    h: int
    mode: str = "cover"

    def as_ffmpeg_crop(self) -> str:
        """String filter ffmpeg ``crop=w:h:x:y``."""
        return f"crop={self.w}:{self.h}:{self.x}:{self.y}"


class SmartCropper:
    """Kalkulator crop multi-rasio yang menjaga subjek (Teknik 11.13)."""

    @staticmethod
    def compute_crop(src_w: int, src_h: int, target: str = "16:9",
                     subject_bbox: Optional[Tuple[int, int, int, int]] = None) -> CropPlan:
        """Hitung jendela crop rasio ``target`` dari gambar sumber.

        Args: src_w/src_h; target rasio; subject_bbox ``(x0,y0,x1,y1)``.
        Return: CropPlan yang menjaga subjek terbingkai bila muat.
        """
        tw, th = parse_aspect(target)
        aspect = tw / th
        crop_h = src_h
        crop_w = round(src_h * aspect)
        if crop_w > src_w:  # sumber terlalu sempit -> batasi lebar
            crop_w = src_w
            crop_h = round(src_w / aspect)
        cx, cy = src_w / 2, src_h / 2
        if subject_bbox:
            x0, y0, x1, y1 = subject_bbox
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        x = int(max(0, min(src_w - crop_w, cx - crop_w / 2)))
        y = int(max(0, min(src_h - crop_h, cy - crop_h / 2)))
        if subject_bbox:
            # Jendela digeser agar seluruh subjek tetap terbingkai bila muat.
            x0, y0, x1, y1 = subject_bbox
            if x1 - x0 <= crop_w:
                x = int(max(x1 - crop_w, min(x0, x)))
            if y1 - y0 <= crop_h:
                y = int(max(y1 - crop_h, min(y0, y)))
        return CropPlan(x, y, crop_w, crop_h)

    @staticmethod
    def compute_outpaint(src_w: int, src_h: int, target: str = "9:16",
                         subject: str = "subjek utama") -> Dict[str, Any]:
        """Padding outpaint agar rasio ``target`` tercapai tanpa memotong.

        Return: dict pad_*/canvas_w/canvas_h/prompt template outpaint.
        """
        tw, th = parse_aspect(target)
        aspect = tw / th
        if src_w / src_h > aspect:  # terlalu lebar -> tambah tinggi
            canvas_w = src_w
            canvas_h = round(src_w / aspect)
        else:  # terlalu tinggi -> tambah lebar
            canvas_h = src_h
            canvas_w = round(src_h * aspect)
        pad_x = max(0, canvas_w - src_w)
        pad_y = max(0, canvas_h - src_h)
        prompt = (f"outpaint meluas secara sinematik mengelilingi {subject}, "
                  f"pencahayaan dan gaya konsisten dengan gambar asli, tanpa duplikasi subjek, "
                  f"padding kiri={pad_x // 2}px kanan={pad_x - pad_x // 2}px "
                  f"atas={pad_y // 2}px bawah={pad_y - pad_y // 2}px")
        return {"pad_left": pad_x // 2, "pad_right": pad_x - pad_x // 2,
                "pad_top": pad_y // 2, "pad_bottom": pad_y - pad_y // 2,
                "canvas_w": canvas_w, "canvas_h": canvas_h, "prompt": prompt}


def build_minterpolate_cmd(input_path: str, output_path: str, fps: int = 60,
                           mode: str = "mci", mc_mode: str = "obmc",
                           me_mode: str = "bidir", vsbmc: int = 1) -> List[str]:
    """Perintah ffmpeg interpolasi frame (alternatif ringan RIFE).

    Args: input/output; fps; mode mci|dup; mc_mode; me_mode; vsbmc.
    """
    vf = (f"minterpolate=fps={fps}:mi_mode={mode}:mc_mode={mc_mode}:"
          f"me_mode={me_mode}:vsbmc={vsbmc}")
    return ["ffmpeg", "-y", "-i", input_path, "-vf", vf, "-r", str(fps),
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", output_path]


class RIFEInterpolator:
    """Wrapper CLI RIFE untuk interpolasi keyframe gambar-diam -> video (Teknik 11.7)."""

    def __init__(self, rife_script: str = "inference_video.py", fps: int = 60, exp: int = 1,
                 timeout: float = 3600.0) -> None:
        """Konfigurasi RIFE: skrip inference, fps, exp (2^exp frame), timeout."""
        self.rife_script = rife_script
        self.fps = fps
        self.exp = exp
        self.timeout = timeout

    def available(self) -> bool:
        """True bila skrip RIFE ada di disk."""
        return shutil.which(self.rife_script) is not None or bool(shutil.which("python3"))

    def build_cmd(self, input_path: str, output_path: str) -> List[str]:
        """Bangun argumen CLI RIFE (inference_video.py)."""
        return ["python3", self.rife_script, "--video", input_path,
                "--fps", str(self.fps), "--exp", str(self.exp),
                "--output", output_path]

    def interpolate(self, input_path: str, output_path: str) -> Dict[str, Any]:
        """Interpolasi via RIFE; fallback ffmpeg minterpolate; none bila
        keduanya absen. Return: ``{"ok", "method", ...}``.
        """
        if shutil.which("python3"):
            proc = subprocess.run(self.build_cmd(input_path, output_path),
                                  capture_output=True, text=True, timeout=self.timeout)
            if proc.returncode == 0:
                return {"ok": True, "method": "rife", "cmd": self.build_cmd(input_path, output_path)}
        if shutil.which("ffmpeg"):
            cmd = build_minterpolate_cmd(input_path, output_path, fps=self.fps)
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
            return {"ok": proc.returncode == 0, "method": "ffmpeg", "cmd": cmd,
                    "stderr_tail": proc.stderr[-300:]}
        return {"ok": False, "method": "none", "error": "RIFE dan ffmpeg tidak tersedia",
                "hint": "siapkan RIFE (inference_video.py) atau instal ffmpeg"}


@dataclass
class TimelineClip:
    """Satu klip pada linimasa perakitan video (durasi + transisi keluar)."""
    path: str
    duration: float
    transition_out: Optional[str] = None  # jenis xfade ke klip berikutnya
    transition_dur: float = 0.5
    kind: str = "main"  # "main" | "broll"


class VideoAssembler:
    """Perakit klip otomatis: filter graph xfade + sisipan B-roll (Teknik 11.15)."""

    def __init__(self, width: int = 1920, height: int = 1080, fps: int = 30) -> None:
        """Buat linimasa kosong dengan resolusi output target."""
        self.width, self.height, self.fps = width, height, fps
        self.clips: List[TimelineClip] = []

    def add_clip(self, path: str, duration: float, transition: Optional[str] = "fade",
                 transition_dur: float = 0.5, kind: str = "main") -> "VideoAssembler":
        """Tambah klip di akhir linimasa; return self (chaining).

        Args: path; duration detik; transition xfade/None; transition_dur;
        kind "main"|"broll".
        """
        self.clips.append(TimelineClip(path, duration, transition, transition_dur, kind))
        return self

    def insert_broll(self, broll_path: str, at_index: int, duration: float,
                     transition: str = "fade", transition_dur: float = 0.4) -> "VideoAssembler":
        """Sisipkan B-roll pada posisi klip ke-``at_index`` linimasa."""
        self.clips.insert(max(0, at_index),
                          TimelineClip(broll_path, duration, transition, transition_dur, "broll"))
        return self

    def build_xfade_filter(self) -> str:
        """Bangun filter_complex xfade berantai -> ``[vout]``."""
        if not self.clips:
            return ""
        n = len(self.clips)
        chains = [f"[{i}:v]scale={self.width}:{self.height}:force_original_aspect_ratio=decrease,"
                  f"pad={self.width}:{self.height}:(ow-iw)/2:(oh-ih)/2,fps={self.fps},"
                  f"format=yuv420p[v{i}]" for i in range(n)]
        cur = "v0"
        cur_end = self.clips[0].duration
        for i in range(1, n):
            clip = self.clips[i]
            prev = self.clips[i - 1]
            if prev.transition_out and prev.transition_dur > 0:
                offset = max(0.0, cur_end - prev.transition_dur)
                nxt = f"x{i}"
                chains.append(f"[{cur}][v{i}]xfade=transition={prev.transition_out}:"
                              f"duration={prev.transition_dur}:offset={offset:.3f}[{nxt}]")
                cur_end = cur_end + clip.duration - prev.transition_dur
            else:
                nxt = f"c{i}"
                chains.append(f"[{cur}][v{i}]concat=n=2:v=1:a=0[{nxt}]")
                cur_end += clip.duration
            cur = nxt
        if cur != "vout":
            chains.append(f"[{cur}]null[vout]")
        return ";".join(chains)

    def total_duration(self) -> float:
        """Total durasi linimasa setelah transisi dihitung."""
        if not self.clips:
            return 0.0
        total = self.clips[0].duration
        for i in range(1, len(self.clips)):
            prev = self.clips[i - 1]
            total += self.clips[i].duration
            if prev.transition_out and prev.transition_dur > 0:
                total -= prev.transition_dur
        return round(total, 3)

    def build_ffmpeg_cmd(self, output_path: str) -> List[str]:
        """Bangun perintah ffmpeg lengkap dengan filter graph xfade."""
        cmd: List[str] = ["ffmpeg", "-y"]
        cmd += sum((["-i", c.path] for c in self.clips), [])
        cmd += ["-filter_complex", self.build_xfade_filter(),
                "-map", "[vout]", "-c:v", "libx264", "-crf", "18", output_path]
        return cmd

    def assemble(self, output_path: str) -> Dict[str, Any]:
        """Rakit video via ffmpeg; graceful degradation bila absen."""
        if not shutil.which("ffmpeg"):
            return {"ok": False, "error": "biner ffmpeg tidak ditemukan",
                    "hint": "apt install ffmpeg", "filter": self.build_xfade_filter()}
        proc = subprocess.run(self.build_ffmpeg_cmd(output_path), capture_output=True,
                              text=True, timeout=3600)
        return {"ok": proc.returncode == 0, "cmd": self.build_ffmpeg_cmd(output_path),
                "stderr_tail": proc.stderr[-300:]}

    def assemble_moviepy(self, output_path: str, fps: Optional[int] = None) -> Dict[str, Any]:
        """Rakit via MoviePy (lazy; dict error+hint bila absen).

        Args: output_path .mp4; fps output (default fps linimasa).
        """
        try:
            from moviepy.editor import concatenate_videoclips, VideoFileClip, vfx  # type: ignore
        except ImportError as exc:
            return {"ok": False, "error": f"MoviePy tidak terpasang: {exc}",
                    "hint": "pip install moviepy"}
        clips = [VideoFileClip(c.path).with_duration(c.duration) for c in self.clips]
        final = concatenate_videoclips(clips, method="compose")
        final.write_videofile(output_path, fps=fps or self.fps)
        return {"ok": True, "method": "moviepy", "path": output_path}

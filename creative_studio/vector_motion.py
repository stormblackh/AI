"""
Motion Graphics Programatik: SVG, Manim, & Komposisi MIDI.

Rencana Upgrade — Aspek 11 (Creative Studio: Image, Video & Audio Synthesis),
Teknik 11.4: Programmatic SVG, Manim & Motion Graphics; Teknik 11.14:
Programmatic MIDI & Algorithmic Music Composition. SVGScene: pembangun dokumen
SVG valid (bentuk/gradien/animasi SMIL) via stdlib ElementTree. ManimScene:
generator skrip Manim Community + wrapper render lazy. MidiComposer: penulis
file MIDI standar (MThd/MTrk, stdlib struct) dengan generator melodi skala &
progresi akor deterministik. Output file nyata tanpa dependensi eksternal.
"""
from __future__ import annotations

import shutil
import struct
import subprocess
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["SVGScene", "ManimScene", "MidiComposer", "note_name"]

SVG_NS = "http://www.w3.org/2000/svg"  # namespace default SVG (tanpa prefiks)
ET.register_namespace("", SVG_NS)


def _fmt(value: object) -> str:
    """Format angka SVG ringkas (int tetap, float 3 desimal tanpa nol)."""
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


class SVGScene:
    """Pembangun scene SVG: bentuk, gradien, dan animasi SMIL (lihat metode)."""

    def __init__(self, width: int = 640, height: int = 360, background: str = "#0b1020") -> None:
        """Inisialisasi dokumen SVG; width/height viewBox, background hex/"". """
        self.width, self.height = width, height
        # xmlns default diurus ET.register_namespace("", SVG_NS) di modul.
        self.root = ET.Element(f"{{{SVG_NS}}}svg", {
            "width": str(width), "height": str(height),
            "viewBox": f"0 0 {width} {height}"})
        self.defs = ET.SubElement(self.root, f"{{{SVG_NS}}}defs")
        if background:
            ET.SubElement(self.root, f"{{{SVG_NS}}}rect",
                          {"x": "0", "y": "0", "width": str(width), "height": str(height), "fill": background})
        self._seq = 0

    def _next_id(self, prefix: str) -> str:
        """Hasilkan id elemen unik (``el-1``, ``el-2``, ...)."""
        self._seq += 1
        return f"{prefix}-{self._seq}"

    def _el(self, tag: str, parent: Optional[ET.Element] = None, **attrs: object) -> ET.Element:
        """Buat sub-elemen SVG dengan atribut ter-format."""
        el = ET.SubElement(parent or self.root, f"{{{SVG_NS}}}{tag}",
                           {k: _fmt(v) for k, v in attrs.items() if v is not None})
        return el

    # ------------------------------ Bentuk ------------------------------

    def rect(self, x: float, y: float, w: float, h: float, fill: str = "#ffffff", stroke: str = "none",
             stroke_width: float = 0.0, rx: float = 0.0, opacity: float = 1.0) -> str:
        """Tambah persegi panjang; kembalikan id elemen untuk animasi."""
        eid = self._next_id("rect")
        self._el("rect", id=eid, x=x, y=y, width=w, height=h, fill=fill, stroke=stroke,
                 **{"stroke-width": stroke_width or None, "rx": rx or None, "opacity": opacity})
        return eid

    def circle(self, cx: float, cy: float, r: float, fill: str = "#ffffff", opacity: float = 1.0) -> str:
        """Tambah lingkaran; kembalikan id elemen."""
        eid = self._next_id("circle")
        self._el("circle", id=eid, cx=cx, cy=cy, r=r, fill=fill, opacity=opacity)
        return eid

    def ellipse(self, cx: float, cy: float, rx: float, ry: float, fill: str = "#ffffff") -> str:
        """Tambah elips; kembalikan id elemen."""
        eid = self._next_id("ellipse")
        self._el("ellipse", id=eid, cx=cx, cy=cy, rx=rx, ry=ry, fill=fill)
        return eid

    def line(self, x1: float, y1: float, x2: float, y2: float, stroke: str = "#ffffff",
             stroke_width: float = 2.0) -> str:
        """Tambah garis; kembalikan id elemen."""
        eid = self._next_id("line")
        self._el("line", id=eid, x1=x1, y1=y1, x2=x2, y2=y2, stroke=stroke, **{"stroke-width": stroke_width})
        return eid

    def polyline(self, points: Sequence[Tuple[float, float]], stroke: str = "#7ee787",
                 fill: str = "none", stroke_width: float = 2.0) -> str:
        """Tambah polyline terbuka dari daftar titik (x, y)."""
        eid = self._next_id("polyline")
        pts = " ".join(f"{_fmt(x)},{_fmt(y)}" for x, y in points)
        self._el("polyline", id=eid, points=pts, fill=fill, stroke=stroke, **{"stroke-width": stroke_width})
        return eid

    def polygon(self, points: Sequence[Tuple[float, float]], fill: str = "#ffa657") -> str:
        """Tambah poligon tertutup dari daftar titik (x, y)."""
        eid = self._next_id("polygon")
        pts = " ".join(f"{_fmt(x)},{_fmt(y)}" for x, y in points)
        self._el("polygon", id=eid, points=pts, fill=fill)
        return eid

    def text(self, x: float, y: float, content: str, size: float = 18, fill: str = "#e6edf3",
             weight: str = "normal", anchor: str = "start") -> str:
        """Tambah teks (di-escape otomatis oleh ElementTree)."""
        eid = self._next_id("text")
        el = self._el("text", id=eid, x=x, y=y, fill=fill, **{
            "font-size": size, "font-family": "sans-serif", "font-weight": weight, "text-anchor": anchor})
        el.text = content
        return eid

    def path(self, d: str, fill: str = "none", stroke: str = "#7ee787", stroke_width: float = 2.0) -> str:
        """Tambah path SVG dari string ``d`` (M/L/C/Q/Z)."""
        eid = self._next_id("path")
        self._el("path", id=eid, d=d, fill=fill, stroke=stroke, **{"stroke-width": stroke_width})
        return eid

    # --------------------------- Gradien & animasi ---------------------------

    def linear_gradient(self, gid: str, stops: Sequence[Tuple[float, str, float]]) -> str:
        """Definisikan gradien linear di ``<defs>``; return ``gid``.

        Args: gid dipakai ``fill="url(#gid)"``; stops list ``(offset, warna,
        opacity)``.
        """
        grad = ET.SubElement(self.defs, f"{{{SVG_NS}}}linearGradient", {"id": gid, "x1": "0", "y1": "0",
                                                                        "x2": "1", "y2": "1"})
        for offset, color, opacity in stops:
            ET.SubElement(grad, f"{{{SVG_NS}}}stop", {"offset": _fmt(offset), "stop-color": color,
                                                      "stop-opacity": _fmt(opacity)})
        return gid

    def radial_gradient(self, gid: str, stops: Sequence[Tuple[float, str, float]], cx: float = 0.5,
                        cy: float = 0.5, r: float = 0.6) -> str:
        """Definisikan gradien radial di ``<defs>``; return ``gid``."""
        grad = ET.SubElement(self.defs, f"{{{SVG_NS}}}radialGradient",
                             {"id": gid, "cx": _fmt(cx), "cy": _fmt(cy), "r": _fmt(r)})
        for offset, color, opacity in stops:
            ET.SubElement(grad, f"{{{SVG_NS}}}stop", {"offset": _fmt(offset), "stop-color": color,
                                                      "stop-opacity": _fmt(opacity)})
        return gid

    def animate(self, target_id: str, attribute: str, values: str, dur: str = "2s",
                repeat: str = "indefinite", begin: str = "0s") -> str:
        """Sisipkan ``<animate>`` SMIL pada elemen target.

        Args: target_id dari metode bentuk; attribute dianimasikan; values
        dipisah ``;``; dur/repeat/begin timing SMIL. Return: id animate.
        """
        eid = self._next_id("anim")
        parent = self.root.find(f".//*[@id='{target_id}']")
        if parent is None:
            raise ValueError(f"Elemen target animasi tidak ditemukan: {target_id}")
        ET.SubElement(parent, f"{{{SVG_NS}}}animate", {
            "id": eid, "attributeName": attribute, "values": values, "dur": dur,
            "repeatCount": repeat, "begin": begin})
        return eid

    def animate_transform(self, target_id: str, transform_type: str, values: str,
                          dur: str = "3s", repeat: str = "indefinite") -> str:
        """Sisipkan ``<animateTransform>`` (translate/scale/rotate)."""
        eid = self._next_id("animtf")
        parent = self.root.find(f".//*[@id='{target_id}']")
        if parent is None:
            raise ValueError(f"Elemen target animasi tidak ditemukan: {target_id}")
        ET.SubElement(parent, f"{{{SVG_NS}}}animateTransform", {
            "id": eid, "attributeName": "transform", "type": transform_type,
            "values": values, "dur": dur, "repeatCount": repeat})
        return eid

    def to_xml(self) -> str:
        """Serialisasi scene menjadi string XML lengkap (ter-indent)."""
        ET.indent(self.root, space="  ")
        return ET.tostring(self.root, encoding="unicode")

    def write(self, path: str) -> str:
        """Tulis scene ke file .svg valid (deklarasi XML); return path."""
        ET.indent(self.root, space="  ")
        ET.ElementTree(self.root).write(path, encoding="utf-8", xml_declaration=True)
        return path


class ManimScene:
    """Generator skrip Manim Community (.py) untuk animasi edukatif.

    Skrip berupa teks; render opsional via ``render`` (cek biner lazy).
    """

    def __init__(self, scene_name: str = "KiloScene") -> None:
        """Buat scene kosong dengan nama kelas Manim tertentu.

        Args:
            scene_name: nama kelas scene Manim (identifier Python valid).
        """
        self.scene_name = scene_name
        self._blocks: List[str] = []

    def title(self, text: str) -> "ManimScene":
        """Tambah blok judul besar di tepi atas layar."""
        self._blocks.append(f'        judul = Text("{text}", font_size=48).to_edge(UP)\n'
                            f"        self.play(Write(judul))\n        self.wait(0.5)")
        return self

    def bullet_list(self, items: Sequence[str]) -> "ManimScene":
        """Tambah blok daftar poin yang muncul berurutan."""
        entries = ",\n            ".join(f'Text("- {item}", font_size=28)' for item in items)
        self._blocks.append("        poin = VGroup(\n            " + entries + "\n        ).arrange(DOWN, aligned_edge=LEFT)"
                            "\n        self.play(LaggedStart(*[FadeIn(p) for p in poin], lag_ratio=0.25))"
                            "\n        self.wait(1)")
        return self

    def formula(self, latex: str) -> "ManimScene":
        """Tambah blok formula LaTeX (MathTex) di paruh atas."""
        self._blocks.append(f"        rumus = MathTex(r{latex!r}).shift(UP * 0.5)\n"
                            f"        self.play(FadeIn(rumus))\n        self.wait(1)")
        return self

    def code_block(self, code: str, language: str = "python") -> "ManimScene":
        """Tambah blok kode tersintaks (mobject Code)."""
        self._blocks.append(f'        kode = Code(code={code!r}, language="{language}", font_size=20)\n'
                            f"        self.play(FadeIn(kode))\n        self.wait(1)")
        return self

    def highlight(self, index: int = 0, color: str = "YELLOW") -> "ManimScene":
        """Sorot poin ke-``index`` dengan lingkaran berwarna."""
        self._blocks.append(f"        kotak = SurroundingRectangle(poin[{index}], color={color})\n"
                            f"        self.play(Create(kotak))\n        self.wait(1)\n"
                            f"        self.play(FadeOut(kotak))")
        return self

    def transition(self, kind: str = "FadeOut") -> "ManimScene":
        """Tambah transisi keluar seluruh mobject (FadeOut/Clear/dsb.)."""
        self._blocks.append(f"        self.play({kind}(*self.mobjects))")
        return self

    def build_script(self) -> str:
        """Rakit skrip Manim lengkap (kelas scene + ``construct``)."""
        body = "\n\n".join(self._blocks) or "        pass  # scene kosong"
        return (
            '"""Skrip Manim dihasilkan otomatis oleh creative_studio (Teknik 11.4).\n\n'
            f"Render: manim -qm {self.scene_name} file_ini.py\n"
            '"""\n'
            "from manim import *\n\n\n"
            f"class {self.scene_name}(Scene):\n"
            "    def construct(self):\n"
            f"{body}\n"
        )

    def write_script(self, path: str) -> str:
        """Tulis skrip Manim ke file .py; kembalikan path."""
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.build_script())
        return path

    def render(self, script_path: str, quality: str = "m", output_dir: str = "media") -> Dict[str, object]:
        """Render skrip via biner ``manim`` (lazy, graceful degradation).

        Args: script_path hasil ``write_script``; quality l/m/h; output_dir
        media. Return: ``{"ok", "cmd"}`` atau ``{"ok": False, "error","hint"}``.
        """
        exe = shutil.which("manim")
        if not exe:
            return {"ok": False, "error": "biner manim tidak ditemukan",
                    "hint": "pip install manim"}
        cmd = [exe, f"-q{quality}", "--media_dir", output_dir, script_path, self.scene_name]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        return {"ok": proc.returncode == 0, "cmd": cmd, "stderr": proc.stderr[-2000:]}


def note_name(midi: int) -> str:
    """Konversi nomor MIDI ke nama notasi (mis. 60 -> ``C4``)."""
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    return f"{names[midi % 12]}{midi // 12 - 1}"


class MidiComposer:
    """Komposer & penulis file MIDI standar (format 0) murni-stdlib.

    Generator: melodi skala mayor/minor/pentatonik + progresi akor
    (pop I-V-vi-IV, senandung I-vi-IV-V, epik) dengan RNG deterministik.
    """

    SCALES: Dict[str, Sequence[int]] = {
        "major": (0, 2, 4, 5, 7, 9, 11),
        "minor": (0, 2, 3, 5, 7, 8, 10),
        "pentatonic": (0, 3, 5, 7, 10),
    }
    PROGRESSIONS: Dict[str, Sequence[int]] = {
        "pop": (0, 4, 5, 3),        # I V vi IV
        "senandung": (0, 5, 3, 4),  # I vi IV V
        "epik": (0, 3, 4, 3),       # I IV V IV
    }
    TICKS_PER_BEAT = 480

    def __init__(self, bpm: int = 100, seed: Optional[int] = None) -> None:
        """Buat komposer dengan tempo (bpm) dan seed RNG melodi."""
        self.bpm = bpm
        self.seed = seed

    note_name = staticmethod(note_name)  # delegasi ke fungsi modul

    @staticmethod
    def _vlq(value: int) -> bytes:
        """Encode nilai sebagai MIDI variable-length quantity (non-negatif)."""
        if value < 0:
            raise ValueError("VLQ tidak mendukung nilai negatif")
        buf = [value & 0x7F]
        value >>= 7
        while value:
            buf.append((value & 0x7F) | 0x80)
            value >>= 7
        return bytes(reversed(buf))

    def compose_melody(self, root: int = 60, scale: str = "minor", bars: int = 8,
                       steps_per_beat: int = 2) -> List[Tuple[int, int, int]]:
        """Generate melodi deterministik pada skala tertentu.

        Args: root MIDI dasar; scale major|minor|pentatonic; bars birama 4/4;
        steps_per_beat resolusi (2=not kedelapan). Return: list ``(pitch,
        start_step, durasi_step)``.
        """
        import random as _random
        rng = _random.Random(f"melodi:{self.seed}:{root}:{scale}:{bars}")
        steps = self.SCALES[scale]
        total = bars * 4 * steps_per_beat
        notes: List[Tuple[int, int, int]] = []
        pos = 0
        while pos < total:
            dur = rng.choice((1, 1, 2, 2, steps_per_beat))
            dur = min(dur, total - pos)
            degree = rng.randrange(len(steps) * 2)  # dua oktaf
            octave, idx = divmod(degree, len(steps))
            pitch = root + steps[idx] + 12 * octave
            if rng.random() > 0.12:  # sedikit rest agar musikal
                notes.append((pitch, pos, dur))
            pos += dur
        return notes

    def compose_progression(self, root: int = 48, progression: str = "pop",
                            bars: int = 8) -> List[Tuple[List[int], int, int]]:
        """Generate progresi akor triad per birama dari derajat diatonik.

        Args: root akor I; progression kunci PROGRESSIONS; bars birama.
        Return: list ``(triad_pitch, start_beat, durasi_beat)``.
        """
        prog = self.PROGRESSIONS[progression]

        def degree_pitch(degree: int) -> int:
            """Pitch skala mayor untuk derajat diatonik tertentu (>= 0)."""
            steps = self.SCALES["major"]
            return root + steps[degree % 7] + 12 * (degree // 7)

        chords: List[Tuple[List[int], int, int]] = []
        for bar in range(bars):
            degree = prog[bar % len(prog)]
            triad = [degree_pitch(degree), degree_pitch(degree + 2), degree_pitch(degree + 4)]
            chords.append((triad, bar * 4, 4))
        return chords

    def write_midi(self, path: str, melody: Optional[Sequence[Tuple[int, int, int]]] = None,
                   chords: Optional[Sequence[Tuple[List[int], int, int]]] = None,
                   program: int = 0, steps_per_beat: int = 2) -> bytes:
        """Tulis file MIDI (MThd + MTrk) dari melodi dan/atau akor.

        Args: path output .mid; melody dari ``compose_melody``; chords dari
        ``compose_progression``; program General MIDI; steps_per_beat skala
        waktu melodi. Return: bytes MIDI yang juga ditulis ke path.
        """
        events: List[Tuple[int, int, bytes]] = []  # (tick, urutan_prioritas, data tanpa delta)
        micros = round(60_000_000 / self.bpm)
        events.append((0, 0, b"\xff\x51\x03" + struct.pack(">I", micros)[1:]))  # Set Tempo
        events.append((0, 1, b"\xc0" + bytes((program & 0x7F,))))  # Program Change
        melody = melody if melody is not None else self.compose_melody()
        for pitch, start, dur in melody:
            on_tick = int(start * self.TICKS_PER_BEAT / steps_per_beat)
            off_tick = int((start + max(1, dur - 0)) * self.TICKS_PER_BEAT / steps_per_beat) - 8
            events.append((on_tick, 2, bytes((0x90, pitch & 0x7F, 92))))
            events.append((max(on_tick + 8, off_tick), 1, bytes((0x80, pitch & 0x7F, 0))))
        for chord, start_beat, dur_beat in chords or []:
            on_tick = start_beat * self.TICKS_PER_BEAT
            for pitch in chord:
                events.append((on_tick, 2, bytes((0x90, pitch & 0x7F, 64))))
                events.append(((start_beat + dur_beat) * self.TICKS_PER_BEAT, 1, bytes((0x80, pitch & 0x7F, 0))))
        events.sort(key=lambda ev: (ev[0], ev[1]))
        track = bytearray()
        last = 0
        for tick, _prio, data in events:
            track.extend(self._vlq(tick - last))
            track.extend(data)
            last = tick
        track.extend(b"\x00\xff\x2f\x00")  # End of Track
        header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, self.TICKS_PER_BEAT)
        blob = header + b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
        with open(path, "wb") as fh:
            fh.write(blob)
        return blob

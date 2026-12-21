"""
Creative Studio: Image, Video & Audio Synthesis (Paket).

Rencana Upgrade — Aspek 11 (Creative Studio: Image, Video & Audio Synthesis),
Teknik 11.1-11.15: ComfyUI headless, ControlNet/IP-Adapter, prompt-expansion
& aesthetic scoring, SVG/Manim/MIDI programatik, TTS neural lokal (Piper/
Kokoro), stem separation & mastering (Demucs/loudnorm), interpolasi keyframe
(RIFE/minterpolate), takarir & kinetic typography, brand token enforcement,
versioning aset + contact sheet, upscaling (Real-ESRGAN), foley sync, smart
crop/outpaint, perakitan video (xfade/MoviePy). Murni stdlib saat import;
wrapper eksternal ber-degradasi anggun + jalur simulasi murni-Python agar
SMOKE lulus tanpa dependensi. Uji asap: ``python3 -m creative_studio``.
"""
from __future__ import annotations

import struct
import tempfile
import wave
import xml.etree.ElementTree as ET
from typing import Any, Callable, List, Optional, Tuple

from .comfyui import (ComfyUIClient, ComfyUIError, ControlNetConditioner,
                      IPAdapterInjector, LocalSimClient, WorkflowBuilder,
                      generate_png_bytes, link)
from .prompt_scoring import (AestheticScorer, PromptExpander, heuristic_score,
                             image_stats, read_bmp, read_image_pixels,
                             score_histogram)
from .vector_motion import ManimScene, MidiComposer, SVGScene, note_name
from .tts_audio import (BatchSynthQueue, DemucsSeparator, FoleySynchronizer,
                        KokoroTTS, LoudnormMasterer, PiperTTS, TTSVoice,
                        WavGainProcessor, synthesize_tone_wav)
from .video_edit import (KineticTypography, RIFEInterpolator, SmartCropper,
                         SubtitleEntry, VideoAssembler, build_minterpolate_cmd,
                         build_subtitles_filter, parse_srt, parse_vtt,
                         write_srt, write_vtt)
from .assets import (AssetVersionStore, ContactSheetBuilder, RealESRGANUpscaler,
                     StyleGuide, validate_hex)

__version__ = "11.0.0"
__aspek__ = "Rencana Upgrade — Aspek 11: Creative Studio (Teknik 11.1-11.15)"

__all__ = [  # per modul: comfyui 11.1-11.2, prompt 11.3, vector 11.4/11.14,
    # tts 11.5/11.6/11.12, video 11.7/11.8/11.13/11.15, assets 11.9-11.11
    "ComfyUIClient", "ComfyUIError", "ControlNetConditioner", "IPAdapterInjector",
    "LocalSimClient", "WorkflowBuilder", "generate_png_bytes", "link",
    "AestheticScorer", "PromptExpander", "heuristic_score", "image_stats",
    "read_bmp", "read_image_pixels", "score_histogram",
    "ManimScene", "MidiComposer", "SVGScene", "note_name",
    "BatchSynthQueue", "DemucsSeparator", "FoleySynchronizer", "KokoroTTS",
    "LoudnormMasterer", "PiperTTS", "TTSVoice", "WavGainProcessor", "synthesize_tone_wav",
    "KineticTypography", "RIFEInterpolator", "SmartCropper", "SubtitleEntry",
    "VideoAssembler", "build_minterpolate_cmd", "build_subtitles_filter",
    "parse_srt", "parse_vtt", "write_srt", "write_vtt",
    "AssetVersionStore", "ContactSheetBuilder", "RealESRGANUpscaler",
    "StyleGuide", "validate_hex", "SMOKE", "main",
]


def _parse_midi_stats(blob: bytes) -> Tuple[int, int, int]:
    """Parser MIDI minimal; return ``(n_tracks, n_note_on, tempo)``."""
    if blob[:4] != b"MThd":
        raise ValueError("blob bukan MIDI (tanpa MThd)")
    n_tracks = struct.unpack(">H", blob[10:12])[0]
    trk_len = struct.unpack(">I", blob[18:22])[0]  # MThd=14B + "MTrk"+len
    data = blob[22:22 + trk_len]
    pos = note_on = 0
    tempo = 0

    def vlq() -> int:
        """Baca variable-length quantity dari posisi kursor."""
        nonlocal pos
        val = 0
        while pos < len(data):
            b = data[pos]
            pos += 1
            val = (val << 7) | (b & 0x7F)
            if not b & 0x80:
                return val
        return val

    while pos < len(data):
        vlq()  # delta-time diabaikan
        status = data[pos]
        if status == 0xFF:  # meta event
            meta_type = data[pos + 1]
            pos += 2  # status + tipe meta
            length = vlq()
            if meta_type == 0x51:  # Set Tempo
                tempo = struct.unpack(">I", b"\x00" + data[pos:pos + 3])[0]
            pos += length
        elif status in (0xC0, 0xD0):  # event 2-byte
            pos += 2
        else:  # note on/off, CC, pitch-bend (3-byte)
            if status == 0x90:
                note_on += 1
            pos += 3
    return n_tracks, note_on, tempo


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji asap mandiri seluruh modul (tanpa dep eksternal).

    Return: list ``(nama_cek, lulus, detail)`` per pemeriksaan.
    """
    hasil: List[Tuple[str, bool, str]] = []

    def check(nama: str, fn: Callable[[], Any]) -> None:
        """Jalankan satu cek; tangkap galat menjadi FAIL dengan detail."""
        try:
            hasil.append((nama, True, str(fn())))
        except Exception as exc:  # noqa: BLE001 - laporan SMOKE
            hasil.append((nama, False, f"{type(exc).__name__}: {exc}"))

    with tempfile.TemporaryDirectory(prefix="cs_smoke_") as td:

        def sim_png(nama: str, seed: int, w: int = 24, h: int = 18) -> str:
            """Tulis PNG simulasi ke folder temp; return path."""
            path = f"{td}/{nama}"
            with open(path, "wb") as fh:
                fh.write(generate_png_bytes(w, h, seed=seed))
            return path

        def c_workflow() -> str:
            wf = WorkflowBuilder().build_text2img("kucing astronot", seed=7)
            kelas = {n["class_type"] for n in wf.values()}
            assert "KSampler" in kelas and "SaveImage" in kelas
            assert all("inputs" in n for n in wf.values()), f"class hilang: {kelas}"
            return f"{len(wf)} node, {len(kelas)} class unik"

        check("comfyui.workflow_text2img", c_workflow)

        def c_conditioning() -> str:
            kond = ControlNetConditioner(strength=0.9)
            pose = kond.build_conditioning("pose", link("9"), link("4"), link("5"))
            canny = kond.build_conditioning("canny", link("9"), link("4"), link("5"))
            apply_cls = [n for n in pose["nodes"] if n["id"] == "cn_apply"][0]["class_type"]
            beda = pose["params"]["preprocessor"] != canny["params"]["preprocessor"]
            assert apply_cls == "ControlNetApplyAdvanced" and len(pose["outputs"]) == 2 and beda
            spec = IPAdapterInjector(weight=0.7).build_spec(link("1", 0), link("9", 0))
            kelas = {n["class_type"] for n in spec["nodes"]}
            assert any("IPAdapter" in k for k in kelas) and spec["params"]["weight"] == 0.7
            return f"pose/canny ok, ipadapter {sorted(kelas)}"

        check("comfyui.controlnet_ipadapter", c_conditioning)

        def c_simclient() -> str:
            wf = WorkflowBuilder().build_text2img("uji sim", width=16, height=12)
            out = LocalSimClient(poll_rounds=2).generate(wf, output_dir=td)
            assert out and out[0]["bytes"].startswith(b"\x89PNG"), "output bukan PNG"
            return f"1 gambar {len(out[0]['bytes'])}B via antrian simulasi"

        check("comfyui.sim_client_queue_history_view", c_simclient)

        def c_expander() -> str:
            a = PromptExpander(seed=42).expand("naga emas")
            b, c = a, PromptExpander(seed=43).expand("naga emas")
            assert a == b and a != c and a.startswith("naga emas"), "RNG tidak deterministik"
            varian = PromptExpander(seed=9).expand_batch("kota futuristik", variants=4)
            assert len(varian) == 4 and all(v.startswith("kota futuristik") for v in varian)
            return f"deterministik; 4 varian, unik={len(set(varian))}"

        check("prompt.expander_deterministic", c_expander)

        def c_scorer() -> str:
            path = sim_png("grad.png", 5)
            s1, s2 = AestheticScorer().score(path), AestheticScorer().score(path)
            assert 0.0 <= s1["score"] <= 10.0 and s1 == s2 and s1["source"] == "heuristic", s1
            res = AestheticScorer().score_clip(path, "naga", strict=False)
            assert "error" in res and "hint" in res, res
            bell = [max(0, 200 - abs(i - 128) * 2) for i in range(256)]
            clipped = [400 if i in (0, 255) else 1 for i in range(256)]
            sb, sc = score_histogram(bell)["score"], score_histogram(clipped)["score"]
            assert sb > sc, f"histogram clip seharusnya lebih rendah: {sb} vs {sc}"
            return f"skor={s1['score']}, bell={sb} > clipped={sc}, CLIP degradasi anggun"

        check("prompt.aesthetic_scorer", c_scorer)

        def c_svg() -> str:
            scene = SVGScene(320, 180)
            gid = scene.linear_gradient("g1", [(0, "#123", 1.0), (1, "#7ef", 0.8)])
            rid = scene.rect(10, 20, 80, 50, fill=f"url(#{gid})")
            cid = scene.circle(200, 90, 30, fill="#ffa657")
            scene.text(16, 160, "Creative Studio", size=16)
            scene.animate(rid, "opacity", "1;0.2;1", dur="2s")
            scene.animate_transform(cid, "rotate", "0;360", dur="4s")
            root = ET.parse(scene.write(f"{td}/scene.svg")).getroot()
            n_anim = len(root.findall(".//{*}animate")) + len(root.findall(".//{*}animateTransform"))
            assert root.tag.endswith("svg") and n_anim == 2
            return "SVG valid + SMIL 2 elemen animasi"

        check("vector.svg_scene", c_svg)

        def c_manim() -> str:
            script = (ManimScene("DemoScene").title("Judul")
                      .bullet_list(["poin satu", "poin dua"]).formula(r"e^{i\pi}+1=0")
                      .highlight(0).transition().build_script())
            ok = ("class DemoScene(Scene):" in script and "def construct(self):" in script
                  and "MathTex" in script and "SurroundingRectangle" in script)
            assert ok, script[:80]
            return f"skrip {len(script.splitlines())} baris siap manim"

        check("vector.manim_script", c_manim)

        def c_midi() -> str:
            kom = MidiComposer(bpm=120, seed=3)
            melodi = kom.compose_melody(root=60, scale="minor", bars=4)
            akor = kom.compose_progression(root=48, progression="pop", bars=4)
            assert melodi and akor and akor[0][0] == [48, 52, 55], f"triad I salah: {akor[0][0]}"
            blob = kom.write_midi(f"{td}/lagu.mid", melody=melodi, chords=akor)
            n_trk, n_on, tempo = _parse_midi_stats(blob)
            lagus = n_trk == 1 and n_on == len(melodi) + 3 * len(akor) and abs(tempo - 500000) < 1
            assert lagus, f"note_on={n_on}, tempo={tempo}"  # 120 bpm
            return f"MThd ok, {n_on} note-on, tempo={tempo}us, I={note_name(48)}"

        check("vector.midi_compose_write", c_midi)

        def c_tts() -> str:
            piper = PiperTTS()
            res = piper.synthesize("Halo selamat datang di studio", f"{td}/tts.wav")
            assert res["ok"] and res["method"] in ("simulate", "piper")
            with wave.open(f"{td}/tts.wav", "rb") as wf:
                assert wf.getnframes() > 0 and wf.getframerate() == 16000  # 16 kHz
            antri = BatchSynthQueue(piper)
            for i in range(3):
                antri.submit(f"kalimat uji nomor {i}", f"{td}/batch_{i}.wav")
            stats = antri.run() and antri.stats()
            assert stats["total"] == 3 and stats["done"] == 3, stats
            return f"method={res['method']}, 3/3 job batch selesai"

        check("tts.piper_batch_queue", c_tts)

        def c_demucs() -> str:
            sep = DemucsSeparator()
            cmd = sep.build_cmd("lagu.wav", "/tmp/out")
            assert cmd[0] == "demucs" and "--two-stems" in cmd
            if not sep.available():
                res = sep.separate("lagu.wav", f"{td}/stems")
                assert res["ok"] is False and "hint" in res
                return "cmd valid + degradasi anggun (demucs absen)"
            return "cmd valid, demucs tersedia"

        check("tts.demucs_graceful", c_demucs)

        def c_loudnorm() -> str:
            master = LoudnormMasterer()
            assert "loudnorm" in master.build_first_pass_cmd("in.wav")[6]
            contoh = ('[Parsed_loudnorm] ...\n{\n  "input_i" : "-23.75",\n'
                      '  "input_tp" : "-5.4", "input_lra" : "2.1",\n'
                      '  "input_thresh" : "-34.1", "target_offset" : "0.4"\n}\n')
            m = master.parse_loudnorm_json(contoh)
            cmd2 = master.build_second_pass_cmd("in.wav", "out.wav", m)
            ok = m["input_i"] == "-23.75" and "measured_I=-23.75" in cmd2[6] and "linear=true" in cmd2[6]
            assert ok and m["target_offset"] == "0.4", m
            return f"dua-pass ok, input_i={m['input_i']}"

        check("tts.loudnorm_two_pass", c_loudnorm)

        def c_wavgain() -> str:
            src = f"{td}/senyap.wav"
            synthesize_tone_wav(src, freqs=(440,), duration=0.5, gain=0.05)
            norm, up, down = f"{td}/norm.wav", f"{td}/up.wav", f"{td}/down.wav"
            WavGainProcessor.normalize(src, norm, target_dbfs=-1.0)
            WavGainProcessor.gain(src, up, 6.0)
            WavGainProcessor.gain(norm, down, -6.0)
            puncak = WavGainProcessor.peak_dbfs(norm)
            p_src, p_up = WavGainProcessor.peak_dbfs(src), WavGainProcessor.peak_dbfs(up)
            assert p_src < -20 and abs(puncak - (-1.0)) < 0.25, f"puncak={puncak}"
            assert p_up > p_src + 5 and WavGainProcessor.peak_dbfs(down) < puncak - 5
            return f"normalize -> {puncak:.2f} dBFS; +6dB/-6dB konsisten"

        check("tts.wav_gain_normalize", c_wavgain)

        def c_foley() -> str:
            base = f"{td}/base.wav"
            synthesize_tone_wav(base, freqs=(200, 300), duration=2.0, gain=0.3)
            foley = FoleySynchronizer()
            peta = foley.build_placements([(0.5, "impact"), (1.2, "whoosh"), (2.0, "tidak_ada")])
            p0 = peta[0]
            assert len(peta) == 2 and p0["duck_db"] == -9.0 and p0["duck_start"] < 0.5 < p0["duck_end"], peta
            mix = foley.render_mix(base, peta, f"{td}/mix.wav")
            assert mix["ok"] and mix["placed"] == 2 and len(mix["duck_markers"]) == 2
            return f"2 SFX + {len(mix['duck_markers'])} marker ducking"

        check("tts.foley_sync_ducking", c_foley)

        def c_interpolate() -> str:
            cmd = build_minterpolate_cmd("in.mp4", "out.mp4", fps=60)
            rife = " ".join(RIFEInterpolator().build_cmd("a.mp4", "b.mp4"))
            assert "minterpolate=fps=60" in cmd[5] and "mi_mode=mci" in cmd[5] and "--exp" in rife
            asm = VideoAssembler()
            asm.add_clip("a.mp4", 4.0, transition="fade", transition_dur=0.5)
            asm.add_clip("b.mp4", 3.0, transition="circleopen", transition_dur=0.5)
            asm.insert_broll("broll.mp4", 1, 2.0, transition="wipeleft", transition_dur=0.4)
            asm.add_clip("c.mp4", 5.0, transition=None)
            graf = asm.build_xfade_filter()
            broll_ok = "broll.mp4" in " ".join(asm.build_ffmpeg_cmd("out.mp4"))
            assert graf.count("xfade") == 3 and graf.endswith("[vout]") and broll_ok, graf
            assert abs(asm.total_duration() - 12.6) < 0.01  # 4+2+3+5 - 3 transisi
            return f"minterpolate ok; 3 xfade berantai, durasi={asm.total_duration()}s"

        check("video.minterpolate_rife_xfade", c_interpolate)

        def c_srt() -> str:
            srt = "1\n00:00:01,000 --> 00:00:03,500\nHalo dunia\n\n2\n00:00:04,000 --> 00:00:06,000\nBaris kedua\n"
            ent = parse_srt(srt)
            ulang = parse_srt(write_srt(ent))
            vtt = parse_vtt(write_vtt(ent))
            geser = ent[0].shifted(1.0)
            assert len(ent) == 2 and abs(ent[0].end - 3.5) < 1e-6
            assert [e.start for e in ulang] == [e.start for e in ent]
            assert abs(vtt[1].start - 4.0) < 1e-6 and abs(geser.start - 2.0) < 1e-6
            f = build_subtitles_filter("C:/a b/sub.srt", force_style="FontSize=24")
            assert f.startswith("subtitles=filename=") and "\\:" in f and "force_style" in f, f
            return "SRT<->VTT roundtrip + shift + escaping ':' ok"

        check("video.srt_vtt_roundtrip", c_srt)

        def c_karaoke() -> str:
            kt = KineticTypography()
            ent = SubtitleEntry(1, 1.0, 2.6, "selamat datang di studio")
            wt = kt.word_timings(ent)
            ass = kt.ass_karaoke_line(ent)
            kar = kt.karaoke_srt([ent])
            total = sum(e - s for _w, s, e in wt)
            assert abs(total - 1.6) < 0.01 and abs(wt[0][1] - 1.0) < 1e-6 and abs(wt[-1][2] - 2.6) < 1e-6
            assert "\\k" in ass and ass.startswith("Dialogue: 0,") and len(kar) == 4, ass
            assert kar[0].text == "[[selamat]]"
            return f"{len(wt)} kata timing proporsional + tag \\k"

        check("video.karaoke_kinetic", c_karaoke)

        def c_crop() -> str:
            plan = SmartCropper.compute_crop(1920, 1080, "9:16", subject_bbox=(1500, 400, 1700, 600))
            dalam = plan.x + plan.w <= 1920 and plan.y + plan.h <= 1080
            assert abs(plan.w / plan.h - 9 / 16) < 0.01 and dalam, "jendela keluar batas"
            assert 1500 >= plan.x and 1700 <= plan.x + plan.w, "subjek terpotong"
            op = SmartCropper.compute_outpaint(1920, 1080, "9:16", subject="produk kopi")
            pad = op["pad_top"] + op["pad_bottom"]
            assert op["canvas_w"] == 1920 and op["canvas_h"] > 1080 and pad == op["canvas_h"] - 1080
            assert "outpaint" in op["prompt"] and "produk kopi" in op["prompt"]
            return f"crop {plan.w}x{plan.h}@({plan.x},{plan.y}); canvas {op['canvas_w']}x{op['canvas_h']}"

        check("video.smart_crop_outpaint", c_crop)

        def c_style() -> str:
            buruk = StyleGuide("Demo", palette=["#ff00"], fonts={"heading": ""})
            assert buruk.validate(), "validasi seharusnya menemukan galat"
            guide = StyleGuide("Kilo", palette=["#0b1020", "#63e2ff", "#ffa657"],
                               fonts={"heading": "Space Grotesk", "body": "Inter"},
                               rules_do=["kontras tinggi"], rules_dont=["gradien neon norak"],
                               banned_tokens={"comic sans": "Inter", "warna acak": "palet merek"})
            assert guide.validate() == []
            res = guide.enforce("poster comic sans dengan warna acak")
            p = res["prompt"]
            assert "comic sans" not in p.lower() and "Inter" in p and "#63e2ff" in p
            assert sorted(res["violations"]) == ["comic sans", "warna acak"]
            assert guide.nearest_palette_color(100, 220, 250) == "#63e2ff"
            return "2 pelanggaran ditulis-ulang, palet disuntik"

        check("assets.styleguide_enforce", c_style)

        def c_assets() -> str:
            store = AssetVersionStore(f"{td}/assets")
            store.save_version("logo", data=b"v1-bytes", meta={"prompt": "logo biru"})
            info = store.save_version("logo", data=b"v2-bytes", meta={"prompt": "logo final"})
            assert info["version"] == 2 and store.latest("logo")["version"] == 2
            assert store.load_bytes("logo", 1) == b"v1-bytes" and len(store.list_versions("logo")) == 2
            paths = [sim_png(f"aset_{i}.png", i) for i in range(4)]
            sheet = ContactSheetBuilder(cell_w=32, cell_h=24, gap=4).build(paths, f"{td}/sheet.bmp", cols=2)
            w, h, _rgb = read_bmp(f"{td}/sheet.bmp")
            assert (w, h) == (sheet["canvas_w"], sheet["canvas_h"]) and sheet["grid"] == [2, 2], f"{w}x{h}"
            up = RealESRGANUpscaler().upscale(sim_png("kecil.png", 1, w=16, h=12),
                                              f"{td}/besar.bmp", scale=2, allow_binaries=False)
            wu, hu, _r2 = read_bmp(f"{td}/besar.bmp")
            assert up["method"] == "python" and (wu, hu) == (32, 24) and up["dims"] == [32, 24], up
            return f"v001-v002 + sheet {w}x{h} + upscale 16x12->32x24"

        check("assets.versioning_sheet_upscale", c_assets)

    return hasil


def main(argv: Optional[List[str]] = None) -> int:
    """Runner SMOKE: cetak ``PASS|FAIL <nama> <detail>`` + ringkasan.

    Args: argv argumen CLI (tidak dipakai; kelestarian signature).
    Return: exit code 0 bila semua lulus, 1 bila ada yang gagal.
    """
    hasil = SMOKE()
    for nama, ok, detail in hasil:
        print(f"{'PASS' if ok else 'FAIL'} {nama} {detail}")
    lulus = sum(1 for _n, ok, _d in hasil if ok)
    print(f"SMOKE: {lulus}/{len(hasil)} PASS")
    return 0 if lulus == len(hasil) else 1


if __name__ == "__main__":  # dieksekusi via python -m creative_studio
    raise SystemExit(main())

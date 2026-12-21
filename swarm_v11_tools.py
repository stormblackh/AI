#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""swarm_v11_tools.py — MCP tools "Rencana Upgrade v11" (300 teknik, 20 aspek)
untuk kilo-swarm / Kilo Code.

Tool baru (semua degradasi anggun — paket di-import lazy, error jelas):
  swarm_v11_status   : ringkasan kapabilitas v11 + health-check cepat
  swarm_reason       : router kompleksitas + kalibrasi ketidakpastian (Aspek 2)
  swarm_math         : matematika formal — presisi tinggi, LP simplex, knapsack,
                       pengecekan persamaan, pi/e/sqrt N digit (Aspek 17)
  swarm_fast_context : kompresi prompt (LLMLingua-lite), delta-diff, BM25 needle,
                       RAPTOR, parse JSON streaming parsial (Aspek 5)
  swarm_research     : EDA otomatis, uji statistik, verifikasi klaim per kalimat,
                       dekomposisi kueri riset, kredibilitas sumber (Aspek 9)
  swarm_knowledge    : ingest dokumen -> markdown, flashcard, briefing harian,
                       zettelkasten, skrip podcast (Aspek 13)
  swarm_av           : analisis audio/video — VAD, bab, stitching, prosodi (Aspek 7)
  swarm_creative     : ekspansi prompt visual, MIDI, SVG scene, style-guide (Aspek 11)
  swarm_voice        : chunking kalimat TTS, barge-in, filler latensi rendah (Aspek 12)
  swarm_canvas       : kanvas artifact HTML, dashboard dari CSV/SQLite, form skema,
                       diagram Mermaid, bundler export (Aspek 14)
  swarm_iot          : konektor OpenAPI->tool, price-tracker, escrow, notifikasi
                       bertingkat (Aspek 15)
  swarm_edge         : router edge-cloud, prober endpoint, codec biner, sync queue,
                       replikator lingkungan (Aspek 20)
  swarm_game         : dungeon WFC/BSP, heightmap noise, ekonomi Monte Carlo,
                       dialogue graph (Aspek 16)
  swarm_tutor        : BKT mastery, FSRS jadwal review, kurikulum, pohon keahlian (Aspek 19)
  swarm_sci          : model SIR/SEIR, DoE, molaritas, meta-analisis 2x2,
                       berat molekul SMILES (Aspek 18)
  swarm_swe          : impact radius AST, mutation testing, fuzzing, bisect,
                       Dockerfile hardening (Aspek 8)
  swarm_secops       : verifikasi integritas MANIFEST, cek egress, taksonomi
                       kegagalan, audit trail hash-chain (Aspek 10)
  swarm_cad          : CAD/rekayasa 6-view, DXF, PCB, FEA truss, slicer (Aspek 6;
                       MENGIKUTI KEBIJAKAN 3D OFF default — nyalakan via fitur 3d)

CARA INTEGRASI (sudah dipatch di swarm_mcp.py):
  try:
      from swarm_v11_tools import TOOLS_V11
      TOOLS = TOOLS + TOOLS_V11
      TOOL_MAP.update({n: (s, f) for n, _d, s, f in TOOLS_V11})
  except Exception as _e:
      _err(...)

Semua tool murni stdlib inti; pustaka berat (numpy, sympy, dst.) di-import lazy
oleh paket tujuan dengan pesan hint 'pip install ...' bila belum ada.
"""
from __future__ import annotations

import dataclasses
import glob
import json
import os
import sys
import traceback

SWARM_DIR = os.environ.get("SWARM_DIR") or os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------
# Util
# ----------------------------------------------------------------------
def _jsonable(x):
    """Konversi rekursif dataclass/tuple/set ke struktur JSON-safe."""
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return _jsonable(dataclasses.asdict(x))
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def _ret(x):
    if isinstance(x, (dict, list)):
        try:
            return json.dumps(_jsonable(x), ensure_ascii=False, indent=1)
        except Exception:
            return str(x)
    return x


def _wrap(fn):
    def w(a):
        try:
            return _ret(fn(a if isinstance(a, dict) else {}))
        except ModuleNotFoundError as e:
            return _ret({"error": f"dependensi belum terpasang: {e}",
                         "hint": "lihat requirements.txt / pesan 'pip install' modul terkait"})
        except Exception as e:
            return _ret({"error": f"{type(e).__name__}: {e}",
                         "trace": traceback.format_exc(limit=3)})
    w.__name__ = getattr(fn, "__name__", "wrapped")
    return w


def _path(p, must_exist=True):
    """Resolusi path aman: absolut, atau relatif terhadap SWARM_DIR."""
    if not p:
        raise ValueError("parameter 'path' wajib")
    q = p if os.path.isabs(p) else os.path.join(SWARM_DIR, p)
    if must_exist and not os.path.exists(q):
        raise FileNotFoundError(f"path tidak ditemukan: {q}")
    return q


def _pkg(name):
    import importlib
    return importlib.import_module(name)


def _read_text(p, limit=2_000_000):
    with open(_path(p), "r", encoding="utf-8", errors="replace") as f:
        return f.read(limit)


def _ok(action, **kw):
    return {"ok": True, "action": action, **kw}


# ======================================================================
# 1. swarm_v11_status
# ======================================================================
def t_swarm_v11_status(a):
    paket = ["av_intelligence", "creative_studio", "live_assistant", "generative_ui",
             "knowledge_twin", "commerce_iot", "edge_cloud", "game_design",
             "formal_math", "research_ds", "sci_discovery", "adaptive_tutor",
             "cad_engineering", "fast_context", "swe_lifecycle", "sec_ops"]
    hasil = {}
    import importlib
    for p in paket:
        try:
            importlib.import_module(p)
            hasil[p] = "OK"
        except Exception as e:
            hasil[p] = f"GAGAL: {type(e).__name__}"
    ok_n = sum(1 for v in hasil.values() if v == "OK")
    if a.get("smoke"):
        lulus, total = 0, 0
        detail = {}
        for p in paket:
            if hasil[p] != "OK":
                continue
            try:
                sm = getattr(importlib.import_module(p), "SMOKE", None)
                if not callable(sm):
                    continue
                res = sm()
                d = sum(1 for r in res if r[1])
                lulus += d
                total += len(res)
                detail[p] = f"{d}/{len(res)}"
            except Exception as e:
                detail[p] = f"error: {e}"
        return _ok("smoke", paket_siap=f"{ok_n}/{len(paket)}",
                   smoke=f"{lulus}/{total}", detail=detail)
    return _ok("status", paket_siap=f"{ok_n}/{len(paket)}", paket=hasil,
               catatan=("3D/CAD default OFF sesuai kebijakan pemilik; "
                        "nyalakan via swarm_features {name:'3d', enabled:true}"))


# ======================================================================
# 2. swarm_reason (Aspek 2: routing kompleksitas + ketidakpastian)
# ======================================================================
def t_swarm_reason(a):
    act = a.get("action", "route")
    if act == "route":
        m = _pkg("reasoning.complexity_router")
        d = m.route(a.get("prompt", ""))
        return _ok(act, keputusan=_jsonable(d))
    if act == "confidence":
        m = _pkg("reasoning.uncertainty")
        rep = m.confidence_report(a.get("text", ""))
        return _ok(act, laporan=_jsonable(rep))
    if act == "mcts_plan":
        m = _pkg("reasoning.mcts")
        angka = [int(x) for x in (a.get("numbers") or [3, 7, 2, 5])]
        target = int(a.get("target", 17))
        problem = m.NumberPath(start=0, target=target, steps=tuple(angka),
                               max_moves=int(a.get("max_steps", 8)))
        solver = m.MCTS(problem, seed=int(a.get("seed", 0)))
        jalur, info = solver.search(max_iterations=int(a.get("iterations", 600)),
                                    time_budget=float(a.get("time_budget", 5.0)))
        return _ok(act, jalur=jalur, info=_jsonable(info))
    if act == "case_retrieve":
        m = _pkg("reasoning.case_based")
        kasus = a.get("cases") or [
            {"features": {"domain": "web", "bahasa": "python", "skala": 5},
             "solution": "fastapi + sqlite", "sukses": True},
            {"features": {"domain": "data", "bahasa": "python", "skala": 8},
             "solution": "polars + duckdb", "sukses": True},
        ]
        toko = m.CaseStore()
        for i, k in enumerate(kasus):
            toko.add(m.Case(case_id=f"c{i}", features=k.get("features", {}),
                            solution=k.get("solution", ""),
                            outcome_success=bool(k.get("sukses", True))))
        ambil = toko.retrieve(a.get("problem", {"domain": "web", "bahasa": "python"}))
        return _ok(act, kandidat=[{"solusi": c.solution, "skor": round(s, 4),
                                   "sukses": c.outcome_success} for c, s in ambil])
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: route | confidence | mcts_plan | case_retrieve"}


# ======================================================================
# 3. swarm_math (Aspek 17)
# ======================================================================
def t_swarm_math(a):
    act = a.get("action", "precision")
    m = _pkg("formal_math.solvers")
    if act == "precision":
        what = a.get("what", "pi")
        n = int(a.get("digits", 50))
        if what == "pi":
            return _ok(act, pi=m.pi_digits(n))
        if what == "e":
            return _ok(act, e=m.e_digits(n))
        if what == "sqrt":
            x = float(a.get("x", 2))
            return _ok(act, sqrt=m.sqrt_decimal(x, n))
        return {"error": "what harus pi | e | sqrt"}
    if act == "lp":
        # Simplex: maksimalkan c.x s.t. A_ub x <= b_ub, x >= 0
        c = a.get("c") or [3, 5]
        A = a.get("A_ub") or [[1, 0], [0, 2], [3, 2]]
        b = a.get("b_ub") or [4, 12, 18]
        senses = a.get("senses") or ["<="] * len(b)
        res = m.simplex(c, A, b, senses, True)
        if isinstance(res, tuple) and len(res) >= 2:
            z, x = res[0], res[1]
        else:
            z, x = res, None
        return _ok(act, nilai_optimum=z, solusi=x)
    if act == "knapsack":
        brt = a.get("weights") or [2, 3, 4, 5]
        nil = a.get("values") or [3, 4, 5, 6]
        kap = int(a.get("capacity", 5))
        val, pilih = m.knapsack(nil, brt, kap)
        return _ok(act, nilai=val, item_dipilih=pilih)
    if act == "check_equation":
        mm = _pkg("formal_math.counterexample")
        ekspresi = a.get("equation", "n*n - n")
        klaim = a.get("claim", "genap")  # genap | ganjil | positif | negatif
        modus = {"genap": lambda v: v % 2 == 0, "ganjil": lambda v: v % 2 != 0,
                 "positif": lambda v: v > 0, "negatif": lambda v: v < 0}.get(klaim)
        if modus is None:
            return {"error": "claim harus genap | ganjil | positif | negatif"}
        kode = compile(ekspresi, "<ekspresi>", "eval")
        pred = lambda n: modus(eval(kode, {"n": n}))
        hasil = mm.test_conjecture(f"{ekspresi} selalu {klaim}", pred,
                                   [(int(a.get("range_min", 1)), int(a.get("range_max", 200)))])
        return _ok(act, hasil=_jsonable(hasil))
    if act == "dimension":
        md = _pkg("formal_math.derivations")
        hasil = md.check_equation(a.get("expr_l", "N"), a.get("expr_r", "kg*m/s^2"),
                                  label=a.get("label", "cek dimensi"))
        return _ok(act, hasil=_jsonable(hasil))
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: precision | lp | knapsack | check_equation | dimension"}


# ======================================================================
# 4. swarm_fast_context (Aspek 5)
# ======================================================================
def t_swarm_fast_context(a):
    act = a.get("action", "compress")
    if act == "compress":
        m = _pkg("fast_context.llmlingua")
        text = a.get("text") or _read_text(a.get("path"))
        r = m.compress(text, rate=float(a.get("rate", 0.5)))
        return _ok(act, terkompres=r.text, statistik=_jsonable(r))
    if act == "delta":
        m = _pkg("fast_context.delta_diff")
        path = _path(a.get("path"))
        teks = _read_text(a.get("path"))
        b = m.DeltaContextBuilder()
        reg = b.register(path, teks)
        # simulasikan revisi kecil untuk melihat delta
        revisi = a.get("new_text") or (teks[: max(len(teks) // 2, 1)] + "\n# revisi v11\n" + teks[max(len(teks) // 2, 1):])
        upd = b.update(path, revisi)
        return _ok(act, register=_jsonable(reg), update=_jsonable(upd),
                   blok_konteks=b.file_block(path, revisi)[:1500])
    if act == "needle":
        m = _pkg("fast_context.needle")
        text = a.get("text") or _read_text(a.get("path"))
        ukuran = int(a.get("chunk_size", 400))
        chunks = [text[i:i + ukuran] for i in range(0, len(text), ukuran)] or [text]
        idx = m.BM25Index(chunks)
        res = idx.search(a.get("query", ""), top_k=int(a.get("top_k", 4)))
        return _ok(act, jumlah_chunk=len(chunks), hasil=_jsonable(res))
    if act == "raptor":
        m = _pkg("fast_context.raptor")
        text = a.get("text") or _read_text(a.get("path"))
        ukuran = int(a.get("chunk_size", 400))
        chunks = [text[i:i + ukuran] for i in range(0, len(text), ukuran)] or [text]
        pohon = m.RaptorTree()
        pohon.build(chunks)
        jawab = pohon.query(a.get("query", ""), top_k=int(a.get("top_k", 5)))
        return _ok(act, jumlah_chunk=len(chunks), jawaban=_jsonable(jawab))
    if act == "stream_json":
        m = _pkg("fast_context.stream_json")
        pj = m.IncrementalJSON()
        feed = a.get("text", '{"items": [1, 2, {"a": "b"')
        ev = pj.feed(feed)
        selesai_ev = pj.finish()
        return _ok(act, events=_jsonable(ev), events_selesai=_jsonable(selesai_ev),
                   snapshot=_jsonable(pj.snapshot()))
    if act == "window":
        m = _pkg("fast_context.window")
        msgs = a.get("messages") or [
            {"role": "system", "content": "Kamu agen swarm."},
            {"role": "user", "content": "halo " * 400},
            {"role": "assistant", "content": "baik " * 400},
            {"role": "user", "content": "ringkas pekerjaan"},
        ]
        hasil = m.compact(msgs, budget=int(a.get("budget_tokens", 300)))
        return _ok(act, hasil=_jsonable(hasil))
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: compress | delta | needle | raptor | stream_json | window"}


# ======================================================================
# 5. swarm_research (Aspek 9)
# ======================================================================
def t_swarm_research(a):
    act = a.get("action", "eda")
    if act == "eda":
        m = _pkg("research_ds.eda")
        if a.get("path"):
            headers, rows = m.load_csv(_path(a.get("path")))
        else:
            headers = a.get("headers") or []
            rows = a.get("rows") or []
            if not headers:
                return {"error": "berikan 'path' CSV atau 'headers'+'rows'"}
        rep = m.run_eda(headers, rows)
        return _ok(act, ringkasan=_jsonable(rep), markdown=m.markdown_report(rep))
    if act == "stats":
        m = _pkg("research_ds.stats_testing")
        uji = a.get("test", "mann_whitney")
        if uji == "mann_whitney":
            r = m.mann_whitney_u(a.get("x") or [1, 2, 3], a.get("y") or [3, 4, 5])
        elif uji == "chi2_independence":
            r = m.chi2_independence(a.get("table") or [[10, 20], [30, 40]])
        elif uji == "chi2_gof":
            r = m.chi2_gof(a.get("observed") or [10, 20, 30],
                           a.get("expected") or [15, 15, 30])
        else:
            return {"error": "test: mann_whitney | chi2_independence | chi2_gof"}
        return _ok(act, uji=uji, hasil=_jsonable(r))
    if act == "verify_claims":
        m = _pkg("research_ds.entailment")
        rep = m.verify_report(a.get("report", ""), a.get("evidences") or [])
        rep["verdicts"] = [v for v in rep.get("verdicts", [])]
        return _ok(act, hasil=_jsonable(rep))
    if act == "decompose":
        m = _pkg("research_ds.queries")
        pohon = m.decompose(a.get("question", ""), max_depth=int(a.get("depth", 2)))
        kueri = m.ranked_queries(pohon)
        return _ok(act, pohon=_jsonable(pohon), kueri=kueri[: int(a.get("top_k", 10))])
    if act == "credibility":
        m = _pkg("research_ds.credibility")
        src = a.get("sources") or [{"url": "https://www.bps.go.id/berita/2024/x",
                                    "published": "2024-06-01"},
                                   {"url": "http://blog-aneh.xyz/post", "published": "2019-01-01"}]
        ranked = m.rank_sources(src)
        return _ok(act, peringkat=_jsonable(ranked))
    if act == "snowball":
        m = _pkg("research_ds.snowballing")
        benih = m.Paper(paper_id="seed-1", title=a.get("seed_title",
                                                        "attention is all you need"))
        res = m.snowball([benih], s2=None,
                         max_depth=int(a.get("depth", 1)))
        return _ok(act, hasil=_jsonable(res))
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: eda | stats | verify_claims | decompose | credibility | snowball"}


# ======================================================================
# 6. swarm_knowledge (Aspek 13)
# ======================================================================
def t_swarm_knowledge(a):
    act = a.get("action", "ingest")
    if act == "ingest":
        m = _pkg("knowledge_twin.ingest")
        path = _path(a.get("path"))
        reg = m.IngestionRegistry()
        hasil = reg.ingest_file(path)
        return _ok(act, hasil=_jsonable(hasil))
    if act == "flashcards":
        m = _pkg("knowledge_twin.study")
        teks = a.get("text") or _read_text(a.get("path"))
        kartu = m.generate_cards(teks, mode=a.get("mode", "both"))
        hasil = {"kartu": _jsonable(kartu),
                 "jumlah": len(kartu)}
        if a.get("anki_tsv"):
            out = a.get("anki_tsv")
            os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
            m.deck_to_anki_tsv(kartu, out)
            hasil["anki_tsv"] = out
        return _ok(act, **hasil)
    if act == "briefing":
        m = _pkg("knowledge_twin.audit")
        b = m.compile_briefing(
            kalender=[{"judul": x, "waktu": ""} for x in (a.get("events") or [])],
            tenggat_catatan=[{"judul": x} for x in (a.get("deadlines") or [])],
            email_headers=None,
            tugas=[{"judul": x} for x in (a.get("tasks") or [])])
        return _ok(act, markdown=b if isinstance(b, str) else _jsonable(b))
    if act == "zettelkasten":
        m = _pkg("knowledge_twin.memory_graph")
        existing = a.get("existing_notes")
        if not isinstance(existing, dict):
            existing = {f"catatan-{i}": t for i, t in enumerate(existing or [])}
        hasil = m.augment_note(a.get("note", "Catatan baru tentang RAG dan memori agen."),
                               existing=existing, top_k=int(a.get("top_k", 3)))
        return _ok(act, saran=hasil)
    if act == "podcast":
        m = _pkg("knowledge_twin.podcast")
        sk = m.PodcastSynthesizer().generate(
            a.get("text") or _read_text(a.get("path")),
            title=a.get("title", "Podcast Twin"))
        return _ok(act, skrip=_jsonable(sk))
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: ingest | flashcards | briefing | zettelkasten | podcast"}


# ======================================================================
# 7. swarm_av (Aspek 7)
# ======================================================================
def t_swarm_av(a):
    act = a.get("action", "vad")
    if act == "vad":
        m = _pkg("av_intelligence.transcription")
        frames = a.get("frames")
        if frames is None:
            # simulasi: burst energi di tengah (hening - bicara - hening)
            frames = [100] * 20 + [9000] * 30 + [80] * 20
        vad = m.EnergyVAD()
        segs = vad.process(frames)
        return _ok(act, segmen=_jsonable(segs),
                   rasio_bicara=vad.speech_ratio(frames),
                   db_per_frame=[round(d, 1) for d in vad.frame_dbs(frames)][:40])
    if act == "chapters":
        m = _pkg("av_intelligence.timeline")
        seg = m.ChapterSegmenter()
        hasil = seg.segment(a.get("transcript") or [
            {"t": 0, "text": "intro topik cuaca"}, {"t": 30, "text": "cuaca hari ini cerah"},
            {"t": 120, "text": "lanjut membahas ekonomi inflasi"},
            {"t": 300, "text": "inflasi naik dua persen"}, {"t": 420, "text": "penutup"}])
        return _ok(act, bab=_jsonable(hasil))
    if act == "grid_plan":
        n = int(a.get("frames", 7))
        cols = max(1, int(a.get("cols", 3)))
        rows = (n + cols - 1) // cols
        w, h = int(a.get("width", 320)), int(a.get("height", 240))
        return _ok(act, rencana={"frames": n, "cols": cols, "rows": rows,
                                 "ukuran_frame": [w, h],
                                 "ukuran_kanvas": [cols * w, rows * h],
                                 "catatan": "gunakan av_intelligence.video_frames.GridStitcher.stitch utk merender grid asli"})
    if act == "prosody":
        m = _pkg("av_intelligence.prosody")
        p = m.ProsodyAnalyzer(sample_rate=int(a.get("sample_rate", 16000)))
        frames = a.get("frames")
        if frames is None:
            import math as _math
            frames = [int(8000 * _math.sin(i / 8) + 9000) for i in range(400)]
        return _ok(act, fitur=_jsonable(p.analyze(frames)))
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: vad | chapters | grid_plan | prosody"}


# ======================================================================
# 8. swarm_creative (Aspek 11)
# ======================================================================
def t_swarm_creative(a):
    act = a.get("action", "expand_prompt")
    if act == "expand_prompt":
        m = _pkg("creative_studio.prompt_scoring")
        ex = m.PromptExpander(seed=int(a.get("seed", 7)))
        hasil = ex.expand(a.get("prompt", "robot keren di kota"))
        return _ok(act, prompt=hasil)
    if act == "midi":
        m = _pkg("creative_studio.vector_motion")
        comp = m.MidiComposer(bpm=int(a.get("bpm", 92)), seed=int(a.get("seed", 3)))
        melodi = comp.compose_melody(root=int(a.get("root", 60)),
                                     scale=a.get("scale", "minor"),
                                     bars=int(a.get("bars", 4)))
        out = a.get("out") or os.path.join(SWARM_DIR, "artifacts", "creative",
                                           f"melodi_{a.get('seed', 3)}.mid")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        comp.write_midi(out, melody=melodi)
        return _ok(act, file=out, jumlah_nada=len(melodi),
                   info="MIDI ditulis (stdlib murni)")
    if act == "svg":
        m = _pkg("creative_studio.vector_motion")
        sc = m.SVGScene(width=int(a.get("width", 400)), height=int(a.get("height", 300)),
                        background=a.get("bg", "#0f172a"))
        for i, warna in enumerate(["#38bdf8", "#f472b6", "#facc15"]):
            sc.circle(80 + i * 110, 150, 46, fill=warna)
        svg = sc.to_xml()
        out = a.get("out") or os.path.join(SWARM_DIR, "artifacts", "creative", "scene.svg")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write(svg)
        return _ok(act, file=out, panjang=len(svg))
    if act == "style_check":
        m = _pkg("creative_studio.assets")
        guide = m.StyleGuide(name=a.get("name") or "Panduan Gaya Swarm",
                             palette=a.get("palette") or ["#0ea5e9", "#f8fafc", "#1e293b"])
        laporan = guide.enforce(a.get("prompt", "poster neon merah hijau font comic sans"))
        return _ok(act, laporan=_jsonable(laporan))
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: expand_prompt | midi | svg | style_check"}


# ======================================================================
# 9. swarm_voice (Aspek 12)
# ======================================================================
def t_swarm_voice(a):
    act = a.get("action", "sentence_chunk")
    if act == "sentence_chunk":
        m = _pkg("live_assistant.speech")
        ch = m.StreamingSentenceChunker()
        toks = a.get("tokens") or ("Halo , bagaimana kabarmu hari ini ? Semoga selalu "
                                    "sehat dan bahagia ya !").split()
        ujaran = ch.feed_all(toks) + ch.flush()
        return _ok(act, antrean=[str(u) for u in ujaran], jumlah=len(ujaran))
    if act == "barge_in":
        m = _pkg("live_assistant.barge_in")
        import struct as _struct
        sm = m.BargeInHandler()
        sm.start_ai_speaking()
        log = []
        # simulasi: 6 frame hening (AI bicara) lalu user menyela (energi tinggi)
        for lvl in ([300] * 6 + [15000] * 8):
            pcm = _struct.pack("<{}h".format(160), *([lvl] * 160))
            ev = sm.feed_user(pcm)
            if ev:
                log.append(_jsonable(ev))
        return _ok(act, ringkasan=_jsonable(sm.summary()), event=log)
    if act == "filler":
        m = _pkg("live_assistant.speech")
        bank = m.SpeculativeFiller()
        frasa = bank.maybe_filler(float(a.get("eta_seconds", 4.0)),
                                  kategori=a.get("category", "cek"))
        return _ok(act, frasa=frasa, statistik=bank.stats(),
                   eta_dipakai=float(a.get("eta_seconds", 4.0)))
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: sentence_chunk | barge_in | filler"}


# ======================================================================
# 10. swarm_canvas (Aspek 14)
# ======================================================================
def t_swarm_canvas(a):
    act = a.get("action", "create")
    if act == "create":
        m = _pkg("generative_ui.canvas")
        cv = m.ArtifactCanvas(root_dir=a.get("base_dir") or os.path.join(SWARM_DIR, "artifacts", "canvas"),
                              title=a.get("name") or "Artefak Kanvas")
        html = a.get("html") or ("<!doctype html><html><body>"
                                 "<h1>Halo dari swarm v11</h1></body></html>")
        versi = cv.write(html, label=a.get("label") or "awal")
        return _ok(act, versi=versi, daftar_versi=_jsonable(cv.versions()),
                   html_terkini=len(cv.read()))
    if act == "dashboard":
        m = _pkg("generative_ui.dashboards")
        path = a.get("csv") or a.get("path")
        if not path:
            return {"error": "berikan 'csv' (path file CSV)"}
        headers, rows = m.read_csv(_path(path))
        y_cols = a.get("y_cols") or [h for h in headers[1:3]] or [headers[0]]
        hasil = m.dashboard_from_csv(_path(path), x_col=a.get("x_col") or headers[0],
                                     y_cols=y_cols, engine=a.get("engine", "chartjs"),
                                     out_dir=a.get("out") or os.path.join(SWARM_DIR, "artifacts", "dashboard"))
        return _ok(act, hasil=_jsonable(hasil))
    if act == "form":
        m = _pkg("generative_ui.runtime")
        skema = a.get("schema") or {
            "title": "Formulir",
            "fields": [{"name": "nama", "type": "string", "label": "Nama"},
                       {"name": "umur", "type": "number", "min": 0}]}
        html = m.form_from_schema(skema)
        return _ok(act, panjang=len(html), html=html[:4000])
    if act == "diagram":
        m = _pkg("generative_ui.diagrams")
        node = a.get("nodes") or [{"id": "a", "label": "Mulai"},
                                  {"id": "b", "label": "Proses"},
                                  {"id": "c", "label": "Selesai"}]
        edge = a.get("edges") or [{"from": "a", "to": "b"}, {"from": "b", "to": "c"}]
        kode = m.flowchart_mermaid(node, edge, direction=a.get("direction", "LR"))
        valid, masalah = m.validate_mermaid(kode)
        html = m.mermaid_html(kode, title=a.get("title", "Diagram"))
        return _ok(act, mermaid=kode, valid=valid, masalah=masalah,
                   html=html if a.get("with_html") else len(html))
    if act == "export":
        m = _pkg("generative_ui.canvas")
        base = a.get("base_dir") or os.path.join(SWARM_DIR, "artifacts", "canvas")
        art_id = a.get("artifact_id")
        art_dir = os.path.join(base, art_id) if art_id else base
        if not os.path.isdir(art_dir):
            return {"error": f"direktori artefak tidak ditemukan: {art_dir}",
                    "hint": "buat dulu via action create"}
        out = a.get("out") or (art_dir + ".zip")
        zip_path = m.export_project_zip(art_dir, out)
        standalone = None
        index = os.path.join(art_dir, "index.html")
        if os.path.exists(index):
            standalone = m.export_standalone(
                open(index, encoding="utf-8").read(), art_dir,
                os.path.join(art_dir, "standalone.html"))
        return _ok(act, zip=str(zip_path), standalone=str(standalone) if standalone else None)
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: create | dashboard | form | diagram | export"}


# ======================================================================
# 11. swarm_iot (Aspek 15)
# ======================================================================
def t_swarm_iot(a):
    act = a.get("action", "openapi_tools")
    if act == "openapi_tools":
        m = _pkg("commerce_iot.openapi_connector")
        if a.get("spec"):
            spec = a.get("spec")
        elif a.get("path"):
            spec = m.load_spec(_path(a.get("path")))
        else:
            return {"error": "berikan 'spec' (dict OpenAPI) atau 'path' file"}
        tools = m.spec_to_tools(spec)
        return _ok(act, server=m.server_dasar(spec), jumlah=len(tools),
                   tools=_jsonable(tools))
    if act == "price_watch":
        m = _pkg("commerce_iot.web_ops")
        tracker = m.PriceTracker(path_db=a.get("db") or os.path.join(SWARM_DIR, ".cache", "price.sqlite"))
        url = a.get("url", "https://contoh.toko/produk")
        if a.get("track"):
            snap = tracker.track(url, str(a.get("price_text", "Rp 100.000")))
            diff = tracker.diff(url)
            return _ok(act, snapshot=_jsonable(snap), diff=_jsonable(diff))
        return _ok(act, dua_terakhir=_jsonable(tracker.dua_terakhir(url)))
    if act == "escrow":
        m = _pkg("commerce_iot.escrow")
        e = m.CheckoutEscrow(transaksi_id=a.get("transaction_id") or "tx-v11")
        langkah = a.get("steps") or ["add_item", "begin_review", "request_signature"]
        hasil_langkah = {}
        for langkah_nama in langkah:
            if langkah_nama == "add_item":
                hasil_langkah[langkah_nama] = _jsonable(
                    e.add_item(a.get("sku", "SKU-1"), a.get("item_name", "Item uji"),
                               qty=int(a.get("qty", 1)),
                               harga_satuan_cents=int(a.get("price_cents", 250000))))
            elif hasattr(e, langkah_nama):
                hasil_langkah[langkah_nama] = _jsonable(getattr(e, langkah_nama)())
        # attempt_pay tanpa approve memang DITOLAK (prinsip escrow: pay gated)
        coba_bayar = _jsonable(e.attempt_pay())
        if isinstance(coba_bayar, dict) and "error" in coba_bayar:
            # ini blokir KEAMANAN yang diharapkan, bukan error teknis
            coba_bayar = {"pesan_blokir": coba_bayar["error"],
                          "benar": True,
                          "note": "pembayaran tertahan sampai approve(token) — prinsip escrow"}
        return _ok(act, langkah=hasil_langkah, coba_bayar_tanpa_approve=coba_bayar,
                   total_cents=e.total_cents())
    if act == "notify":
        m = _pkg("commerce_iot.automations")
        router = m.NotificationRouter()
        hasil = router.notify(a.get("id", "notif-1"),
                              a.get("message", "Server down!"), paksa=bool(a.get("force")))
        return _ok(act, hasil=_jsonable(hasil), statistik=getattr(router, "stats", lambda: {})())
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: openapi_tools | price_watch | escrow | notify"}


# ======================================================================
# 12. swarm_edge (Aspek 20)
# ======================================================================
def t_swarm_edge(a):
    act = a.get("action", "offload")
    if act == "offload":
        m = _pkg("edge_cloud.offloader")
        t = a.get("task") or {}
        desc = m.TaskDescriptor(
            task_id=t.get("task_id", "t-1"), kind=t.get("kind", "summarize"),
            latency_sensitivity=float(t.get("latency_sensitivity", 0.3)),
            token_size=int(t.get("token_size", 90000)), privacy=bool(t.get("privacy", True)),
            capabilities=t.get("capabilities") or [])
        o = m.OffloadRouter()
        return _ok(act, keputusan=_jsonable(o.route(desc)),
                   skor_edge=o.skor_edge(desc), skor_cloud=o.skor_cloud(desc))
    if act == "probe":
        m = _pkg("edge_cloud.prober")
        p = m.EndpointProber()
        for ep in (a.get("endpoints") or [{"nama": "nim-a", "base_url": "http://127.0.0.1:8100"}]):
            try:
                p.tambah(m.Endpoint(nama=ep.get("nama", "ep"),
                                    base_url=ep.get("base_url", ep.get("url", "http://127.0.0.1:8100"))))
            except Exception as e:
                return {"error": f"gagal menambah endpoint: {e}"}
        hasil = p.probe_semua()
        return _ok(act, hasil=_jsonable(hasil), status=p.status_json())
    if act == "wire":
        m = _pkg("edge_cloud.wire")
        data = a.get("data") or {"nama": "swarm", "versi": 11, "aktif": True,
                                 "tag": ["mcp", "kilo"]}
        enc = m.encode(data)
        dec = m.decode(enc)[0] if isinstance(m.decode(enc), tuple) else m.decode(enc)
        try:
            ukuran_json = len(json.dumps(data, ensure_ascii=False).encode())
            rasio = round(len(enc) / max(ukuran_json, 1), 3)
        except Exception:
            ukuran_json, rasio = None, None
        return _ok(act, bytes=len(enc), bytes_json=ukuran_json, rasio=rasio,
                   roundtrip_sama=(dec == data), hasil=_jsonable(dec))
    if act == "queue":
        m = _pkg("edge_cloud.sync_queue")
        q = m.SyncQueue(path=a.get("db") or os.path.join(SWARM_DIR, ".cache", "syncq.sqlite"))
        if a.get("enqueue"):
            info = q.enqueue({"payload": a.get("enqueue")},
                             dedup_key=a.get("dedup_key") or "",
                             lane=int(a.get("lane", 2)))
            return _ok(act, enqueue=_jsonable(info), statistik=_jsonable(q.statistik()))
        return _ok(act, antrean=_jsonable(q.isi_antrean()), statistik=_jsonable(q.statistik()))
    if act == "replicate":
        m = _pkg("edge_cloud.replicator")
        hasil = m.freeze(root=SWARM_DIR,
                         keluar=a.get("out") or os.path.join(SWARM_DIR, "replicator"))
        return _ok(act, hasil=_jsonable(hasil))
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: offload | probe | wire | queue | replicate"}


# ======================================================================
# 13. swarm_game (Aspek 16)
# ======================================================================
def t_swarm_game(a):
    act = a.get("action", "dungeon")
    m = _pkg("game_design.procgen")
    if act == "dungeon":
        d = m.generate_dungeon(width=int(a.get("width", 33)),
                               height=int(a.get("height", 21)),
                               seed=int(a.get("seed", 42)))
        return _ok(act, ascii=m.grid_to_ascii(d["grid"]) if "grid" in d else str(d)[:2000],
                   detail=_jsonable(d))
    if act == "heightmap":
        hm = m.generate_heightmap(width=int(a.get("width", 64)),
                                  height=int(a.get("height", 64)),
                                  seed=int(a.get("seed", 7)),
                                  scale=float(a.get("scale", 0.08)))
        if a.get("out"):
            m.write_png16_heightmap(hm, _path(a.get("out"), must_exist=False))
        return _ok(act, ukuran=[len(hm), len(hm[0])],
                   tinggi_min=min(min(r) for r in hm), tinggi_maks=max(max(r) for r in hm))
    if act == "economy":
        mm = _pkg("game_design.systems")
        drops = [mm.DropEntry(name=d.get("name", "pedang"),
                               weight=float(d.get("weight", d.get("drop_rate", 0.05))),
                               value=float(d.get("value", d.get("harga", 500))),
                               qty_lo=int(d.get("qty_lo", 1)), qty_hi=int(d.get("qty_hi", 1)))
                 for d in (a.get("drops") or [{"name": "pedang", "weight": 0.05, "value": 500},
                                              {"name": "ramuan", "weight": 0.4, "value": 50}])]
        eb = mm.EconomyBalancer(drops, seed=int(a.get("seed", 1)))
        stat = eb.stats(runs=int(a.get("runs", 2000)), hours=float(a.get("hours", 1.0)))
        return _ok(act, statistik=_jsonable(stat), saran=_jsonable(eb.suggest()))
    if act == "dialogue":
        mm = _pkg("game_design.npc")
        g = mm.DialogueGraph()
        g.add_node(mm.DialogueNode("mulai", "Petani", "Petani menyapa pendatang."))
        g.add_node(mm.DialogueNode("tanya", "Pemain", "Ada pekerjaan untukku?"))
        return _ok(act, ekspor=g.export_json()[:3000])
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: dungeon | heightmap | economy | dialogue"}


# ======================================================================
# 14. swarm_tutor (Aspek 19)
# ======================================================================
def t_swarm_tutor(a):
    act = a.get("action", "bkt")
    if act == "bkt":
        m = _pkg("adaptive_tutor.bkt")
        graf = m.GrafPenguasaan()
        graf.tambah("aljabar-dasar")
        graf.tambah("persamaan-linier", prasyarat=["aljabar-dasar"])
        jawab = a.get("answers") or [1, 1, 0, 1, 1]
        for j in jawab:
            graf.jawab("aljabar-dasar", bool(j))
        return _ok(act, penguasaan_persen=graf.persen_penguasaan("aljabar-dasar"),
                   dikuasai=graf.dikuasai("aljabar-dasar"),
                   terkunci_lanjutan=graf.terkunci("persamaan-linier"),
                   laporan=_jsonable(graf.laporan()))
    if act == "fsrs":
        m = _pkg("adaptive_tutor.fsrs")
        pj = m.PenjadwalFSRS()
        kartu = m.KartuFSRS(id_kartu=a.get("card_id", "k1"))
        jejak = []
        hari = 0.0
        for kualitas in (a.get("grades") or [3, 4, 4]):
            hari += 1.0
            hasil_review = pj.review(kartu, int(kualitas), hari)
            jejak.append(_jsonable(hasil_review))
        return _ok(act, kartu=_jsonable(kartu), jejak=jejak)
    if act == "curriculum":
        m = _pkg("adaptive_tutor.curriculum")
        kur = m.susun_kurikulum(tujuan=a.get("goal", "Kuasai machine learning"),
                                minggu=int(a.get("weeks", 8)),
                                jam_per_minggu=float(a.get("hours_per_week", 6)))
        return _ok(act, roadmap=m.roadmap_markdown(kur),
                   jalur_kritis=m.jalur_kritis(kur),
                   rencana_mingguan=_jsonable(m.rencana_mingguan(kur)))
    if act == "skill_tree":
        m = _pkg("adaptive_tutor.skill_tree")
        skills = a.get("skills") or [("dasar-python", 100), ("oop", 60), ("async", 10)]
        pohon = m.PohonKeahlian(definisi=[(s, None) if not isinstance(s, tuple) else (s[0], None)
                                          for s in skills])
        hari = 0
        for s, pct in skills:
            n_benar = max(1, int(pct) // 10)
            for i in range(n_benar):
                hari += 1
                pohon.catat(s, i * 10 < pct, float(hari))
        return _ok(act, mermaid=pohon.mermaid(), status=_jsonable(pohon.status_pohon()),
                   aksi=_jsonable(pohon.aksi_berikutnya()))
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: bkt | fsrs | curriculum | skill_tree"}


# ======================================================================
# 15. swarm_sci (Aspek 18)
# ======================================================================
def t_swarm_sci(a):
    act = a.get("action", "sir")
    if act == "sir":
        m = _pkg("sci_discovery.models")
        p = m.ParameterSIR(beta=float(a.get("beta", 0.3)), gamma=float(a.get("gamma", 0.1)))
        hasil = m.jalankan_sir(s0=float(a.get("s0", 999)), i0=float(a.get("i0", 1)),
                                r0v=0.0, p=p, hari=int(a.get("days", 120)))
        stat = m.statistik_puncak(hasil)
        return _ok(act, r0=m.r0_sir(p), statistik=_jsonable(stat),
                   puncak_I=max(hasil["I"]))
    if act == "doe":
        m = _pkg("sci_discovery.doe")
        faktor = a.get("factors") or {"suhu": [30, 60, 90], "waktu": [10, 30]}
        try:
            desain = m.desain_faktorial_k(list(faktor.keys()), list(faktor.values()))
        except Exception:
            desain = m.desain_penuh_2level(k=len(faktor))
        return _ok(act, jumlah_run=len(desain), desain=_jsonable(desain))
    if act == "molarity":
        m = _pkg("sci_discovery.lab")
        mol = m.molaritas(massa_g=float(a.get("grams", 5.84)),
                          mr=float(a.get("molar_mass", 58.44)),
                          volume=float(a.get("volume_l", 0.5)), satuan_vol="L")
        pengenceran = m.pengenceran(c1=mol if isinstance(mol, float) else 0.2,
                                   v2=float(a.get("volume_final_l", 1.0)),
                                   c2=float(a.get("target_molarity", 0.02))) \
            if hasattr(m, "pengenceran") else None
        return _ok(act, molaritas=mol, pengenceran=_jsonable(pengenceran) if pengenceran is not None else None)
    if act == "meta":
        m = _pkg("sci_discovery.meta_analysis")
        bawaan = [{"a": 12, "b": 8, "c": 20, "d": 30}, {"a": 15, "b": 6, "c": 18, "d": 28}]
        studi = [m.Studi2x2(nama=x.get("nama", f"studi-{i}"),
                            event_obat=int(x.get("event_obat", x.get("a", 12))),
                            total_obat=int(x.get("total_obat", x.get("a", 12) + x.get("b", 8))),
                            event_kontrol=int(x.get("event_kontrol", x.get("c", 20))),
                            total_kontrol=int(x.get("total_kontrol", x.get("c", 20) + x.get("d", 30))))
                 for i, x in enumerate(a.get("studies") or bawaan)]
        per_studi = [m.analisis_2x2(s) for s in studi]
        try:
            import dataclasses as _dc
            hetero = m.heterogenitas([_dc.asdict(s) for s in studi])
        except Exception:
            hetero = None
        return _ok(act, per_studi=_jsonable(per_studi), heterogenitas=_jsonable(hetero) if hetero is not None else None)
    if act == "chem":
        m = _pkg("sci_discovery.chem")
        smi = a.get("smiles", "CCO")
        return _ok(act, smiles=smi, berat_molekul=m.berat_molekul(smi),
                   rumus=m.rumus_molekul(smi), logp_lite=m.logp_lite(smi),
                   cincin=m.jumlah_cincin(smi), lipinski=m.cek_lipinski(smi))
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: sir | doe | molarity | meta | chem"}


# ======================================================================
# 16. swarm_swe (Aspek 8)
# ======================================================================
def t_swarm_swe(a):
    act = a.get("action", "impact")
    if act == "impact":
        m = _pkg("swe_lifecycle.impact_radius")
        root = a.get("root") or SWARM_DIR
        graf = m.build_import_graph(root)
        target = a.get("module") or "swarm_mcp"
        return _ok(act, radius=_jsonable(m.impact_radius(graf, target)),
                   skor=m.blast_radius_score(graf, target),
                   markdown=m.impact_markdown(graf, target),
                   test_disarankan=m.suggest_tests(graf, target))
    if act == "mutation":
        m = _pkg("swe_lifecycle.mutation_testing")
        path = a.get("path")
        if not path:
            return {"error": "berikan 'path' file python target mutasi"}
        sumber = _read_text(path)
        nama_modul = os.path.splitext(os.path.basename(path))[0]
        cmd = a.get("test_cmd") or ["python3", "-m", "py_compile", path]
        hasil = m.run_mutation_testing(sumber, nama_modul, cmd)
        return _ok(act, hasil=_jsonable(hasil),
                   laporan=m.mutation_report(hasil, nama_modul))
    if act == "fuzz":
        m = _pkg("swe_lifecycle.fuzzer")
        kode = a.get("code") or "def f(x):\n    return 10 // x\n"
        ns = {}
        exec(kode, ns)  # kode contoh terpercaya dari agen; tetap dibatasi timeout
        fn = ns.get(a.get("fn_name", "f"))
        if not callable(fn):
            return {"error": f"fungsi '{a.get('fn_name', 'f')}' tidak ditemukan di kode"}
        fuzzer = m.Fuzzer(seed=int(a.get("seed", 1)), timeout=float(a.get("timeout", 2.0)))
        gens = [m.int_boundary, m.string_zoo, m.list_zoo][: max(fn.__code__.co_argcount, 1)]
        hasil = fuzzer.fuzz_callable(fn, gens, runs=int(a.get("runs", 60)))
        return _ok(act, hasil=_jsonable(hasil), laporan=m.fuzz_report(hasil)
                   if isinstance(hasil, list) else None)
    if act == "harden":
        m = _pkg("swe_lifecycle.container_harden")
        if a.get("dockerfile"):
            temuan = m.lint_dockerfile(_read_text(a.get("dockerfile")))
            return _ok(act, temuan=_jsonable(temuan), ringkasan=m.lint_summary(temuan))
        spec = m.DockerfileSpec(app_name=a.get("app_name") or "swarm")
        if a.get("app_cmd"):
            try:
                spec.runtime_cmd = a.get("app_cmd")
            except Exception:
                pass
        return _ok(act, dockerfile=m.generate_dockerfile(spec),
                   checklist=m.hardening_checklist(),
                   compose_security=m.compose_security_opts())
    if act == "doc_sync":
        m = _pkg("swe_lifecycle.doc_sync")
        from pathlib import Path as _P
        target = _P(a.get("module_path") or os.path.join(SWARM_DIR, "swarm_v11_tools.py"))
        hasil = m.run_sync_check(target)
        return _ok(act, hasil=_jsonable(hasil))
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: impact | mutation | fuzz | harden | doc_sync"}


# ======================================================================
# 17. swarm_secops (Aspek 10)
# ======================================================================
def t_swarm_secops(a):
    act = a.get("action", "integrity")
    if act == "integrity":
        m = _pkg("sec_ops.integrity_guard")
        from pathlib import Path as _P
        root = _P(a.get("root") or SWARM_DIR)
        manifest = _P(a.get("manifest") or os.path.join(SWARM_DIR, "MANIFEST.sha256"))
        if not manifest.exists():
            jumlah = m.write_manifest(root, manifest)
            return _ok(act, dibuat_baru=True, file_manifest=str(manifest),
                       jumlah_file=jumlah,
                       hint="manifest baru ditulis; jalankan ulang untuk verifikasi")
        laporan = m.verify_manifest(root, manifest)
        return _ok(act, laporan=_jsonable(laporan))
    if act == "egress":
        m = _pkg("sec_ops.egress_allowlist")
        kebijakan = m.EgressPolicy(allowlist=(a.get("allow") or
                             ["*.nvidia.com", "*.openrouter.ai", "api.github.com",
                              "127.0.0.1", "localhost"]))
        urls = a.get("urls") or ["https://integrate.api.nvidia.com/v1/chat",
                                  "https://evil.example.com/x"]
        return _ok(act, hasil=_jsonable(kebijakan.enforce_many(urls)))
    if act == "classify_failure":
        m = _pkg("sec_ops.failure_taxonomy")
        k = m.classify_failure(a.get("error") or
                               "HTTPError: 429 Too Many Requests after 3 attempts")
        return _ok(act, klasifikasi=_jsonable(k))
    if act == "audit":
        m = _pkg("sec_ops.audit_trail")
        from pathlib import Path as _P
        db = _P(a.get("db") or os.path.join(SWARM_DIR, ".cache", "audit.jsonl"))
        os.makedirs(db.parent, exist_ok=True)
        if a.get("event"):
            rec = m.AuditRecorder(db, trace_id=a.get("trace_id", "v11"))
            entri = rec.record(a.get("event"), a.get("tool") or "manual",
                               a.get("payload") or {}, a.get("decision") or "n/a",
                               a.get("output") or {})
            utuh, posisi, pesan = m.verify_chain(db)
            return _ok(act, entri=_jsonable(entri), rantai_utuh=utuh,
                       posisi_gagal=posisi, pesan=pesan)
        if db.exists():
            utuh, posisi, pesan = m.verify_chain(db)
            return _ok(act, rantai_utuh=utuh, posisi_gagal=posisi, pesan=pesan)
        return _ok(act, rantai_utuh=True, pesan="belum ada log; kirim 'event' untuk merekam")
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi: integrity | egress | classify_failure | audit"}


# ======================================================================
# 18. swarm_cad (Aspek 6 — mengikuti kebijakan 3D OFF)
# ======================================================================
def t_swarm_cad(a):
    m = _pkg("cad_engineering")
    if not m.cad_enabled():
        return m.disabled_payload()
    act = a.get("action", "views")
    if act == "views":
        v = _pkg("cad_engineering.views")
        mesh = m.Mesh.from_obj_text(a.get("obj") or m.CUBE_OBJ)
        hasil = v.render_6view(mesh)
        return _ok(act, hasil=_jsonable(hasil))
    if act == "fea":
        f = _pkg("cad_engineering.solvers")
        hasil = f.truss_2d(a.get("truss") or {
            "node": [[0, 0], [2, 0], [1, 1.5]], "elemen": [[0, 2], [1, 2], [0, 1]],
            "beban": {2: [0, -1000]}, "tumpuan": {0: [1, 1], 1: [1, 1]}})
        return _ok(act, hasil=_jsonable(hasil))
    if act == "slicer":
        s = _pkg("cad_engineering.slicer")
        mesh = m.Mesh.from_obj_text(a.get("obj") or m.CUBE_OBJ)
        hasil = s.analisis(mesh, layer=float(a.get("layer_height", 0.2)))
        return _ok(act, hasil=_jsonable(hasil))
    return {"error": f"aksi '{act}' tidak dikenal",
            "hint": "aksi (saat 3D aktif): views | fea | slicer"}


# ======================================================================
# Registrasi
# ======================================================================
_S = {"type": "object", "properties": {}, "required": []}


def _sch(action_hint, extra=None, required=None):
    props = {"action": {"type": "string", "description": action_hint}}
    if extra:
        props.update(extra)
    return {"type": "object", "properties": props,
            "required": required or ["action"]}


TOOLS_V11 = [
    ("swarm_v11_status",
     "Status & health-check kapabilitas Rencana Upgrade v11 (16 paket baru, 300 teknik). "
     "action: status | smoke",
     {"type": "object", "properties": {
         "action": {"type": "string", "enum": ["status", "smoke"]}},
         "required": []}, t_swarm_v11_status),

    ("swarm_reason",
     "Reasoning adaptif (Aspek 2): route = klasifikasi kompleksitas prompt -> model/strategi; "
     "confidence = kalibrasi ketidakpastian per klaim; mcts_plan = rencana MCTS; "
     "case_retrieve = penalaran berbasis kasus analog",
     _sch("route | confidence | mcts_plan | case_retrieve",
          {"prompt": {"type": "string"}, "text": {"type": "string"},
           "numbers": {"type": "array", "items": {"type": "number"}},
           "target": {"type": "number"},
           "problem": {"type": "object"},
           "cases": {"type": "array", "items": {"type": "object"}}},
          ["action"]), t_swarm_reason),

    ("swarm_math",
     "Matematika formal (Aspek 17): precision (pi/e/sqrt N digit), lp (simplex), "
     "knapsack, check_equation (cari kontradiksi), dimension (analisis dimensi)",
     _sch("precision | lp | knapsack | check_equation | dimension",
          {"what": {"type": "string", "enum": ["pi", "e", "sqrt"]},
           "digits": {"type": "integer"}, "x": {"type": "number"},
           "c": {"type": "array", "items": {"type": "number"}},
           "A_ub": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
           "b_ub": {"type": "array", "items": {"type": "number"}},
           "weights": {"type": "array", "items": {"type": "number"}},
           "values": {"type": "array", "items": {"type": "number"}},
           "capacity": {"type": "integer"},
           "equation": {"type": "string"}, "claim": {"type": "string"},
           "expr_l": {"type": "string"}, "expr_r": {"type": "string"}},
          ["action"]), t_swarm_math),

    ("swarm_fast_context",
     "Konteks cepat & memori panjang (Aspek 5): compress (LLMLingua-lite), delta "
     "(injeksi delta-diff file), needle (BM25 haystack), raptor (pohon ringkasan), "
     "stream_json (parse JSON parsial), window (kompaksi konteks berjangkar)",
     _sch("compress | delta | needle | raptor | stream_json | window",
          {"text": {"type": "string"}, "path": {"type": "string"},
           "rate": {"type": "number"}, "query": {"type": "string"},
           "top_k": {"type": "integer"}, "chunk_size": {"type": "integer"},
           "messages": {"type": "array", "items": {"type": "object"}},
           "budget_tokens": {"type": "integer"}}, ["action"]), t_swarm_fast_context),

    ("swarm_research",
     "Riset mendalam & data science (Aspek 9): eda (analisis eksploratif CSV), stats "
     "(uji statistik), verify_claims (cek klaim vs bukti anti-halusinasi), decompose "
     "(dekomposisi kueri), credibility (bobot sumber), snowball (mode offline)",
     _sch("eda | stats | verify_claims | decompose | credibility | snowball",
          {"path": {"type": "string"}, "headers": {"type": "array", "items": {"type": "string"}},
           "rows": {"type": "array", "items": {"type": "object"}},
           "test": {"type": "string"}, "x": {"type": "array", "items": {"type": "number"}},
           "y": {"type": "array", "items": {"type": "number"}},
           "table": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
           "observed": {"type": "array", "items": {"type": "number"}},
           "expected": {"type": "array", "items": {"type": "number"}},
           "report": {"type": "string"}, "evidences": {"type": "array", "items": {"type": "string"}},
           "question": {"type": "string"}, "depth": {"type": "integer"},
           "sources": {"type": "array", "items": {"type": "object"}}}, ["action"]),
     t_swarm_research),

    ("swarm_knowledge",
     "Personal knowledge twin (Aspek 13): ingest (dokumen -> markdown), flashcards, "
     "briefing (ringkasan harian), zettelkasten (backlink & tag), podcast (skrip 2 host)",
     _sch("ingest | flashcards | briefing | zettelkasten | podcast",
          {"path": {"type": "string"}, "text": {"type": "string"},
           "max_cards": {"type": "integer"}, "events": {"type": "array", "items": {"type": "string"}},
           "tasks": {"type": "array", "items": {"type": "string"}},
           "deadlines": {"type": "array", "items": {"type": "object"}},
           "note": {"type": "string"}, "existing_notes": {"type": "array", "items": {"type": "string"}},
           "mode": {"type": "string", "enum": ["santai", "debat", "eksekutif"]}},
          ["action"]), t_swarm_knowledge),

    ("swarm_av",
     "Intelijen audio-video (Aspek 7): vad (segmentasi suara), chapters (segmentasi "
     "bab dari transkrip), grid_plan (kolase frame), prosody (fitur prosodi)",
     _sch("vad | chapters | grid_plan | prosody",
          {"frames": {"type": "array", "items": {"type": "number"}},
           "threshold": {"type": "integer"}, "sample_rate": {"type": "integer"},
           "transcript": {"type": "array", "items": {"type": "object"}},
           "min_duration": {"type": "number"},
           "frames_count": {"type": "integer"}, "cols": {"type": "integer"},
           "width": {"type": "integer"}, "height": {"type": "integer"}}, ["action"]),
     t_swarm_av),

    ("swarm_creative",
     "Studio kreatif (Aspek 11): expand_prompt, midi (komposisi -> file .mid), svg "
     "(scene vektor -> file .svg), style_check (penegakan style-guide)",
     _sch("expand_prompt | midi | svg | style_check",
          {"prompt": {"type": "string"}, "seed": {"type": "integer"},
           "bpm": {"type": "integer"}, "scale": {"type": "string"}, "bars": {"type": "integer"},
           "out": {"type": "string"}, "width": {"type": "integer"}, "height": {"type": "integer"},
           "bg": {"type": "string"}, "palette": {"type": "array", "items": {"type": "string"}}},
          ["action"]), t_swarm_creative),

    ("swarm_voice",
     "Asisten suara live (Aspek 12): sentence_chunk (antrean kalimat utk TTS "
     "streaming), barge_in (simulasi interupsi), filler (frasa jembatan latensi rendah)",
     _sch("sentence_chunk | barge_in | filler",
          {"tokens": {"type": "array", "items": {"type": "string"}},
           "frames": {"type": "array", "items": {"type": "number"}},
           "eta_seconds": {"type": "number"}}, ["action"]), t_swarm_voice),

    ("swarm_canvas",
     "Kanvas generatif interaktif (Aspek 14): create (artifact HTML hot-reload), "
     "dashboard (CSV -> dashboard HTML), form (skema -> form HTML), diagram "
     "(node/edge -> Mermaid), export (bundle mandiri)",
     _sch("create | dashboard | form | diagram | export",
          {"html": {"type": "string"}, "name": {"type": "string"},
           "csv": {"type": "string"}, "title": {"type": "string"}, "out": {"type": "string"},
           "schema": {"type": "object"}, "nodes": {"type": "array", "items": {"type": "object"}},
           "edges": {"type": "array", "items": {"type": "object"}},
           "artifact_id": {"type": "string"}, "base_dir": {"type": "string"}}, ["action"]),
     t_swarm_canvas),

    ("swarm_iot",
     "Commerce & IoT (Aspek 15): openapi_tools (spesifikasi -> definisi tool), "
     "price_watch (snapshot & diff harga), escrow (mesin status checkout), notify "
     "(rencana eskalasi notifikasi)",
     _sch("openapi_tools | price_watch | escrow | notify",
          {"spec": {"type": "object"}, "path": {"type": "string"},
           "url": {"type": "string"}, "price": {"type": "number"},
           "snapshot": {"type": "boolean"}, "db": {"type": "string"},
           "steps": {"type": "array", "items": {"type": "string"}},
           "message": {"type": "string"}, "level": {"type": "string"}}, ["action"]),
     t_swarm_iot),

    ("swarm_edge",
     "Edge-cloud hybrid (Aspek 20): offload (keputusan tugas lokal vs cloud), probe "
     "(kesehatan endpoint), wire (codec biner Swire), queue (antrean sync offline), "
     "replicate (pembekuan lingkungan)",
     _sch("offload | probe | wire | queue | replicate",
          {"task": {"type": "object"},
           "endpoints": {"type": "array", "items": {"type": "object"}},
           "data": {"type": "object"}, "enqueue": {"type": "string"},
           "priority": {"type": "integer"}, "db": {"type": "string"}, "out": {"type": "string"}},
          ["action"]), t_swarm_edge),

    ("swarm_game",
     "Desain game otonom (Aspek 16): dungeon (WFC/BSP), heightmap (noise terrain -> "
     "PNG16), economy (Monte Carlo balancer), dialogue (graph dialog bercabang)",
     _sch("dungeon | heightmap | economy | dialogue",
          {"width": {"type": "integer"}, "height": {"type": "integer"},
           "seed": {"type": "integer"}, "scale": {"type": "number"},
           "out": {"type": "string"}, "players": {"type": "integer"},
           "days": {"type": "integer"}}, ["action"]), t_swarm_game),

    ("swarm_tutor",
     "Tutor adaptif (Aspek 19): bkt (pembaruan penguasaan), fsrs (jadwal review), "
     "curriculum (roadmap belajar), skill_tree (pohon keahlian + mermaid)",
     _sch("bkt | fsrs | curriculum | skill_tree",
          {"answers": {"type": "array", "items": {"type": "integer"}},
           "grades": {"type": "array", "items": {"type": "integer"}},
           "retention": {"type": "number"}, "goal": {"type": "string"},
           "weeks": {"type": "integer"}, "hours_per_week": {"type": "integer"},
           "skills": {"type": "array", "items": {"type": "array"}}}, ["action"]),
     t_swarm_tutor),

    ("swarm_sci",
     "Penemuan ilmiah (Aspek 18): sir (model epidemi + R0), doe (desain eksperimen), "
     "molarity (hitung lab), meta (meta-analisis 2x2), chem (SMILES -> info molekul)",
     _sch("sir | doe | molarity | meta | chem",
          {"beta": {"type": "number"}, "gamma": {"type": "number"},
           "population": {"type": "number"}, "days": {"type": "integer"},
           "s0": {"type": "number"}, "i0": {"type": "number"},
           "factors": {"type": "object"}, "grams": {"type": "number"},
           "molar_mass": {"type": "number"}, "volume_l": {"type": "number"},
           "studies": {"type": "array", "items": {"type": "object"}},
           "smiles": {"type": "string"}}, ["action"]), t_swarm_sci),

    ("swarm_swe",
     "Siklus SWE & DevOps (Aspek 8): impact (radius dampak AST), mutation (mutation "
     "testing), fuzz (fuzzing edge-case), harden (Dockerfile generator + lint), "
     "doc_sync (cek sinkron dokumentasi)",
     _sch("impact | mutation | fuzz | harden | doc_sync",
          {"module": {"type": "string"}, "root": {"type": "string"},
           "path": {"type": "string"}, "test_cmd": {"type": "array", "items": {"type": "string"}},
           "code": {"type": "string"}, "seed": {"type": "integer"}, "runs": {"type": "integer"},
           "dockerfile": {"type": "string"}, "base_image": {"type": "string"},
           "app_cmd": {"type": "string"}}, ["action"]), t_swarm_swe),

    ("swarm_secops",
     "Keamanan & tata kelola (Aspek 10): integrity (verifikasi MANIFEST.sha256), "
     "egress (cek allowlist domain), classify_failure (taksonomi error), audit "
     "(audit trail hash-chain)",
     _sch("integrity | egress | classify_failure | audit",
          {"root": {"type": "string"},
           "allow": {"type": "array", "items": {"type": "string"}},
           "urls": {"type": "array", "items": {"type": "string"}},
           "error": {"type": "string"}, "event": {"type": "string"},
           "payload": {"type": "object"}, "db": {"type": "string"}}, ["action"]),
     t_swarm_secops),

    ("swarm_cad",
     "CAD & simulasi rekayasa (Aspek 6): views (6-view orthographic), fea (truss 2D), "
     "slicer (analisis cetak 3D). Default OFF mengikuti kebijakan 3D pemilik — "
     "nyalakan via swarm_features {name:'3d', enabled:true}",
     _sch("views | fea | slicer",
          {"obj": {"type": "string"}, "truss": {"type": "object"},
           "layer_height": {"type": "number"}}, ["action"]), t_swarm_cad),
]

TOOLS_V11 = [(n, d, s, _wrap(f)) for n, d, s, f in TOOLS_V11]


if __name__ == "__main__":  # uji cepat tanpa MCP
    for nama, _d, _s, fn in TOOLS_V11:
        try:
            out = fn({"action": "x-invalid"})
            print(f"OK  {nama}: {str(out)[:80]}")
        except Exception as e:
            print(f"ERR {nama}: {e}")

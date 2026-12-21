"""
Paket game_design — Autonomous Game Design, Procedural Worlds & NPC Simulation.

Rencana Upgrade — Aspek 16 (Autonomous Game Design, Procedural Worlds & NPC
Simulation): 15 teknik game-dev otomatis murni python — 16.1 runner CLI
Godot/Unity headless (engine_cli); 16.2 WFC/L-System/BSP (procgen); 16.3
behavior tree + memori NPC (npc); 16.4 bot playtesting (playtest); 16.5
sintesis shader GLSL/HLSL (shaders); 16.6 graf dialog dinamis (npc); 16.7
slicer sprite-sheet + packer atlas (assets); 16.8 auto-fit hitbox + ragdoll
(assets); 16.9 kesulitan adaptif (systems); 16.10 mixer musik stem adaptif
(systems); 16.11 analisis navmesh/chokepoint (systems); 16.12 ekstraksi &
lokalisasi string (localization); 16.13 ekonomi Monte Carlo (systems);
16.14 terrain heightmap/voxel/gua (procgen); 16.15 perekam highlight trailer
(playtest). Konvensi: stdlib saja saat import; binari eksternal dibungkus
wrapper + jalur simulasi murni; PRNG/WFC/noise deterministik terhadap seed.
"""
from __future__ import annotations

import json as _json
import os as _os
import tempfile as _tempfile
from typing import List, Tuple

from .engine_cli import (BuildReport, GodotRunner, UnityRunner, make_engine_runner,
                         parse_test_summary, scan_project)
from .procgen import (DIRS, LSystem, PerlinNoise2D, SeededRandom, TileSet, ValueNoise3D,
                      WaveFunctionCollapse, bsp_partition, carve_caves, coastline_tileset,
                      erode, export_map_json, export_terrain_json, generate_dungeon,
                      generate_heightmap, grid_to_ascii, heightmap_to_voxels, png_chunk,
                      write_png16_heightmap)
from .npc import (BTNode, BehaviorTree, Blackboard, Cooldown, Condition, DialogueChoice,
                  DialogueCondition, DialogueEffect, DialogueGraph, DialogueNode, Inverter,
                  Leaf, MemoryEvent, NPCMemory, Parallel, Repeater, Selector, Sequence,
                  Status, Succeeder, UtilityAction, make_example_dialogue,
                  make_villager_actions, select_utility_action)
from .playtest import (DungeonSim, EpisodeResult, FFmpegClipBuilder, GameSim, GreedyPolicy,
                       HighlightExtractor, RandomPolicy, ScriptedPolicy, aggregate,
                       balance_flags, run_episodes)
from .shaders import ShaderSynth
from .assets import (Bone, Frame, PackedAtlas, ShelfPacker, SpriteSheetGrid,
                     build_physics_body_json, build_ragdoll, fit_capsule, fit_circle,
                     make_checker_frame_rows, mask_bounds, rects_from_mask,
                     write_png_rgba, write_ppm)
from .systems import (AdaptiveDifficulty, AdaptiveMusicMixer, DropEntry, EconomyBalancer,
                      EconomyStats, GridNav, StemLayer)
from .localization import (ExtractedString, LocaleWriter, StringExtractor, check_glossary,
                           check_placeholder_consistency, extract_placeholders, is_rtl,
                           pseudo_translate)

__version__ = "1.0.0"
__aspect__ = "16"

__all__ = [
    # engine_cli (Teknik 16.1)
    "BuildReport", "GodotRunner", "UnityRunner", "make_engine_runner",
    "parse_test_summary", "scan_project",
    # procgen (Teknik 16.2 + 16.14) & primitif _noise
    "DIRS", "LSystem", "PerlinNoise2D", "SeededRandom", "TileSet", "ValueNoise3D",
    "WaveFunctionCollapse", "bsp_partition", "carve_caves", "coastline_tileset", "erode",
    "export_map_json", "export_terrain_json", "generate_dungeon", "generate_heightmap",
    "grid_to_ascii", "heightmap_to_voxels", "png_chunk", "write_png16_heightmap",
    # npc (Teknik 16.3 + 16.6)
    "BTNode", "BehaviorTree", "Blackboard", "Cooldown", "Condition", "DialogueChoice",
    "DialogueCondition", "DialogueEffect", "DialogueGraph", "DialogueNode", "Inverter",
    "Leaf", "MemoryEvent", "NPCMemory", "Parallel", "Repeater", "Selector", "Sequence",
    "Status", "Succeeder", "UtilityAction", "make_example_dialogue",
    "make_villager_actions", "select_utility_action",
    # playtest (Teknik 16.4 + 16.15)
    "DungeonSim", "EpisodeResult", "FFmpegClipBuilder", "GameSim", "GreedyPolicy",
    "HighlightExtractor", "RandomPolicy", "ScriptedPolicy", "aggregate", "balance_flags",
    "run_episodes",
    # shaders (Teknik 16.5)
    "ShaderSynth",
    # assets (Teknik 16.7 + 16.8)
    "Bone", "Frame", "PackedAtlas", "ShelfPacker", "SpriteSheetGrid",
    "build_physics_body_json", "build_ragdoll", "fit_capsule", "fit_circle",
    "make_checker_frame_rows", "mask_bounds", "rects_from_mask", "write_png_rgba",
    "write_ppm",
    # systems (Teknik 16.9 + 16.10 + 16.11 + 16.13)
    "AdaptiveDifficulty", "AdaptiveMusicMixer", "DropEntry", "EconomyBalancer",
    "EconomyStats", "GridNav", "StemLayer",
    # localization (Teknik 16.12)
    "ExtractedString", "LocaleWriter", "StringExtractor", "check_glossary",
    "check_placeholder_consistency", "extract_placeholders", "is_rtl", "pseudo_translate",
]


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Suite uji cepat seluruh modul (murni stdlib, tanpa pihak ketiga)."""
    hasil: List[Tuple[str, bool, str]] = []

    def chk(nama: str, kondisi: bool, detail: str = "") -> None:
        hasil.append((nama, bool(kondisi), str(detail)))

    # --- engine_cli (Teknik 16.1) ---
    gr = GodotRunner(project_dir="proyek", godot_bin="godot")
    imp, exp = gr.import_cmd(), gr.export_cmd("Windows Desktop", "build/game.exe")
    chk("engine_cli.godot_cmd",
        imp == ["godot", "--headless", "--path", "proyek", "--import"]
        and "--export-release" in exp and "build/game.exe" in exp,
        f"import={' '.join(imp)}")
    gut = parse_test_summary("Totals: Tests: 12, Passed: 10, Failed: 2")
    gdu = parse_test_summary("TOTALS: TESTS:12 PASSED:10 FAILED:2 ERRORS:0")
    chk("engine_cli.parse_tests",
        gut == {"total": 12, "passed": 10, "failed": 2} and gdu["passed"] == 10,
        f"gut={gut}")
    ucmd = UnityRunner(project_dir="proyek-unity").test_cmd()
    chk("engine_cli.unity_cmd",
        all(t in ucmd for t in ("-batchmode", "-runTests", "-testPlatform",
                                "EditMode", "-projectPath")), " ".join(ucmd[:6]))
    with _tempfile.TemporaryDirectory() as tmp:
        gd, ut = _os.path.join(tmp, "gd"), _os.path.join(tmp, "ut")
        emp = _os.path.join(tmp, "kosong")
        _os.makedirs(_os.path.join(gd, "addons", "gut"))
        _os.makedirs(ut)
        open(_os.path.join(gd, "project.godot"), "w").write("config_version=5\n")
        _os.makedirs(_os.path.join(ut, "Assets"))
        _os.makedirs(_os.path.join(ut, "ProjectSettings"))
        open(_os.path.join(ut, "ProjectSettings", "ProjectVersion.txt"), "w").write("2022.3.4f1\n")
        e1, n1 = scan_project(gd)
        e2, _ = scan_project(ut)
        e3, _ = scan_project(emp)
        rep = gr.run(imp, dry_run=True)
        chk("engine_cli.scan_and_dryrun",
            e1 == "godot" and e2 == "unity" and e3 == "unknown"
            and any("gut" in x for x in n1) and rep.dry_run and rep.command == imp,
            f"deteksi={e1}/{e2}/{e3} dry_run={rep.dry_run}")

    # --- procgen (Teknik 16.2) ---
    ts = coastline_tileset()
    wfc1 = WaveFunctionCollapse(ts, 8, 8, seed=42).generate()
    wfc2 = WaveFunctionCollapse(ts, 8, 8, seed=42).generate()
    wfc3 = WaveFunctionCollapse(ts, 8, 8, seed=43).generate()
    ok_val = wfc1 is not None and WaveFunctionCollapse.validate(wfc1, ts)
    huruf = set(ch for row in (wfc1 or []) for ch in row)
    chk("procgen.wfc_deterministik",
        wfc1 is not None and wfc1 == wfc2 and ok_val and wfc1 != wfc3
        and huruf <= {"S", "C", "L"} and len(huruf) >= 2,
        f"tiles={sorted(huruf)} valid={ok_val}")
    ls = LSystem("F", {"F": "F[+F][-F]"}, angle_deg=25, seed=0)
    s2, poly = ls.iterate(2), None
    poly = ls.to_polylines(s2)
    lsto = LSystem("F", {"F": [("FF", 0.5), ("F+F", 0.5)]}, seed=7)
    chk("procgen.lsystem",
        len(s2) == 33 and len(poly) > 0 and lsto.iterate(3) == lsto.iterate(3)
        and len(lsto.iterate(3)) > 8, f"len(s2)={len(s2)} polyline={len(poly)}")
    leaves = bsp_partition(32, 24, min_size=6, max_depth=4, seed=5)
    dg = generate_dungeon(33, 21, seed=5)
    asci = grid_to_ascii(dg["grid"])
    chk("procgen.bsp_dungeon",
        len(leaves) >= 2 and len(dg["rooms"]) >= 2 and all(r["w"] >= 1 for r in dg["rooms"])
        and asci.count("#") > 0 and asci.count(".") > 0,
        f"leaf={len(leaves)} ruang={len(dg['rooms'])}")

    # --- procgen (Teknik 16.14) ---
    v1, v2 = PerlinNoise2D(5).fbm(0.37, 1.42), PerlinNoise2D(5).fbm(0.37, 1.42)
    hm = generate_heightmap(12, 12, seed=9)
    in_range = all(-0.05 <= v <= 1.05 for row in hm for v in row)
    ero = erode([[1.0, 0.0], [0.0, 0.0]], iterations=1, talus=0.1)
    vox = heightmap_to_voxels(hm, max_height=16)
    caves = carve_caves(8, 8, 8, seed=3, frequency=0.5)
    n_air = sum(1 for z in caves for row in z for c in row if c)
    chk("procgen.noise_deterministik",
        abs(v1 - v2) < 1e-12 and -1.05 <= v1 <= 1.05 and in_range
        and 0 < ero[0][0] - ero[0][1] < 1.0,
        f"fbm={v1:.4f} erosi={ero[0][0] - ero[0][1]:.3f}")
    with _tempfile.TemporaryDirectory() as tmp:
        p16 = write_png16_heightmap(_os.path.join(tmp, "hm.png"), hm)
        blob = open(p16, "rb").read()
        pj = _os.path.join(tmp, "terrain.json")
        export_terrain_json(pj, hm, vox)
        pmap = _os.path.join(tmp, "map.json")
        export_map_json(pmap, dg)
        chk("procgen.terrain_ekspor",
            blob[:8] == b"\x89PNG\r\n\x1a\n" and blob[12:16] == b"IHDR" and blob[24] == 16
            and len(vox) == 144 and 0 < n_air < 512
            and _os.path.getsize(pj) > 100 and _os.path.getsize(pmap) > 100,
            f"png16={len(blob)}B vox={len(vox)} gua_udara={n_air}")

    # --- npc (Teknik 16.3) ---
    bb = Blackboard({"hp": 80, "enemy_dekat": True})
    sehat = Condition(lambda b: b.get("hp", 0) > 50)
    serang = Leaf(lambda b: Status.SUCCESS if b.get("enemy_dekat") else Status.FAILURE)
    seq, sel = Sequence([sehat, serang]), Selector([sehat, serang])
    par = Parallel([sehat, serang], success_threshold=2, failure_threshold=1)
    bb.set("hp", 10)
    rep_bt = Repeater(Leaf(lambda b: Status.SUCCESS), 2)
    r1, r2 = rep_bt.tick(bb), rep_bt.tick(bb)
    cd = Cooldown(Condition(lambda b: True), 1.0)
    c1 = cd.tick(bb); bb.advance(0.5); c2 = cd.tick(bb); bb.advance(1.0); c3 = cd.tick(bb)
    chk("npc.behavior_tree",
        seq.tick(bb) == Status.FAILURE and sel.tick(bb) == Status.SUCCESS
        and par.tick(bb) == Status.FAILURE and Inverter(sehat).tick(bb) == Status.SUCCESS
        and (r1, r2) == (Status.RUNNING, Status.SUCCESS)
        and (c1, c2, c3) == (Status.SUCCESS, Status.FAILURE, Status.SUCCESS),
        "seq=failure sel=success par=failure inv=success")
    mem = NPCMemory()
    mem.interact("gift", t=0.0)
    mem.interact("insult", t=1.0)
    mem.record(0.0, "kota", "melihat pencuri", importance=1.0)
    mem.record(50.0, "hutan", "diserang serigala", importance=0.6)
    top = mem.recall(n=2, now=100.0)
    aksi, skor = select_utility_action(make_villager_actions(), Blackboard({"hp": 10}))
    chk("npc.memory_utility",
        mem.player_affinity == -5.0 and mem.activity_at(8) == "bekerja"
        and mem.relationship_label() == "netral"
        and top[0].content == "diserang serigala" and aksi.name == "kabur",
        f"afinitas={mem.player_affinity} aksi={aksi.name}")

    # --- npc (Teknik 16.6) ---
    play1 = make_example_dialogue().play("start")
    g2 = make_example_dialogue()
    g2.store["affinity"] = 0
    play2 = g2.play("start")
    doc = _json.loads(make_example_dialogue().export_json())
    chk("npc.dialogue_graph",
        play1["steps"] == 4 and play1["variables"]["quest_done"] == 1
        and play1["variables"]["affinity"] == 15 and play1["ended"]
        and play2["steps"] == 3 and len(doc["nodes"]) == 4,
        f"langkah={play1['steps']} var={play1['variables']}")

    # --- playtest (Teknik 16.4) ---
    eps = run_episodes(lambda: DungeonSim(9, 9, hazard_count=8),
                       lambda seed: GreedyPolicy(), n=20, base_seed=100)
    agg = aggregate(eps)
    agg2 = aggregate(run_episodes(lambda: DungeonSim(9, 9, hazard_count=8),
                                  lambda seed: GreedyPolicy(), n=20, base_seed=100))
    mustahil = aggregate(run_episodes(lambda: DungeonSim(9, 9, wall_row=4),
                                      lambda seed: GreedyPolicy(), n=5, base_seed=1))
    flag_m = balance_flags(mustahil)
    chk("playtest.bot_balance",
        agg["win_rate"] == agg2["win_rate"] and 0.0 <= agg["win_rate"] <= 1.0
        and agg["episodes"] == 20 and mustahil["win_rate"] == 0.0
        and any(f[0] == "WIN_RATE_RENDAH" for f in flag_m),
        f"win_rate={agg['win_rate']:.2f} flag={[f[0] for f in flag_m]}")

    # --- playtest (Teknik 16.15) ---
    events = [{"t": i * 0.5, "type": "move"} for i in range(20)]
    events += [{"t": 10 + i * 0.3, "type": "kill"} for i in range(6)]
    events += [{"t": 14, "type": "damage"}]
    segs = HighlightExtractor(window=3.0, top_k=2, min_score=2.0).segments(events)
    with _tempfile.TemporaryDirectory() as tmp:
        man = FFmpegClipBuilder().build_clip_manifest("rec.mp4", segs, tmp)
        chk("playtest.highlight_trailer",
            len(segs) >= 1 and segs[0]["score"] >= 2.0 and len(man["clips"]) == len(segs)
            and "concat" in " ".join(man["concat_cmd"])
            and _os.path.isfile(man["concat_list"])
            and _os.path.isfile(_os.path.join(tmp, "manifest.json"))
            and all("ffmpeg" in c["cmd"] for c in man["clips"]),
            f"segmen={len(segs)} skor={segs[0]['score'] if segs else 0}")

    # --- shaders (Teknik 16.5) ---
    synth = ShaderSynth(octaves=4)
    ok_semua = True
    for nama in ("water", "fire", "toon", "dissolve", "fbm_texture"):
        src = synth.synthesize(nama, {"u_time": 2.0} if "u_time" in src_param(nama) else None)
        ok_semua = ok_semua and "void main()" in src and src.count("{") == src.count("}")
    hlsl = synth.to_hlsl("water")
    valid, pesan = synth.validate(synth.synthesize("water"))
    chk("shaders.synth_hlsl",
        ok_semua and "uniform float u_time;" in synth.synthesize("water")
        and "lerp(" in hlsl and "float3" in hlsl and "vec3" not in hlsl
        and "PSMain" in hlsl and "SV_Target" in hlsl
        and hlsl.count("{") == hlsl.count("}") and valid,
        f"5 template ok={ok_semua} valid={pesan[:40]}")

    # --- assets (Teknik 16.7) ---
    grid = SpriteSheetGrid(tile_w=16, tile_h=16, cols=4, rows=3, margin=2, spacing=1)
    frames, f5 = grid.slice(), grid.frame(5)
    paket = ShelfPacker(max_width=48, padding=1).pack([
        Frame("a", 0, 0, 0, 32, 32), Frame("b", 1, 0, 0, 16, 16),
        Frame("c", 2, 0, 0, 16, 8), Frame("d", 3, 0, 0, 8, 24)])
    rects = [(v["x"], v["y"], v["w"], v["h"]) for v in paket.frames.values()]
    tumpang = any(not (r1[0] + r1[2] <= r2[0] or r2[0] + r2[2] <= r1[0]
                       or r1[1] + r1[3] <= r2[1] or r2[1] + r2[3] <= r1[1])
                  for i, r1 in enumerate(rects) for r2 in rects[i + 1:])
    dalam = all(0 <= x and 0 <= y and x + w <= paket.width and y + h <= paket.height
                for x, y, w, h in rects)
    atlas = _json.loads(paket.to_json())
    with _tempfile.TemporaryDirectory() as tmp:
        rows = make_checker_frame_rows(Frame("t", 0, 0, 0, 8, 8), cell=4)
        p_png = write_png_rgba(_os.path.join(tmp, "t.png"), rows)
        p_ppm = write_ppm(_os.path.join(tmp, "t.ppm"), [r[:3] for r in rows])
        chk("assets.slice_pack_png",
            len(frames) == 12 and (f5.x, f5.y) == (19, 19) and grid.sheet_size() == (71, 54)
            and not tumpang and dalam and len(atlas["frames"]) == 4
            and open(p_png, "rb").read(8) == b"\x89PNG\r\n\x1a\n"
            and open(p_ppm, "rb").read(2) == b"P6",
            f"frame={len(frames)} atlas={paket.width}x{paket.height}")

    # --- assets (Teknik 16.8) ---
    mask = [[True, True, False, False, False, False, False, False],
            [True, True, False, False, False, False, True, True],
            [True, True, False, False, False, False, True, True],
            [False, False, False, False, False, False, True, True],
            [False, False, False, False, False, False, True, True]]
    rects_m = rects_from_mask(mask)
    covered = [[False] * 8 for _ in range(5)]
    for x, y, w, h in rects_m:
        for yy in range(y, y + h):
            for xx in range(x, x + w):
                covered[yy][xx] = True
    capsule = fit_capsule([[j in (3, 4) for j in range(8)] for i in range(10)])
    bones = [Bone("torso", None, 4.0, 90.0), Bone("head", "torso", 1.2, 0.0),
             Bone("lengan", "torso", 2.0, -90.0)]
    rag = build_ragdoll(bones)
    body = build_physics_body_json(mask, bones=bones)
    chk("assets.hitbox_ragdoll",
        covered == mask and len(rects_m) == 2
        and capsule is not None and capsule["y2"] > capsule["y1"]
        and len(rag["bodies"]) == 3 and len(rag["joints"]) == 2
        and abs(rag["joints"][0]["anchor"][1] - 4.0) < 1e-9
        and set(body) == {"name", "hitboxes", "capsule", "circle", "ragdoll"},
        f"rect={rects_m} joint={len(rag['joints'])}")

    # --- systems (Teknik 16.9) ---
    levels = [{"enemy_hp": 50, "enemy_damage": 8, "label": "mudah"},
              {"enemy_hp": 100, "enemy_damage": 15, "label": "sedang"},
              {"enemy_hp": 200, "enemy_damage": 25, "label": "sulit"}]
    ad = AdaptiveDifficulty(levels)
    p0 = ad.parameters()
    for _ in range(5):
        ad.observe(death=True, accuracy=0.2, time_ratio=1.5)
    param = ad.parameters()
    fase_a, int_a = AdaptiveDifficulty.pacing(45.0)
    fase_r, _ = AdaptiveDifficulty.pacing(80.0)
    chk("systems.adaptive_difficulty",
        p0["enemy_hp"] == 100 and ad.level < 1.0 and ad.performance() < 0.5
        and 50 < param["enemy_hp"] < 100 and param["enemy_damage"] > 8
        and ad.stress() > 0.3 and fase_a == "attack" and int_a > 0.5
        and fase_r == "rest" and ad.level >= 0.0,
        f"level={ad.level:.2f} perf={ad.performance():.2f} hp={param['enemy_hp']:.0f}")

    # --- systems (Teknik 16.10) ---
    stems = [StemLayer("drums", "drums.wav", 0.7, 1.0),
             StemLayer("pad", "pad.wav", 0.0, 0.6),
             StemLayer("menu", "menu.wav", 0.0, 0.15)]
    mixer = AdaptiveMusicMixer(stems)
    mixer.set_state("combat")
    mixer.update(3.0)
    g_combat = [s.gain for s in stems]
    cmd = mixer.ffmpeg_amix_command("mix.wav")
    mixer.set_state("explore")
    mixer.update(3.0)
    with _tempfile.TemporaryDirectory() as tmp:
        plan = mixer.export_mix_plan(_os.path.join(tmp, "plan.json"))
        ok_plan = _os.path.isfile(_os.path.join(tmp, "plan.json"))
    chk("systems.adaptive_music",
        g_combat[0] > 0.99 and g_combat[1] < 0.01 and stems[1].gain > 0.99
        and stems[0].gain < 0.01 and "amix" in " ".join(cmd) and "drums.wav" in cmd
        and ok_plan and plan["intensity"] == 0.4,
        f"gain_combat={[round(g, 2) for g in g_combat]} intensity={plan['intensity']}")

    # --- systems (Teknik 16.11) ---
    koridor = [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 1, 0, 0],
               [1, 1, 1, 1, 1], [0, 0, 1, 0, 0]]
    nav = GridNav(koridor)
    path, cost = nav.astar((0, 0), (2, 4))
    fcost, fdir = nav.flow_field((2, 4))
    choke = nav.chokepoints((2, 4), ratio=0.8)
    terpisah = [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]]
    nav2 = GridNav(terpisah)
    unreachable = nav2.unreachable_regions((0, 0))
    p_blocked, c_blocked = nav2.astar((0, 0), (0, 3))
    chk("systems.navmesh",
        len(path) >= 5 and (2, 2) in path and 4.0 < cost < 7.0
        and fcost[0][0] < 20.0 and fdir[0][0] != (0, 0)
        and any(cp["cell"] == [2, 2] for cp in choke)
        and len(unreachable) == 1 and unreachable[0]["size"] == 10
        and p_blocked == [] and c_blocked == float("inf"),
        f"path={len(path)} cost={cost:.2f} choke={[c['cell'] for c in choke]}")

    # --- systems (Teknik 16.13) ---
    drops = [DropEntry("gold_kecil", 50, 10), DropEntry("gold_sedang", 30, 25),
             DropEntry("gem", 15, 100), DropEntry("pedang", 5, 250)]
    eco = EconomyBalancer(drops, kills_per_hour=30, sink_gold_per_hour=400, seed=0)
    st = eco.stats(runs=10000, hours=1.0)
    infl = eco.inflation_index(hours=6, runs=200)
    saran = eco.suggest((900.0, 1400.0))
    chk("systems.economy_montecarlo",
        abs(st.analytic_ev_per_hour - 800.0) < 1e-6
        and abs(st.ev_per_hour - st.analytic_ev_per_hour) < 0.08 * 800.0
        and st.variance > 0 and len(infl) == 7 and infl[-1] > infl[0] > 0
        and len(saran) >= 1,
        f"mc={st.ev_per_hour:.1f} analitik={st.analytic_ev_per_hour:.1f} infl6j={infl[-1]:.2f}")

    # --- localization (Teknik 16.12) ---
    gd_src = ('extends Node\nfunc _ready():\n'
              '    var a = tr("Selamat datang!")\n'
              '    var b = tr("Kalahkan {0} goblin dengan %d serangan")\n'
              '    var path = "res://scene.tscn"\n')
    ext = StringExtractor()
    ent_gd = ext.extract_source(gd_src, "ui.gd", "gd")
    ph = ent_gd[1].placeholders if len(ent_gd) == 2 else []
    ent_js = ext.extract_source('{"text": "Halo", "dialog": "Pergi!", "hp": 10}',
                                "data.json", "json")
    pseudo = pseudo_translate("Kill the dragon")
    inner = pseudo.strip("«»")
    konsisten = check_placeholder_consistency("Kalahkan {0}", "Defeat {0}")
    gangguan = check_placeholder_consistency("Kalahkan {0}", "Kalahkan saja")
    gloss_ent = [ExtractedString("k1", "Cast Fireball now", "a.gd", 1, []),
                 ExtractedString("k2", "Fireball mastery", "a.gd", 2, [])]
    probs = check_glossary(gloss_ent, {"k1": "Lempar Bola Api",
                                       "k2": "Keahlian Bola Bengkok"},
                           {"Fireball": "Bola Api"})
    with _tempfile.TemporaryDirectory() as tmp:
        lw = LocaleWriter("id_ID")
        tr = {e.key: pseudo_translate(e.text) for e in ent_gd}
        fcsv = lw.write_csv(_os.path.join(tmp, "id.csv"), ent_gd, tr)
        fjson = lw.write_json(_os.path.join(tmp, "id.json"), ent_gd, tr)
        fpo = lw.write_po(_os.path.join(tmp, "id.po"), ent_gd, tr)
        po_isi = open(fpo, encoding="utf-8").read()
        jdoc = _json.load(open(fjson, encoding="utf-8"))
        ok_files = all(_os.path.isfile(f) for f in (fcsv, fjson, fpo))
    chk("localization.extract_pseudo",
        len(ent_gd) == 2 and ent_gd[1].line == 4 and "{0}" in ph and "%d" in ph
        and len(ent_js) == 2 and len(inner) >= 1.3 * 14 and "í" in pseudo
        and is_rtl("ar") and not is_rtl("id") and konsisten == [] and len(gangguan) == 1
        and len(probs) == 1 and probs[0]["term"] == "Fireball" and ok_files
        and "msgid" in po_isi and len(jdoc["strings"]) == 2 and jdoc["rtl"] is False,
        f"entri={len(ent_gd)}+{len(ent_js)} pseudo={len(pseudo)}chr")

    return hasil


def src_param(nama: str) -> dict:
    """Akses parameter default template shader (pembantu SMOKE)."""
    from .shaders import _PARAMS
    return _PARAMS[nama]


def run_smoke() -> int:
    """Cetak hasil SMOKE baris-per-baris; return jumlah check gagal (0 = sukses)."""
    hasil = SMOKE()
    for nama, ok, detail in hasil:
        teks = detail if detail else "-"
        if len(teks) > 110:
            teks = teks[:107] + "..."
        print(f"{'PASS' if ok else 'FAIL'} {nama} {teks}")
    n_ok = sum(1 for _, ok, _ in hasil if ok)
    print(f"SMOKE: {n_ok}/{len(hasil)} PASS")
    return len(hasil) - n_ok


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(min(1, run_smoke()))

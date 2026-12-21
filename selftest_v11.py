#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""selftest_v11.py — Self-test lengkap Rencana Upgrade v11.

Menjalankan bertingkat (semua tanpa jaringan / tanpa dependensi eksternal):
  1. Import 16 paket baru + 18 modul baru di paket lama.
  2. SMOKE() tiap paket baru (ratusan tes unit).
  3. Load swarm_v11_tools (18 tool MCP) + panggil aksi default tiap tool.
  4. Muat swarm_mcp penuh + hitung tool terdaftar.
  5. Detektor error DEGRADED function di nvidia_key_router.

Pemakaian:
  python3 selftest_v11.py            # semua
  python3 selftest_v11.py --quick    # skip SMOKE berat (hanya import + tool)
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
import sys

SWARM_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SWARM_DIR)
sys.path.insert(0, SWARM_DIR)

PAKET_BARU = [
    "av_intelligence", "creative_studio", "live_assistant", "generative_ui",
    "knowledge_twin", "commerce_iot", "edge_cloud", "game_design",
    "formal_math", "research_ds", "sci_discovery", "adaptive_tutor",
    "cad_engineering", "fast_context", "swe_lifecycle", "sec_ops",
]
MODUL_LAMA_BARU = [
    "orchestration.auction_bidding", "orchestration.dag_scheduler",
    "reasoning.mcts", "reasoning.case_based", "reasoning.complexity_router",
    "reasoning.uncertainty",
    "self_healing.watchdog", "self_healing.goal_drift", "self_healing.backoff",
    "self_healing.gc_collector", "self_healing.wake_up_briefing",
    "self_healing.experiment_matrix",
    "os_control.accessibility_tree", "os_control.frame_dedup",
    "os_control.visual_verify", "os_control.action_batching",
    "os_control.modal_dismissal", "os_control.virtual_display",
]


def bagian(judul: str) -> None:
    print(f"\n=== {judul} ===")


def main() -> int:
    quick = "--quick" in sys.argv
    ok_total = fail_total = 0

    # 1. Import
    bagian("1. Import paket & modul baru")
    for nama in PAKET_BARU + MODUL_LAMA_BARU:
        try:
            importlib.import_module(nama)
            ok_total += 1
            print(f"PASS import {nama}")
        except Exception as e:
            fail_total += 1
            print(f"FAIL import {nama}: {type(e).__name__}: {e}")

    # 2. SMOKE per paket
    if not quick:
        bagian("2. SMOKE per paket baru")
        for nama in PAKET_BARU:
            try:
                mod = importlib.import_module(nama)
                sm = getattr(mod, "SMOKE", None)
                if not callable(sm):
                    print(f"SKIP {nama}: tanpa SMOKE()")
                    continue
                hasil = sm()
                lulus = sum(1 for r in hasil if r[1])
                ok_total += lulus
                fail_total += len(hasil) - lulus
                status = "PASS" if lulus == len(hasil) else "FAIL"
                print(f"{status} {nama}: SMOKE {lulus}/{len(hasil)}")
                for t in hasil:
                    if not t[1]:
                        print(f"  -> FAIL {t[0]}: {t[2]}")
            except Exception as e:
                fail_total += 1
                print(f"FAIL {nama}: {type(e).__name__}: {e}")

    # 3. Tool v11
    bagian("3. Tool MCP v11 (aksi default)")
    # argumen default aman (tanpa jaringan) utk tool yang butuh input
    default_args = {
        "swarm_fast_context": {"action": "compress",
                               "text": "Kata pengisi akan dihapus, angka 2024 dan NVIDIA dipertahankan. " * 5},
        "swarm_research": {"action": "stats", "test": "mann_whitney",
                           "x": [1, 2, 3], "y": [3, 4, 5]},
        "swarm_knowledge": {"action": "flashcards",
                            "text": "Fotosintesis mengubah cahaya jadi energi. Klorofil pigmen hijau."},
        "swarm_iot": {"action": "escrow", "steps": ["add_item", "begin_review"]},
        "swarm_canvas": {"action": "form"},
        "swarm_cad": {"action": "views"},
    }
    try:
        import swarm_v11_tools as T
        for nama, _d, _s, fn in T.TOOLS_V11:
            try:
                args = default_args.get(nama, {"action": "status"} if nama == "swarm_v11_status" else {})
                out = fn(args)
                s = out if isinstance(out, str) else str(out)
                error_nyata = bool(re.search(r'"error":\s*"', s[:400]))
                # swarm_cad yang ter-gate memang menolak dengan pesan kebijakan
                if nama == "swarm_cad" and "kebijakan" in s:
                    error_nyata = False
                if error_nyata:
                    fail_total += 1
                    print(f"FAIL {nama}: {s[:140]}")
                else:
                    ok_total += 1
                    print(f"PASS {nama}")
            except Exception as e:
                fail_total += 1
                print(f"FAIL {nama}: {type(e).__name__}: {e}")
    except Exception as e:
        fail_total += 1
        print(f"FAIL memuat swarm_v11_tools: {e}")

    # 4. swarm_mcp penuh
    bagian("4. swarm_mcp penuh")
    try:
        import swarm_mcp
        n = len(swarm_mcp.TOOL_MAP)
        if n >= 60:
            ok_total += 1
            print(f"PASS swarm_mcp: {n} tool terdaftar")
        else:
            fail_total += 1
            print(f"FAIL swarm_mcp: hanya {n} tool (harusnya >= 60)")
    except Exception as e:
        fail_total += 1
        print(f"FAIL swarm_mcp: {type(e).__name__}: {e}")

    # 5. Detektor DEGRADED
    bagian("5. Detektor error DEGRADED function (router)")
    try:
        spec = importlib.util.spec_from_file_location(
            "nkr_v11", os.path.join(SWARM_DIR, "nvidia_key_router.py"))
        nkr = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(nkr)
        except Exception:
            pass  # server binding bisa gagal di lingkungan terbatas; fungsi tetap ada
        pesan = ("Function id '948fe171-ce7a-4332-8bc0-5e14e90259f9': "
                 "DEGRADED function cannot be invoked")
        deteksi = nkr._degraded_function_error(pesan)
        negatif = nkr._degraded_function_error("model not found")
        if deteksi and not negatif:
            ok_total += 1
            print("PASS detektor DEGRADED (positif & negatif benar)")
        else:
            fail_total += 1
            print(f"FAIL detektor DEGRADED: deteksi={deteksi} negatif={negatif}")
    except Exception as e:
        fail_total += 1
        print(f"FAIL detektor DEGRADED: {type(e).__name__}: {e}")

    print(f"\nSELFTEST v11: {ok_total} PASS / {fail_total} FAIL")
    return 0 if fail_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
AI 3D Pipeline Orchestrator
Loop terikat max 3 iterasi: Coder → Blender → Contact Sheet → Evaluator → Delta Patch

Coder (custom 3D AI) memanggil LLM NVIDIA nyata — bukan stub parametrik:
rute: router swarm (alias swarm:code) → NVIDIA direct (rotasi SWARM_NV_KEY_n)
→ OpenRouter BYOK/preset (model non-:free). Semua rute gagal → fallback
parametrik deterministik lama supaya pipeline tetap jalan offline.
"""

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add utils to path
sys.path.insert(0, str(Path(__file__).parent / "utils"))

from param_render import render_template
from contact_sheet import make_contact_sheet
from delta_patch import apply_deltas
from vision_local import evaluate_contact_sheet

MAX_ITERATIONS = 3
SKILL_DIR = Path(__file__).parent
OUTPUT_DIR = SKILL_DIR / "output"
TEMPLATES_DIR = SKILL_DIR / "templates" / "blender"
PROMPTS_DIR = SKILL_DIR / "prompt_templates"


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run_blender(script_path: Path, output_path: Path, mode: str = "draft") -> bool:
    """Jalankan Blender headless dengan script. Return True jika sukses."""
    blender_bin = os.environ.get("SWARM_BLENDER_BIN") or "blender"
    
    # Cek apakah blender ada
    if not subprocess.run(["which", blender_bin], capture_output=True).returncode == 0:
        print(f"[ERROR] Blender tidak ditemukan: {blender_bin}")
        print("Set env SWARM_BLENDER_BIN atau tambahkan ke PATH")
        return False
    
    # Replace {{OUTPUT_PATH}} placeholder in script
    script_content = script_path.read_text(encoding="utf-8")
    script_content = script_content.replace("{{OUTPUT_PATH}}", str(output_path))
    script_path.write_text(script_content, encoding="utf-8")
    
    cmd = [blender_bin, "-b", "-P", str(script_path)]
    env = {**os.environ, "PYTHONPATH": str(TEMPLATES_DIR)}
    
    print(f"[BLENDER] {mode} mode → {output_path.name}")
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
    dt = time.time() - t0
    
    if result.returncode != 0:
        print(f"[BLENDER ERROR] exit={result.returncode} ({dt:.1f}s)")
        print(result.stderr[-2000:])
        return False
    
    print(f"[BLENDER OK] {dt:.1f}s")
    return True


# ---------------------------------------------------------------------------
# CUSTOM 3D AI — Otak Coder via LLM NVIDIA (Des 2026, menggantikan stub)
# Rute (urutan prioritas): router swarm (alias swarm:code) → NVIDIA direct
# (rotasi SWARM_NV_KEY_1..32) → OpenRouter BYOK/preset (model non-:free).
# ---------------------------------------------------------------------------

LLM_TIMEOUT_S = float(os.environ.get("SWARM_AI3D_TIMEOUT", "120"))
LLM_MAX_TOKENS = int(os.environ.get("SWARM_AI3D_MAX_TOKENS", "8192"))
LLM_TEMPERATURE = float(os.environ.get("SWARM_AI3D_TEMPERATURE", "0.35"))
LLM_MAX_ATTEMPTS = max(1, int(os.environ.get("SWARM_AI3D_RETRIES", "2")))
_NV_KEY_CURSOR = {"i": 0}


def _nv_direct_keys() -> List[str]:
    keys: List[str] = []
    for i in range(1, 33):
        value = os.environ.get(f"SWARM_NV_KEY_{i}", "").strip()
        if value:
            keys.append(value)
    return keys


def _llm_routes() -> List[Dict]:
    """Bangun daftar rute LLM sesuai env tersedia (urutan = prioritas)."""
    routes: List[Dict] = []
    router_url = os.environ.get("SWARM_ROUTER_URL", "").rstrip("/")
    router_key = os.environ.get("SWARM_ROUTER_KEY", "").strip()
    if router_url and router_key:
        routes.append({
            "name": "router-swarm",
            "url": router_url + "/v1/chat/completions",
            "headers": {"Authorization": f"Bearer {router_key}"},
            "model": os.environ.get("SWARM_AI3D_ROUTER_MODEL", "swarm:code"),
        })
    keys = _nv_direct_keys()
    if keys:
        upstream = os.environ.get(
            "SWARM_NV_UPSTREAM", "https://integrate.api.nvidia.com/v1").rstrip("/")
        routes.append({
            "name": "nvidia-direct",
            "url": upstream + "/chat/completions",
            "headers": {},
            "keys": keys,
            "model": os.environ.get("SWARM_AI3D_MODEL", "moonshotai/kimi-k3.1-pro"),
        })
    or_key = os.environ.get("SWARM_OR_KEY", "").strip()
    if or_key:
        model = os.environ.get("SWARM_AI3D_OR_MODEL",
                               "nvidia/nemotron-3-ultra-550b-a55b")
        if model.strip().lower().endswith(":free"):
            # Kebijakan user: model gratis bawaan OpenRouter DILARANG — wajib
            # BYOK/preset. Rute dilewati (bukan crash) supaya rute lain tetap jalan.
            print(f"[CODER][LLM] SWARM_AI3D_OR_MODEL='{model}' varian :free "
                  "(dilarang, wajib BYOK/preset non-free) — rute OpenRouter dilewati")
        else:
            routes.append({
                "name": "openrouter-byok",
                "url": (os.environ.get(
                    "SWARM_OR_UPSTREAM", "https://openrouter.ai/api/v1").rstrip("/")
                    + "/chat/completions"),
                "headers": {"Authorization": f"Bearer {or_key}",
                            "HTTP-Referer": "kilo-swarm-ai3d",
                            "X-Title": "kilo-swarm-ai3d"},
                "model": model,
            })
    return routes


def _llm_chat(system_prompt: str, user_text: str) -> Optional[Dict]:
    """Coba semua rute LLM; return {'route','model','content'} atau None."""
    import requests  # dependensi venv swarm; lazy agar modul tetap bisa diimpor

    routes = _llm_routes()
    if not routes:
        print("[CODER][LLM] tidak ada rute LLM terkonfigurasi "
              "(SWARM_ROUTER_URL+SWARM_ROUTER_KEY / SWARM_NV_KEY_n / SWARM_OR_KEY)")
        return None
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text}]
    for route in routes:
        keys = route.get("keys") or [None]
        for _attempt in range(1, LLM_MAX_ATTEMPTS + 1):
            headers = {"Content-Type": "application/json"}
            headers.update(route.get("headers") or {})
            if route["name"] == "nvidia-direct":
                # Rotasi round-robin key direct; 429 -> attempt berikutnya
                # otomatis memakai key berbeda (cursor maju tiap request).
                headers["Authorization"] = "Bearer " + keys[_NV_KEY_CURSOR["i"] % len(keys)]
                _NV_KEY_CURSOR["i"] += 1
            try:
                response = requests.post(
                    route["url"], timeout=LLM_TIMEOUT_S, headers=headers,
                    json={"model": route["model"], "temperature": LLM_TEMPERATURE,
                          "max_tokens": LLM_MAX_TOKENS, "messages": messages})
            except Exception as exc:
                print(f"[CODER][LLM] {route['name']} transport error: {type(exc).__name__}")
                break  # rute mati -> coba rute berikutnya
            if response.status_code == 200:
                try:
                    content = response.json()["choices"][0]["message"]["content"]
                    return {"route": route["name"], "model": route["model"],
                            "content": content}
                except (KeyError, IndexError, TypeError, ValueError):
                    print(f"[CODER][LLM] {route['name']} payload bukan chat completion")
                    break
            if response.status_code in (408, 429, 500, 502, 503, 504):
                wait = 0.0
                try:
                    wait = min(60.0, float(response.headers.get("Retry-After") or 0))
                except (TypeError, ValueError):
                    wait = 0.0
                note = f" (tunggu {wait:.0f}s)" if wait else " (ganti key/rute)"
                print(f"[CODER][LLM] {route['name']} HTTP {response.status_code}{note}")
                if wait:
                    time.sleep(wait)
                continue  # attempt berikutnya (key direct sudah berganti)
            print(f"[CODER][LLM] {route['name']} HTTP {response.status_code}: "
                  f"{response.text[:160]}")
            break  # 400/401/403/404 -> salah config rute ini, lanjut rute berikutnya
    return None


def _extract_json_object(text: str) -> Optional[Dict]:
    """Ambil objek JSON pertama dari jawaban LLM (tahan code fence & teks lain)."""
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
        text = text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    pos = 0
    while True:
        start = text.find("{", pos)
        if start < 0:
            return None
        depth, in_str, esc, end = 0, False, False, -1
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == "\"":
                    in_str = False
                continue
            if ch == "\"":
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end < 0:
            return None
        try:
            parsed = json.loads(text[start:end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        pos = start + 1


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Merge rekursif; nilai override menang, dict+dict digabung."""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _schema_digest() -> str:
    """Ringkasan parameter_schema.json (top-level + 1 level) — hemat token,
    LLM menghasilkan field valid tanpa dump schema penuh ke prompt."""
    try:
        schema = load_json(SKILL_DIR / "parameter_schema.json")
    except Exception:
        return ""
    lines = []
    for name, spec in (schema.get("properties") or {}).items():
        if not isinstance(spec, dict):
            continue
        if spec.get("type") == "object" and isinstance(spec.get("properties"), dict):
            parts = []
            for sub_name, sub_spec in spec["properties"].items():
                if not isinstance(sub_spec, dict):
                    continue
                if "enum" in sub_spec:
                    parts.append(f"{sub_name}={'|'.join(map(str, sub_spec['enum']))}")
                elif sub_spec.get("type") in ("number", "integer"):
                    parts.append(f"{sub_name}={sub_spec.get('minimum', '?')}"
                                 f"..{sub_spec.get('maximum', '?')}")
                elif sub_spec.get("type") == "boolean":
                    parts.append(f"{sub_name}=bool")
            if parts:
                lines.append(f"- {name}: " + "; ".join(parts))
        elif "enum" in spec:
            lines.append(f"- {name}: {'|'.join(map(str, spec['enum']))}")
    return "\n".join(lines)


def _validate_params(params: Any) -> List[str]:
    """Validasi params LLM terhadap parameter_schema.json; return daftar error."""
    if not isinstance(params, dict):
        return ["params bukan object JSON"]
    try:
        import jsonschema
        jsonschema.validate(params, load_json(SKILL_DIR / "parameter_schema.json"))
        return []
    except ImportError:
        # Fallback minimal saat jsonschema tidak terpasang
        errors = []
        if params.get("object_type") not in {"character", "prop", "vehicle",
                                             "architecture", "creature",
                                             "organic", "hard_surface"}:
            errors.append("object_type tidak valid/terlewat")
        if params.get("style") not in {"organic", "hard_surface", "stylized",
                                       "anime", "pixel", "realistic", "lowpoly"}:
            errors.append("style tidak valid/terlewat")
        if not isinstance(params.get("proportions"), dict):
            errors.append("proportions wajib object")
        return errors
    except Exception as exc:
        return [str(exc).splitlines()[0][:200]]


def call_coder_llm(user_prompt: str, previous_params: Optional[Dict],
                   critique: Optional[Dict], iteration: int) -> Dict:
    """
    Otak Coder generatif: LLM NVIDIA menghasilkan params JSON (valid schema)
    + script Blender. Rute: router swarm -> NVIDIA direct (rotasi key) ->
    OpenRouter BYOK/preset (non-:free). Semua gagal -> fallback parametrik
    deterministik (pipeline tetap jalan offline, kualitas lama).
    """
    coder_prompt = (PROMPTS_DIR / "coder_prompt.md").read_text(encoding="utf-8")
    system_prompt = coder_prompt
    digest = _schema_digest()
    if digest:
        system_prompt += (
            "\n\n## Field Reference (ringkas, dari parameter_schema.json)\n" + digest +
            "\n\nWAJIB: field top-level HANYA dari daftar di atas (tanpa tambahan), "
            "minimal object_type+style+proportions; script Blender menulis output "
            "ke path placeholder literal {{OUTPUT_PATH}} (di-replace orchestrator "
            "sebelum eksekusi).")

    # Basis params: previous (--params / iterasi sebelumnya) -> resume params_0 ->
    # default netral. (Contoh robot tidak lagi dipakai sebagai base otomatis;
    # pakai --params untuk mulai dari contoh.)
    if previous_params:
        base_params = previous_params
    elif (OUTPUT_DIR / "params_0.json").exists():
        base_params = load_json(OUTPUT_DIR / "params_0.json")
        print("[CODER] Loaded saved params from params_0.json")
    else:
        base_params = get_default_params()

    # Hemat token: previous_params hanya dikirim saat benar-benar konteks revisi.
    explicit_start = bool(previous_params) or (OUTPUT_DIR / "params_0.json").exists()
    llm_input = {
        "user_prompt": user_prompt,
        "iteration": iteration,
        "previous_params": base_params if (iteration > 0 or explicit_start) else None,
        "critique": critique,
    }

    print(f"[CODER] Iterasi {iteration} — generate via LLM NVIDIA (custom 3D AI)...")
    feedback_errors: List[str] = []
    for _attempt in range(1, LLM_MAX_ATTEMPTS + 1):
        user_text = json.dumps(llm_input, ensure_ascii=False)
        if feedback_errors:
            user_text += ("\n\nSEBELUMNYA DITOLAK VALIDATOR. Perbaiki dan keluarkan "
                          "ulang JSON lengkap. Error: " + "; ".join(feedback_errors[:5]))
        raw = _llm_chat(system_prompt, user_text)
        if raw is None:
            break  # semua rute mati -> langsung fallback parametrik
        parsed = _extract_json_object(raw["content"])
        if not parsed or not isinstance(parsed.get("params"), dict):
            feedback_errors = ["output bukan JSON {params, script, changed_params}"]
            print("[CODER][LLM] output tidak sesuai kontrak JSON — retry")
            continue
        errors = _validate_params(parsed["params"])
        if errors:
            feedback_errors = errors
            print(f"[CODER][LLM] params tidak lolos schema: {errors[:2]}")
            continue
        params = _deep_merge(base_params, parsed["params"])
        script = str(parsed.get("script") or "").strip()
        script_source = "llm" if script else "template"
        if script_source == "template":
            script = render_template(params, TEMPLATES_DIR, mode="draft")
        changed = parsed.get("changed_params")
        if not isinstance(changed, list):
            changed = list((critique or {}).get("deltas", {}).keys())
        print(f"[CODER][LLM] OK via {raw['route']} ({raw['model']}) — "
              f"script: {script_source}, changed: {len(changed)}")
        return {"params": params, "script": script, "changed_params": changed,
                "script_source": script_source}

    # ---- Fallback parametrik deterministik (semua rute LLM gagal) ----
    print("[CODER] Fallback parametrik deterministik (LLM tidak tersedia/tidak valid)")
    params = copy.deepcopy(base_params)
    if critique and critique.get("deltas"):
        params = apply_deltas(params, critique["deltas"])
        print(f"[CODER] Applied deltas: {list(critique['deltas'].keys())}")
    script = render_template(params, TEMPLATES_DIR, mode="draft")
    return {"params": params, "script": script,
            "changed_params": list((critique or {}).get("deltas", {}).keys()) if critique else [],
            "script_source": "template"}


def get_default_params() -> Dict:
    """Default parameters untuk quick start."""
    return {
        "object_type": "character",
        "style": "lowpoly",
        "proportions": {
            "head_body_ratio": 0.14,
            "torso_height_ratio": 0.35,
            "limb_length_ratio": 1.0,
            "torso_width_ratio": 1.0,
            "shoulder_width_ratio": 1.0,
            "hip_width_ratio": 1.0
        },
        "shape_keys": {},
        "primitives": {
            "use_metaballs": False,
            "metaball_resolution": 0.1,
            "metaball_threshold": 0.5,
            "use_skin_modifier": False,
            "skin_branch_smoothing": 2,
            "base_primitive": "box"
        },
        "surface_refinement": {
            "voxel_size": 0.05,
            "subdiv_levels": 0,
            "subdiv_render_levels": 1,
            "smooth_shading": True,
            "smooth_angle": 30
        },
        "lattice_deformation": {
            "use_lattice": False,
            "lattice_resolution_u": 6,
            "lattice_resolution_v": 6,
            "lattice_resolution_w": 6
        },
        "rigging": {
            "enabled": True,
            "rig_type": "meta_rig",
            "ik_targets": ["hand.L", "hand.R", "foot.L", "foot.R"],
            "pole_targets": True,
            "auto_weights": True,
            "bone_layers": True
        },
        "animation": {
            "enabled": False,
            "type": "idle",
            "loop": True,
            "duration_frames": 60,
            "fps": 30,
            "harmonic_motion": {
                "amplitude": 0.3,
                "frequency": 1.0,
                "phase_offset": 0.0,
                "damping": 0.0
            },
            "physics_secondary": {
                "enabled": False,
                "cloth_objects": [],
                "rigid_body_objects": [],
                "hair_particles": False
            }
        },
        "curves_procedural": {
            "enabled": False,
            "hair_curves": {
                "count": 2000,
                "length": 0.5,
                "clump_factor": 0.3,
                "roughness": 0.2
            },
            "mechanical_curves": {
                "profile": "round",
                "bevel_depth": 0.02,
                "resolution": 12
            }
        },
        "hard_surface": {
            "enabled": False,
            "boolean_operations": [],
            "bevel_modifier": {
                "width": 0.01,
                "segments": 3,
                "profile": 0.5,
                "limit_method": "angle"
            }
        },
        "materials": {
            "base_color": [0.8, 0.8, 0.8, 1.0],
            "roughness": 0.5,
            "metallic": 0.0,
            "subsurface": 0.0,
            "clearcoat": 0.0,
            "use_toon_shader": False,
            "toon_bands": 3
        },
        "render": {
            "draft": {
                "engine": "WORKBENCH",
                "mode": "MATCAP",
                "resolution": 512,
                "samples": 1
            },
            "final": {
                "engine": "EEVEE",
                "resolution": 1920,
                "samples": 64,
                "denoising": True,
                "motion_blur": False
            },
            "video": {
                "enabled": True,
                "camera_type": "orbit",
                "duration_seconds": 5.0,
                "fps": 30,
                "codec": "H264"
            },
            "toon_2d": {
                "enabled": False,
                "outline_thickness": 1.5,
                "color_ramp_stops": 3
            }
        },
        "export": {
            "formats": ["glb", "fbx", "mp4"],
            "apply_modifiers": True,
            "include_animations": True,
            "include_materials": True,
            "include_armature": True,
            "fbx_version": "7500"
        }
    }


def main():
    parser = argparse.ArgumentParser(description="AI 3D Pipeline Orchestrator")
    parser.add_argument("--prompt", type=str, help="User prompt bahasa alami")
    parser.add_argument("--params", type=Path, help="File parameter YAML/JSON untuk start")
    parser.add_argument("--max-iter", type=int, default=MAX_ITERATIONS, help="Max iterasi (default 3)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory")
    args = parser.parse_args()
    
    if not args.prompt and not args.params:
        parser.error("Harus provide --prompt atau --params")
    
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load initial params
    if args.params:
        import yaml
        if args.params.suffix in [".yaml", ".yml"]:
            previous_params = yaml.safe_load(args.params.read_text())
        else:
            previous_params = json.loads(args.params.read_text())
    else:
        previous_params = None
    
    critique = None
    user_prompt = args.prompt or "Generate from provided parameters"
    
    print("=" * 60)
    print("AI 3D PIPELINE START")
    print(f"Prompt: {user_prompt}")
    print(f"Max iterations: {args.max_iter}")
    print(f"Output: {args.output_dir}")
    print("=" * 60)
    
    for iteration in range(args.max_iter):
        print(f"\n{'='*20} ITERASI {iteration} {'='*20}")
        
        # 1. CODER: Generate params + script
        coder_result = call_coder_llm(user_prompt, previous_params, critique, iteration)
        params = coder_result["params"]
        script_content = coder_result["script"]
        
        # Save params for this iteration
        iter_params_path = args.output_dir / f"params_{iteration}.json"
        save_json(iter_params_path, params)
        
        # 2. EXECUTOR: Run Blender (draft mode)
        script_path = args.output_dir / f"script_{iteration}.py"
        script_path.write_text(script_content, encoding="utf-8")
        
        draft_output = args.output_dir / f"draft_{iteration}.glb"
        success = run_blender(script_path, draft_output, mode="draft")

        if not success and coder_result.get("script_source") == "llm":
            # Script hasil LLM gagal dieksekusi Blender — satu kali retry
            # dengan script template deterministik dari params yang sama.
            print("[CODER] Script LLM gagal di Blender — retry dengan script template")
            template_script = render_template(params, TEMPLATES_DIR, mode="draft")
            script_path.write_text(template_script, encoding="utf-8")
            success = run_blender(script_path, draft_output, mode="draft")
        
        if not success:
            print(f"[ERROR] Blender gagal di iterasi {iteration}, stop.")
            break
        
        # 3. CONTACT SHEET: 4 kamera → 1 grid
        contact_path = args.output_dir / f"contact_{iteration}.jpg"
        print(f"[CONTACT SHEET] Generating {contact_path.name}...")
        make_contact_sheet(draft_output, contact_path, resolution=512)
        
        # 4. EVALUATOR: VLM lokal (Ollama)
        print(f"[EVALUATOR] Analyzing {contact_path.name}...")
        evaluator_prompt = (PROMPTS_DIR / "evaluator_prompt.md").read_text(encoding="utf-8")
        critique = evaluate_contact_sheet(contact_path, evaluator_prompt)
        
        print(f"[EVALUATOR] Passed: {critique.get('passed')}, Issues: {len(critique.get('issues', []))}")
        for issue in critique.get("issues", []):
            print(f"  - [{issue['severity'].upper()}] {issue['type']}: {issue['desc']} ({issue['camera']})")
        
        # Save critique
        critique_path = args.output_dir / f"critique_{iteration}.json"
        save_json(critique_path, critique)
        
        # 5. CHECK LOOP CONDITION
        if critique.get("passed", False):
            print(f"\n✅ EVALUATOR PASSED di iterasi {iteration}!")
            break
        
        if iteration == args.max_iter - 1:
            print(f"\n⚠️ MAX ITERATIONS ({args.max_iter}) reached, proceeding to final export anyway.")
            break
        
        # Prepare for next iteration
        previous_params = params
        # Continue loop
    
    # 6. FINAL EXPORT (EEVEE/Cycles + GLB/FBX/MP4)
    print(f"\n{'='*20} FINAL EXPORT {'='*20}")
    
    # Render final script dengan quality settings
    final_script = render_template(params, TEMPLATES_DIR, mode="final")
    final_script_path = args.output_dir / "script_final.py"
    final_script_path.write_text(final_script, encoding="utf-8")
    
    final_output = args.output_dir / "final.glb"
    success = run_blender(final_script_path, final_output, mode="final")
    
    if success:
        print(f"\n✅ FINAL EXPORT BERHASIL: {final_output}")
        
        # Export additional formats jika diminta
        export_formats = params.get("export", {}).get("formats", ["glb"])
        for fmt in export_formats:
            if fmt == "fbx":
                export_script = render_template(params, TEMPLATES_DIR, mode="final", custom_template=TEMPLATES_DIR / "export" / "glb_fbx.py.j2")
                fbx_path = args.output_dir / "script_export_fbx.py"
                fbx_path.write_text(export_script.replace("{{INPUT_GLTF}}", str(final_output)), encoding="utf-8")
                fbx_output = args.output_dir / "final.fbx"
                run_blender(fbx_path, fbx_output, mode="export")
                print(f"[EXPORT] FBX: {fbx_output}")
            elif fmt == "mp4":
                mp4_script = render_template(params, TEMPLATES_DIR, mode="final", custom_template=TEMPLATES_DIR / "export" / "mp4_render.py.j2")
                mp4_path = args.output_dir / "script_export_mp4.py"
                mp4_path.write_text(mp4_script.replace("{{INPUT_GLTF}}", str(final_output)), encoding="utf-8")
                mp4_output = args.output_dir / "final.mp4"
                run_blender(mp4_path, mp4_output, mode="export")
                print(f"[EXPORT] MP4: {mp4_output}")
            elif fmt == "png" and params.get("render", {}).get("toon_2d", {}).get("enabled", False):
                toon_script = render_template(params, TEMPLATES_DIR, mode="final", custom_template=TEMPLATES_DIR / "rendering" / "toon_shader.py.j2")
                toon_path = args.output_dir / "script_toon.py"
                toon_path.write_text(toon_script.replace("{{INPUT_GLTF}}", str(final_output)), encoding="utf-8")
                toon_output = args.output_dir / "final_toon.png"
                run_blender(toon_path, toon_output, mode="export")
                print(f"[EXPORT] Toon PNG: {toon_output}")
        
        # Video render jika enabled
        if params.get("render", {}).get("video", {}).get("enabled", True) and "mp4" not in export_formats:
            mp4_script = render_template(params, TEMPLATES_DIR, mode="final", custom_template=TEMPLATES_DIR / "export" / "mp4_render.py.j2")
            mp4_path = args.output_dir / "script_export_mp4.py"
            mp4_path.write_text(mp4_script.replace("{{INPUT_GLTF}}", str(final_output)), encoding="utf-8")
            mp4_output = args.output_dir / "final.mp4"
            run_blender(mp4_path, mp4_output, mode="export")
            print(f"[VIDEO] MP4: {mp4_output}")
    
    print("\n" + "=" * 60)
    print("PIPELINE SELESAI")
    print(f"Output files di: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
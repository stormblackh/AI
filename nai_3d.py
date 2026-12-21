#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""nai_3d.py — N-AI 3D Engine (v7, Des 2026).

Mesin 3D generatif "kualitas-dulu" untuk kilo-swarm — pengganti jalur lama yang
parametrik (hasil "sangat jelek"). Strategi utama:

  1) CONCEPT-IMAGE-FIRST: teks -> gambar konsep bersih (subyek tunggal, latar
     netral) -> IMAGE-TO-3D. Model image-to-3D (TRELLIS / Hunyuan3D / Tripo /
     Meshy) jauh lebih akurat dari text-to-3D langsung; ini cara gratis
     mengejar kualitas Meshy.
  2) MULTI-BACKEND DENGAN FAILOVER OTOMATIS (urutan kualitas, v7):
       hf_trellis2 (microsoft/TRELLIS.2 HF Space, image-to-3D, PBR 4B) —
                    GRATIS pakai token akun HF GRATIS (SWARM_HF_TOKEN);
                    kuota GPU ZeroGPU ~5 menit/hari — jalur kualitas
                    TERTINGGI yang gratis. Cadangan akun anonim sangat kecil.
       hf_hunyuan  (tencent/Hunyuan3D-2.1 HF Space; shape+tekstur) — gratis.
       nim_local   (TRELLIS NIM self-host docker nvcr.io/nim/microsoft/trellis
                    di SWARM_NIM_LOCAL_URL; endpoint /v1/infer menerima image
                    base64 — BERBEDA dgn hosted. Butuh GPU NVIDIA lokal.)
       trellis-local (SWARM_TRELLIS_DIR)   -> offline, gratis, kelas riset
       hunyuan-local (SWARM_HUNYUAN_DIR)   -> offline, gratis, kelas riset
       nv_trellis  (kunci NVIDIA build.nvidia.com, SWARM_NV_KEY_n; WAJIB diisi
                    sendiri di .env — key tidak disertakan dalam paket)
                    -> TRELLIS ASLI di NVIDIA NIM; gratis rate-limit ~40
                    req/menit per kunci. CATATAN AKURASI v7 (diverifikasi dari
                    API reference resmi): parameter 'image' endpoint hosted ini
                    HANYA menerima 4 gambar contoh ('data:image/png;
                    example_id,0..3') — base64 gambar bebas DITOLAK 422.
                    Backend ini TEXT-TO-3D SAJA dan prompt WAJIB <= 77
                    karakter (dikompres otomatis). Gambar konsep tetap berguna
                    lewat vision-enriched prompt (2b).
       tripo      (SWARM_TRIPO_KEY — CATATAN AKURASI v7: kredit API Tripo
                   BERBAYAR; 'gratis 200 kredit/bln' hanya berlaku di Tripo
                   Studio web UI, BUKAN untuk API.)
       3daistudio (SWARM_3DAISTUDIO_KEY)
       meshy      (SWARM_MESHY_KEY, plan Pro)
       tripo_sr   (TripoSR lokal CPU via setup_triposr.sh) -> NEURAL offline
                    tanpa kunci/GPU; jauh di atas parametrik.
       parametric (trimesh + Blender) -> fallback TERAKHIR tanpa kunci/GPU.
       (urutan bisa dioverride: SWARM_AI3D_BACKENDS="nv_trellis,tripo_sr")
  2b) VISION-ENRICHED PROMPT + BEST-OF-N (v7, gratis via router swarm):
       - Konsep image dideskripsikan oleh model vision router (N_ai) menjadi
         prompt 3D kaya <= 77 char -> dipakai jalur text-to-3D nv_trellis.
       - BEST-OF-N: utk nv_trellis quality=high, beberapa seed di-generate,
         tiap kandidat dirender, model vision memberi skor -> terbaik dipilih
         (SWARM_AI3D_BESTOF, default 2, maks 4). Tanpa router -> heuristik
         mesh (watertight, jumlah face).
  3) POST-PROCESS KUALITAS: merge vertex, isi lubang, decimate ke budget face,
     smoothing Taubin, recenter + skala normalisasi, cek watertight.
  4) RENDER 3D->2D: hero shot + turntable via Blender (PBR, 3-point lighting)
     atau fallback matplotlib yang tetap bershading — dipakai juga oleh
     swarm_image_gen sebagai image generation TANPA watermark.

CLI:
    python3 nai_3d.py --prompt "robot low-poly merah" --quality high
    python3 nai_3d.py --image ref.png              # image-to-3D langsung
    python3 nai_3d.py --selftest                    # uji offline (tanpa API/Blender)

Env (opsional, lihat .env.example): SWARM_NV_KEY_1..N (TRELLIS NIM!),
SWARM_HF_TOKEN (token akun HF GRATIS -> kuota TRELLIS.2 Space),
SWARM_TRIPOSR_DIR (jalankan setup_triposr.sh sekali),
SWARM_TRELLIS_DIR, SWARM_HUNYUAN_DIR, SWARM_TRIPO_KEY, SWARM_3DAISTUDIO_KEY,
SWARM_MESHY_KEY, SWARM_BLENDER_BIN, SWARM_AI3D_CONCEPT (default 1),
SWARM_AI3D_FACE_BUDGET (default 60000), SWARM_AI3D_BACKENDS,
SWARM_AI3D_HF_TIMEOUT (default 420), SWARM_TRIPOSR_RES (default 160),
SWARM_ROUTER_URL/SWARM_ROUTER_KEY/SWARM_PORT (vision router swarm —
untuk vision-enriched prompt & best-of pick; kunci TIDAK pernah dilog),
SWARM_AI3D_BESTOF (default 2), SWARM_AI3D_T2_RES (default 1024),
SWARM_NIM_LOCAL_URL (TRELLIS NIM self-host).
"""
import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import quote

SWARM_DIR = os.environ.get("SWARM_DIR") or os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SWARM_DIR, "models")
CONCEPT_ON = os.environ.get("SWARM_AI3D_CONCEPT", "1") != "0"
FACE_BUDGET = int(os.environ.get("SWARM_AI3D_FACE_BUDGET", "60000"))
TRIPO_KEY = os.environ.get("SWARM_TRIPO_KEY", "")
STUDIO_KEY = os.environ.get("SWARM_3DAISTUDIO_KEY", "")
MESHY_KEY = os.environ.get("SWARM_MESHY_KEY", "")
HF_TOKEN = os.environ.get("SWARM_HF_TOKEN", "")


# ---------------------------------------------------------------- util umum
def _env_file_keys():
    """Baca $SWARM_DIR/.env utk kunci opsional (hanya jika env belum ada) —
    termasuk SWARM_NV_KEY_1..N (TRELLIS NIM) dan var AI3D baru."""
    try:
        path = os.path.join(SWARM_DIR, ".env")
        if not os.path.isfile(path):
            return
        wanted = {}
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            wanted[k.strip()] = v.strip().strip('"').strip("'")
        passthrough = ["SWARM_TRIPO_KEY", "SWARM_3DAISTUDIO_KEY", "SWARM_MESHY_KEY",
                       "SWARM_BLENDER_BIN", "SWARM_HF_TOKEN", "SWARM_TRIPOSR_DIR",
                       "SWARM_TRELLIS_DIR", "SWARM_HUNYUAN_DIR", "SWARM_TRIPOSR_RES",
                       "SWARM_AI3D_CONCEPT", "SWARM_AI3D_FACE_BUDGET",
                       "SWARM_AI3D_BACKENDS", "SWARM_AI3D_LOCAL_TIMEOUT",
                       "SWARM_AI3D_HF_TIMEOUT", "SWARM_ROUTER_URL",
                       "SWARM_ROUTER_KEY", "SWARM_PORT", "SWARM_AI3D_ROUTER_MODEL",
                       "SWARM_AI3D_BESTOF", "SWARM_AI3D_T2_RES", "SWARM_AI3D_T2_TEX",
                       "SWARM_NIM_LOCAL_URL"]
        passthrough += ["SWARM_NV_KEY_%d" % i for i in range(1, 33)]
        passthrough += ["SWARM_HF_TOKEN_%d" % i for i in range(1, 33)]
        for k in passthrough:
            val = wanted.get(k)
            if val:
                os.environ.setdefault(k, val)
        global TRIPO_KEY, STUDIO_KEY, MESHY_KEY, HF_TOKEN
        TRIPO_KEY = os.environ.get("SWARM_TRIPO_KEY", TRIPO_KEY)
        STUDIO_KEY = os.environ.get("SWARM_3DAISTUDIO_KEY", STUDIO_KEY)
        MESHY_KEY = os.environ.get("SWARM_MESHY_KEY", MESHY_KEY)
        HF_TOKEN = os.environ.get("SWARM_HF_TOKEN", HF_TOKEN)
    except Exception:
        pass


_env_file_keys()


def _norm(path, base=MODELS_DIR):
    path = str(path or "").strip()
    if not path:
        return ""
    path = os.path.expanduser(path)
    if not os.path.isabs(path):
        path = os.path.join(base, path)
    return os.path.abspath(path)


def _http_raw(method, url, headers=None, json_body=None, timeout=180.0):
    import urllib.request
    import urllib.error
    req = urllib.request.Request(url, method=str(method).upper())
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    body = None
    if json_body is not None:
        body = json.dumps(json_body).encode()
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, body, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        return 0, str(e).encode()


def _walk(obj, fn):
    if isinstance(obj, dict):
        for k, v in obj.items():
            fn(k, v)
            _walk(v, fn)
    elif isinstance(obj, list):
        for it in obj:
            _walk(it, fn)


def _blender_bin():
    exe = os.environ.get("SWARM_BLENDER_BIN") or shutil.which("blender")
    if exe and (os.path.isfile(exe) or shutil.which(exe)):
        return shutil.which(exe) or exe
    return None


def _log(tag, **kw):
    print("[%s] %s" % (tag, " ".join("%s=%s" % (k, v) for k, v in kw.items())), flush=True)


# --------------------------------------------- NVIDIA NIM TRELLIS (utama)
NIM_TRELLIS_URL = "https://ai.api.nvidia.com/v1/genai/microsoft/trellis"
NIM_TRELLIS_PROMPT_MAX = 77      # batas resmi API reference (terverifikasi)
_nv_state = {"minute": 0, "hits": 0, "cooldown": {}, "last": -1}


def _nim_prompt(prompt):
    """Kompres prompt ke <= NIM_TRELLIS_PROMPT_MAX karakter (batas API hosted
    TRELLIS NIM; dipotong di batas kata supaya tidak menggantung di tengah
    kata)."""
    p = " ".join((prompt or "").split())
    if len(p) <= NIM_TRELLIS_PROMPT_MAX:
        return p
    cut = p[:NIM_TRELLIS_PROMPT_MAX]
    sp = cut.rfind(" ")
    if sp > 40:
        cut = cut[:sp]
    return cut.rstrip(",.;:-")


# -------------------------------------------- vision router swarm (gratis)
def _router_cfg():
    """URL/kunci router swarm (N_ai vision) dari env — untuk vision-enriched
    prompt & best-of pick. Kunci hanya dipakai utk header, TIDAK PERNAH dilog."""
    url = (os.environ.get("SWARM_ROUTER_URL") or "").strip().rstrip("/")
    if not url:
        port = (os.environ.get("SWARM_PORT") or "8100").strip()
        url = "http://127.0.0.1:%s/v1" % port
    key = (os.environ.get("SWARM_ROUTER_KEY") or "").strip()
    model = (os.environ.get("SWARM_AI3D_ROUTER_MODEL") or "N_ai").strip()
    return url, key, model


def _router_configured():
    url, key, _ = _router_cfg()
    return bool(url and key)


def _router_vision(image_path, question, timeout=150.0):
    """Kirim gambar+pertanyaan ke model vision router swarm (OpenAI-compat).
    Kembalikan teks jawaban atau None. Anti-keluhan: reasoning_content juga
    dibaca (model reasoning NVIDIA kadang menaruh jawaban di situ)."""
    try:
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
    except Exception:
        return None
    url, key, model = _router_cfg()
    payload = {"model": model, "max_tokens": 700, "messages": [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
            {"type": "text", "text": question}]}]}
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    st, raw = _http_raw("POST", url + "/chat/completions", headers=headers,
                        json_body=payload, timeout=timeout)
    if st != 200:
        _log("router_vision", warn="HTTP %s" % st)
        return None
    try:
        data = json.loads(raw)
        msg = data["choices"][0]["message"]
        for k in ("content", "reasoning_content"):
            v = msg.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    except Exception:
        pass
    return None


def _vision_describe_prompt(concept_path, orig_prompt):
    """Router vision mendeskripsikan gambar konsep -> prompt 3D bahasa
    Inggris <= 70 char utk jalur text-to-3D NIM. Kembalikan None bila gagal."""
    q = ("Look at this concept image of a 3D asset. Write ONE English "
         "text-to-3D prompt, maximum 70 characters, that captures: subject "
         "type, distinctive shapes/features, colors, material. "
         "Output ONLY the prompt, no quotes, no explanation.")
    ans = _router_vision(concept_path, q)
    if not ans:
        return None
    line = ans.strip().splitlines()[0].strip().strip("\"'`").strip()
    line = " ".join(line.split())
    # hanya terima latin (prompt NIM harus Inggris); sisanya buang
    if len(line) < 12 or not all(ord(c) < 128 for c in line):
        return None
    return _nim_prompt(line)


def _vision_score(render_path, orig_prompt):
    """Router vision menilai render kandidat 1-10 vs prompt asal.
    Kembalikan int atau None."""
    q = ("Rate this 3D model render from 1 to 10 for how well it matches "
         "this brief: '%s'. Reply ONLY compact JSON like "
         "'{\"score\": 7, \"issue\": \"short main problem\"}' - no other text."
         % orig_prompt[:120])
    ans = _router_vision(render_path, q)
    if not ans:
        return None
    m = re.search(r'["\']?score["\']?\s*[:=]\s*([1-9]|10)\b', ans)
    return int(m.group(1)) if m else None


def _nv_keys():
    """Kumpulkan SWARM_NV_KEY_1..N — kunci build.nvidia.com yang sama dengan
    router swarm; TRELLIS NIM memakainya secara gratis (rate-limit per kunci)."""
    keys = []
    for i in range(1, 33):
        k = (os.environ.get("SWARM_NV_KEY_%d" % i) or "").strip()
        if k:
            keys.append(k)
    k0 = (os.environ.get("SWARM_NV_KEY") or "").strip()
    if k0:
        keys.append(k0)
    return keys


def _nv_pick_key():
    keys = _nv_keys()
    if not keys:
        return None
    now = time.strftime("%Y%m%d%H%M")
    if _nv_state["minute"] != now:
        _nv_state.update(minute=now, hits=0)
    if _nv_state["hits"] >= 36:          # margin aman di bawah 40 rpm
        return None
    nowts = time.time()
    n = len(keys)
    for off in range(1, n + 1):
        idx = (_nv_state["last"] + off) % n
        k = keys[idx]
        if nowts >= _nv_state["cooldown"].get(k, 0):
            _nv_state["last"] = idx
            _nv_state["hits"] += 1
            return k
    return None


# ------------------------------------------------- Hugging Face token rotation
_hf_state = {"minute": "", "hits": 0, "cooldown": {}, "last": -1}

def _hf_tokens():
    """Kumpulkan SWARM_HF_TOKEN_1..N — token HF read-only untuk Spaces."""
    tokens = []
    for i in range(1, 33):
        t = (os.environ.get("SWARM_HF_TOKEN_%d" % i) or "").strip()
        if t:
            tokens.append(t)
    t0 = (os.environ.get("SWARM_HF_TOKEN") or "").strip()
    if t0:
        tokens.append(t0)
    return tokens


def _hf_pick_token():
    tokens = _hf_tokens()
    if not tokens:
        return None
    now = time.strftime("%Y%m%d%H%M")
    if _hf_state["minute"] != now:
        _hf_state.update(minute=now, hits=0)
    # HF rate-limit per akun ~120 req/menit (conservative 100)
    if _hf_state["hits"] >= 100:
        return None
    nowts = time.time()
    n = len(tokens)
    for off in range(1, n + 1):
        idx = (_hf_state["last"] + off) % n
        t = tokens[idx]
        if nowts >= _hf_state["cooldown"].get(t, 0):
            _hf_state["last"] = idx
            _hf_state["hits"] += 1
            return t
    return None


def _b64_glb_from_response(raw, out_glb):
    """Ekstrak GLB base64 dari respons NIM (artifacts[].base64 dkk)."""
    try:
        data = json.loads(raw)
    except Exception:
        return None
    cands = []

    def _find(k, v):
        if isinstance(v, str) and len(v) > 256 and k in (
                "base64", "b64", "glb", "content", "data", "model"):
            cands.append(v)
            if "base64," in v[:64]:
                cands.append(v.split("base64,", 1)[1])
    _walk(data, _find)
    for c in cands:
        try:
            blob = base64.b64decode(c, validate=False)
        except Exception:
            continue
        if len(blob) < 512 or blob[:4] != b"glTF":
            continue
        with open(out_glb, "wb") as f:
            f.write(blob)
        return out_glb
    return None


def backend_nv_trellis(prompt, image_path, out_glb, timeout_s=600, seed=0):
    """TRELLIS ASLI di NVIDIA NIM hosted (build.nvidia.com/microsoft/trellis).
    Kunci = SWARM_NV_KEY_n (sama dgn router). Respons: JSON berisi
    artifacts[].base64 (GLB) — di-decode lalu disimpan.

    AKURASI v7 (diverifikasi dr API reference resmi, Des 2026): endpoint
    hosted ini TIDAK menerima gambar bebas — parameter 'image' hanya menerima
    'data:image/png;example_id,0..3' (4 gambar contoh tetap). Base64 gambar
    bebas akan ditolak 422. Maka backend ini TEXT-TO-3D SAJA; prompt > 77
    karakter dikompres oleh _nim_prompt(). 'image_path' diabaikan (dipakai
    upstream lewat vision-enriched prompt oleh generate())."""
    if not _nv_keys():
        return None
    if not (prompt or "").strip():
        return None
    p = _nim_prompt(prompt)
    payload = {"prompt": p, "mode": "text", "no_texture": False,
               "slat_cfg_scale": 3, "ss_cfg_scale": 7.5,
               "slat_sampling_steps": 25, "ss_sampling_steps": 25,
               "seed": int(seed) % 4294967295}
    for _ in range(max(2, len(_nv_keys()))):
        key = _nv_pick_key()
        if not key:
            return None
        st, raw = _http_raw("POST", NIM_TRELLIS_URL,
                            headers={"Authorization": "Bearer " + key,
                                     "Accept": "application/json"},
                            json_body=payload, timeout=timeout_s)
        if st == 200:
            got = _b64_glb_from_response(raw, out_glb)
            if got:
                _log("nv_trellis", ok="GLB %dKB (prompt %d char)"
                     % (os.path.getsize(out_glb) // 1024, len(p)))
                return out_glb
            _log("nv_trellis", warn="HTTP 200 tapi GLB tak terkandung")
            break
        if st in (401, 403):
            _log("nv_trellis", warn="HTTP %s — kunci ditolak, coba kunci lain" % st)
            _nv_state["cooldown"][key] = time.time() + 3600
            continue
        if st == 429:
            _log("nv_trellis", warn="HTTP 429 — rate-limit, kunci didinginkan")
            _nv_state["cooldown"][key] = time.time() + 120
            continue
        _log("nv_trellis", warn="HTTP %s: %s" % (st, (raw or b"")[:160]))
        break
    return None


# -------------------------------------- TRELLIS NIM self-host (opsional GPU)
def backend_nim_local(prompt, image_path, out_glb, timeout_s=600):
    """TRELLIS NIM SELF-HOSTED via docker (nvcr.io/nim/microsoft/trellis;
    jalankan dgn -e NIM_MODEL_VARIANT=large:text+large:image). Endpoint
    /v1/infer MENERIMA image base64 (berbeda dgn hosted ai.api.nvidia.com
    yang hanya example_id) — sumber: docs NIM visual-genai + halaman deploy
    resmi. Aktif hanya bila SWARM_NIM_LOCAL_URL di-set (default off)."""
    base = (os.environ.get("SWARM_NIM_LOCAL_URL") or "").strip().rstrip("/")
    if not base:
        return None
    attempts = []
    if image_path and os.path.isfile(image_path):
        try:
            with open(image_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            mime = "image/jpeg" if image_path.lower().endswith((".jpg", ".jpeg")) \
                else "image/png"
            attempts.append({"prompt": _nim_prompt(prompt), "mode": "image",
                            "image": "data:%s;base64,%s" % (mime, b64), "seed": 0})
        except Exception:
            pass
    if (prompt or "").strip():
        attempts.append({"prompt": _nim_prompt(prompt), "mode": "text", "seed": 0})
    for payload in attempts:
        st, raw = _http_raw("POST", base + "/v1/infer",
                            headers={"Accept": "application/json"},
                            json_body=payload, timeout=timeout_s)
        if st == 200 and _b64_glb_from_response(raw, out_glb):
            _log("nim_local", ok="GLB %dKB" % (os.path.getsize(out_glb) // 1024))
            return out_glb
        _log("nim_local", warn="HTTP %s: %s" % (st, (raw or b"")[:160]))
    return None


# -------------------------------------------- HF Spaces (TRELLIS.2 / Hunyuan3D)
_BACKEND_STATE = os.path.join(MODELS_DIR, "backend_state.json")
_HF_TIMEOUT = int(os.environ.get("SWARM_AI3D_HF_TIMEOUT", "420"))


def _state_get(name):
    try:
        with open(_BACKEND_STATE, "r", encoding="utf-8") as f:
            e = (json.load(f) or {}).get(name) or {}
        if float(e.get("blocked_until", 0)) > time.time():
            return e
    except Exception:
        pass
    return None


def _state_set(name, seconds, reason):
    try:
        os.makedirs(MODELS_DIR, exist_ok=True)
        try:
            with open(_BACKEND_STATE, "r", encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            d = {}
        d[name] = {"blocked_until": time.time() + seconds, "reason": str(reason)[:200]}
        with open(_BACKEND_STATE, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
    except Exception:
        pass


_TTL_RETRY = re.compile(r"Try again in (\d+):(\d+):(\d+)", re.I)
_TTL_HARD = re.compile(r"(larger than the maximum|Subscribe to Hugging Face PRO)", re.I)


def _hf_quota_seconds(msg):
    m = _TTL_RETRY.search(msg or "")
    if m:
        h, mi, s = (int(x) for x in m.groups())
        return h * 3600 + mi * 60 + s + 60
    if _TTL_HARD.search(msg or ""):
        return 6 * 3600
    return 0


def _gradio_predict(space, api_name, kwargs, timeout_s):
    """Panggil HF Space via gradio_client dgn timeout keras. Kembalikan
    (result, None) atau (None, pesan_error; diawali 'QUOTA <detik> ' bila
    kuota GPU ZeroGPU habis — dipakai utk cooldown otomatis).
    Token dirotasi via SWARM_HF_TOKEN_1..N (mirip SWARM_NV_KEY_n)."""
    try:
        from gradio_client import Client  # type: ignore
    except Exception as e:
        return None, "gradio_client belum terpasang: %s" % e
    from concurrent.futures import ThreadPoolExecutor
    
    # Try each available token
    tokens = _hf_tokens()
    if not tokens:
        tokens = [None]  # fallback to anonymous
    
    for token in tokens:
        ex = ThreadPoolExecutor(max_workers=1)
        try:
            def _call(tok=token):
                c = Client(space, verbose=False, token=tok)
                return c.predict(**kwargs, api_name=api_name)
            fut = ex.submit(_call)
            try:
                return fut.result(timeout=timeout_s), None
            except Exception as e:
                msg = "%s: %s" % (type(e).__name__, str(e))
                q = _hf_quota_seconds(msg)
                if q:
                    _log("hf_token", warn="QUOTA token=%s... cooldown=%ds" % (token[:12] if token else "anon", q))
                    _hf_state["cooldown"][token] = time.time() + q
                return None, ("QUOTA %d %s" % (q, msg)) if q else msg
        finally:
            ex.shutdown(wait=False)
    return None, "semua HF token habis/cooldown"


def _pick_glb(result, out_glb):
    if not result:
        return None
    items = result if isinstance(result, (list, tuple)) else [result]
    paths = [x for x in items if isinstance(x, str) and os.path.isfile(x) and
             x.lower().endswith(".glb") and os.path.getsize(x) > 2048]
    if not paths:
        return None
    shutil.copyfile(paths[0], out_glb)
    return out_glb


def backend_hf_trellis2(prompt, image_path, out_glb, timeout_s=0):
    """TRELLIS.2-4B (image-to-3D, PBR, resolusi 512/1024/1536) via HF Space
    microsoft/TRELLIS.2 — GRATIS. Tanpa token (anonim) kuota sangat kecil;
    SWARM_HF_TOKEN dari akun HF GRATIS memberi kuota ~5 menit GPU/hari
    (akun PRO membuka lebih). v7: resolusi/tekstur via env + tangga turun
    otomatis 1024 -> 512 saat kena batas durasi GPU, sebelum cooldown."""
    if _state_get("hf_trellis2"):
        return None
    if not image_path or not os.path.isfile(image_path):
        return None
    try:
        from gradio_client import handle_file  # type: ignore
    except Exception as e:
        _log("hf_trellis2", warn="gradio_client belum terpasang: %s" % e)
        return None
    res_hi = (os.environ.get("SWARM_AI3D_T2_RES") or "1024").strip()
    tex_hi = int(os.environ.get("SWARM_AI3D_T2_TEX") or 2048)
    dec_hi = 300000 if res_hi != "512" else 100000
    if res_hi == "512":
        tex_hi = min(tex_hi, 1024); dec_hi = min(dec_hi, 100000)
    kw_hi = dict(image=handle_file(image_path), seed=0, resolution=res_hi,
              ss_guidance_strength=7.5, ss_guidance_rescale=0.7, ss_sampling_steps=12,
              ss_rescale_t=5.0, shape_slat_guidance_strength=7.5,
              shape_slat_guidance_rescale=0.5, shape_slat_sampling_steps=12,
              shape_slat_rescale_t=3.0, tex_slat_guidance_strength=1.0,
              tex_slat_guidance_rescale=0.0, tex_slat_sampling_steps=12,
              tex_slat_rescale_t=3.0, decimation_target=dec_hi, texture_size=tex_hi)
    res, err = _gradio_predict("microsoft/TRELLIS.2", "/generate_glb", kw_hi,
                               timeout_s or _HF_TIMEOUT)
    if res is None and err and err.startswith("QUOTA ") and res_hi != "512":
        # tangga turun: 1x coba resolusi 512 (lebih ringan, kadang lolos
        # batas durasi GPU akun gratis) SEBELUM cooldown panjang
        _log("hf_trellis2", warn="kuota pd %s — coba 512 sekali" % res_hi)
        kw_lo = dict(kw_hi, resolution="512", texture_size=min(tex_hi, 1024),
                     decimation_target=min(dec_hi, 100000))
        res, err = _gradio_predict("microsoft/TRELLIS.2", "/generate_glb", kw_lo,
                                   timeout_s or _HF_TIMEOUT)
        if res is not None:
            _log("hf_trellis2", ok="GLB 512 lolos batas kuota")
    got = _pick_glb(res, out_glb)
    if got:
        _log("hf_trellis2", ok="GLB %dKB" % (os.path.getsize(out_glb) // 1024))
        return out_glb
    if err:
        if err.startswith("QUOTA "):
            secs = int(err.split(" ", 2)[1] or 0) or 3600
            _state_set("hf_trellis2", secs, err.split(" ", 2)[2])
            _log("hf_trellis2", warn="kuota GPU — dilewati %ds: %s" % (secs, err[:120]))
        else:
            _log("hf_trellis2", warn=err[:200])
        return None
    return _pick_glb(res, out_glb)


def backend_hf_hunyuan(prompt, image_path, out_glb, timeout_s=0):
    """Hunyuan3D-2.1 (shape + tekstur) via HF Space tencent/Hunyuan3D-2.1 —
    GRATIS; kuota anonim terbatas (SWARM_HF_TOKEN menambah kuota)."""
    if _state_get("hf_hunyuan"):
        return None
    if not image_path or not os.path.isfile(image_path):
        return None
    try:
        from gradio_client import handle_file  # type: ignore
    except Exception as e:
        _log("hf_hunyuan", warn="gradio_client belum terpasang: %s" % e)
        return None
    kw = dict(image=handle_file(image_path), steps=30, guidance_scale=5.0,
              seed=1234, octree_resolution=256, check_box_rembg=True,
              num_chunks=8000, randomize_seed=False)
    res, err = _gradio_predict("tencent/Hunyuan3D-2.1", "/generation_all", kw,
                               timeout_s or _HF_TIMEOUT)
    if err:
        if err.startswith("QUOTA "):
            secs = int(err.split(" ", 2)[1] or 0) or 3600
            _state_set("hf_hunyuan", secs, err.split(" ", 2)[2])
            _log("hf_hunyuan", warn="kuota GPU — dilewati %ds: %s" % (secs, err[:120]))
        else:
            _log("hf_hunyuan", warn=err[:200])
        return None
    return _pick_glb(res, out_glb)


# ------------------------------------------------------- TripoSR lokal (CPU)
def _tripo_sr_ready():
    d = os.environ.get("SWARM_TRIPOSR_DIR", "")
    if not d:
        return False
    if os.path.isfile(os.path.join(d, ".ready")):
        return True
    return bool(os.path.isfile(os.path.join(d, "venv", "bin", "python")) and
                os.path.isdir(os.path.join(d, "TripoSR")))


def backend_tripo_sr(prompt, image_path, out_glb, timeout_s=0):
    """TripoSR LOKAL (StabilityAI) — jaringan saraf image-to-3D ASLI di CPU,
    offline & gratis (tanpa kunci/GPU). Setup sekali: ./setup_triposr.sh.
    Kualitas menengah: DI ATAS parametrik jauh, DI BAWAH TRELLIS.2/Hunyuan."""
    d = os.environ.get("SWARM_TRIPOSR_DIR", "")
    if not d or not _tripo_sr_ready():
        return None
    if not image_path or not os.path.isfile(image_path):
        return None
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tripo_sr_worker.py")
    if not os.path.isfile(worker):
        return None
    repo = os.path.join(d, "TripoSR")
    py = os.path.join(d, "venv", "bin", "python")
    if not os.path.isfile(py):
        py = sys.executable
    timeout = timeout_s or int(os.environ.get("SWARM_AI3D_TRIPOSR_TIMEOUT", "900"))
    try:
        r = subprocess.run([py, worker, "--image", os.path.abspath(image_path),
                            "--out", os.path.abspath(out_glb), "--repo", repo,
                            "--res", os.environ.get("SWARM_TRIPOSR_RES", "160")],
                           capture_output=True, text=True, timeout=timeout)
    except Exception as e:
        _log("tripo_sr", warn="%s: %s" % (type(e).__name__, e))
        return None
    ok = os.path.isfile(out_glb) and os.path.getsize(out_glb) > 2000
    if not ok:
        _log("tripo_sr", warn="exit %s tail=%s" % (r.returncode, (r.stderr or "")[-200:]))
        return None
    return out_glb


# ---------------------------------------------------------- palet & material
PALETTE = {
    "metal": (0.75, 0.77, 0.80), "chrome": (0.85, 0.87, 0.90), "steel": (0.55, 0.58, 0.62),
    "iron": (0.40, 0.42, 0.45), "gold": (0.85, 0.67, 0.20), "silver": (0.88, 0.89, 0.92),
    "red": (0.78, 0.18, 0.18), "blue": (0.18, 0.32, 0.78), "green": (0.16, 0.55, 0.28),
    "yellow": (0.90, 0.78, 0.10), "orange": (0.92, 0.48, 0.12), "purple": (0.48, 0.20, 0.62),
    "pink": (0.92, 0.52, 0.66), "white": (0.92, 0.92, 0.94), "black": (0.10, 0.10, 0.12),
    "gray": (0.55, 0.55, 0.58), "grey": (0.55, 0.55, 0.58), "brown": (0.45, 0.30, 0.18),
    "wood": (0.55, 0.36, 0.20), "copper": (0.72, 0.45, 0.33), "emerald": (0.05, 0.78, 0.45),
    "teal": (0.10, 0.62, 0.60), "skin": (0.94, 0.78, 0.65), "pastel": (0.85, 0.80, 0.90),
}
METAL_HINTS = ("metal", "chrome", "steel", "iron", "gold", "silver", "copper", "robot", "mekanik", "mech")
GLOW_HINTS = ("glow", "neon", "emissive", "lampu", "led", "cyber")


def _prompt_color(prompt):
    low = " " + (prompt or "").lower() + " "
    for name, rgb in PALETTE.items():
        if re.search(r"(?<![a-z])%s(?![a-z])" % name, low):
            return name, rgb
    return None, (0.62, 0.62, 0.66)


def _material_hints(prompt):
    low = (prompt or "").lower()
    metal = any(h in low for h in METAL_HINTS)
    glow = any(h in low for h in GLOW_HINTS)
    return {"metallic": 0.9 if metal else 0.05,
            "roughness": 0.25 if metal else 0.55,
            "emission": (2.5, 2.0, 2.5) if glow else None}


# ------------------------------------------------------- gambar konsep (text->image)
def _crop_watermark_corner(src, dst):
    """Buang pojok kanan-bawah (tempat watermark umum) — aman utk subyek di tengah."""
    try:
        from PIL import Image
        with Image.open(src) as im:
            w, h = im.size
            im.crop((0, 0, int(w * 0.90), int(h * 0.93))).save(dst)
        return dst
    except Exception as e:
        _log("concept", warn="crop gagal (%s) — pakai asli" % type(e).__name__)
        return src


def _fg_mask_local(a, thr=0.16, k=21):
    """Mask foreground dgn latar LOKAL-median (robust gradien/vinyet — median
    filter jendela besar memperkirakan latar per-piksel; subyek menonjol
    sebagai residu). a: array float 0..1 HxWx3. Kembalikan mask bool."""
    import numpy as np
    from scipy import ndimage
    bg = np.stack([ndimage.median_filter(a[:, :, c], size=k) for c in range(3)],
                  axis=2)
    d = np.linalg.norm(a - bg, axis=2)
    return d > thr


def _concept_score(img_path):
    """Skor kelayakan gambar konsep utk image-to-3D (0-100 atau -1 bila buruk):
    latar relatif seragam (lokal-median), subyek tunggal SOLID (bukan
    ring/halo/figura). Deteksi: rasio foreground masuk akal (3-60%) DAN
    komponen terbesar tidak berongga (ring/halo: luas-isi >> luas-nyata)."""
    try:
        import numpy as np
        from PIL import Image
        im = Image.open(img_path).convert("RGB")
        im.thumbnail((256, 256))          # mask di resolusi rendah — cepat
        a = np.asarray(im).astype(np.float32) / 255.0
        mask = _fg_mask_local(a)
        fg = float(mask.mean())
        if fg < 0.03 or fg > 0.60:
            return -1, fg, 0.0
        from scipy import ndimage
        lab, n = ndimage.label(mask)
        if n < 1:
            return -1, fg, 0.0
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        biggest = int(np.argmax(sizes)) + 1
        comp = lab == biggest
        filled = ndimage.binary_fill_holes(comp)
        hollow = float(filled.sum()) / max(1.0, float(comp.sum()))
        if hollow > 1.30:          # ring/halo/figura -> buruk utk image-to-3D
            return -1, fg, hollow
        solid = float(comp.sum()) / max(1.0, float(mask.sum()))
        score = 100 - abs(fg - 0.22) * 100 - max(0.0, hollow - 1.0) * 40 \
                - max(0.0, 0.75 - solid) * 60
        return score, fg, hollow
    except Exception:
        return 50.0, 0.2, 1.0      # tak bisa dinilai -> anggap sedang


def concept_image(prompt, out_dir, size=1024, tries=3):
    """Teks -> gambar konsep bersih (subyek tunggal, latar netral) via Pollinations
    flux + nologo. Ini HANYA intermediate (dipakai utk image-to-3D & conditioning),
    bukan output user; pojok watermark tetap di-crop sebelum dipakai.
    v7: retry sampai 3x (seed beda + backoff, Pollinations kadang 503) DAN
    validasi kelayakan tiap kandidat (latar seragam, bukan ring/halo) — kandidat
    buruk ditolak, kandidat terbaik dipakai."""
    try:
        from PIL import Image
    except Exception:
        return None
    safe = (prompt or "3d model")[:180]
    full_prompt = (quote("3d render of a single %s, full body, centered, neutral "
                         "studio lighting, plain flat light gray background, high "
                         "detail, no text, no watermark, no border, no halo, no ring, "
                         "no vignette, no background elements" % safe))
    raw = os.path.join(out_dir, "concept_raw.png")
    cut = os.path.join(out_dir, "concept.png")
    best = None            # (score, cut_path)
    for attempt in range(tries):
        seed = (int(time.time()) % 100000) + attempt * 137
        url = ("https://image.pollinations.ai/prompt/%s?width=%d&height=%d"
               "&nologo=true&model=flux&seed=%d" % (full_prompt, size, size, seed))
        status, content = _http_raw("GET", url, timeout=240.0)
        if status != 200 or not content or len(content) < 500:
            _log("concept", warn="percobaan %d/%d: HTTP %s — retry" % (attempt + 1, tries, status))
            time.sleep(3 + attempt * 5)
            continue
        cand_raw = raw if attempt == 0 else raw.replace(".png", "_%d.png" % attempt)
        with open(cand_raw, "wb") as f:
            f.write(content)
        cand_cut = cut if attempt == 0 else cut.replace(".png", "_%d.png" % attempt)
        cand_cut = _crop_watermark_corner(cand_raw, cand_cut)
        score, fg, hollow = _concept_score(cand_cut)
        _log("concept", kandidat=attempt + 1, score=round(score, 1),
             fg=round(fg, 3), hollow=round(hollow, 2))
        if score >= 0 and (best is None or score > best[0]):
            best = (score, cand_cut)
        if score >= 60:      # cukup bagus — jangan buang kuota
            break
        time.sleep(2)
    if best:
        return best[1]
    _log("concept", warn="gagal / semua kandidat tak layak setelah %d percobaan" % tries)
    return None


# --------------------------------------------------------------- backends API
def _poll_task(base, poll_paths, headers, tid, timeout_s, interval=6.0):
    deadline = time.time() + timeout_s
    final = None
    while time.time() < deadline:
        time.sleep(interval)
        for tpl in poll_paths:
            st, raw = _http_raw("GET", base + (tpl % tid), headers, timeout=60)
            if st == 200:
                break
        if st != 200:
            continue
        try:
            final = json.loads(raw)
        except Exception:
            continue
        status = {}

        def _find(k, v):
            if k == "status" and isinstance(v, str):
                status["v"] = v.lower()
        _walk(final, _find)
        s = status.get("v", "")
        if s in ("success", "succeeded", "done", "complete", "completed", "finished"):
            return final
        if s in ("failed", "error", "cancelled", "canceled"):
            return None
    return final


def _extract_glb(final, out):
    urls = []

    def _find(k, v):
        if isinstance(v, str) and v.startswith("http") and (
                ".glb" in v or k in ("asset_url", "model_url", "output_url", "pbr_model")):
            urls.append(v)
    _walk(final or {}, _find)
    if not urls:
        return None
    st, content = _http_raw("GET", urls[0], timeout=300)
    if st != 200 or not content:
        return None
    with open(out, "wb") as f:
        f.write(content)
    return out


def _image_to_payload_url(image_path):
    """File lokal -> data URL base64 (banyak API image-to-3D menerimanya;
    bila ditolak, backend akan fallback ke text-to-3D secara otomatis)."""
    if not image_path or not os.path.isfile(image_path):
        return None
    try:
        with open(image_path, "rb") as f:
            raw = f.read()
        if len(raw) > 9_000_000:
            return None
        b64 = base64.b64encode(raw).decode("ascii")
        mime = "image/png" if image_path.lower().endswith(".png") else "image/jpeg"
        return "data:%s;base64,%s" % (mime, b64)
    except Exception:
        return None


def backend_tripo(prompt, image_path, out_glb, timeout_s=600):
    key = TRIPO_KEY
    if not key:
        return None
    base = "https://openapi.tripo3d.ai"
    headers = {"Authorization": "Bearer " + key}
    img_url = _image_to_payload_url(image_path)
    if img_url:
        body, path = {"image_url": img_url}, "/v3/generation/image-to-model"
    else:
        body, path = {"prompt": prompt, "texture": True, "pbr": True}, \
                     "/v3/generation/text-to-model"
    st, raw = _http_raw("POST", base + path, headers, json_body=body, timeout=90)
    if st != 200:
        _log("tripo", warn="create HTTP %s" % st)
        return None
    try:
        data = json.loads(raw)
    except Exception:
        return None
    task_id = {}

    def _find_id(k, v):
        if k in ("task_id", "id") and v and not isinstance(v, (dict, list)):
            task_id.setdefault("id", str(v))
    _walk(data, _find_id)
    tid = task_id.get("id")
    if not tid:
        return None
    final = _poll_task(base, ["/v3/task/%s", "/v3/tasks/%s", "/v3/generation/task/%s"],
                       headers, tid, timeout_s)
    return _extract_glb(final, out_glb)


def backend_3daistudio(prompt, image_path, out_glb, timeout_s=600):
    key = STUDIO_KEY
    if not key:
        return None
    base = "https://api.3daistudio.com"
    headers = {"Authorization": "Bearer " + key}
    img_url = _image_to_payload_url(image_path)
    if img_url:
        body, path = {"image": img_url}, "/v1/3d-models/tripo/image-to-3d/p2/"
    else:
        body, path = {"prompt": prompt, "enable_pbr": True}, \
                     "/v1/3d-models/tripo/text-to-3d/p2/"
    st, raw = _http_raw("POST", base + path, headers, json_body=body, timeout=90)
    if st != 200:
        _log("3daistudio", warn="create HTTP %s" % st)
        return None
    try:
        data = json.loads(raw)
    except Exception:
        return None
    task_id = {}

    def _find_id(k, v):
        if k in ("task_id", "id") and v and not isinstance(v, (dict, list)):
            task_id.setdefault("id", str(v))
    _walk(data, _find_id)
    tid = task_id.get("id")
    if not tid:
        return None
    final = _poll_task(base, ["/v1/generation-request/%s/status/"], headers, tid, timeout_s)
    return _extract_glb(final, out_glb)


def backend_meshy(prompt, image_path, out_glb, timeout_s=600):
    key = MESHY_KEY
    if not key:
        return None
    base = "https://api.meshy.ai"
    headers = {"Authorization": "Bearer " + key}
    img_url = _image_to_payload_url(image_path)
    if img_url:
        body, path = {"image_url": img_url}, "/openapi/v2/image-to-3d"
    else:
        body, path = {"prompt": prompt, "enable_pbr": True,
                      "target_formats": ["glb"]}, "/openapi/v2/text-to-3d"
    st, raw = _http_raw("POST", base + path, headers, json_body=body, timeout=90)
    if st != 200:
        _log("meshy", warn="create HTTP %s" % st)
        return None
    try:
        data = json.loads(raw)
    except Exception:
        return None
    task_id = {}

    def _find_id(k, v):
        if k in ("task_id", "id") and v and not isinstance(v, (dict, list)):
            task_id.setdefault("id", str(v))
    _walk(data, _find_id)
    tid = task_id.get("id")
    if not tid:
        return None
    final = _poll_task(base, ["/openapi/v2/tasks/%s"], headers, tid, timeout_s)
    return _extract_glb(final, out_glb)


# ----------------------------------------------------- backends lokal (riset)
def _py_with_dir(repo_dir):
    """Pilih interpreter repo (venv sendiri bila ada) lalu kembalikan cmd."""
    venv_py = os.path.join(repo_dir, ".venv", "bin", "python")
    if os.path.isfile(venv_py):
        return venv_py
    return sys.executable


def _local_repo_generate(repo_dir, code, image_path, prompt, out_glb):
    """Jalankan pipeline lokal (TRELLIS/Hunyuan3D) lewat subprocess terisolasi;
    kode dijalankan dengan cwd=repo_dir sehingga bobot & dependensi ketemu."""
    if not repo_dir or not os.path.isdir(repo_dir):
        return None
    py = _py_with_dir(repo_dir)
    img = _norm(image_path, SWARM_DIR) if image_path else ""
    script = code.replace("__IMAGE__", json.dumps(img)).replace("__PROMPT__", json.dumps(prompt)) \
                .replace("__OUT__", json.dumps(os.path.abspath(out_glb)))
    tmp = os.path.join(SWARM_DIR, "models", "_nai_local_%d.py" % int(time.time()))
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(script)
    try:
        r = subprocess.run([py, tmp], cwd=repo_dir, capture_output=True, text=True,
                           timeout=int(os.environ.get("SWARM_AI3D_LOCAL_TIMEOUT", "900")))
        ok_file = os.path.isfile(out_glb) and os.path.getsize(out_glb) > 2000
        if not ok_file:
            _log("local", warn="exit %s tail=%s" % (r.returncode, (r.stdout or r.stderr or "")[-300:]))
            return None
        return out_glb
    except Exception as e:
        _log("local", warn="%s: %s" % (type(e).__name__, e))
        return None
    finally:
        try:
            os.remove(tmp)
        except Exception:
            pass


_TRELLIS_CODE = """
import os, json
img = __IMAGE__ or None
prompt = __PROMPT__
out = __OUT__
from trellis.pipelines import TrellisImageTo3DPipeline
pipe = TrellisImageTo3DPipeline.from_pretrained(os.environ.get("SWARM_TRELLIS_MODEL",
      "JeffreyXiang/TRELLIS-image-large"))
kw = {"seed": 0, "formats": ["glb"]}
if img:
    outs = pipe.run(img, **kw)
else:
    outs = pipe.run(prompt, **kw)
path = outs["glb"] if isinstance(outs, dict) else outs
os.replace(path, out)
"""

_HUNYUAN_CODE = """
import os, json
img = __IMAGE__ or None
prompt = __PROMPT__
out = __OUT__
from hy3dgen.shapegen import Hunyuan3DDiTFlow2ImageTo3DPipeline
pipe = Hunyuan3DDiTFlow2ImageTo3DPipeline.from_pretrained(os.environ.get("SWARM_HUNYUAN_MODEL",
      "tencent/Hunyuan3D-2"))
src = img or prompt
mesh = pipe(image=src) if img else pipe(prompt=src)
mesh.export(out)
"""


def backend_trellis_local(prompt, image_path, out_glb):
    repo = os.environ.get("SWARM_TRELLIS_DIR", "")
    if not repo:
        return None
    return _local_repo_generate(repo, _TRELLIS_CODE, image_path, prompt, out_glb)


def backend_hunyuan_local(prompt, image_path, out_glb):
    repo = os.environ.get("SWARM_HUNYUAN_DIR", "")
    if not repo:
        return None
    return _local_repo_generate(repo, _HUNYUAN_CODE, image_path, prompt, out_glb)


# ------------------------------------------------------- fallback parametrik
def backend_parametric(prompt, image_path=None, out_glb=None):
    """Fallback terakhir TANPA API/GPU/Blender: komposisi primitif trimesh dari
    kata kunci + warna prompt. Kualitas placeholder — gunakan backends di atas."""
    if out_glb is None:
        out_glb = os.path.join(MODELS_DIR, "parametric_%d.glb" % int(time.time()))
    try:
        import trimesh
        import numpy as np
    except Exception as e:
        _log("parametric", warn="trimesh hilang: %s" % e)
        return None
    low = (prompt or "").lower()
    color_name, rgb = _prompt_color(prompt)

    def box(ext, pos):
        m = trimesh.creation.box(extents=ext)
        m.apply_translation(pos)
        return m

    def cyl(r, h, pos, z_axis=True):
        m = trimesh.creation.cylinder(radius=r, height=h, sections=24)
        if not z_axis:
            m.apply_transform(trimesh.transformations.rotation_matrix(
                1.5708, [1, 0, 0]))
        m.apply_translation(pos)
        return m

    def sph(r, pos):
        m = trimesh.creation.icosphere(subdivisions=3, radius=r)
        m.apply_translation(pos)
        return m

    parts = []
    if any(w in low for w in ("robot", "mech", "android", "cyborg")):
        parts += [box([0.9, 0.5, 1.2], (0, 0, 0.6)),          # torso
                  sph(0.33, (0, 0, 1.62)),                      # kepala
                  cyl(0.12, 0.9, (-0.62, 0, 0.35), False),      # lengan L
                  cyl(0.12, 0.9, (0.62, 0, 0.35), False),
                  box([0.34, 0.34, 0.8], (-0.25, 0, -0.55)),    # kaki
                  box([0.34, 0.34, 0.8], (0.25, 0, -0.55))]
    elif any(w in low for w in ("creature", "monster", "beast", "hewan", "organic")):
        parts += [sph(0.55, (0, 0, 0.55)), sph(0.35, (0, 0.55, 0.95)),
                  sph(0.18, (-0.55, 0, 0.75)), sph(0.18, (0.55, 0, 0.75)),
                  cyl(0.16, 0.7, (-0.28, -0.12, 0.14)), cyl(0.16, 0.7, (0.28, -0.12, 0.14)),
                  sph(0.3, (0, -0.62, 0.42))]                   # ekor
    elif any(w in low for w in ("car", "mobil", "vehicle", "roda")):
        parts += [box([1.8, 0.8, 0.5], (0, 0, 0.45)),
                  box([0.9, 0.7, 0.4], (-0.05, 0, 0.85)),
                  cyl(0.22, 0.12, (-0.6, 0.42, 0.2), False), cyl(0.22, 0.12, (0.6, 0.42, 0.2), False),
                  cyl(0.22, 0.12, (-0.6, -0.42, 0.2), False), cyl(0.22, 0.12, (0.6, -0.42, 0.2), False)]
    else:  # generik: patung/vas/abstrak
        parts += [cyl(0.42, 1.1, (0, 0, 0.55)), sph(0.5, (0, 0, 1.25))]
    mesh = trimesh.util.concatenate(parts)
    face_colors = (np.array((*[int(c * 255) for c in rgb], 255))).reshape(1, 4)
    mesh.visual.face_colors = np.tile(face_colors, (len(mesh.faces), 1))
    os.makedirs(os.path.dirname(out_glb) or ".", exist_ok=True)
    mesh.export(out_glb)
    return out_glb


# ------------------------------------------------------------ post-processing
def postprocess(glb_path, face_budget=None, smooth=True):
    """Bersih-bersih mesh: merge vertex, isi lubang, decimate ke budget,
    smoothing Taubin, recenter + skala. Mengembalikan (path, stats)."""
    face_budget = face_budget or FACE_BUDGET
    try:
        import trimesh
        import numpy as np
    except Exception as e:
        _log("post", warn="trimesh hilang: %s" % e)
        return glb_path, {}
    try:
        loaded = trimesh.load(glb_path, process=True)
        if isinstance(loaded, trimesh.Scene):
            geoms = [g for g in loaded.geometry.values() if hasattr(g, "faces")]
            mesh = trimesh.util.concatenate(geoms) if len(geoms) > 1 else geoms[0]
        else:
            mesh = loaded
        if not hasattr(mesh, "faces") or len(mesh.faces) == 0:
            return glb_path, {}
        try:
            mesh.fill_holes()
        except Exception:
            pass
        if len(mesh.faces) > face_budget:
            try:
                mesh = mesh.simplify_quadric_decimation(face_count=face_budget)
            except Exception:
                try:
                    import fast_simplification
                    faces, verts = fast_simplification.simplify(
                        mesh.faces.astype(np.int32), mesh.vertices, target_count=face_budget)
                    mesh = trimesh.Trimesh(verts, faces)
                except Exception as e:
                    _log("post", warn="decimate dilewati: %s" % type(e).__name__)
        if smooth:
            try:
                trimesh.smoothing.filter_taubin(mesh, lamb=0.5, mu=-0.53, iterations=8)
            except Exception:
                pass
        try:
            mesh.apply_translation(-mesh.centroid)
            scale = float(np.max(np.abs(mesh.extents))) or 1.0
            mesh.apply_scale(1.8 / max(scale, 1e-9))
        except Exception:
            pass
        mesh.export(glb_path)
        stats = {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
                 "watertight": bool(mesh.is_watertight),
                 "bounds": [round(float(x), 3) for x in mesh.bounds.flatten()]}
        return glb_path, stats
    except Exception as e:
        _log("post", warn="%s: %s" % (type(e).__name__, e))
        return glb_path, {}


# ------------------------------------------------------------------- render
_B_HERO = """
import bpy, math, os
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=__GLB__)
objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
if not objs:
    raise SystemExit("tidak ada MESH")
import mathutils
lo = mathutils.Vector((1e9, 1e9, 1e9)); hi = mathutils.Vector((-1e9, -1e9, -1e9))
for o in objs:
    for c in o.bound_box:
        v = o.matrix_world @ mathutils.Vector(c)
        lo.x = min(lo.x, v.x); lo.y = min(lo.y, v.y); lo.z = min(lo.z, v.z)
        hi.x = max(hi.x, v.x); hi.y = max(hi.y, v.y); hi.z = max(hi.z, v.z)
center = (lo + hi) * 0.5
radius = max((hi - lo).length * 0.5, 0.001)
world = bpy.data.worlds.new("w"); world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (__BG_R__, __BG_G__, __BG_B__, 1.0)
bg.inputs[1].default_value = 0.35
bpy.context.scene.world = world
def light(name, kind, loc, energy, angle=0.5):
    data = bpy.data.lights.new(name, kind)
    data.energy = energy
    if kind == 'AREA':
        data.size = radius * 3
    lamp = bpy.data.objects.new(name, data)
    lamp.location = loc
    if kind == 'SPOT':
        lamp.rotation_euler = angle_math(angle)
    bpy.context.scene.collection.objects.link(lamp)
def angle_math(a):
    return (math.radians(70), 0, math.radians(a))
light("key", 'AREA', (center.x + radius*2.2, center.y - radius*2.2, center.z + radius*2.6), 6.0 * max(radius, 0.3))
light("fill", 'AREA', (center.x - radius*3.0, center.y - radius*1.2, center.z + radius*1.2), 2.0 * max(radius, 0.3))
light("rim", 'AREA', (center.x - radius*0.5, center.y + radius*3.2, center.z + radius*2.8), 3.0 * max(radius, 0.3))
for o in objs:
    if not o.data.materials:
        mat = bpy.data.materials.new("nai")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (__R__, __G__, __B__, 1.0)
        bsdf.inputs["Metallic"].default_value = __METAL__
        bsdf.inputs["Roughness"].default_value = __ROUGH__
        if __EMISSION__:
            em = mat.node_tree.nodes.new("ShaderNodeEmission")
            em.inputs["Color"].default_value = (__R__, __G__, __B__, 1.0)
            em.inputs["Strength"].default_value = 3.0
            mat.node_tree.links.new(em.outputs[0], mat.node_tree.nodes["Material Output"].inputs[0])
        o.data.materials.append(mat)
cam_data = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cam_data)
az = math.radians(__AZ__)
d = radius * 3.1
cam.location = (center.x + d * math.sin(az), center.y - d * math.cos(az), center.z + radius * 0.9)
direction = center - cam.location
cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
bpy.context.scene.collection.objects.link(cam)
bpy.context.scene.camera = cam
sc = bpy.context.scene
sc.render.engine = __ENGINE__
if sc.render.engine == 'CYCLES':
    sc.cycles.samples = __SAMPLES__
    sc.cycles.device = 'CPU'
sc.render.resolution_x = __RES__
sc.render.resolution_y = __RES__
sc.render.film_transparent = False
sc.render.filepath = __OUT__
bpy.ops.render.render(write_still=True)
"""


def render_blender(glb_path, out_png, resolution=1024, azimuth=28, engine="CYCLES",
                   samples=96, prompt=""):
    exe = _blender_bin()
    if not exe:
        return None
    color_name, (r, g, b) = _prompt_color(prompt)
    hints = _material_hints(prompt)
    code = (_B_HERO.replace("__GLB__", json.dumps(os.path.abspath(glb_path)))
            .replace("__OUT__", json.dumps(os.path.abspath(out_png)))
            .replace("__R__", str(r)).replace("__G__", str(g)).replace("__B__", str(b))
            .replace("__BG_R__", "0.95").replace("__BG_G__", "0.95").replace("__BG_B__", "0.97")
            .replace("__METAL__", str(hints["metallic"]))
            .replace("__ROUGH__", str(hints["roughness"]))
            .replace("__EMISSION__", "True" if hints["emission"] else "False")
            .replace("__AZ__", str(azimuth))
            .replace("__ENGINE__", repr(engine))
            .replace("__SAMPLES__", str(samples))
            .replace("__RES__", str(resolution)))
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    tmp = out_png + ".py"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(code)
    try:
        r = subprocess.run([exe, "-b", "-P", tmp], capture_output=True, text=True, timeout=600)
        ok = os.path.isfile(out_png) and os.path.getsize(out_png) > 5000
        if not ok:
            _log("render", warn="blender exit %s tail=%s" % (r.returncode, (r.stdout or r.stderr or "")[-300:]))
            return None
        return out_png
    except Exception as e:
        _log("render", warn="%s: %s" % (type(e).__name__, e))
        return None
    finally:
        try:
            os.remove(tmp)
        except Exception:
            pass


def render_matplotlib(glb_path, out_png, resolution=1024, azimuth=28, elevation=18):
    """Render fallback TANPA Blender: trisurf lambert-shaded (tetap layak
    sebagai 'image generation 3D->2D' offline)."""
    try:
        import trimesh
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except Exception as e:
        _log("render", warn="matplotlib hilang: %s" % e)
        return None
    try:
        loaded = trimesh.load(glb_path, process=True)
        if isinstance(loaded, trimesh.Scene):
            geoms = [g for g in loaded.geometry.values() if hasattr(g, "faces")]
            mesh = trimesh.util.concatenate(geoms) if len(geoms) > 1 else geoms[0]
        else:
            mesh = loaded
        v, f = mesh.vertices, mesh.faces
        # normals per-face utk shading
        tri = v[f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        lens = np.linalg.norm(n, axis=1, keepdims=True)
        lens[lens == 0] = 1.0
        n = n / lens
        # warna vertex dari model neural (TripoSR/TRELLIS membawa vertex color)
        vcol = None
        try:
            vc = mesh.visual.vertex_colors
            if isinstance(vc, np.ndarray) and vc.shape[0] == len(v):
                vcol = np.asarray(vc, dtype=np.float32)[:, :3] / 255.0
        except Exception:
            pass
        if vcol is not None:
            base_face = vcol[f].mean(axis=1)
        else:
            _, base = _prompt_color(os.environ.get("NAI_LAST_PROMPT", ""))
            base_face = np.tile(np.asarray(base, dtype=np.float32), (len(f), 1))
        # dua lampu (key + fill) + ambient — kesan studio sederhana
        l1 = np.array([-0.55, 0.35, 0.75]); l1 /= np.linalg.norm(l1)
        l2 = np.array([0.62, -0.48, 0.35]); l2 /= np.linalg.norm(l2)
        shade = 0.26 + 0.62 * np.clip(n @ l1, 0, 1) + 0.24 * np.clip(n @ l2, 0, 1)
        face_rgb = np.clip(shade[:, None] * base_face, 0.02, 1.0)
        fig = plt.figure(figsize=(resolution / 100, resolution / 100), dpi=100)
        ax = fig.add_subplot(111, projection="3d")
        pc = Poly3DCollection(tri, facecolors=face_rgb, edgecolors="none")
        ax.add_collection3d(pc)
        mins, maxs = mesh.bounds
        exts = np.asarray(maxs) - np.asarray(mins)
        span = float(np.max(exts)) or 1.0
        pad = span * 0.05
        lo, hi = mins - pad, maxs + pad
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        try:
            ax.set_box_aspect(tuple(hi - lo))
            ax.set_proj_type("ortho")
        except Exception:
            pass
        ax.set_axis_off()
        ax.set_facecolor((0.95, 0.95, 0.97))
        ax.view_init(elev=elevation, azim=azimuth)
        try:
            ax.set_position([0, 0, 1, 1])
        except Exception:
            fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        fig.savefig(out_png, dpi=100, facecolor=(0.95, 0.95, 0.97))
        plt.close(fig)
        return out_png if os.path.isfile(out_png) else None
    except Exception as e:
        _log("render", warn="%s: %s" % (type(e).__name__, e))
        return None


def render_hero(glb_path, out_png, resolution=1024, prompt="", azimuth=28):
    os.environ["NAI_LAST_PROMPT"] = prompt or ""
    png = render_blender(glb_path, out_png, resolution=resolution, azimuth=azimuth, prompt=prompt)
    if png:
        return png, "blender"
    png = render_matplotlib(glb_path, out_png, resolution=resolution, azimuth=azimuth)
    return (png, "matplotlib") if png else (None, None)


def render_turntable(glb_path, out_dir, n=4, resolution=768, prompt=""):
    outs = []
    os.makedirs(out_dir, exist_ok=True)
    for i in range(n):
        az = 28 + i * (360 // n)
        out = os.path.join(out_dir, "turn_%02d.png" % (i + 1))
        png, engine = render_hero(glb_path, out, resolution=resolution, prompt=prompt, azimuth=az)
        if png:
            outs.append(out)
    return outs


# ------------------------------------------------------------------ generate
# backend yang MENERIMA gambar (image-to-3D). nv_trellis sengaja TIDAK
# diikutkan: endpoint hosted NVIDIA TRELLIS hanya menerima 4 gambar contoh
# (terverifikasi dari API reference resmi — base64 bebas = 422).
_IMG_BACKENDS = ("hf_trellis2", "hf_hunyuan", "nim_local", "trellis", "hunyuan",
                 "tripo", "3daistudio", "meshy")
BACKEND_ORDER = ("hf_trellis2", "hf_hunyuan", "nim_local", "trellis", "hunyuan",
                 "nv_trellis", "tripo", "3daistudio", "meshy")
BACKEND_LABELS = {
    "nv_trellis": "TRELLIS hosted NVIDIA NIM — TEXT-to-3D saja (kunci SWARM_NV_KEY_n, gratis 40 rpm/kunci; prompt <=77 char)",
    "hf_trellis2": "TRELLIS.2-4B image-to-3D PBR via HF Space microsoft/TRELLIS.2 (SWARM_HF_TOKEN_1..N akun gratis ~5 mnt GPU/hari, rotasi multi-token)",
    "hf_hunyuan": "Hunyuan3D-2.1 image-to-3D via HF Space tencent/Hunyuan3D-2.1 (SWARM_HF_TOKEN_1..N)",
    "nim_local": "TRELLIS NIM self-host docker (SWARM_NIM_LOCAL_URL; image base64 OK; butuh GPU)",
    "trellis": "TRELLIS lokal (SWARM_TRELLIS_DIR)",
    "hunyuan": "Hunyuan3D lokal (SWARM_HUNYUAN_DIR)",
    "tripo": "Tripo API (SWARM_TRIPO_KEY — kredit API BERBAYAR; 200 gratis/bln hanya Studio web)",
    "3daistudio": "3DAIStudio API (SWARM_3DAISTUDIO_KEY)",
    "meshy": "Meshy API (SWARM_MESHY_KEY, plan Pro)",
}


def backend_available():
    return {"nv_trellis": bool(_nv_keys()),
            "hf_trellis2": (not _state_get("hf_trellis2")) and bool(_hf_tokens()),
            "hf_hunyuan": (not _state_get("hf_hunyuan")) and bool(_hf_tokens()),
            "nim_local": bool((os.environ.get("SWARM_NIM_LOCAL_URL") or "").strip()),
            "trellis": bool(os.environ.get("SWARM_TRELLIS_DIR")),
            "hunyuan": bool(os.environ.get("SWARM_HUNYUAN_DIR")),
            "tripo": bool(TRIPO_KEY),
            "3daistudio": bool(STUDIO_KEY),
            "meshy": bool(MESHY_KEY),
            "tripo_sr": _tripo_sr_ready(),
            "parametric": True}


def _mesh_stats(path):
    """Statistik ringan mesh (utk best-of & info) tanpa mengubah file."""
    try:
        import trimesh
        m = trimesh.load(path, force="mesh", process=False)
        return {"vertices": int(len(m.vertices)), "faces": int(len(m.faces)),
                "watertight": bool(m.is_watertight)}
    except Exception:
        return {}


def _pick_best(cands, heroes, prompt):
    """Pilih kandidat terbaik: skor vision router (kalau ada) -> heuristik
    mesh (watertight, faces). Kembalikan (path, skor_atau_None, metode, why)."""
    # 1) vision scoring — hanya bila SEMUA kandidat punya hero & bisa diskor
    if heroes and _router_configured():
        scores = {}
        for cand, hero in heroes.items():
            s = _vision_score(hero, prompt)
            if s is not None:
                scores[cand] = s
        if len(scores) == len(cands) and len(cands) > 1:
            best = max(scores, key=scores.get)
            return best, scores[best], "vision", "skor %s/10" % scores[best]
    # 2) heuristik mesh: watertight dulu, lalu jumlah face (detail)
    def _rank(p):
        st = _mesh_stats(p)
        return (int(bool(st.get("watertight"))), int(st.get("faces") or 0))
    best = max(cands, key=_rank)
    st = _mesh_stats(best)
    return best, None, "heuristik", "watertight=%s faces=%s" % (
        st.get("watertight"), st.get("faces"))


def generate(prompt, image=None, quality="high", backend="auto", out_dir=None,
             render=True, face_budget=None, bestof=None):
    """Buat model 3D (multi-backend + post-process + render). Kembalikan dict:
    {glb, stats, backend, render, turntable[], concept, notes[]}.
    bestof: jumlah kandidat seed utk jalur nv_trellis quality=high
    (default env SWARM_AI3D_BESTOF=2, maks 4; dipilih via vision router)."""
    prompt = (prompt or "").strip()
    image = _norm(image, SWARM_DIR) if image else None
    if not prompt and not image:
        return {"error": "berikan 'prompt' dan/atau 'image'"}
    quality = quality if quality in ("draft", "high") else "high"
    out_dir = out_dir or os.path.join(MODELS_DIR, "nai_%d" % int(time.time()))
    os.makedirs(out_dir, exist_ok=True)
    notes = []
    concept = None
    result = {"prompt": prompt, "quality": quality, "out_dir": out_dir}

    # 1) concept-image-first utk teks — kondisi v7 (akurat):
    #    hanya bila ada backend image-to-3D, ATAU nv_trellis + router vision
    #    (konsep dipakai lewat vision-enriched prompt).
    if image:
        notes.append("input gambar dipakai langsung utk image-to-3D")
    elif CONCEPT_ON and quality == "high":
        avail = backend_available()
        img_ok = any(avail.get(b) for b in _IMG_BACKENDS)
        nv_router_ok = avail.get("nv_trellis") and _router_configured()
        if img_ok or nv_router_ok:
            concept = concept_image(prompt, out_dir)
            if concept:
                notes.append("concept-image-first: teks->gambar konsep->image-to-3D")
            else:
                notes.append("concept image gagal — lanjut text-to-3D langsung")

    # 1b) vision-enriched prompt utk jalur text-only nv_trellis:
    #     router vision (N_ai) mendeskripsikan gambar konsep -> prompt <=77 char
    nv_prompt = prompt
    if concept and not image and _router_configured():
        vp = _vision_describe_prompt(concept, prompt)
        if vp and len(vp) >= 12:
            nv_prompt = vp
            notes.append("vision-enriched prompt (dr konsep): %s" % vp)
        else:
            notes.append("vision-describe gagal — pakai prompt asli")

    # 2) jalankan backend berantai
    if backend != "auto" and backend not in BACKEND_ORDER:
        return {"error": "backend tidak dikenal: %s (pilihan: auto|%s)" %
                (backend, "|".join(BACKEND_ORDER))}
    if backend == "auto":
        custom = [b.strip() for b in (os.environ.get("SWARM_AI3D_BACKENDS") or "").split(",")
                  if b.strip() and b.strip() in BACKEND_ORDER]
        order = custom or list(BACKEND_ORDER)
    else:
        order = [backend]
    fns = {"nv_trellis": backend_nv_trellis, "hf_trellis2": backend_hf_trellis2,
           "hf_hunyuan": backend_hf_hunyuan, "nim_local": backend_nim_local,
           "trellis": backend_trellis_local, "hunyuan": backend_hunyuan_local,
           "tripo": backend_tripo, "3daistudio": backend_3daistudio,
           "meshy": backend_meshy, "tripo_sr": backend_tripo_sr,
           "parametric": backend_parametric}
    glb = None
    used = None
    for name in order:
        fn = fns.get(name)
        if not fn:
            continue
        try:
            # nv_trellis = text-only: kirim vision-enriched prompt (bukan image)
            glb = fn(nv_prompt if name == "nv_trellis" else prompt,
                     image or concept, os.path.join(out_dir, "model.glb"))
        except Exception as e:
            _log("backend", name=name, warn="%s: %s" % (type(e).__name__, e))
            glb = None
        if glb:
            used = name
            notes.append("backend terpakai: %s" % name)
            break
        notes.append("backend %s gagal/berikutnya" % name)
    if not glb:
        return {"error": "semua backend gagal", "notes": notes,
                "available": backend_available()}

    # 2b) BEST-OF-N (v7) — jalur nv_trellis quality=high: beberapa seed
    #     di-generate -> dirender -> terbaik dipilih vision router (gratis)
    stats = {}
    post_done = False
    bestof_n = 1
    if quality == "high" and used == "nv_trellis":
        if bestof is None:
            try:
                bestof_n = int(os.environ.get("SWARM_AI3D_BESTOF") or 2)
            except Exception:
                bestof_n = 2
        else:
            bestof_n = int(bestof)
        bestof_n = max(1, min(4, bestof_n))
    if bestof_n > 1:
        cands = [glb]
        heroes = {}
        try:
            for i in range(1, bestof_n):
                cand = os.path.join(out_dir, "model_cand%d.glb" % i)
                got = backend_nv_trellis(nv_prompt, None, cand,
                                         seed=(int(time.time()) % 100000) + i * 7717)
                if got and os.path.isfile(got) and os.path.getsize(got) > 2000:
                    cands.append(got)
            if len(cands) > 1:
                for cand in cands:
                    postprocess(cand, face_budget=face_budget, smooth=True)
                    if render:
                        hp, _e = render_hero(cand, cand[:-4] + "_hero.png",
                                             resolution=512, prompt=prompt)
                        if hp:
                            heroes[cand] = hp
                pick, score, method, why = _pick_best(cands, heroes, prompt)
                notes.append("best-of %d kandidat: pilih %s via %s (%s)"
                             % (len(cands), os.path.basename(pick), method, why))
                if pick != glb:
                    shutil.copyfile(pick, glb)
                stats = _mesh_stats(glb)
                post_done = True
        except Exception as e:
            _log("bestof", warn="%s: %s" % (type(e).__name__, e))

    # 3) post-process kualitas (dilewati bila best-of sudah per-kandidat)
    if not post_done:
        glb, stats = postprocess(glb, face_budget=face_budget,
                                 smooth=(quality == "high"))

    # 4) render preview (3D->2D)
    hero = turn = None
    if render:
        hero, engine = render_hero(glb, os.path.join(out_dir, "hero.png"),
                                   resolution=1024 if quality == "high" else 768,
                                   prompt=prompt)
        if hero:
            notes.append("render hero via %s" % engine)
        if quality == "high":
            tt = render_turntable(glb, os.path.join(out_dir, "turntable"),
                                  n=4, resolution=640, prompt=prompt)
            turn = tt
            if tt:
                notes.append("turntable %d sudut" % len(tt))
    result.update({"glb": glb, "stats": stats, "backend": used,
                   "render": hero, "turntable": turn or [],
                   "concept": concept, "notes": notes})
    # write result.json for background polling
    try:
        rj = os.path.join(out_dir, "result.json")
        with open(rj, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1, default=str)
    except Exception as e:
        _log("result.json", warn="write gagal: %s" % e)
    return result


def render3d_image(prompt, out_png, size=1024, quality="high"):
    """IMAGE GENERATION via 3D->2D (pilihan user: tanpa watermark sama sekali).
    prompt -> model 3D (generate) -> render hero. Return dict."""
    res = generate(prompt, quality=quality, render=True)
    if res.get("error"):
        return res
    if not res.get("render"):
        return {"error": "model jadi tapi render gagal", "glb": res.get("glb")}
    if out_png:
        import shutil as _sh
        _sh.copyfile(res["render"], out_png)
    res["image"] = out_png or res["render"]
    return res


# ------------------------------------------------------------------ selftest
def selftest():
    print("== N-AI 3D Engine selftest v7 (offline) ==")
    print("backend tersedia:", backend_available())
    print("urutan backend :", BACKEND_ORDER)
    # uji 1: kompresi prompt NIM <= 77 char (batas resmi API hosted TRELLIS)
    long_prompt = ("naga timur megah dengan tubuh melingkar, tanduk rusa, "
                  "sisik keemasan, mulut terbuka, ekor panjang berombak, "
                  "warna hijau zamrud dan emas, ornamen detail")
    p77 = _nim_prompt(long_prompt)
    ok77 = len(p77) <= NIM_TRELLIS_PROMPT_MAX and p77.strip()
    print("uji prompt<=77char:", "OK (%d char) -> %r" % (len(p77), p77) if ok77
          else "GAGAL (%d char)" % len(p77))
    if not ok77:
        return 1
    # uji 2: payload nv_trellis tidak lagi menyertakan image base64
    import inspect as _ins
    src = _ins.getsource(backend_nv_trellis)
    ok_noimg = "img_b64" not in src and "image=" not in src.split('payload = ')[-1]
    print("uji nv_trellis text-only:", "OK" if ok_noimg else "GAGAL")
    if not ok_noimg:
        return 1
    # uji 3: generate end-to-end jalur offline
    res = generate("robot metalik biru dengan kepala bulat", quality="draft",
                   render=True, face_budget=8000)
    if res.get("error"):
        print("SELFTEST GAGAL:", res)
        return 1
    print("backend:", res["backend"], "| glb:", res["glb"])
    print("stats:", res["stats"])
    print("render:", res["render"], "| turntable:", res["turntable"])
    glb_ok = os.path.isfile(res["glb"]) and os.path.getsize(res["glb"]) > 1000
    ren_ok = res.get("render") and os.path.isfile(res["render"]) \
        and os.path.getsize(res["render"]) > 5000
    print("HASIL:", "OK" if (glb_ok and ren_ok) else "GAGAL")
    return 0 if (glb_ok and ren_ok) else 1


def main():
    ap = argparse.ArgumentParser(description="N-AI 3D Engine")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--image", default="")
    ap.add_argument("--quality", default="high", choices=["draft", "high"])
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--face-budget", type=int, default=0)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--render-image", default="",
                    help="generate 3D lalu render ke file gambar ini (image gen 3D->2D)")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    if args.render_image:
        out = _norm(args.render_image, MODELS_DIR)
        res = render3d_image(args.prompt, out, quality=args.quality)
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
        sys.exit(0 if res.get("image") else 1)
    if not args.prompt and not args.image:
        ap.print_help()
        sys.exit(2)
    res = generate(args.prompt, image=args.image, quality=args.quality,
                   backend=args.backend, out_dir=args.out_dir or None,
                   render=not args.no_render,
                   face_budget=args.face_budget or None)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    sys.exit(0 if res.get("glb") else 1)


if __name__ == "__main__":
    main()

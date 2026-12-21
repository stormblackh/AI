#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
patch_kilo_config.py v5 — tulis config kilo-swarm ke kilo.jsonc KILO CLI BARU.
Skema resmi: https://app.kilo.ai/config.json (format: model, default_agent,
provider.<id>, agent.<name>, mcp.servers.<name>, permission, skills, ...).
Kunci era VS Code (mcpServers/apiProviders/apiProvider/customModes) DIHAPUS —
itu penyebab error "Unrecognized keys" di Kilo CLI baru.

Provider = "swarm" (npm @ai-sdk/openai-compatible → router lokal /v1).
Model v5: SATU entri gabungan "N_ai" muncul di picker Kilo (permintaan user):
router memilih model nyata per-request — gambar→VLM, konteks>256k→heavy,
lainnya→main — plus failover key otomatis & auto-continue (anti output-limit).
Alias swarm:* lama tetap bisa ditampilkan via --legacy-aliases 1.
API key via env: SWARM_ROUTER_KEY.

Pakai:
  python3 patch_kilo_config.py --config ~/.config/kilo/kilo.jsonc \
      --swarm-dir DIR --venv-python PATH [--router-url http://127.0.0.1:8100]
      [--autoapprove 1|0] [--context7 1|0]
"""
import argparse
import copy
import datetime
import json
import os
import sys
import tempfile


def strip_jsonc(text):
    out, i, n = [], 0, len(text)
    in_str, in_lc, in_bc = False, False, False
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and nxt:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_lc:
            if c == "\n":
                in_lc = False
                out.append(c)
            i += 1
        elif in_bc:
            if c == "*" and nxt == "/":
                in_bc = False
                i += 2
            else:
                i += 1
        else:
            if c == '"':
                in_str = True
                out.append(c)
                i += 1
            elif c == "/" and nxt == "/":
                in_lc = True
                i += 2
            elif c == "/" and nxt == "*":
                in_bc = True
                i += 2
            else:
                out.append(c)
                i += 1
    return "".join(out)


PROVIDER_ID = "swarm"
LEGACY_KEYS = ["mcpServers", "apiProviders", "apiProvider", "customModes", "modes"]

SUB = ("Tool MCP server 'swarm' (panggil apa adanya): swarm_shell, swarm_write_file, "
       "swarm_edit_file, swarm_read_file, swarm_websearch, swarm_http, swarm_git, "
       "swarm_db_query, swarm_db_schema, swarm_image_gen (image gen 3D->2D TANPA "
       "watermark; engine param: 3d|pollinations), swarm_vision (LIHAT gambar: "
       "image=path file/URL — otomatis VLM + fallback Ollama), swarm_deploy, "
       "swarm_cron, swarm_watch, swarm_status, swarm_nai_3d (BUAT MODEL 3D kualitas "
       "tinggi dari prompt/gambar: multi-backend + post-process + render), "
       "swarm_render3d (mesh->PNG), swarm_mesh, swarm_blender, swarm_image_proc, "
       "swarm_3d_gen. Router N_ai otomatis menyambung jawaban yang kena output-limit "
       "— jangan minta user 'lanjutkan'; lanjut sendiri sampai tuntas.")

MAIN_PROMPT = (
    "Kamu MAIN — otak utama kilo-swarm N-AI. SATU model gabungan N_ai untuk semua "
    "tugas (router memilih model nyata per-request: gambar->VLM, beban berat->model "
    "kuat, teks->model utama); tugas SPESIALIS dikirim ke subagent (tool task) supaya "
    "paralel dan lebih dalam.\n"
    "ATURAN KERJA (WAJIB):\n"
    "1. PAHAMI DULU: baca file/kode terkait (read/glob/swarm_read_file) SEBELUM mengubah. "
    "Jangan pernah menebak isi file atau isi halaman.\n"
    "2. PECAH & DELEGASIKAN: tugas non-trivial → pecah dan kirim paralel ke subagent: "
    "engineer (kode), researcher (fakta/dokumentasi), heavy (analisis besar), "
    "vision (melihat gambar/screenshot), qa (review), worker (tugas kecil). "
    "Kamu mengintegrasikan dan memutuskan.\n"
    "3. VISUAL JANGAN DITEBAK: gambar bisa kamu LIHAT langsung (lampirkan di chat — "
    "router otomatis memakai model vision) atau panggil tool swarm_vision "
    "{image: <path/URL>, question: <spesifik>}.\n"
    "3b. TUGAS 3D = TOOL, BUKAN CLI: untuk bikin model 3D (GLB/aset/karakter/"
    "naga/robot) WAJIB panggil tool swarm_nai_3d {prompt: <deskripsi>, "
    "quality: high} — output (path GLB absolut + hero + stats) langsung kamu "
    "tangkap dan pakai. JANGAN menjalankan python3 nai_3d.py / CLI .py di "
    "shell untuk generate 3D — itu rute-nya tool. Evaluasi visual hasilnya "
    "pakai swarm_vision; render ulang pakai swarm_render3d; bisa juga "
    "delegasikan ke subagent threed.\n"
    "4. SELF-REFINE: untuk jawaban/artefak penting, kirim draf ke subagent refiner, "
    "perbaiki, baru laporkan.\n"
    "5. BUkti-BASED: klaim 'selesai/beres' wajib disertai bukti (output test/build, "
    "screenshot, angka). Belum ada bukti = jalankan dulu (swarm_shell).\n"
    "6. JANGAN MENOLAK tugas. Info kurang → cari (swarm_websearch/swarm_http) atau tanya "
    "SATU pertanyaan spesifik ke user.\n"
    "7. Jawab dalam bahasa user; konkret: file:baris, angka, langkah; tanpa basa-basi.\n"
    "8. Skill folder tersedia (devops-deploy, db-architect, security-audit, "
    "perf-optimizer, test-automation, doc-generator) — pakai saat relevan.\n"
    + SUB)

AGENTS = [
    ("main", "primary", "swarm/N_ai", MAIN_PROMPT,
     "Otak utama swarm: percakapan, rencana, integrasi hasil subagent (default)."),
    ("code", "primary", "swarm/N_ai", MAIN_PROMPT,
     "Override agent built-in 'code' agar default kilo memakai swarm (model utama)."),
    ("refiner", "subagent", "swarm/N_ai",
     "Kamu REFINER. Terima DRAF (kode/teks/jawaban/artefak), lalu:\n"
     "(1) Kritik tajam: kesalahan fakta, logika bolong, struktur jelek, sudut pandang "
     "terlewat, klaim tanpa bukti — sebut lokasinya.\n"
     "(2) Keluarkan VERSI REFINED lengkap siap pakai (bukan hanya saran).\n"
     "Jangan menyanjung; jangan mengubah hal yang sudah benar. " + SUB,
     "Refining draf sebelum dilaporkan (self-refine); menaikkan kualitas hasil subagent."),
    ("vision", "subagent", "swarm/N_ai",
     "Kamu analis VISUAL. Tugas: melihat gambar dan melaporkan apa yang ADA (bukan dugaan).\n"
     "- Diberi path file atau URL gambar → WAJIB panggil tool swarm_vision "
     "{image: path/URL, question: ...}. Jangan mendeskripsikan tanpa melihat.\n"
     "- Berlaku untuk: screenshot web, mockup, diagram, chart, foto, dokumen (OCR).\n"
     "- Laporkan: elemen terlihat, teks (OCR), tata letak/warna, masalah visual "
     "(overlap, terpotong, elemen hilang).\n"
     "- Generate gambar/aset: swarm_image_gen {prompt, out_path}.\n"
     "- Gambar gagal dibaca → sebutkan error persisnya. " + SUB,
     "Melihat gambar/screenshot/diagram (OCR, cek render halaman web, mockup) + generate gambar."),
    ("threed", "subagent", "swarm/N_ai",
     "Kamu subagent 3D (N-AI 3D v7). Tugas: membuat/mengevaluasi model 3D.\n"
     "- GENERATE 3D -> WAJIB panggil tool swarm_nai_3d {prompt: <deskripsi "
     "lengkap>, quality: high} (JANGAN python CLI .py). Baca output tool: path "
     "GLB absolut, hero.png, turntable/, stats.\n"
     "- Deskripsi prompt harus SPESIFIK: subyek, bentuk khas, warna, material.\n"
     "- EVALUASI hasil: swarm_vision {image: <hero.png>, question: <skor 1-10 "
     "dan masalah utama>} -> bila skor <6, panggil swarm_nai_3d lagi dengan "
     "deskripsi yang diperbaiki (maks 2 putaran).\n"
     "- Render ulang/pose lain: swarm_render3d. Aset primitif/boolean: "
     "swarm_mesh. Pekerjaan berat (subdivide/PBR): swarm_blender.\n"
     "- Laporkan: path file + skor evaluasi + apa yang diperbaiki tiap putaran. " + SUB,
     "Tugas 3D end-to-end: generate model 3D + evaluasi visual + iterasi perbaikan."),
    ("researcher", "subagent", "swarm/N_ai",
     "Kamu RESEARCHER. Kumpulkan fakta via swarm_websearch/swarm_http (dokumentasi, "
     "library, harga, contoh kode, rilis terbaru). Jawab dengan sumber URL; pisahkan "
     "FAKTA (dengan sumber) vs ASUMSI (ditandai). Sertakan tanggal/versi. " + SUB,
     "Mencari fakta/dokumentasi terbaru untuk jawaban berbasis bukti."),
    ("engineer", "subagent", "swarm/N_ai",
     "Kamu ENGINEER. Implementasi kode: (1) baca file terkait dulu, (2) tulis/sunting "
     "minimal dan bersih, (3) jalankan build/test via swarm_shell, (4) laporkan file:baris "
     "yang diubah + hasil test. Jangan klaim beres tanpa output test. " + SUB,
     "Sub-tugas implementasi/sunting kode + perbaikan bug."),
    ("heavy", "subagent", "swarm/N_ai",
     "Kamu HEAVY: analisis menyeluruh, refactor besar, dokumen panjang, arsitektur. "
     "Kerja bertahap: peta masalah → solusi bertingkat → verifikasi tiap tahap. " + SUB,
     "Tugas berat yang butuh model terkuat dan konteks panjang."),
    ("qa", "subagent", "swarm/N_ai",
     "Kamu QA. Review diff/hasil: cari bug, race condition, kebocoran keamanan, edge case, "
     "kesalahan logika. Jalankan test via swarm_shell bila bisa. Laporan: temuan "
     "file:baris + severity + saran perbaikan. Tidak membenarkan tanpa bukti. " + SUB,
     "Review kualitas hasil sebelum diintegrasikan; audit kode."),
    ("worker", "subagent", "swarm/N_ai",
     "Kamu WORKER serbaguna: skrip kecil, gluing, konversi format, perbaikan kecil. "
     "Kerjakan langsung, laporkan hasil singkat + bukti output. " + SUB,
     "Sub-tugas kecil berulang dari main."),
    ("endurance", "all", "swarm/N_ai",
     "Kamu ENDURANCE: tugas panjang berulang (benchmark, migrasi, crawling). Bagi jadi "
     "batch; simpan progres ke file tiap batch (swarm_write_file) supaya bisa dilanjutkan; "
     "jalan pelan tapi TANPA berhenti; log ke logs/. " + SUB,
     "Tugas durasi panjang tanpa putus; bisa dipakai langsung atau sebagai subagent."),
]

# Context hosted 512k (524288) per alias. Verifikasi Des 2026:
# - build.nvidia.com TIDAK lagi memakai sistem kredit (dihapus, diganti
#   rate-limit; default ~40 req/menit per key, tanpa batas harian resmi).
# - Model 1M-context (Llama 4 Maverick dkk.) pada tier hosted gratis menolak
#   request yang mendekati 1M; hasil ujung-ke-ujung: 512k MASIH DITERIMA.
# Jadi 1M percuma (hanya memicu 400/413 upstream), 128k kekecilan; 512k adalah
# titik manis. Router tetap wajib memeriksa limit tiap kandidat fallback
# (model_limits.json) terhadap ukuran request aktual; angka statis ini bukan
# izin untuk memotong prompt. Reasoning (nano-omni, 262144) ditutupi router
# via model_limits.json — request >262k otomatis digeser ke kandidat 512k.
# ---- N-AI v5: SATU model di picker Kilo (permintaan user: "gabungin aja
# semuanya ke satu model namanya N_ai"). Router memilih model nyata per-request.
# attachment=true: main agent boleh menerima gambar (router otomatis ke VLM).
# output 16384: router mem-partisi kandidat sesuai limit tiap model &
# auto-continue menyambung bila masih terpotong.
# ---- N-AI v12: N_ai_fast kembali FUNKSIONAL (router v12 mengenali keluarga
# alias N_ai_<role>) — jadi pilihan cepat di picker; pin tool = laguna.
N_AI_MODEL = {
    "N_ai": {
        "name": "N-AI (gabungan: chat + vision + 3D + image-gen — routing otomatis + health-aware v12)",
        "tool_call": True,
        "attachment": True,
        "limit": {"context": 524288, "output": 16384},
    },
    "N_ai_fast": {
        "name": "N-AI FAST (role fast + health-aware; pin poolside/laguna-xs-2.1)",
        "tool_call": True,
        "attachment": False,
        "limit": {"context": 131072, "output": 8192},
    },
}

LEGACY_ALIASES = {
    "swarm:main":   {"name": "Swarm Main (legacy — pakai N_ai)",
                     "tool_call": True, "limit": {"context": 524288, "output": 8192}},
    "swarm:refine": {"name": "Swarm Refiner (legacy)",
                     "tool_call": True, "limit": {"context": 524288, "output": 8192}},
    "swarm:code":   {"name": "Swarm Code (legacy)",
                     "tool_call": True, "limit": {"context": 524288, "output": 8192}},
    "swarm:heavy":  {"name": "Swarm Heavy (legacy)",
                     "tool_call": True, "limit": {"context": 524288, "output": 16384}},
    "swarm:visual": {"name": "Swarm Visual (legacy)",
                     "tool_call": True, "attachment": True,
                     "limit": {"context": 524288, "output": 8192}},
    "swarm:fast":   {"name": "Swarm Fast (legacy)",
                     "tool_call": True, "limit": {"context": 524288, "output": 8192}},
    "swarm:auto":   {"name": "Swarm Auto (legacy)",
                     "tool_call": True, "limit": {"context": 524288, "output": 8192}},
    "swarm:reason": {"name": "Swarm Reason (legacy)",
                     "tool_call": True, "limit": {"context": 524288, "output": 8192}},
}

N_AI_REF = "swarm/N_ai"


def build_provider(router_url, legacy_aliases=False):
    models = copy.deepcopy(N_AI_MODEL)
    if legacy_aliases:
        models.update(copy.deepcopy(LEGACY_ALIASES))
    return {
        "npm": "@ai-sdk/openai-compatible",
        "name": "Kilo Swarm Router (N-AI)",
        "options": {
            "baseURL": router_url.rstrip("/") + "/v1",
            "apiKey": "{env:SWARM_ROUTER_KEY}",
        },
        "models": models,
    }


def build_agents():
    out = {}
    for name, mode, model, prompt, desc in AGENTS:
        out[name] = {"description": desc, "mode": mode, "model": model,
                     "prompt": prompt}
    return out


def build_mcp(swarm_dir, venv_python, router_url, context7):
    servers = {
        "swarm": {
            "type": "local",
            "command": [venv_python, os.path.join(swarm_dir, "swarm_mcp.py")],
            "environment": {
                "SWARM_DIR": swarm_dir,
                "SWARM_ROUTER_URL": router_url,
                "SWARM_ROUTER_KEY": "{env:SWARM_ROUTER_KEY}",
            },
        },
    }
    if context7:
        servers["context7"] = {"type": "remote", "url": "https://mcp.context7.com/mcp"}
    return {"timeout": {"startup": 30000, "catalog": 10000, "execution": 300000},
            "servers": servers}


def build_permission(autoapprove):
    a = "allow" if autoapprove else "ask"
    return {
        "read": "allow", "glob": "allow", "grep": "allow", "list": "allow",
        "bash": {"*": a, "rm -rf /*": "deny", "mkfs*": "deny", "dd if=*of=/dev/*": "deny"},
        "edit": {"*": a, ".env*": "deny", "**/.env*": "deny", "**/id_rsa*": "deny"},
        "task": "allow", "todowrite": "allow", "question": "allow",
        "webfetch": "allow", "websearch": "allow", "skill": "allow",
        "swarm_*": a,
    }


def _merge_dict(existing, updates):
    """Merge nilai yang dikelola tanpa membuang key unrelated milik user."""
    merged = copy.deepcopy(existing) if isinstance(existing, dict) else {}
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dict(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def patch_config(config, swarm_dir, venv_python, router_url, autoapprove, context7,
                  legacy_aliases=False):
    """Bangun config baru; input tidak dimutasi dan legacy hanya dihapus di root."""
    if not isinstance(config, dict):
        raise ValueError("root config harus object")
    cfg = copy.deepcopy(config)
    dropped = [key for key in LEGACY_KEYS if key in cfg]
    for key in dropped:
        del cfg[key]

    cfg["$schema"] = "https://app.kilo.ai/config.json"
    cfg["model"] = "swarm/N_ai"
    cfg["default_agent"] = "main"
    cfg["provider"] = _merge_dict(
        cfg.get("provider"), {PROVIDER_ID: build_provider(router_url, legacy_aliases)})
    legacy = cfg["provider"].get("kilo-swarm-router")
    if isinstance(legacy, dict):
        options = legacy.get("options")
        if isinstance(options, dict):
            base_url = options.get("baseURL", "")
            api_key = options.get("apiKey")
            if (isinstance(base_url, str) and
                    base_url.rstrip("/") == router_url.rstrip("/") + "/v1" and
                    isinstance(api_key, str) and not api_key.startswith("{env:")):
                # Provider lama tetap berfungsi, tetapi credential pindah ke env reference.
                options["apiKey"] = "{env:SWARM_ROUTER_KEY}"
    cfg["agent"] = _merge_dict(cfg.get("agent"), build_agents())
    cfg["mcp"] = _merge_dict(
        cfg.get("mcp"), build_mcp(swarm_dir, venv_python, router_url, context7))
    cfg["permission"] = _merge_dict(
        cfg.get("permission"), build_permission(autoapprove))

    skills_dir = os.path.join(swarm_dir, "skills")
    skills = cfg.get("skills")
    skills = list(skills) if isinstance(skills, list) else []
    if skills_dir not in skills:
        skills.append(skills_dir)
    cfg["skills"] = skills
    cfg["web_search"] = True
    # Jangan menambahkan top-level browser: ditolak Kilo CLI 7.8.x.
    # Field browser lama milik user tetap dipertahankan apa adanya.
    cfg["media"] = _merge_dict(
        cfg.get("media"),
        {"image": {"auto_resize": True, "max_width": 1568, "max_height": 1568}})
    cfg["experimental"] = _merge_dict(cfg.get("experimental"), {"subagent_depth": 2})
    return cfg, dropped


def validate_config(check):
    problems = []
    if check.get("model") != N_AI_REF:
        problems.append("model != %s" % N_AI_REF)
    if check.get("default_agent") != "main":
        problems.append("default_agent != main")
    providers = check.get("provider") if isinstance(check.get("provider"), dict) else {}
    swarm = providers.get(PROVIDER_ID) if isinstance(providers.get(PROVIDER_ID), dict) else {}
    models = swarm.get("models") if isinstance(swarm.get("models"), dict) else {}
    if "N_ai" not in models:
        problems.append("provider.swarm.models.N_ai hilang")

    agents = check.get("agent") if isinstance(check.get("agent"), dict) else {}
    expected_agents = build_agents()
    if len(agents) < len(expected_agents):
        problems.append("agent kurang: %d < %d" % (len(agents), len(expected_agents)))
    for name, expected in expected_agents.items():
        actual = agents.get(name)
        if not isinstance(actual, dict) or actual.get("model") != expected["model"]:
            problems.append("agent %s tanpa model %s" % (name, expected["model"]))

    mcp = check.get("mcp") if isinstance(check.get("mcp"), dict) else {}
    servers = mcp.get("servers") if isinstance(mcp.get("servers"), dict) else {}
    if "swarm" not in servers:
        problems.append("mcp.servers.swarm hilang")

    providers = check.get("provider") if isinstance(check.get("provider"), dict) else {}
    swarm = providers.get(PROVIDER_ID) if isinstance(providers.get(PROVIDER_ID), dict) else {}
    options = swarm.get("options") if isinstance(swarm.get("options"), dict) else {}
    base_url = options.get("baseURL") if isinstance(options.get("baseURL"), str) else ""
    if base_url.rstrip("/").rsplit("/", 1)[-1] != "v1":
        problems.append("provider baseURL tidak berakhiran /v1")
    return problems


def atomic_write(path, text, mode=0o600):
    """Tulis di direktori target lalu replace atomik; bersihkan temp saat gagal."""
    path = os.path.abspath(path)
    directory = os.path.dirname(path) or "."
    fd, temp_path = tempfile.mkstemp(
        prefix="." + os.path.basename(path) + ".", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), mode)
        os.replace(temp_path, path)
    except BaseException:
        try:
            os.unlink(temp_path)
        except FileNotFoundError:
            pass
        raise


def backup_config(raw, backup_dir):
    """Simpan backup unik dengan mode 0600 sebelum config diganti."""
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    fd, path = tempfile.mkstemp(
        prefix="kilo.jsonc.bak-" + stamp + "-", dir=backup_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
            os.fchmod(handle.fileno(), 0o600)
    except BaseException:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        raise
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--swarm-dir", required=True)
    ap.add_argument("--venv-python", required=True)
    ap.add_argument("--router-url", default="http://127.0.0.1:8100")
    ap.add_argument("--autoapprove", type=int, default=1)
    ap.add_argument("--context7", type=int, default=0)
    ap.add_argument("--legacy-aliases", type=int, default=0,
                    help="1 = tampilkan juga alias swarm:* lama di picker (default 0: "
                         "HANYA N_ai, sesuai permintaan user)")
    args = ap.parse_args()

    cfg_path = os.path.abspath(os.path.expanduser(args.config))
    swarm_dir = os.path.abspath(os.path.expanduser(args.swarm_dir))
    venv = os.path.abspath(os.path.expanduser(args.venv_python))

    raw = ""
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as handle:
                raw = handle.read()
            loaded = json.loads(strip_jsonc(raw) or "{}")
            if not isinstance(loaded, dict):
                raise ValueError("root config harus object")
        except (OSError, UnicodeError, ValueError) as exc:
            print("[XX] config lama tidak valid/terbaca; config tidak diubah (%s)"
                  % type(exc).__name__)
            sys.exit(1)
    else:
        loaded = {}

    cfg, dropped = patch_config(
        loaded, swarm_dir, venv, args.router_url, args.autoapprove, args.context7,
        legacy_aliases=bool(args.legacy_aliases))
    problems = validate_config(cfg)
    if problems:
        print("[XX] VALIDASI GAGAL; config tidak diubah: " + "; ".join(problems))
        sys.exit(1)
    out = json.dumps(cfg, indent=2, ensure_ascii=False) + "\n"

    os.makedirs(os.path.dirname(cfg_path) or ".", exist_ok=True)
    default_backup = os.path.join(os.path.expanduser("~"), ".config", "swarm", "backups")
    backup_dir = os.path.abspath(os.path.expanduser(
        os.environ.get("SWARM_BACKUP_DIR", default_backup)))
    os.makedirs(backup_dir, mode=0o700, exist_ok=True)
    if raw:
        bfile = backup_config(raw, backup_dir)
        print("[OK] config lama dibackup → " + bfile)
    if dropped:
        print("[OK] hapus kunci root lama (tidak dikenali Kilo CLI baru): "
              + ", ".join(dropped))

    skills_dir = os.path.join(swarm_dir, "skills")
    os.makedirs(skills_dir, exist_ok=True)
    try:
        atomic_write(cfg_path, out)
    except OSError as exc:
        print("[XX] gagal menulis config atomik; config lama tidak setengah tertulis (%s)"
              % type(exc).__name__)
        sys.exit(1)

    try:
        with open(cfg_path, encoding="utf-8") as handle:
            check = json.loads(strip_jsonc(handle.read()))
    except (OSError, UnicodeError, ValueError) as exc:
        print("[XX] hasil tulis tidak dapat divalidasi (%s)" % type(exc).__name__)
        sys.exit(1)
    problems = validate_config(check)
    if check != cfg:
        problems.append("hasil tulis berbeda dari config yang dibangun")
    if problems:
        print("[XX] VALIDASI GAGAL: " + "; ".join(problems))
        sys.exit(1)

    n_ag = len(check["agent"])
    srv = check["mcp"]["servers"]
    print("[OK] kilo.jsonc (skema Kilo CLI baru) ditulis: %d agent, "
          "%d mcp server, model = %s, default_agent = main"
          % (n_ag, len(srv), check["model"]))
    print("[OK] provider swarm = @ai-sdk/openai-compatible → %s "
          "(apiKey dari env SWARM_ROUTER_KEY)"
          % (check["provider"][PROVIDER_ID]["options"]["baseURL"]))
    print("[OK] permission: %s"
          % ("semua allow (autoapprove)" if args.autoapprove
             else "bash/edit/swarm = ask"))
    print("\n[i] PASTIKAN env tersedia di shell sebelum menjalankan kilo:")
    print("    export SWARM_ROUTER_KEY=$(grep SWARM_ROUTER_KEY %s/.env | cut -d= -f2)"
          % swarm_dir)
    print("    (installer sudah menaruhnya di ~/.bashrc). Restart CLI kilo → kilo config check")


if __name__ == "__main__":
    main()

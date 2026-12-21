#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""kilo-swarm dynamic router v5 (N-AI).

Routing role/literal dengan failover key/provider, metadata context per model,
idle-first + LRU/EWMA, auth fail-closed, dan SSE yang selalu dibersihkan.
Semua credential hanya dibaca dari environment atau $SWARM_DIR/.env dan tidak
pernah ditulis ke response/log.

Upgrade v5 "N-AI" (Des 2026):
- Alias N_ai: SATU model gabungan untuk Kilo — routing cerdas per-request
  (gambar -> model vision; konteks >256k -> heavy; default main).
- Vision-aware: request yang memuat gambar OTOMATIS diarahkan hanya ke model
  yang mampu melihat gambar (VLM), berapapun alias-nya — memperbaiki
  "swarm visual tapi gak bisa lihat gambar". Respons vision yang kosong /
  error dianggap model tidak bisa gambar -> fallback model vision berikutnya.
- Auto-continue (anti output-limit): finish_reason=length otomatis dilanjutkan
  (non-stream digabung jadi satu respons; stream di-splice dengan chunk
  sintetis) sampai SWARM_AUTO_CONTINUE_ROUNDS habis / cap token tercapai.
- Default max_tokens bila klien tidak menyebutkannya (SWARM_MAX_TOKENS_DEFAULT).

Upgrade v12 "TOOLCALL-SAFE" (21 Des 2026) — memperbaiki "N-AI tidak bisa
memanggil tool / langsung berhenti saat panggil tool":
- Keluarga alias N-AI: N_ai, N_ai_fast, nai:fast, n-ai-heavy, N_AI_CODE, ...
  dipetakan ke role router (suffix = role apa pun). kilo.jsonc audit 2026-12-20
  memakai "N_ai_fast" yang TIDAK dikenal router v5/v11 → semua request 404
  → chat & tool-call langsung mati. Sekarang seluruh varian dikenali.
- Rotasi respons kosong: HTTP 200 tanpa content/tool_calls/reasoning
  (EMPTY200, mis. nemotron-3.5-lightning) TIDAK lagi diteruskan ke klien —
  model diberi cooldown + kandidat berikutnya dicoba (dulu hanya request
  bergambar yang diperiksa; akar bug 'chat/tool-call diam').
- Rotasi error 4xx (400/422): error upstream tidak langsung mematikan chat;
  kandidat berikutnya dicoba, error asli dikembalikan hanya bila SEMUA
  kandidat gagal (dulu 400 pertama langsung diteruskan → Kilo mati).
- Model hang (timeout): hanya 1 attempt per model per request + cooldown
  panjang (SWARM_TIMEOUT_MODEL_COOLDOWN) — tidak lagi membakar 2x30 detik.
- Stream first-chunk probe: SEBELUM stream dikommit ke klien, router menunggu
  token bermakna pertama (maks SWARM_STREAM_PROBE_TIMEOUT). Stream kosong /
  macet di awal → rotasi model berikutnya; klien tidak pernah 'stuck
  thinking'. Setelah stream jalan, jeda antar-chunk dibatasi
  SWARM_STREAM_CHUNK_TIMEOUT (bukan sisa deadline penuh).
- Health-aware routing: skor ok/fail per model (decay half-life
  SWARM_HEALTH_TTL, persist ke models/router_health.json) mengurutkan
  kandidat — model yang terbukti hidup naik ke depan, model yang sering
  hang/kosong/4xx turun ke belakang. Request yang membawa definisi tools
  diprioritaskan ke model yang terbukti mendukung function-calling
  (SWARM_TOOL_PIN_MODELS + pembelajaran otomatis tools_ok).
- DEGRADED function-calling: rotasi dengan tools UTUH; hanya bila SEMUA
  kandidat gagal dgn DEGRADED, diulang sekali tanpa tools (graceful
  degradation; header X-Swarm-Tools-Stripped tetap ada).

Kebijakan Des 2026 (verifikasi ulang):
- NVIDIA build.nvidia.com: sistem kredit DIHAPUS — diganti rate-limit
  (default ~40 req/menit per key, rolling 60 detik, tanpa reset harian resmi).
- OpenRouter: WAJIB mode BYOK/preset (key NVIDIA didaftarkan di dashboard
  OpenRouter). Varian model ":free" bawaan OpenRouter DILARANG secara default
  (SWARM_OR_ALLOW_FREE=0) — request BYOK tidak menghitung kuota model gratis.
"""
import asyncio
import hmac
import json
import os
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from quota_scheduler import QuotaScheduler, WindowPolicy

START_TS = time.time()
PROVIDERS = ("nvidia", "openrouter")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _load_dotenv(path: str) -> None:
    """Muat hanya env milik SWARM_DIR; jangan pernah jatuh ke CWD produksi."""
    try:
        if not path or not os.path.isfile(path):
            return
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                if key:
                    # File $SWARM_DIR menang atas export shell basi (anti-401 v5.2).
                    os.environ[key] = value.strip().strip('"').strip("'")
    except Exception as exc:
        print(f"[router] warn: gagal membaca env yang dikonfigurasi ({type(exc).__name__})", flush=True)


SWARM_DIR = os.path.abspath(_env("SWARM_DIR", os.path.dirname(os.path.abspath(__file__))))
_load_dotenv(os.path.join(SWARM_DIR, ".env"))

NV_UPSTREAM = _env("SWARM_NV_UPSTREAM", "https://integrate.api.nvidia.com/v1").rstrip("/")
OR_UPSTREAM = _env("SWARM_OR_UPSTREAM", "https://openrouter.ai/api/v1").rstrip("/")
PORT = int(_env("SWARM_PORT", "8100"))
ROUTER_KEY = _env("SWARM_ROUTER_KEY", "")
KEY_CAP = max(1, int(_env("SWARM_KEY_CAP", "3")))
READ_TO = float(_env("SWARM_TIMEOUT", "300"))
COOLDOWN_S = float(_env("SWARM_COOLDOWN", "60"))
REFRESH_S = max(1, int(_env("SWARM_REFRESH", "600")))
REQUEST_DEADLINE_S = min(150.0, max(1.0, float(_env("SWARM_REQUEST_DEADLINE", "150"))))
ATTEMPT_TIMEOUT_S = min(30.0, max(1.0, float(_env("SWARM_ATTEMPT_TIMEOUT", "30"))))
MAX_ATTEMPTS = min(5, max(1, int(_env("SWARM_MAX_ATTEMPTS", "5"))))
MODEL_ATTEMPT_BUDGET = max(1, int(_env("SWARM_MODEL_ATTEMPT_BUDGET", "2")))
MODEL_TRANSIENT_COOLDOWN_S = max(0.0, float(_env("SWARM_MODEL_TRANSIENT_COOLDOWN", "15")))
MODEL_INVALID_COOLDOWN_S = max(1.0, float(_env("SWARM_MODEL_INVALID_COOLDOWN", "3600")))
QUOTA_ENABLED = _env("SWARM_QUOTA_ENABLED", "1") != "0"
QUOTA_MAX_WAIT_S = max(0.0, float(_env("SWARM_QUOTA_MAX_WAIT", "2")))
# BYOK-first: model :free OpenRouter dilarang default (kebijakan user — wajib
# BYOK/preset; model gratis bawaan OpenRouter tidak dipakai). Set
# SWARM_OR_ALLOW_FREE=1 untuk membuka kembali secara eksplisit.
OR_ALLOW_FREE = _env("SWARM_OR_ALLOW_FREE", "0") != "0"
# ---- N-AI v5: alias gabungan + anti-output-limit + vision-aware ----
# N_ai = satu entri model di picker Kilo; router memilih model nyata per request.
N_AI_ALIASES = {x.strip().lower() for x in _env("SWARM_N_AI_ALIASES", "n_ai,nai,n-ai").split(",") if x.strip()}
AUTO_CONTINUE = _env("SWARM_AUTO_CONTINUE", "1") != "0"
AUTO_CONTINUE_ROUNDS = max(0, int(_env("SWARM_AUTO_CONTINUE_ROUNDS", "4")))
AUTO_CONTINUE_MAX_TOKENS = max(1024, int(_env("SWARM_AUTO_CONTINUE_MAX_TOKENS", "32768")))
AUTO_CONTINUE_WAIT_S = max(0.0, float(_env("SWARM_AUTO_CONTINUE_WAIT", "3")))
MAX_TOKENS_DEFAULT = max(0, int(_env("SWARM_MAX_TOKENS_DEFAULT", "16384")))
# ---- N-AI v12: toolcall-safe routing (anti 'langsung stop saat panggil tool') ----
# Probe token bermakna pertama stream SEBELUM dikommit ke klien (anti stuck).
STREAM_PROBE = _env("SWARM_STREAM_PROBE", "1") != "0"
STREAM_PROBE_TIMEOUT_S = min(60.0, max(2.0, float(_env("SWARM_STREAM_PROBE_TIMEOUT", "20"))))
STREAM_CHUNK_TIMEOUT_S = min(120.0, max(2.0, float(_env("SWARM_STREAM_CHUNK_TIMEOUT", "30"))))
# Respons 200 kosong (EMPTY200) → cooldown model sepanjang ini + rotasi.
EMPTY_MODEL_COOLDOWN_S = max(1.0, float(_env("SWARM_EMPTY_MODEL_COOLDOWN", "300")))
# Model hang/timeout → cooldown sepanjang ini (tidak dibakar 2x per request).
TIMEOUT_MODEL_COOLDOWN_S = max(1.0, float(_env("SWARM_TIMEOUT_MODEL_COOLDOWN", "120")))
# Health-aware ordering: model terbukti hidup didahulukan; skor persist.
HEALTH_ENABLED = _env("SWARM_HEALTH_ENABLED", "1") != "0"
HEALTH_TTL_S = max(60.0, float(_env("SWARM_HEALTH_TTL", "3600")))
HEALTH_PERSIST = _env("SWARM_HEALTH_PERSIST", "1") != "0"
HEALTH_FILE = os.path.join(SWARM_DIR, "models", "router_health.json")
# Model yang PASTI mendukung function-calling — didahulukan saat request
# membawa definisi tools (audit 2026-12-20: hanya laguna yang TOOLS_OK).
TOOL_PIN_MODELS = {x.strip().lower() for x in
                   _env("SWARM_TOOL_PIN_MODELS", "poolside/laguna-xs-2.1").split(",") if x.strip()}
# Blokir permanen model tertentu dari kandidat role/alias (csv id lengkap).
EXCLUDE_MODELS = {x.strip().lower() for x in
                  _env("SWARM_NV_EXCLUDE", _env("SWARM_EXCLUDE_MODELS", "")).split(",") if x.strip()}
TIMEOUT_CFG = httpx.Timeout(connect=15.0, read=min(READ_TO, ATTEMPT_TIMEOUT_S),
                            write=30.0, pool=10.0)
_limits_path = _env("SWARM_MODEL_LIMITS_FILE", os.path.join(SWARM_DIR, "model_limits.json"))
MODEL_LIMITS_FILE = _limits_path if os.path.isabs(_limits_path) else os.path.join(SWARM_DIR, _limits_path)


def _safe_text(value: Any) -> str:
    text = str(value)
    secrets = [ROUTER_KEY] + [k.key for k in KEYS]
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return text


def _safe_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_safe_json(v) for v in value]
    if isinstance(value, str):
        return _safe_text(value)
    return value


def _log(event: str, **fields: Any) -> None:
    """Structured access/event log; callers never pass prompts or credentials."""
    record = {"ts": round(time.time(), 3), "event": event, **fields}
    print(json.dumps(_safe_json(record), ensure_ascii=False, separators=(",", ":")), flush=True)


class Key:
    __slots__ = ("idx", "name", "provider", "key", "in_flight", "total", "ok",
                 "e429", "e5xx", "eother", "cooldown_until", "last_used", "ewma_ms")

    def __init__(self, idx: int, name: str, provider: str, key: str):
        self.idx, self.name, self.provider, self.key = idx, name, provider, key
        self.in_flight = 0
        self.total = self.ok = self.e429 = self.e5xx = self.eother = 0
        self.cooldown_until = 0.0
        self.last_used = 0.0
        self.ewma_ms: Optional[float] = None


KEYS: List[Key] = []
for _i in range(1, 33):
    _value = _env(f"SWARM_NV_KEY_{_i}", "").strip()
    if _value:
        KEYS.append(Key(len(KEYS) + 1, f"SWARM_NV_KEY_{_i}", "nvidia", _value))
_or_key = _env("SWARM_OR_KEY", "").strip()
if _or_key:
    KEYS.append(Key(len(KEYS) + 1, "SWARM_OR_KEY", "openrouter", _or_key))
BY_PROVIDER: Dict[str, List[Key]] = {provider: [] for provider in PROVIDERS}
for _key in KEYS:
    BY_PROVIDER[_key.provider].append(_key)


def _positive_int(value: Any) -> Optional[int]:
    try:
        result = int(value)
        return result if result > 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _build_quota_scheduler() -> QuotaScheduler:
    if not QUOTA_ENABLED:
        return QuotaScheduler()
    # Default "key": tiap SWARM_NV_KEY_n punya budget sendiri — benar untuk
    # setup multi-key direct dari akun berbeda (kapasitas N x 40 RPM). Jika
    # semua key berasal dari SATU akun, set SWARM_NV_QUOTA_SCOPE=provider agar
    # tidak menabrak limit akun (429 tetap ditangani cooldown+rotasi bila terlanjur).
    nvidia_scope = _env("SWARM_NV_QUOTA_SCOPE", "key")
    if nvidia_scope not in ("provider", "key"):
        nvidia_scope = "key"
    # Verifikasi Des 2026 (forum NVIDIA): kredit dihapus, diganti rate-limit;
    # default "up to 40 RPM" per key. 32 = safety 0.8x40, bukan klaim resmi.
    nvidia_rpm = _positive_int(_env("SWARM_NV_RPM", "32")) or 32
    # Tidak ada batas harian resmi pasca-penghapusan kredit; 8000/hari hanya
    # throttle konservatif. Naikkan via SWARM_NV_DAILY bila mau lebih longgar.
    nvidia_daily = _positive_int(_env("SWARM_NV_DAILY", "8000")) or 8000
    or_rpm = _positive_int(_env("SWARM_OR_FREE_RPM", "20")) or 20
    or_daily = _positive_int(_env("SWARM_OR_FREE_DAILY", "50")) or 50
    policies = [
        WindowPolicy("nvidia-minute", "nvidia", nvidia_rpm, 60,
                     scope=nvidia_scope, pacing=True, burst=4,
                     source="verified_2026_12_credits_removed_rate_limit_40rpm_safety_0.8"),
        WindowPolicy("nvidia-daily", "nvidia", nvidia_daily, 86400,
                     scope=nvidia_scope, calendar_utc=True, pacing=True, burst=64,
                     source="no_official_daily_cap_post_credits_conservative_throttle"),
        WindowPolicy("openrouter-free-minute", "openrouter", or_rpm, 60,
                     pacing=True, burst=4, free_only=True, source="official_free_limit"),
        WindowPolicy("openrouter-free-daily", "openrouter", or_daily, 86400,
                     calendar_utc=True, pacing=True, burst=5, free_only=True,
                     source="official_default_until_key_api"),
    ]
    return QuotaScheduler(policies, {"nvidia": nvidia_scope, "openrouter": "provider"})


QUOTA = _build_quota_scheduler()
MODEL_COOLDOWN: Dict[Tuple[str, str], float] = {}
REQUEST_METRICS = {"client_requests": 0, "client_success": 0, "upstream_attempts": 0,
                   "quota_waits": 0, "quota_local_429": 0, "degraded_function": 0,
                   "tools_stripped_fallback": 0,
                   # v12: rotasi anti-'chat diam'
                   "empty_response_rotations": 0, "empty_stream_rotations": 0,
                   "stream_probe_rotations": 0, "client_error_rotations": 0,
                   "timeout_rotations": 0}

# ---- N-AI v12: model health (skor ok/fail ber-decay + tools_ok) ----
MODEL_HEALTH: Dict[Tuple[str, str], Dict[str, Any]] = {}
_health_last_write = 0.0


def _health_decay(value: float, dt: float) -> float:
    """Peluruhan eksponensial (half-life HEALTH_TTL_S) — model bisa pulih."""
    if dt <= 0 or value <= 0:
        return value
    return value * (0.5 ** (dt / HEALTH_TTL_S))


def _health_load() -> None:
    """Muat skor health dari restart sebelumnya (models/router_health.json)."""
    if not HEALTH_PERSIST:
        return
    try:
        with open(HEALTH_FILE, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        models = raw.get("models") if isinstance(raw, dict) else None
        if not isinstance(models, dict):
            return
        now = time.time()
        for packed, entry in models.items():
            if not isinstance(entry, dict) or "|" not in str(packed):
                continue
            provider, model = str(packed).split("|", 1)
            if provider not in PROVIDERS or not model:
                continue
            last_ts = float(entry.get("last_ts") or now)
            dt = max(0.0, now - last_ts)
            MODEL_HEALTH[(provider, model)] = {
                "ok": _health_decay(float(entry.get("ok") or 0.0), dt),
                "fail": _health_decay(float(entry.get("fail") or 0.0), dt),
                "last_ts": last_ts,
                "tools_ok": bool(entry.get("tools_ok")),
            }
        if MODEL_HEALTH:
            _log("health_loaded", models=len(MODEL_HEALTH))
    except FileNotFoundError:
        pass
    except Exception as exc:
        _log("health_load_warning", error=type(exc).__name__)


def _health_save(force: bool = False) -> None:
    """Persist skor health (atomic, debounce 5 detik) agar belajar lintas restart."""
    global _health_last_write
    if not HEALTH_PERSIST:
        return
    now = time.time()
    if not force and now - _health_last_write < 5.0:
        return
    _health_last_write = now
    try:
        os.makedirs(os.path.dirname(HEALTH_FILE), exist_ok=True)
        payload = {"_hint": "Router model health (ok/fail decay + tools_ok). "
                            "Hapus file ini atau POST /admin/health {\"reset\": true} untuk reset.",
                   "models": {f"{provider}|{model}": {
                       "ok": round(float(h.get("ok", 0.0)), 3),
                       "fail": round(float(h.get("fail", 0.0)), 3),
                       "last_ts": float(h.get("last_ts") or now),
                       "tools_ok": bool(h.get("tools_ok"))}
                       for (provider, model), h in MODEL_HEALTH.items()}}
        tmp_path = HEALTH_FILE + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.replace(tmp_path, HEALTH_FILE)
    except Exception as exc:
        _log("health_save_warning", error=type(exc).__name__)


def _health_event(provider: str, model: str, ok: bool,
                  tool_call_success: bool = False) -> None:
    """Catat hasil attempt: ok menaikkan skor, gagal menurunkan (bobot 2x)."""
    if not HEALTH_ENABLED:
        return
    now = time.time()
    h = MODEL_HEALTH.get((provider, model))
    if h is None:
        h = {"ok": 0.0, "fail": 0.0, "last_ts": now, "tools_ok": False}
        MODEL_HEALTH[(provider, model)] = h
    dt = now - float(h.get("last_ts") or now)
    h["ok"] = min(_health_decay(float(h.get("ok", 0.0)), dt), 50.0)
    h["fail"] = min(_health_decay(float(h.get("fail", 0.0)), dt), 50.0)
    h["last_ts"] = now
    if ok:
        h["ok"] += 1.0
        if tool_call_success:
            h["tools_ok"] = True
    else:
        h["fail"] += 1.0
    _health_save()


def _health_score(provider: str, model: str) -> float:
    """Skor pengurutan kandidat: positif = terbukti hidup, negatif = sering gagal."""
    if not HEALTH_ENABLED:
        return 0.0
    h = MODEL_HEALTH.get((provider, model))
    if not h:
        return 0.0
    dt = max(0.0, time.time() - float(h.get("last_ts") or time.time()))
    ok = _health_decay(float(h.get("ok", 0.0)), dt)
    fail = _health_decay(float(h.get("fail", 0.0)), dt)
    return ok - 2.0 * fail


def _health_snapshot(limit: int = 30) -> List[dict]:
    rows: List[dict] = []
    if not HEALTH_ENABLED:
        return rows
    for (provider, model), h in MODEL_HEALTH.items():
        if not (h.get("ok") or h.get("fail") or h.get("tools_ok")):
            continue
        rows.append({"provider": provider, "model": model,
                     "score": round(_health_score(provider, model), 2),
                     "ok": round(float(h.get("ok", 0.0)), 2),
                     "fail": round(float(h.get("fail", 0.0)), 2),
                     "tools_ok": bool(h.get("tools_ok"))})
    rows.sort(key=lambda row: row["score"])
    return rows[:limit]


def _limits(value: Any) -> Dict[str, Optional[int]]:
    """Normalisasi metadata NVIDIA, OpenRouter, dan file override."""
    if not isinstance(value, dict):
        return {"context_length": None, "max_output_tokens": None}
    top = value.get("top_provider") if isinstance(value.get("top_provider"), dict) else {}
    static = value.get("limit") if isinstance(value.get("limit"), dict) else {}
    context = next((n for n in (
        _positive_int(value.get("context_length")),
        _positive_int(value.get("context_window")),
        _positive_int(top.get("context_length")),
        _positive_int(static.get("context")),
    ) if n is not None), None)
    output = next((n for n in (
        _positive_int(value.get("max_output_tokens")),
        _positive_int(value.get("max_completion_tokens")),
        _positive_int(top.get("max_completion_tokens")),
        _positive_int(static.get("output")),
    ) if n is not None), None)
    return {"context_length": context, "max_output_tokens": output}


def _merge_limits(live: Dict[str, Optional[int]], override: Dict[str, Optional[int]]) -> Dict[str, Optional[int]]:
    return {
        "context_length": override.get("context_length") or live.get("context_length"),
        "max_output_tokens": override.get("max_output_tokens") or live.get("max_output_tokens"),
    }


def _load_limit_file(strict: bool = False) -> Dict[str, Dict[str, Dict[str, Optional[int]]]]:
    result: Dict[str, Dict[str, Dict[str, Optional[int]]]] = {p: {} for p in PROVIDERS}
    if not MODEL_LIMITS_FILE or not os.path.isfile(MODEL_LIMITS_FILE):
        return result
    try:
        with open(MODEL_LIMITS_FILE, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, dict):
            raise ValueError("root harus object")
        if isinstance(raw.get("models"), dict):
            raw = raw["models"]
        # Flat model-id -> limits berlaku untuk provider yang memiliki ID itu.
        for model_id, value in raw.items():
            if model_id in PROVIDERS or not isinstance(value, dict):
                continue
            normal = _limits(value)
            for provider in PROVIDERS:
                result[provider][model_id] = normal
        # Nested provider -> model-id -> limits dapat meng override flat entry.
        for provider in PROVIDERS:
            section = raw.get(provider)
            if isinstance(section, dict):
                for model_id, value in section.items():
                    if isinstance(value, dict):
                        result[provider][model_id] = _limits(value)
    except Exception as exc:
        _log("model_limits_warning", error=type(exc).__name__)
        if strict:
            raise
        return {p: {} for p in PROVIDERS}
    return result


CATALOG: Dict[str, set] = {provider: set() for provider in PROVIDERS}
CATALOG_ALIVE: Dict[str, bool] = {provider: False for provider in PROVIDERS}
MODEL_INFO: Dict[str, Dict[str, Dict[str, Optional[int]]]] = {p: {} for p in PROVIDERS}
MODEL_FILE_LIMITS = _load_limit_file()
BAD_MODEL_SUBSTR = ("embed", "rerank", "whisper", "tts", "voice", "video",
                    "image", "flux", "stable", "diffusion", "sdxl", "dall", "guard",
                    "sora", "veo", "moderation", "translation", "nli-")
ROLE_PREFS: Dict[str, List[str]] = {
    # ID spesifik lebih dahulu: jangan biarkan nama peran generik seperti
    # "fast"/"reason" memilih model ekstraksi/robotics yang kebetulan mirip.
    "main": ["kimi-k3.1-pro", "nemotron-3-ultra", "nemotron-3.5-super",
             "kimi", "ultra", "super", "nemotron"],
    "refine": ["kimi-k3.1-pro", "nemotron-3-ultra", "nemotron-3.5-super",
               "kimi", "ultra", "super", "nemotron"],
    "code": ["kimi-k3.1-pro", "nemotron-3-ultra", "nemotron-3.5-super",
             "kimi", "deepseek", "qwen", "coder", "starcoder", "codegemma",
             "ultra", "super", "nemotron"],
    "heavy": ["nemotron-3-ultra", "kimi-k3.1-pro", "nemotron-3.5-super",
              "ultra", "550", "405", "large", "max", "pro", "super", "kimi"],
    "visual": ["nemotron-3.5-super", "nemotron-3-nano-omni", "super-vl",
               "vision", "vl", "omni", "multimodal", "super", "nemotron"],
    "fast": ["nemotron-3.5-lightning", "kimi-k3.1-pro", "nemotron-3-ultra",
             "lightning", "nano", "mini", "flash", "small", "a3b", "8b", "lite"],
    "reason": ["nemotron-3-nano-omni", "nemotron-3-ultra", "kimi-k3.1-pro",
               "nemotron-3.5-super", "reasoning", "thinking", "r1", "omni", "ultra", "nemotron"],
    "auto": ["kimi-k3.1-pro", "nemotron-3-ultra", "nemotron-3.5-super",
             "kimi", "ultra", "super", "lightning", "nano", "nemotron"],
}
KNOWN_ROLES = set(ROLE_PREFS)


# ---- N-AI v5: deteksi request bervisi + model VLM ----
VLM_MARKERS = ("vl", "vision", "omni", "multimodal", "clip", "banana",
               "gpt-4o", "gpt-4.1", "gemini", "pixtral", "llava", "moondream",
               "internvl", "glm-4.5v", "glm-4.6v", "glm-5v")


def _is_vision_model(model_id: str) -> bool:
    low = str(model_id).lower()
    return any(marker in low for marker in VLM_MARKERS)


def _has_image_content(body: dict) -> bool:
    """True bila messages memuat bagian gambar (image_url / input_image / file gambar)."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                part_type = str(part.get("type") or "").lower()
                if part_type in ("image_url", "input_image", "image"):
                    return True
                if part_type == "file" and "image" in str(part.get("mimeType") or ""):
                    return True
        elif isinstance(content, str) and "data:image/" in content[:200]:
            return True
    return False


def _vision_output_cap(targets: List[Tuple[str, str]]) -> Optional[int]:
    """Cap output utk request bervisi supaya kandidat VLM tetap lolos partisi limit."""
    caps = []
    for provider, model in targets:
        if _is_vision_model(model):
            limit = _target_limits(provider, model).get("max_output_tokens")
            if limit:
                caps.append(int(limit))
    return min(caps) if caps else None


def _catalog_from_env(provider: str) -> set:
    prefix = "NV" if provider == "nvidia" else "OR"
    raw = _env(f"SWARM_{prefix}_MODES_FALLBACK", _env(f"SWARM_{prefix}_MODELS_FALLBACK", ""))
    return {mid.strip() for mid in raw.split(",") if mid.strip()
            and not any(bad in mid.lower() for bad in BAD_MODEL_SUBSTR)}


for _provider in PROVIDERS:
    CATALOG[_provider] |= _catalog_from_env(_provider)
    for _model_id in CATALOG[_provider]:
        MODEL_INFO[_provider][_model_id] = MODEL_FILE_LIMITS[_provider].get(
            _model_id, _limits(None))

LOCK = asyncio.Lock()
REFRESH_TASK = None
ROLE_CACHE: Dict[Tuple[str, str], List[str]] = {}
_client: Optional[httpx.AsyncClient] = None


async def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=TIMEOUT_CFG, follow_redirects=True)
    return _client


async def fetch_catalog(provider: str) -> bool:
    keys = BY_PROVIDER.get(provider, [])
    if not keys:
        return False
    upstream = NV_UPSTREAM if provider == "nvidia" else OR_UPSTREAM
    client = await get_client()
    for key in keys:
        try:
            response = await client.get(f"{upstream}/models",
                                        headers={"Authorization": f"Bearer {key.key}"}, timeout=20.0)
            if response.status_code != 200:
                continue
            data = (response.json() or {}).get("data") or []
            found: Dict[str, Dict[str, Optional[int]]] = {}
            for item in data:
                model_id = item.get("id") if isinstance(item, dict) else None
                if model_id and not any(bad in model_id.lower() for bad in BAD_MODEL_SUBSTR):
                    found[model_id] = _merge_limits(
                        _limits(item), MODEL_FILE_LIMITS[provider].get(model_id, _limits(None)))
            if found:
                async with LOCK:
                    CATALOG[provider] = set(found)
                    MODEL_INFO[provider] = found
                    CATALOG_ALIVE[provider] = True
                    ROLE_CACHE.clear()
                return True
        except Exception:
            continue
    return False


async def fetch_openrouter_quota() -> bool:
    if not QUOTA_ENABLED or not BY_PROVIDER["openrouter"]:
        return False
    key = BY_PROVIDER["openrouter"][0]
    try:
        client = await get_client()
        response = await client.get(f"{OR_UPSTREAM}/key",
                                    headers={"Authorization": f"Bearer {key.key}"}, timeout=20.0)
        if response.status_code != 200:
            return False
        data = (response.json() or {}).get("data") or {}
        daily = data.get("free_model_daily_requests")
        if not isinstance(daily, dict):
            return False
        limit = _positive_int(daily.get("limit"))
        used = _positive_int(daily.get("used")) or 0
        if limit is None:
            return False
        return QUOTA.update_daily("openrouter-free-daily", limit, used,
                                  source="observed_openrouter_key_api")
    except Exception as exc:
        _log("quota_fetch_warning", error=type(exc).__name__)
        return False


async def refresh_all() -> Dict[str, bool]:
    global MODEL_FILE_LIMITS
    try:
        MODEL_FILE_LIMITS = _load_limit_file(strict=True)
    except Exception:
        # File rusak saat refresh tidak boleh menimpa last-known-good overrides.
        _log("model_limits_keep_last_known_good")
    # Catalog dan quota refresh tidak saling menunggu; /key jarang dipanggil.
    results, quota_ok = await asyncio.gather(
        asyncio.gather(*(fetch_catalog(provider) for provider in PROVIDERS)),
        fetch_openrouter_quota(),
    )
    _log("quota_refreshed", openrouter=quota_ok)
    async with LOCK:
        for provider in PROVIDERS:
            for model_id in CATALOG[provider]:
                MODEL_INFO[provider][model_id] = _merge_limits(
                    MODEL_INFO[provider].get(model_id, _limits(None)),
                    MODEL_FILE_LIMITS[provider].get(model_id, _limits(None)))
    return dict(zip(PROVIDERS, results))


async def _refresh_loop() -> None:
    while True:
        await asyncio.sleep(REFRESH_S)
        try:
            await refresh_all()
            _log("catalog_refreshed", nv=len(CATALOG["nvidia"]), or_=len(CATALOG["openrouter"]))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _log("catalog_refresh_warning", error=type(exc).__name__)


def role_candidates(provider: str, role: str, vision_only: bool = False) -> List[str]:
    cache_key = (provider, role, bool(vision_only))
    cached = ROLE_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    scored = []
    for model_id in CATALOG.get(provider, set()):
        if vision_only and not _is_vision_model(model_id):
            continue
        if model_id.lower() in EXCLUDE_MODELS:
            continue
        low = model_id.lower()
        best = next((i for i, keyword in enumerate(ROLE_PREFS[role]) if keyword in low), None)
        scored.append((999 if best is None else best, low, model_id))
    scored.sort()
    result = [model_id for _score, _low, model_id in scored]
    fast_text_fallback = "poolside/laguna-xs-2.1"
    if (provider == "nvidia" and role != "visual" and not vision_only
            and fast_text_fallback in result):
        result.remove(fast_text_fallback)
        result.insert(min(2, len(result)), fast_text_fallback)
    # Bounded by len(PROVIDERS) * len(KNOWN_ROLES) * 2; cleared on catalog changes.
    ROLE_CACHE[cache_key] = result
    return list(result)


def pick_key(provider: str, exclude: set) -> Optional[Key]:
    now = time.time()
    keys = [key for key in BY_PROVIDER.get(provider, [])
            if key.idx not in exclude and key.in_flight < KEY_CAP and now >= key.cooldown_until]
    if not keys:
        return None
    idle = [key for key in keys if key.in_flight == 0]
    pool = idle if idle else keys
    # Idle-first terjadi di atas; LRU menjaga rotasi, EWMA menjadi tiebreaker.
    pool.sort(key=lambda key: (key.in_flight, key.last_used,
                               key.ewma_ms is None, key.ewma_ms or 0.0, key.idx))
    return pool[0]


def acquire_key(provider: str, exclude: set, model: str):
    """Pick and atomically pre-charge quota without awaiting between check/reserve."""
    local_exclude = set(exclude)
    retry_after = 0.0
    reasons = []
    while True:
        key = pick_key(provider, local_exclude)
        if key is None:
            return None, None, retry_after, reasons
        decision = QUOTA.try_acquire(provider, key.name, model)
        if decision.allowed:
            return key, decision.token, 0.0, []
        retry_after = max(retry_after, decision.retry_after_s)
        reasons.append(decision.reason)
        local_exclude.add(key.idx)


def classify(status: int) -> str:
    if status in (408, 429):
        return "429"
    if 500 <= status <= 599:
        return "5xx"
    if status in (401, 403):
        return "auth"
    return "other"


def cooldown(key: Key, seconds: float) -> None:
    key.cooldown_until = max(key.cooldown_until, time.time() + seconds)


def _release(key: Key, ok_flag: bool, started: Optional[float] = None,
             quota_token: Optional[str] = None) -> None:
    key.in_flight = max(0, key.in_flight - 1)
    QUOTA.release(quota_token)
    if ok_flag:
        key.ok += 1
        if started is not None:
            elapsed = max(0.0, (time.monotonic() - started) * 1000.0)
            key.ewma_ms = elapsed if key.ewma_ms is None else key.ewma_ms * 0.8 + elapsed * 0.2


async def _send_attempt_with_deadline(key: Key, model: str, body: dict,
                                      stream: bool, deadline: float):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise asyncio.TimeoutError
    return await asyncio.wait_for(
        _send_attempt(key, model, body, stream),
        timeout=min(ATTEMPT_TIMEOUT_S, remaining),
    )


def _deadline_response() -> JSONResponse:
    return JSONResponse(status_code=504, content={"error": {
        "message": "Batas waktu total router tercapai sebelum jawaban selesai",
        "code": 504,
        "type": "router_deadline_exceeded",
    }})


def _sse_error(message: str, code: int, error_type: str) -> bytes:
    return (b"data: " + json.dumps({"error": {
        "message": message,
        "code": code,
        "type": error_type,
    }}).encode("utf-8") + b"\n\n")


app = FastAPI(title="kilo-swarm dynamic router (N-AI)", version="12.0")


@app.middleware("http")
async def auth_guard(request: Request, call_next):
    incoming = request.headers.get("x-request-id", "")
    trace_id = incoming if (0 < len(incoming) <= 64 and
                            all(c.isalnum() or c in "-_" for c in incoming)) else uuid.uuid4().hex
    request.state.trace_id = trace_id
    started = time.monotonic()
    status_code = 500
    try:
        if request.url.path == "/health":
            response = await call_next(request)
        elif not ROUTER_KEY:
            response = JSONResponse(status_code=403, content={
                "error": {"message": "SWARM_ROUTER_KEY belum dikonfigurasi; akses ditolak",
                          "code": 403, "type": "router_auth_not_configured"}})
        else:
            auth = request.headers.get("authorization", "")
            expected = f"Bearer {ROUTER_KEY}"
            if not hmac.compare_digest(auth, expected):
                response = JSONResponse(status_code=401, content={
                    "error": {"message": "Authorization Bearer SWARM_ROUTER_KEY diperlukan",
                              "code": 401, "type": "router_auth_failed"}})
            else:
                response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Swarm-Request-ID"] = trace_id
        return response
    finally:
        _log("http_request", trace_id=trace_id, method=request.method,
             path=request.url.path, status=status_code,
             latency_ms=round((time.monotonic() - started) * 1000.0, 2))


async def _send_attempt(key: Key, model: str, body: dict, stream: bool):
    upstream = NV_UPSTREAM if key.provider == "nvidia" else OR_UPSTREAM
    headers = {"Authorization": f"Bearer {key.key}", "Content-Type": "application/json"}
    if key.provider == "openrouter":
        headers["HTTP-Referer"] = "kilo-swarm"
        headers["X-Title"] = "kilo-swarm"
    key.total += 1
    response: Optional[httpx.Response] = None
    try:
        client = await get_client()
        if stream:
            req = client.build_request("POST", f"{upstream}/chat/completions",
                                       json={**body, "model": model}, headers=headers)
            response = await client.send(req, stream=True)
            resp_headers = dict(response.headers)
            if response.status_code >= 400:
                raw = await response.aread()
                await response.aclose()
                try:
                    payload = json.loads(raw.decode("utf-8", "replace"))
                except Exception:
                    payload = {"error": {"message": raw[:300].decode("utf-8", "replace")}}
                return response.status_code, payload, None, resp_headers
            return response.status_code, None, response, resp_headers
        response = await client.post(f"{upstream}/chat/completions",
                                     json={**body, "model": model}, headers=headers)
        resp_headers = dict(response.headers)
        try:
            payload = response.json()
        except Exception:
            payload = None
        finally:
            await response.aclose()
        return response.status_code, payload, None, resp_headers
    except asyncio.CancelledError:
        if response is not None:
            await response.aclose()
        raise
    except Exception as exc:
        if response is not None:
            try:
                await response.aclose()
            except Exception:
                pass
        return 0, None, type(exc).__name__, {}


def _requested_output(body: dict) -> int:
    values = [_positive_int(body.get(name)) or 0 for name in ("max_tokens", "max_completion_tokens")]
    return max(values)


def _json_tokens(value: Any) -> int:
    try:
        size = len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError):
        size = len(str(value).encode("utf-8", "replace"))
    return max(1, (size + 3) // 4)


def estimate_request_tokens(body: dict) -> Dict[str, int]:
    messages = body.get("messages") or []
    if isinstance(messages, list):
        prompt = sum(4 + _json_tokens(message) for message in messages)
    else:
        prompt = _json_tokens(messages)
    for field in ("tools", "functions"):
        value = body.get(field)
        if value:
            prompt += 4 + _json_tokens(value)
    output = _requested_output(body)
    return {"prompt_tokens": prompt, "output_tokens": output, "required_tokens": prompt + output}


def _target_limits(provider: str, model: str) -> Dict[str, Optional[int]]:
    return MODEL_INFO.get(provider, {}).get(model, _limits(None))


def _limit_failure(limits: Dict[str, Optional[int]], estimate: Dict[str, int]) -> Optional[str]:
    reasons = []
    context = limits.get("context_length")
    output = limits.get("max_output_tokens")
    if context is not None and estimate["required_tokens"] > context:
        reasons.append("required_tokens>context_length")
    if output is not None and estimate["output_tokens"] > output:
        reasons.append("requested_output>max_output_tokens")
    return ",".join(reasons) if reasons else None


def _unique_targets(targets: Iterable[Tuple[str, str]]) -> List[Tuple[str, str]]:
    return list(dict.fromkeys(targets))


def _partition_targets(targets: List[Tuple[str, str]], body: dict):
    estimate = estimate_request_tokens(body)
    eligible, skipped = [], []
    for provider, model in targets:
        limits = _target_limits(provider, model)
        reason = _limit_failure(limits, estimate)
        row = {"provider": provider, "model": model, **limits}
        if reason:
            skipped.append({**row, "reason": reason})
        else:
            eligible.append((provider, model))
    return eligible, skipped, estimate


def _too_large(asked: str, skipped: List[dict], estimate: Dict[str, int]) -> JSONResponse:
    detail = {
        "message": f"Request untuk '{_safe_text(asked)}' melebihi limit semua kandidat yang diketahui; prompt tidak dipotong",
        "code": 413,
        "type": "context_length_exceeded",
        "estimation_method": "utf8_json_bytes_ceil_div_4_plus_message_overhead",
        **estimate,
        "candidates": skipped,
        "candidate_limits": skipped,
    }
    return JSONResponse(status_code=413, content={"error": detail, **estimate},
                        headers={"X-Swarm-Estimated-Tokens": str(estimate["required_tokens"])})


def _success_headers(provider: str, key: Key, model: str,
                     estimate: Dict[str, int]) -> Dict[str, str]:
    limits = _target_limits(provider, model)
    headers = {"X-Swarm-Provider": provider, "X-Swarm-Key": f"key#{key.idx}",
               "X-Swarm-Model": model,
               "X-Swarm-Estimated-Tokens": str(estimate["required_tokens"])}
    context = limits.get("context_length")
    if context is not None:
        headers["X-Swarm-Context-Window"] = str(context)
    return headers


def _parse_nai_alias(asked: str) -> Optional[str]:
    """Parse keluarga alias N-AI → nama role router.

    Return:
    - ""          → alias polos (N_ai / nai / n-ai) → routing pintar per-request
    - "<role>"    → alias bersuffix role eksplisit yang dikenal
    - None        → bukan keluarga alias N-AI (diteruskan literal)

    Dikenali (case-insensitive): N_ai / nai / n-ai dan semua varian bersuffix
    role — N_ai_fast, nai:fast, n-ai-heavy, N_AI_CODE, nai_visual, ...
    v12: kilo.jsonc memakai "N_ai_fast" yang TIDAK dikenal router lama →
    setiap request 404 → chat/tool-call langsung mati. Suffix yang bukan
    role dikenal TIDAK dianggap alias (diteruskan literal).
    """
    low = asked.strip().lower()
    if not low:
        return None
    if low in N_AI_ALIASES:
        return ""
    for prefix in ("n_ai", "nai", "n-ai"):
        if low.startswith(prefix):
            rest = low[len(prefix):].lstrip(":-_ ")
            if not rest:
                return ""
            if rest in KNOWN_ROLES:
                return rest
            return None
    return None


def _payload_has_tool_calls(payload: Any) -> bool:
    """Apakah respons upstream membawa tool_calls (untuk health tools_ok)."""
    try:
        choices = (payload or {}).get("choices")
        if not isinstance(choices, list) or not choices:
            return False
        message = (choices[0] or {}).get("message") or {}
        return bool(message.get("tool_calls"))
    except Exception:
        return False


def _reorder_targets(targets: List[Tuple[str, str]], body: dict) -> List[Tuple[str, str]]:
    """Urutkan kandidat v12: model tool-capable + skor kesehatan dulu.

    - Request yang membawa definisi tools diprioritaskan ke model yang
      terbukti mendukung function-calling (SWARM_TOOL_PIN_MODELS atau
      tools_ok tercatat) — mencegah tool-call 'ditelan' model teks biasa.
    - Skor health (ok - 2*fail, decay) menaikkan model yang terbukti hidup
      dan menurunkan model yang sering hang/kosong/4xx ke belakang.
    Urutan relatif role-fit dipertahankan (stable sort).
    """
    if not targets:
        return targets
    if HEALTH_ENABLED:
        scored = [(_health_score(provider, model), idx, (provider, model))
                  for idx, (provider, model) in enumerate(targets)]
        scored.sort(key=lambda row: (-row[0], row[1]))
        ordered = [target for _score, _idx, target in scored]
    else:
        ordered = list(targets)
    if _body_has_tools(body):
        def _tool_capable(target: Tuple[str, str]) -> bool:
            health = MODEL_HEALTH.get(target)
            return (target[1].lower() in TOOL_PIN_MODELS
                    or bool(health and health.get("tools_ok")))
        head = [t for t in ordered if _tool_capable(t)]
        if head:
            head_set = set(head)
            ordered = head + [t for t in ordered if t not in head_set]
    return ordered


async def _resolve_targets(model: str, body: Optional[dict] = None) -> Tuple[List[Tuple[str, str]], str]:
    body = body or {}
    asked = model.strip()
    role = asked.lower()
    has_images = _has_image_content(body)
    # ---- N-AI v12: keluarga alias gabungan (N_ai, N_ai_fast, nai:fast, ...) ----
    nai_role = _parse_nai_alias(asked)
    if nai_role is not None:
        if nai_role:
            # Alias role eksplisit (nai:fast / N_ai_fast / n-ai-heavy):
            # kandidat role tersebut; request bergambar tetap vision-aware
            # (VLM dulu; bila tak ada VLM, kembali ke daftar role penuh).
            cands = [(provider, mid) for provider in PROVIDERS
                     for mid in role_candidates(provider, nai_role, vision_only=has_images)]
            if not cands:
                cands = [(provider, mid) for provider in PROVIDERS
                         for mid in role_candidates(provider, nai_role)]
            return cands, "nai-role"
        # Alias polos (N_ai) → routing pintar per isi request.
        if has_images:
            return [(provider, mid) for provider in PROVIDERS
                    for mid in role_candidates(provider, "visual", vision_only=True)], "nai-visual"
        estimate = estimate_request_tokens(body)
        if estimate["required_tokens"] > 262144:
            return [(provider, mid) for provider in PROVIDERS
                    for mid in role_candidates(provider, "heavy")], "nai-heavy"
        return [(provider, mid) for provider in PROVIDERS
                for mid in role_candidates(provider, "auto")], "nai-auto"
    if role.startswith("swarm:") and role[6:] in KNOWN_ROLES:
        role = role[6:]
        # Vision-aware: role APA PUN yang membawa gambar diarahkan ke VLM saja;
        # bila katalog tak punya VLM, kembali ke daftar role penuh (jangan 404).
        cands = [(provider, mid) for provider in PROVIDERS
                 for mid in role_candidates(provider, role, vision_only=has_images)]
        if not cands:
            cands = [(provider, mid) for provider in PROVIDERS
                     for mid in role_candidates(provider, role)]
        return cands, "role"
    # Literal: bila request bervisi tapi model literal bukan VLM, kandidat vision
    # ditaruh PALING DEPAN supaya gambar benar-benar dilihat (bukan dijawab buta
    # oleh model teks); model literal tetap jadi fallback terakhir.
    if has_images and not _is_vision_model(asked):
        visual = [(provider, mid) for provider in PROVIDERS
                  for mid in role_candidates(provider, "visual", vision_only=True)]
        literal = [(p, asked) for p in PROVIDERS if asked in CATALOG.get(p, set())]
        if visual:
            return visual + literal, "literal-vision-first"
    # Kebijakan BYOK-first (Des 2026): permintaan varian ":free" ditulis ulang
    # ke model bare sebelum resolusi — dialihkan ke NVIDIA direct / BYOK,
    # bukan kuota model gratis OpenRouter. Buka kembali via SWARM_OR_ALLOW_FREE=1.
    if model.endswith(":free") and not OR_ALLOW_FREE:
        model = model[:-5]
    out = []
    if model in CATALOG.get("nvidia", set()):
        out.append(("nvidia", model))
    if model in CATALOG.get("openrouter", set()):
        out.append(("openrouter", model))
    if out:
        return out, "literal"
    free_variant = model + ":free"
    # Kebijakan BYOK-first (Des 2026): varian :free OpenRouter dilarang default —
    # hanya dibuka eksplisit via SWARM_OR_ALLOW_FREE=1. Permintaan ":free"
    # eksplisit tetap diarahkan ke model bare di NVIDIA direct (baris bare di
    # bawah), bukan ke kuota model gratis OpenRouter.
    if OR_ALLOW_FREE and free_variant in CATALOG.get("openrouter", set()):
        out.append(("openrouter", free_variant))
    bare = model[:-5] if model.endswith(":free") else None
    if bare and bare in CATALOG.get("nvidia", set()):
        out.append(("nvidia", bare))
    if out:
        return out, "literal-cross"
    if CATALOG_ALIVE["nvidia"] and CATALOG_ALIVE["openrouter"]:
        return [], "unknown"
    return [("nvidia", model), ("openrouter", model)], "passthrough"


async def _bad_model_note(provider: str, model: str, message: str, status: int = 0) -> bool:
    low = message.lower()
    incompatible_422 = status == 422 and any(text in low for text in (
        "invalid extraction request", "check model", "not supported", "unsupported",
        "not a chat model", "incompatible model",
    ))
    bad = status == 404 or incompatible_422 or any(text in low for text in (
        "not a valid model", "model not found", "does not exist", "no such model",
    ))
    if bad:
        async with LOCK:
            CATALOG[provider].discard(model)
            ROLE_CACHE.clear()
            MODEL_COOLDOWN[(provider, model)] = max(
                MODEL_COOLDOWN.get((provider, model), 0.0), time.time() + MODEL_INVALID_COOLDOWN_S)
        _log("invalid_model_removed", provider=provider, model=model, status=status)
    return bad


def _degraded_function_error(message: str) -> bool:
    """Deteksi error upstream 'DEGRADED function cannot be invoked'.

    Contoh nyata (pantau Des 2026, klien Kilo via provider GLM/Z.ai): HTTP 400
    {"status":400,"title":"Bad Request","detail":"Function id '...': DEGRADED
    function cannot be invoked"} — registry function-calling di sisi PENYEDIA
    sedang rusak untuk kombinasi model/endpoint tertentu; bukan salah payload
    klien, sehingga pantas dirotasi (key/model lain bisa sehat) dan bukan
    dianggap error permanen.
    """
    low = (message or "").lower()
    if not low:
        return False
    if "cannot be invoked" in low and "function" in low:
        return True
    return "degraded" in low and "function" in low


def _body_has_tools(body: dict) -> bool:
    """Apakah request membawa definisi tool/function calling."""
    return bool(body.get("tools") or body.get("functions") or body.get("tool_choice"))


def _strip_tool_definitions(body: dict) -> dict:
    """Salinan body tanpa tools/functions/tool_choice (graceful degradation).

    Dipakai saat registry function penyedia DEGRADED: obrolan tetap dilanjutkan
    sebagai chat murni daripada gagal total dengan 400.
    """
    return {k: v for k, v in body.items()
            if k not in ("tools", "functions", "tool_choice")}


def _upstream_error_text(payload: Any) -> str:
    """Ambil variasi error OpenAI maupun NVIDIA tanpa membuang detail 404."""
    if not isinstance(payload, dict):
        return ""
    parts = []
    error = payload.get("error")
    if isinstance(error, str):
        parts.append(error)
    elif isinstance(error, dict):
        parts.extend(str(error[key]) for key in ("message", "detail", "title") if error.get(key))
    parts.extend(str(payload[key]) for key in ("message", "detail", "title") if payload.get(key))
    return " ".join(parts)


# ---- N-AI v5: auto-continue (anti output-limit) ----
async def _acquire_with_wait(provider: str, model: str,
                               max_wait_s: float = 3.0) -> Tuple[Optional[Key], Optional[str]]:
    """Acquire key utk continuation; bila ditolak pacing kuota (jarak antar-request),
    tunggu singkat lalu coba sekali lagi — continuation pantas menunggu ~2 detik
    daripada memotong jawaban (pacing nvidia-minute ~60/32 RPM)."""
    for attempt in range(2):
        key, quota_token, wait, _reasons = acquire_key(provider, set(), model)
        if key is not None:
            return key, quota_token
        if attempt == 0 and 0 < wait <= max_wait_s:
            await asyncio.sleep(wait + 0.05)
    return None, None


def _auto_continue_allowed(body: dict) -> bool:
    if not AUTO_CONTINUE or AUTO_CONTINUE_ROUNDS <= 0:
        return False
    # Respons yang membawa tool tidak disambung (tool-call harus selesai sendiri).
    return not (body.get("tools") or body.get("functions") or body.get("tool_choice"))


def _continuation_body(body: dict, so_far: str, round_idx: int) -> dict:
    messages = [dict(m) if isinstance(m, dict) else m for m in (body.get("messages") or [])]
    messages.append({"role": "assistant", "content": so_far})
    if round_idx == 0:
        nudge = ("Continue exactly from the last character. Do NOT repeat any previous text, "
                 "do not apologize, do not add meta commentary.")
    else:
        nudge = "continue"
    messages.append({"role": "user", "content": nudge})
    cont = {k: v for k, v in body.items()
            if k not in ("messages", "stream", "tools", "functions", "tool_choice", "tool_calls")}
    cont["messages"] = messages
    cont["stream"] = False
    return cont


def _merge_usage(base: dict, extra: dict) -> dict:
    out = dict(base or {})
    for k, v in (extra or {}).items():
        if isinstance(v, int) and isinstance(out.get(k), int):
            out[k] += v
        elif k not in out or out.get(k) is None:
            out[k] = v
    return out


def _assistant_is_empty(payload: Any) -> bool:
    """Respons 200 TANPA content/tool_calls/reasoning = tidak berguna.

    Dulu pemeriksaan ini hanya berlaku untuk request bergambar (model buta
    gambar); v12 memperluas ke SEMUA request — akar bug 'chat/tool-call
    diam': model EMPTY200 (mis. nemotron-3.5-lightning) membalas 200 kosong
    dan router lama meneruskannya ke klien apa adanya.
    """
    if not isinstance(payload, dict):
        return True
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return True
    message = (choices[0] or {}).get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    # Model VLM reasoning (nano-omni/super-vl) menaruh isi di reasoning_content
    # dan content=None sampai reasoning selesai -> itu BUKAN jawaban kosong.
    reasoning = message.get("reasoning_content")
    return not (str(content or "").strip() or str(reasoning or "").strip()
                or message.get("tool_calls"))


def _promote_reasoning(payload: Any) -> None:
    """Jawaban akhir kosong tapi reasoning_content ada (model reasoning VLM
    kehabisan token saat bernalar) -> promosikan reasoning jadi content
    supaya klien tidak menerima jawaban kosong."""
    if not isinstance(payload, dict):
        return
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return
    message = (choices[0] or {}).get("message")
    if not isinstance(message, dict):
        return
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    if not str(content or "").strip():
        reasoning = message.get("reasoning_content")
        if reasoning and str(reasoning).strip():
            message["content"] = str(reasoning)


async def _auto_continue_nonstream(provider: str, model: str, body: dict,
                                   payload: dict, deadline: float) -> dict:
    """Sambung respons non-stream yang kena finish_reason=length; gabung jadi satu."""
    if not _auto_continue_allowed(body) or not isinstance(payload, dict):
        return payload
    try:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return payload
        rounds_done = 0
        total_chars = 0
        pieces: List[str] = []
        choice = choices[0] or {}
        message = choice.get("message") or {}
        so_far = str(message.get("content") or "")
        total_chars = len(so_far)
        usage = payload.get("usage") or {}
        while (rounds_done < AUTO_CONTINUE_ROUNDS
               and total_chars < AUTO_CONTINUE_MAX_TOKENS * 4):
            if choice.get("finish_reason") != "length" or (message or {}).get("tool_calls"):
                break
            cont_body = _continuation_body(body, so_far, rounds_done)
            key, quota_token = await _acquire_with_wait(provider, model, AUTO_CONTINUE_WAIT_S)
            if key is None:
                break
            key.in_flight += 1
            key.last_used = time.time()
            started = time.monotonic()
            status, cont_payload, _extra, resp_headers = 0, None, None, {}
            try:
                status, cont_payload, _extra, resp_headers = await _send_attempt_with_deadline(
                    key, model, cont_body, False, deadline)
            except asyncio.CancelledError:
                _release(key, False, quota_token=quota_token)
                raise
            except Exception:
                status, cont_payload = 0, None
            if status:
                QUOTA.observe(provider, key.name, model, status, resp_headers, cont_payload)
            ok = status == 200 and isinstance(cont_payload, dict)
            _release(key, ok, started, quota_token)
            if not ok:
                break
            cont_choices = cont_payload.get("choices") or [{}]
            choice = cont_choices[0] if cont_choices else {}
            message = choice.get("message") or {}
            piece = str(message.get("content") or "")
            rounds_done += 1
            if not piece.strip():
                break
            pieces.append(piece)
            so_far += piece
            total_chars += len(piece)
            usage = _merge_usage(usage, cont_payload.get("usage") or {})
        if pieces and isinstance(payload.get("choices"), list) and payload["choices"]:
            message = (payload["choices"][0] or {}).get("message")
            if isinstance(message, dict):
                message["content"] = str(message.get("content") or "") + "".join(pieces)
            payload["choices"][0]["finish_reason"] = "stop"
            payload["usage"] = usage
            payload["nai_auto_continue"] = rounds_done
            _log("auto_continue", provider=provider, model=model,
                 rounds=rounds_done, chars=total_chars)
    except Exception as exc:
        _log("auto_continue_warning", error=type(exc).__name__)
    return payload


class _SSESession:
    """Iterator baris SSE sekali-konsumsi di atas httpx streaming response.

    Dipakai BERSAMA oleh fase probe dan fase relay sehingga tidak ada byte
    yang hilang atau terbaca dua kali (v12)."""

    __slots__ = ("_iter", "buf", "ended")

    def __init__(self, response: httpx.Response):
        self._iter = response.aiter_bytes().__aiter__()
        self.buf = b""
        self.ended = False

    async def next_line(self) -> Optional[bytes]:
        while b"\n" not in self.buf:
            if self.ended:
                if self.buf:
                    line, self.buf = self.buf, b""
                    return line + b"\n"
                return None
            try:
                raw = await self._iter.__anext__()
            except StopAsyncIteration:
                self.ended = True
                continue
            self.buf += raw
        line, self.buf = self.buf.split(b"\n", 1)
        return line + b"\n"


def _sse_line_meaningful(line: bytes) -> bool:
    """Chunk SSE 'bermakna': ada content/reasoning/tool_calls (bukan role/usage)."""
    stripped = line.strip()
    if not stripped.startswith(b"data:"):
        return False
    data = stripped[5:].strip()
    if not data or data == b"[DONE]":
        return False
    try:
        chunk = json.loads(data)
    except Exception:
        return False
    if not isinstance(chunk, dict):
        return False
    if isinstance(chunk.get("error"), (dict, str)):
        return False
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    choice = choices[0] if isinstance(choices[0], dict) else {}
    delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
    if delta.get("tool_calls") or choice.get("tool_calls"):
        return True
    content = delta.get("content")
    if isinstance(content, str) and content.strip():
        return True
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and str(part.get("text") or "").strip():
                return True
    reasoning = delta.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        return True
    return False


async def _probe_stream_first(session: "_SSESession", timeout_s: float,
                              deadline: float) -> Tuple[Optional[bool], List[bytes]]:
    """N-AI v12: tunggu token bermakna PERTAMA sebelum stream dikommit ke klien.

    Return (meaningful, preread_lines):
    - (True,  lines) → ada token/tool-call → aman dikommit (lines di-replay).
    - (False, lines) → stream BERAKHIR tanpa isi (EMPTY200 versi SSE) → rotasi.
    - (None,  lines) → macet menunggu token pertama ('stuck thinking') → rotasi.
    """
    preread: List[bytes] = []
    budget_end = min(time.monotonic() + timeout_s, deadline)
    while True:
        remaining = budget_end - time.monotonic()
        if remaining <= 0:
            return None, preread
        try:
            line = await asyncio.wait_for(session.next_line(), timeout=remaining)
        except asyncio.TimeoutError:
            return None, preread
        except Exception:
            return None, preread
        if line is None:
            return False, preread
        preread.append(line)
        if _sse_line_meaningful(line):
            return True, preread


async def _sse_continue_relay(upstream, provider: str, model: str, body: dict,
                             deadline: float, session: Optional["_SSESession"] = None,
                             preread: Optional[List[bytes]] = None):
    """Relay SSE + auto-continue: finish_reason=length ditahan, respons disambung
    dengan chunk sintetis, DONE diterbitkan hanya setelah benar-benar selesai.

    v12: menerima session SSE (iterator bersama dengan fase probe) plus
    baris yang sudah terbaca saat probe — tidak ada byte hilang/double."""
    text_parts: List[str] = []
    has_tool_calls = False
    saw_length = False
    usage: dict = {}
    base_chunk: Optional[dict] = None
    if session is None:
        session = _SSESession(upstream)
    preread = list(preread or [])

    async def _lines():
        for pre in preread:
            yield pre
        while True:
            line = await session.next_line()
            if line is None:
                break
            yield line

    def _sse(obj: dict) -> bytes:
        return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"

    def _delta_chunk(text: str) -> dict:
        chunk = dict(base_chunk or {})
        chunk["choices"] = [{"index": 0, "delta": {"content": text}, "finish_reason": None}]
        return chunk

    async for line in _lines():
        stripped = line.strip()
        if not stripped.startswith(b"data:"):
            yield line
            continue
        data = stripped[5:].strip()
        if data == b"[DONE]":
            continue  # DONE selalu diterbitkan sendiri di akhir
        try:
            chunk = json.loads(data)
        except Exception:
            yield line
            continue
        if not isinstance(chunk, dict):
            yield line
            continue
        if base_chunk is None and chunk.get("object") == "chat.completion.chunk":
            base_chunk = {"id": chunk.get("id") or "nai", "object": "chat.completion.chunk",
                          "created": chunk.get("created") or int(time.time()),
                          "model": chunk.get("model") or model}
        choices = chunk.get("choices") or []
        choice0 = choices[0] if choices else {}
        delta = choice0.get("delta") or {}
        if delta.get("content"):
            text_parts.append(str(delta["content"]))
        if delta.get("tool_calls") or choice0.get("tool_calls"):
            has_tool_calls = True
        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
            usage = chunk["usage"]
        if choice0.get("finish_reason") == "length":
            saw_length = True
            continue  # chunk finish=length ditahan
        yield line
    # v12: upstream selesai normal → catat kesehatan (+ dukungan tool bila ada).
    _health_event(provider, model, ok=True, tool_call_success=has_tool_calls)
    # Upstream selesai; sambung bila aman & terpotong
    if saw_length and not has_tool_calls and _auto_continue_allowed(body):
        rounds = 0
        so_far = "".join(text_parts)
        while (rounds < AUTO_CONTINUE_ROUNDS
               and len(so_far) < AUTO_CONTINUE_MAX_TOKENS * 4):
            cont_body = _continuation_body(body, so_far, rounds)
            key, quota_token = await _acquire_with_wait(provider, model, AUTO_CONTINUE_WAIT_S)
            if key is None:
                break
            key.in_flight += 1
            key.last_used = time.time()
            started = time.monotonic()
            status, cont_payload, _extra, resp_headers = 0, None, None, {}
            try:
                status, cont_payload, _extra, resp_headers = await _send_attempt_with_deadline(
                    key, model, cont_body, False, deadline)
            except Exception:
                status, cont_payload = 0, None
            if status:
                QUOTA.observe(provider, key.name, model, status, resp_headers, cont_payload)
            ok = status == 200 and isinstance(cont_payload, dict)
            _release(key, ok, started, quota_token)
            if not ok:
                break
            piece = str(((cont_payload.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            rounds += 1
            if not piece.strip():
                break
            for i in range(0, len(piece), 200):
                yield _sse(_delta_chunk(piece[i:i + 200]))
            so_far += piece
            usage = _merge_usage(usage, cont_payload.get("usage") or {})
            finish2 = (cont_payload.get("choices") or [{}])[0].get("finish_reason")
            if finish2 != "length":
                break
        if rounds:
            _log("auto_continue_stream", provider=provider, model=model,
                 rounds=rounds, chars=len(so_far))
    tail = dict(base_chunk or {})
    tail["choices"] = [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    if usage:
        tail["usage"] = usage
    yield _sse(tail)
    yield b"data: [DONE]\n\n"


async def chat_completions(request: Request, prepared_body: Optional[dict] = None,
                           quota_retried: bool = False,
                           deadline: Optional[float] = None):
    if deadline is None:
        deadline = time.monotonic() + REQUEST_DEADLINE_S
    try:
        body = prepared_body if prepared_body is not None else await request.json()
        if not isinstance(body, dict):
            raise ValueError("body bukan object")
    except Exception:
        return JSONResponse(status_code=400, content={"error": {"message": "body harus JSON object", "code": 400}})
    if not quota_retried:
        REQUEST_METRICS["client_requests"] += 1
    stream = bool(body.get("stream"))
    asked = str(body.get("model") or "").strip()
    if not asked:
        return JSONResponse(status_code=400, content={
            "error": {"message": "field 'model' wajib (nama model atau alias N_ai / swarm:main|refine|code|heavy|visual|fast|reason|auto)",
                      "code": 400}})
    # N-AI v5: default max_tokens bila klien tidak menyebutkannya (anti-output-limit).
    has_images = _has_image_content(body)
    if not has_images and MAX_TOKENS_DEFAULT > 0 and not _requested_output(body):
        body["max_tokens"] = MAX_TOKENS_DEFAULT
    targets, _kind = await _resolve_targets(asked, body)
    if not targets:
        return JSONResponse(status_code=404, content={
            "error": {"message": "model tidak ada di katalog live; lihat GET /v1/models", "code": 404}})
    if time.monotonic() >= deadline:
        return _deadline_response()
    targets = _unique_targets(targets)
    # N-AI v12: urutkan kandidat — model yang terbukti hidup/tool-capable dulu.
    targets = _reorder_targets(targets, body)
    # N-AI v5: request bergambar -> clamp output ke kapasitas VLM supaya
    # kandidat vision tetap lolos partisi limit (tidak tergeser ke model teks).
    if has_images:
        vlm_cap = _vision_output_cap(targets)
        asked_out = _requested_output(body)
        if vlm_cap and asked_out and asked_out > vlm_cap:
            body["max_tokens"] = vlm_cap
        # Model VLM reasoning menghabiskan token di reasoning_content;
        # floor 4096 (tidak melebihi cap VLM) supaya jawaban akhir ikut keluar.
        # Klien yang tak menyebut max_tokens diberi default ter-cap (sebelumnya
        # request bergambar tak dapat default sama sekali).
        if asked_out and asked_out < 4096:
            body["max_tokens"] = min(4096, vlm_cap) if vlm_cap else 4096
        elif not asked_out and MAX_TOKENS_DEFAULT > 0:
            body["max_tokens"] = min(MAX_TOKENS_DEFAULT, vlm_cap) if vlm_cap else MAX_TOKENS_DEFAULT
    targets, skipped, estimate = _partition_targets(targets, body)
    if not targets:
        return _too_large(asked, skipped, estimate)

    attempts_log: List[dict] = []
    quota_denials: List[Tuple[float, str]] = []
    used_keys: set = set()
    used_models: set = set()
    n_attempt = 0
    saw_upstream_413 = False
    last_client_error: Optional[dict] = None  # v12: 4xx terakhir bila semua kandidat gagal
    degraded_seen = False  # v12: DEGRADED function-calling upstream terlihat

    for provider, model in targets:
        if time.monotonic() >= deadline:
            return _deadline_response()
        if (provider, model) in used_models:
            continue
        if MODEL_COOLDOWN.get((provider, model), 0.0) > time.time():
            attempts_log.append({"provider": provider, "model": model, "action": "model_cooldown"})
            continue
        model_attempts = 0
        while n_attempt < MAX_ATTEMPTS and model_attempts < MODEL_ATTEMPT_BUDGET:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return _deadline_response()
            key, quota_token, quota_wait, quota_reasons = acquire_key(provider, used_keys, model)
            if key is None:
                attempts_log.append({"provider": provider, "model": model, "stage": "no_available_key",
                                     "quota_reasons": quota_reasons[:4]})
                if quota_wait > 0:
                    quota_denials.append((quota_wait, "scheduler"))
                break
            n_attempt += 1
            model_attempts += 1
            REQUEST_METRICS["upstream_attempts"] += 1
            key.in_flight += 1
            key.last_used = time.time()
            started = time.monotonic()
            try:
                status, payload, extra, response_headers = await _send_attempt_with_deadline(
                    key, model, body, stream, deadline)
            except asyncio.CancelledError:
                _release(key, False, quota_token=quota_token)
                raise
            except Exception as exc:
                status, payload, extra, response_headers = 0, None, type(exc).__name__, {}

            observed_delay = QUOTA.observe(provider, key.name, model, status,
                                           response_headers, payload) if status else None
            if status == 0:
                key.eother += 1
                cooldown(key, 30.0)
                used_keys.add(key.idx)
                _release(key, False, quota_token=quota_token)
                _health_event(provider, model, ok=False)
                # N-AI v12: model HANG (timeout) — jangan bakar attempt kedua di
                # model yang sama; langsung cooldown panjang + model berikutnya.
                if "timeout" in str(extra or "").lower():
                    model_attempts = MODEL_ATTEMPT_BUDGET
                    MODEL_COOLDOWN[(provider, model)] = max(
                        MODEL_COOLDOWN.get((provider, model), 0.0),
                        time.time() + TIMEOUT_MODEL_COOLDOWN_S)
                    REQUEST_METRICS["timeout_rotations"] += 1
                    attempts_log.append({"key": key.idx, "provider": provider, "model": model,
                                         "error": _safe_text(extra), "action": "timeout_next_model"})
                    _log("upstream_timeout_rotate", key=key.idx, provider=provider, model=model)
                    if time.monotonic() >= deadline:
                        return _deadline_response()
                    break
                attempts_log.append({"key": key.idx, "provider": provider, "model": model,
                                     "error": _safe_text(extra), "action": "transport_cooldown"})
                _log("upstream_transport_error", key=key.idx, provider=provider, model=model)
                if time.monotonic() >= deadline:
                    return _deadline_response()
                if model_attempts >= MODEL_ATTEMPT_BUDGET:
                    MODEL_COOLDOWN[(provider, model)] = time.time() + MODEL_TRANSIENT_COOLDOWN_S
                    break
                continue

            if status == 200 and stream and extra is not None:
                upstream_response = extra
                # N-AI v12: PROBE token bermakna pertama SEBELUM komit ke klien.
                # Stream kosong (EMPTY200 versi SSE) atau macet di awal →
                # respons TIDAK pernah dikirim ke klien; model dicooldown +
                # rotasi ke kandidat berikutnya (anti 'stuck thinking').
                session = _SSESession(upstream_response)
                meaningful: Optional[bool]
                preread: List[bytes] = []
                if STREAM_PROBE:
                    meaningful, preread = await _probe_stream_first(
                        session, STREAM_PROBE_TIMEOUT_S, deadline)
                else:
                    meaningful, preread = True, []
                if meaningful is not True:
                    await upstream_response.aclose()
                    _release(key, False, started, quota_token)
                    _health_event(provider, model, ok=False)
                    if meaningful is None:
                        MODEL_COOLDOWN[(provider, model)] = max(
                            MODEL_COOLDOWN.get((provider, model), 0.0),
                            time.time() + MODEL_TRANSIENT_COOLDOWN_S)
                        REQUEST_METRICS["stream_probe_rotations"] += 1
                        attempts_log.append({"key": key.idx, "provider": provider,
                                             "model": model, "status": 200,
                                             "action": "stream_probe_timeout_next_model"})
                        _log("stream_probe_timeout", provider=provider, model=model,
                             probe_timeout_s=STREAM_PROBE_TIMEOUT_S)
                    else:
                        MODEL_COOLDOWN[(provider, model)] = max(
                            MODEL_COOLDOWN.get((provider, model), 0.0),
                            time.time() + EMPTY_MODEL_COOLDOWN_S)
                        REQUEST_METRICS["empty_stream_rotations"] += 1
                        attempts_log.append({"key": key.idx, "provider": provider,
                                             "model": model, "status": 200,
                                             "action": "stream_empty_next_model"})
                        _log("stream_empty_response", provider=provider, model=model)
                    break
                MODEL_COOLDOWN.pop((provider, model), None)
                REQUEST_METRICS["client_success"] += 1
                _health_event(provider, model, ok=True)
                cleaned = False
                stream_ok = False

                async def cleanup(k=key, response=upstream_response, begun=started, token=quota_token):
                    nonlocal cleaned
                    if cleaned:
                        return
                    cleaned = True
                    try:
                        await response.aclose()
                    finally:
                        _release(k, stream_ok, begun, token)

                relay_gen = _sse_continue_relay(
                    upstream_response, provider, model, body, deadline,
                    session=session, preread=preread)
                stream_done = {"ok": False}

                async def relay():
                    nonlocal stream_ok
                    try:
                        iterator = relay_gen.__aiter__()
                        while True:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise asyncio.TimeoutError
                            # v12: jeda antar-chunk dibatasi (bukan sisa deadline
                            # penuh) agar stream yang macet di tengah tidak
                            # menggantung klien sampai 150 detik.
                            try:
                                chunk = await asyncio.wait_for(
                                    iterator.__anext__(),
                                    timeout=min(STREAM_CHUNK_TIMEOUT_S, remaining))
                            except StopAsyncIteration:
                                break
                            yield chunk
                        stream_done["ok"] = True
                        stream_ok = True
                    except asyncio.TimeoutError:
                        yield _sse_error(
                            "Batas waktu total router tercapai sebelum jawaban selesai",
                            504, "router_deadline_exceeded")
                        yield b"data: [DONE]\n\n"
                    except httpx.TimeoutException as exc:
                        _log("upstream_stream_error", provider=provider, model=model,
                             error=type(exc).__name__)
                        yield _sse_error("Upstream stream timeout", 504, "upstream_timeout")
                        yield b"data: [DONE]\n\n"
                    except httpx.TransportError as exc:
                        _log("upstream_stream_error", provider=provider, model=model,
                             error=type(exc).__name__)
                        yield _sse_error("Upstream stream transport error", 502,
                                         "upstream_transport_error")
                        yield b"data: [DONE]\n\n"
                    finally:
                        stream_ok = stream_ok or stream_done["ok"]
                        await cleanup()

                _success = _success_headers(provider, key, model, estimate)
                return StreamingResponse(relay(), media_type="text/event-stream",
                                         background=BackgroundTask(cleanup),
                                         headers=_success)

            if status == 200 and payload is not None:
                # N-AI v12: respons 200 TAPI kosong (tanpa content/tool_calls/
                # reasoning) = model tidak berguna untuk request ini — dulu
                # hanya request bergambar yang diperiksa; ini akar bug
                # 'chat/tool-call diam'. Cooldown + rotasi kandidat berikutnya.
                if _assistant_is_empty(payload):
                    _release(key, False, started, quota_token)
                    _health_event(provider, model, ok=False)
                    MODEL_COOLDOWN[(provider, model)] = max(
                        MODEL_COOLDOWN.get((provider, model), 0.0),
                        time.time() + EMPTY_MODEL_COOLDOWN_S)
                    REQUEST_METRICS["empty_response_rotations"] += 1
                    attempts_log.append({"key": key.idx, "provider": provider, "model": model,
                                         "status": status, "action": "empty_response_next_model"})
                    _log("empty_assistant_response", provider=provider, model=model,
                         has_images=has_images)
                    break
                MODEL_COOLDOWN.pop((provider, model), None)
                REQUEST_METRICS["client_success"] += 1
                _release(key, True, started, quota_token)
                _health_event(provider, model, ok=True,
                              tool_call_success=_payload_has_tool_calls(payload))
                _log("upstream_success", key=key.idx, provider=provider, model=model, stream=False)
                # N-AI v5: sambung respons yang terpotong (finish_reason=length).
                payload = await _auto_continue_nonstream(
                    provider, model, body, payload, deadline)
                if time.monotonic() >= deadline:
                    return _deadline_response()
                # Terakhir: reasoning-only (content kosong) -> promosikan reasoning.
                _promote_reasoning(payload)
                _success = _success_headers(provider, key, model, estimate)
                return JSONResponse(status_code=200, content=payload,
                                    headers=_success)

            if status == 200:
                key.eother += 1
                _release(key, False, quota_token=quota_token)
                attempts_log.append({"key": key.idx, "provider": provider, "model": model,
                                     "status": 502, "action": "invalid_json_next_model"})
                break

            category = classify(status)
            if category == "429":
                key.e429 += 1
                cooldown(key, observed_delay if observed_delay is not None else COOLDOWN_S)
                used_keys.add(key.idx)
                _release(key, False, quota_token=quota_token)
                attempts_log.append({"key": key.idx, "provider": provider, "model": model,
                                     "status": status, "action": "rate_limit_cooldown"})
                if observed_delay is not None:
                    quota_denials.append((observed_delay, "upstream_rate_limit"))
                continue
            if category == "5xx":
                key.e5xx += 1
                cooldown(key, observed_delay if observed_delay is not None else 15.0)
                used_keys.add(key.idx)
                _release(key, False, quota_token=quota_token)
                _health_event(provider, model, ok=False)
                attempts_log.append({"key": key.idx, "provider": provider, "model": model,
                                     "status": status, "action": "server_error_cooldown"})
                if model_attempts >= MODEL_ATTEMPT_BUDGET:
                    MODEL_COOLDOWN[(provider, model)] = time.time() + MODEL_TRANSIENT_COOLDOWN_S
                    break
                continue
            if category == "auth":
                key.eother += 1
                cooldown(key, 600.0)
                used_keys.add(key.idx)
                _release(key, False, quota_token=quota_token)
                attempts_log.append({"key": key.idx, "provider": provider, "model": model,
                                     "status": status, "action": "auth_cooldown"})
                continue

            key.eother += 1
            _release(key, False, quota_token=quota_token)
            safe_payload = _safe_json(payload)
            message = _upstream_error_text(safe_payload)
            # N-AI v12: 'DEGRADED function cannot be invoked' = registry
            # function-calling sisi PENYEDIA rusak untuk kombinasi model ini
            # (bukan salah payload klien) → cooldown model + rotasi; tools
            # TETAP utuh. Strip-tools hanya sebagai pass terakhir (bawah).
            if _degraded_function_error(message):
                REQUEST_METRICS["degraded_function"] += 1
                degraded_seen = True
                _health_event(provider, model, ok=False)
                MODEL_COOLDOWN[(provider, model)] = max(
                    MODEL_COOLDOWN.get((provider, model), 0.0),
                    time.time() + MODEL_TRANSIENT_COOLDOWN_S)
                used_keys.add(key.idx)
                attempts_log.append({"key": key.idx, "provider": provider,
                                     "model": model, "status": status,
                                     "action": "degraded_function_rotate"})
                _log("degraded_function_detected", provider=provider,
                     model=model, key=key.idx)
                # v12: rotasi ke kandidat berikutnya dengan tools TETAP utuh;
                # strip-tools hanya dilakukan sebagai pass TERAKHIR (lihat
                # bawah) bila semua kandidat gagal karena DEGRADED.
                break
            bad_model = await _bad_model_note(provider, model, message, status=status)
            if bad_model:
                _health_event(provider, model, ok=False)
                attempts_log.append({"key": key.idx, "provider": provider, "model": model,
                                     "status": status, "action": "invalid_model_next"})
                break
            if status == 413:
                saw_upstream_413 = True
                skipped.append({"provider": provider, "model": model,
                                **_target_limits(provider, model),
                                "reason": "upstream_413",
                                "upstream_message": message[:300]})
                attempts_log.append({"key": key.idx, "provider": provider, "model": model,
                                     "status": status, "action": "too_large_next_model"})
                break
            # N-AI v12: 4xx lain (400/422/...) JANGAN langsung dimatikan — model
            # upstream sering menolak spesifik (param/registry) sementara model
            # lain menerima request yang sama. Rotasi ke kandidat berikutnya;
            # error asli disimpan dan hanya dikembalikan bila SEMUA gagal.
            if 400 <= status < 500:
                _health_event(provider, model, ok=False)
                MODEL_COOLDOWN[(provider, model)] = max(
                    MODEL_COOLDOWN.get((provider, model), 0.0),
                    time.time() + MODEL_TRANSIENT_COOLDOWN_S)
                REQUEST_METRICS["client_error_rotations"] += 1
                last_client_error = {"status": status, "payload": safe_payload,
                                     "provider": provider, "model": model}
                attempts_log.append({"key": key.idx, "provider": provider, "model": model,
                                     "status": status, "action": "client_error_next_model"})
                _log("upstream_client_error_rotate", provider=provider, model=model,
                     status=status)
                break
            headers = {"X-Swarm-Provider": provider, "X-Swarm-Model": model}
            if observed_delay is not None:
                headers["Retry-After"] = str(max(1, int(observed_delay + 0.999)))
            return JSONResponse(status_code=status, content=safe_payload or {
                "error": {"message": f"upstream {provider} menolak request", "code": status}},
                headers=headers)

    if time.monotonic() >= deadline:
        return _deadline_response()
    reason = "attempt_limit" if n_attempt >= MAX_ATTEMPTS else "all_keys_busy_or_cooldown"
    if saw_upstream_413:
        return _too_large(asked, skipped, estimate)
    # N-AI v12: SEMUA kandidat gagal & minimal satu DEGRADED function-calling
    # → pass terakhir: ulang sekali TANPA definisi tools supaya obrolan tetap
    # berjalan (graceful degradation; header X-Swarm-Tools-Stripped ditandai).
    if (degraded_seen and not quota_retried and _body_has_tools(body)
            and time.monotonic() < deadline):
        REQUEST_METRICS["tools_stripped_fallback"] += 1
        _log("degraded_function_tools_stripped", retry_pass=True,
             models=[t[1] for t in targets][:6])
        for target in targets:
            MODEL_COOLDOWN.pop(target, None)
        stripped = _strip_tool_definitions(body)
        response = await chat_completions(request, prepared_body=stripped,
                                          quota_retried=True, deadline=deadline)
        try:
            response.headers["X-Swarm-Tools-Stripped"] = "1"
        except Exception:
            pass
        return response
    # v12: semua kandidat gagal dan yang terakhir adalah error 4xx upstream —
    # kembalikan error ASLI tersebut (bukan 503 generik) agar klien bisa
    # menampilkan penyebab sesungguhnya.
    if last_client_error is not None:
        err_payload = last_client_error.get("payload") or {
            "error": {"message": (f"upstream {last_client_error['provider']} menolak "
                                  f"request ({last_client_error['model']})"),
                      "code": last_client_error["status"]}}
        return JSONResponse(status_code=last_client_error["status"], content=err_payload,
                            headers={"X-Swarm-Provider": last_client_error["provider"],
                                     "X-Swarm-Model": last_client_error["model"]})
    if quota_denials:
        retry_after = max(0.001, min(delay for delay, _source in quota_denials))
        remaining = deadline - time.monotonic()
        if not quota_retried and retry_after <= QUOTA_MAX_WAIT_S and retry_after < remaining:
            REQUEST_METRICS["quota_waits"] += 1
            await asyncio.sleep(retry_after)
            return await chat_completions(
                request, prepared_body=body, quota_retried=True, deadline=deadline)
        REQUEST_METRICS["quota_local_429"] += 1
        seconds = max(1, int(retry_after + 0.999))
        return JSONResponse(status_code=429, content={
            "error": {"message": "Semua rute yang sesuai sedang menunggu window kuota; request tidak diboroskan",
                      "code": 429, "type": "quota_scheduled", "retry_after_s": retry_after,
                      "required_tokens": estimate["required_tokens"],
                      "attempts": _safe_json(attempts_log[:12])}},
            headers={"Retry-After": str(seconds), "X-Swarm-Quota-Retry": str(retry_after)})
    return JSONResponse(status_code=503, content={
        "error": {"message": f"Semua jalur gagal untuk '{_safe_text(asked)}' ({reason})",
                  "code": 503, "reason": reason,
                  "required_tokens": estimate["required_tokens"],
                  "attempts": _safe_json(attempts_log[:12])}})


@app.post("/v1/chat/completions")
async def chat_ep(request: Request):
    return await chat_completions(request)


@app.get("/v1/models")
async def models_ep():
    merged = []
    for provider in PROVIDERS:
        for model_id in sorted(CATALOG.get(provider, set())):
            limits = _target_limits(provider, model_id)
            merged.append({"id": model_id, "object": "model", "owned_by": provider,
                           "provider": provider, **limits,
                           "context_window": limits.get("context_length")})
    # N-AI v5: alias gabungan tampil sebagai model pertama (routing per-request).
    merged.insert(0, {"id": "N_ai", "object": "model", "owned_by": "router",
                      "provider": "router", "context_length": 524288,
                      "context_window": 524288,
                      "description": "Alias gabungan: gambar->VLM, >256k->heavy, lainnya main"})
    # v12: keluarga alias N_ai_<role> ikut tampil (semuanya fungsional kini).
    for role_name in ("fast", "heavy", "code", "visual", "reason", "main"):
        merged.append({"id": f"N_ai_{role_name}", "object": "model", "owned_by": "router",
                       "provider": "router", "context_length": 524288,
                       "context_window": 524288,
                       "description": f"Alias N-AI role '{role_name}' + health-aware routing"})
    return {"object": "list", "data": merged}


@app.get("/health")
async def health():
    return {"ok": True, "nv_keys": len(BY_PROVIDER["nvidia"]),
            "or_keys": len(BY_PROVIDER["openrouter"]),
            "models": {"nvidia": len(CATALOG["nvidia"]), "openrouter": len(CATALOG["openrouter"]),
                       "live": CATALOG_ALIVE},
            "auth_configured": bool(ROUTER_KEY), "cap_per_key": KEY_CAP,
            "uptime_s": int(time.time() - START_TS)}


@app.get("/status")
async def status():
    rows = []
    now = time.time()
    for key in KEYS:
        rows.append({"key": f"#{key.idx} {key.name}", "provider": key.provider,
                     "in_flight": key.in_flight, "idle": key.in_flight == 0,
                     "cooldown_s": max(0, round(key.cooldown_until - now, 1)),
                     "latency_ewma_ms": round(key.ewma_ms, 2) if key.ewma_ms is not None else None,
                     "total": key.total, "ok": key.ok, "e429": key.e429,
                     "e5xx": key.e5xx, "eother": key.eother})
    amplification = (REQUEST_METRICS["upstream_attempts"] / REQUEST_METRICS["client_requests"]
                     if REQUEST_METRICS["client_requests"] else 1.0)
    return {"ok": True, "cap_per_key": KEY_CAP, "keys": rows,
            "models": {"nvidia": len(CATALOG["nvidia"]), "openrouter": len(CATALOG["openrouter"]),
                       "live": CATALOG_ALIVE},
            "model_limits": {provider: {model: _target_limits(provider, model)
                                        for model in sorted(CATALOG[provider])}
                             for provider in PROVIDERS},
            "role_cache": {"entries": len(ROLE_CACHE),
                           "bound": len(PROVIDERS) * len(KNOWN_ROLES)},
            "request_metrics": {**REQUEST_METRICS, "upstream_amplification": amplification},
            "quota": {"enabled": QUOTA_ENABLED, **QUOTA.snapshot(),
                      "planning": QUOTA.capacity(amplification)},
            "model_cooldowns": sum(1 for until in MODEL_COOLDOWN.values() if until > now),
            "model_health": _health_snapshot(),
            "now": time.time()}


@app.post("/admin/reset")
async def admin_reset():
    for key in KEYS:
        key.cooldown_until = 0.0
    MODEL_COOLDOWN.clear()
    QUOTA.reset_observed()
    return {"ok": True, "msg": "cooldown dibersihkan; penggunaan kuota tetap dipertahankan"}


@app.post("/admin/cooldown")
async def admin_cooldown(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    seconds = min(86400.0, max(0.0, float(body.get("seconds", 30))))
    provider = body.get("provider")
    count = 0
    for key in KEYS:
        if provider in (None, "all", key.provider):
            cooldown(key, seconds)
            count += 1
    return {"ok": True, "cooldown_keys": count, "seconds": seconds, "provider": provider or "all"}


@app.post("/admin/refresh")
async def admin_refresh():
    result = await refresh_all()
    return {"ok": any(result.values()), "fetch": result,
            "models": {"nvidia": len(CATALOG["nvidia"]), "openrouter": len(CATALOG["openrouter"])},
            "fallback_active": {p: not CATALOG_ALIVE[p] and bool(CATALOG[p]) for p in PROVIDERS}}


@app.post("/admin/health")
async def admin_health(request: Request):
    """v12: lihat / reset model health (skor ok/fail + tools_ok)."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if body.get("reset"):
        MODEL_HEALTH.clear()
        _health_save(force=True)
        return {"ok": True, "msg": "model health direset; urutan kandidat kembali ke role-fit"}
    return {"ok": True, "health_enabled": HEALTH_ENABLED,
            "stream_probe": STREAM_PROBE,
            "model_health": _health_snapshot(limit=200)}


@app.on_event("startup")
async def _boot():
    if not KEYS:
        _log("upstream_keys_missing")
    if not ROUTER_KEY:
        _log("router_auth_not_configured")
    _health_load()
    _log("router_start", version="v12-nai-toolcall-safe", keys=len(KEYS), port=PORT, cap=KEY_CAP,
         n_ai_aliases=sorted(N_AI_ALIASES), auto_continue=AUTO_CONTINUE,
         stream_probe=STREAM_PROBE, health_enabled=HEALTH_ENABLED,
         tool_pins=sorted(TOOL_PIN_MODELS), excluded=len(EXCLUDE_MODELS))
    result = await refresh_all()
    _log("catalog_loaded", nv=len(CATALOG["nvidia"]), or_=len(CATALOG["openrouter"]),
         providers=result)
    global REFRESH_TASK
    REFRESH_TASK = asyncio.create_task(_refresh_loop())


@app.on_event("shutdown")
async def _shutdown():
    global REFRESH_TASK
    if REFRESH_TASK is not None:
        REFRESH_TASK.cancel()
        try:
            await REFRESH_TASK
        except asyncio.CancelledError:
            pass
        REFRESH_TASK = None
    _health_save(force=True)
    if _client is not None and not _client.is_closed:
        await _client.aclose()


def main():
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()

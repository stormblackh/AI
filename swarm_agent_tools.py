#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""swarm_agent_tools.py — AGENT PARITY v10 (Copilot / Claude Code / Cursor /
Antigravity / OpenCode + riset terbaru) untuk kilo-swarm, TETAP via Kilo Code.

Pemetaan fitur (fitur <- tool asal):
  swarm_web         : browser visual (Copilot coding-agent browser via Playwright
                      + Antigravity "browser control" + screenshot artifact)
  swarm_artifact    : Antigravity Artifacts (task list, plan, walkthrough,
                      screenshot, browser recording, verification report) + komentar
  swarm_jobs        : background agents (Cursor Background Agents + Claude Code
                      background tasks + Antigravity Agent Manager inbox)
  swarm_hooks       : Claude Code hooks (automasi deterministik per-event)
  swarm_plan        : Claude Code Plan Mode + Antigravity implementation plan
  swarm_checkpoint  : Claude Code checkpoints/undo (snapshot & restore file)
  swarm_memory      : Cursor Memories + memori jangka panjang (riset self-evolving)
  swarm_rules       : CLAUDE.md/AGENTS.md/.kilo rules dinamis — riset ACE
                      (Agentic Context Engineering: konteks yang berevolusi)
  swarm_diagnostics : OpenCode LSP diagnostics (error terstruktur utk auto-fix)
  swarm_codebase    : Copilot #codebase (search agentic: ripgrep+symbol+repomap)
  swarm_dev_loop    : Copilot agent mode "auto-correct in a loop" (run->fix->rerun)
  swarm_review      : Cursor BugBot / Copilot PR review (diff -> temuan)
  swarm_verify      : Antigravity verification workflows (bukti kerja, bukan klaim)
  swarm_learn       : Antigravity knowledge base + riset self-improving agents
  swarm_features    : saklar fitur runtime (3D OFF default sesuai kebijakan owner;
                      visual browser TETAP AKTIF)

Semua tool: sync, tanpa dependensi wajib baru (Playwright/aiohttp opsional dengan
degradasi anggun), log ke stderr, aman dipakai dari MCP stdio.
"""
from __future__ import annotations

import base64
import glob as _glob
import hashlib
import html.parser
import io
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SWARM_DIR = os.environ.get("SWARM_DIR") or os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(SWARM_DIR, "artifacts", "agent")
PLAN_DIR = os.path.join(SWARM_DIR, "plans")
CKPT_DIR = os.path.join(SWARM_DIR, "checkpoints")
JOB_DIR = os.path.join(SWARM_DIR, "logs", "jobs")
LESSON_FILE = os.path.join(SWARM_DIR, "lessons", "agent_lessons.jsonl")
MEMORY_FILE = os.path.join(SWARM_DIR, "memory", "agent_memory.jsonl")
FEATURE_FILE = os.path.join(SWARM_DIR, "swarm_features.json")
HOOK_FILE = os.path.join(SWARM_DIR, "swarm_hooks.json")
RULES_DIR = os.path.join(SWARM_DIR, ".kilo", "rules")

for _d in (ARTIFACT_DIR, PLAN_DIR, CKPT_DIR, JOB_DIR, os.path.dirname(LESSON_FILE),
           os.path.dirname(MEMORY_FILE), os.path.dirname(HOOK_FILE), RULES_DIR):
    try:
        os.makedirs(_d, exist_ok=True)
    except Exception:
        pass


def _err(msg: str) -> None:
    try:
        sys.stderr.write("[swarm-agent] %s\n" % msg)
        sys.stderr.flush()
    except Exception:
        pass


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ts() -> float:
    return time.time()


def _uid(prefix: str = "") -> str:
    return (prefix + uuid.uuid4().hex[:12]) if prefix else uuid.uuid4().hex[:12]


# ======================================================================
# Config router (.env) + AI helpers (chat & vision) — pola swarm_mcp
# ======================================================================
def _env_dict() -> Dict[str, str]:
    env = {}
    p = os.path.join(SWARM_DIR, ".env")
    try:
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    ln = ln.strip()
                    if not ln or ln.startswith("#") or "=" not in ln:
                        continue
                    k, v = ln.split("=", 1)
                    env[k.strip()] = v.strip().strip('"').strip("'")
    except Exception:
        pass
    return env


_ENV = _env_dict()
ROUTER_URL = os.environ.get("SWARM_ROUTER_URL") or _ENV.get("SWARM_ROUTER_URL") or "http://127.0.0.1:8100"
ROUTER_KEY = os.environ.get("SWARM_ROUTER_KEY") or _ENV.get("SWARM_ROUTER_KEY") or _ENV.get("NVIDIA_API_KEY") or ""


class AIUnavailable(Exception):
    pass


def _router_chat(messages: List[dict], model: str = "swarm:fast",
                 max_tokens: int = 2000, temperature: Optional[float] = None,
                 timeout: float = 180.0) -> str:
    """Panggil router swarm (OpenAI-compatible /v1/chat/completions)."""
    body: Dict[str, Any] = {"model": model, "messages": messages,
                            "max_tokens": max_tokens}
    if temperature is not None:
        body["temperature"] = temperature
    req = urllib.request.Request(
        ROUTER_URL.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 **({"Authorization": "Bearer " + ROUTER_KEY} if ROUTER_KEY else {})},
        method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        txt = msg.get("content") or ch.get("text") or ""
        if not txt:
            raise AIUnavailable("router mengembalikan kosong: %s" % json.dumps(data)[:300])
        return txt
    except AIUnavailable:
        raise
    except Exception as e:
        raise AIUnavailable("router %s gagal: %s" % (ROUTER_URL, e))


def _router_vision(img_path: str, question: str, model: str = "swarm:visual",
                   max_tokens: int = 900) -> str:
    """Lihat gambar lokal lewat VLM router (pola swarm_vision)."""
    p = os.path.abspath(img_path)
    if not os.path.isfile(p):
        raise AIUnavailable("file gambar tidak ada: %s" % p)
    raw = open(p, "rb").read()
    mime = mimetypes.guess_type(p)[0] or "image/png"
    if len(raw) > 1_600_000:
        try:
            from PIL import Image  # type: ignore
            buf = io.BytesIO()
            with Image.open(p) as im:
                im.thumbnail((1568, 1568))
                im.convert("RGB").save(buf, format="JPEG", quality=88)
            raw, mime = buf.getvalue(), "image/jpeg"
        except Exception:
            pass
    if len(raw) > 12_000_000:
        raise AIUnavailable("gambar terlalu besar: %s" % p)
    part = {"type": "image_url",
            "image_url": {"url": "data:%s;base64,%s" % (mime, base64.b64encode(raw).decode("ascii"))}}
    return _router_chat(
        [{"role": "user", "content": [{"type": "text", "text": question}, part]}],
        model=model, max_tokens=max_tokens)


def _json_loose(txt: str) -> Optional[Any]:
    """Ekstrak objek/list JSON dari teks LLM (toleran fence/komentar)."""
    if not txt:
        return None
    m = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", txt, re.S)
    if not m:
        m = re.search(r"([\[{].*[\]}])", txt, re.S)
    if not m:
        return None
    cand = m.group(1)
    for attempt in (cand, cand.replace("'", '"')):
        try:
            return json.loads(attempt)
        except Exception:
            continue
    return None


# ======================================================================
# Feature flags (3D shutdown default; visual tetap ON)
# ======================================================================
_FEATURES: Dict[str, Any] = {"3d": False, "kaggle": False, "visual": True, "web": True}
_FLOCK = threading.RLock()


def _load_features() -> None:
    global _FEATURES
    try:
        if os.path.isfile(FEATURE_FILE):
            with open(FEATURE_FILE, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                base = {"3d": False, "kaggle": False, "visual": True, "web": True}
                base.update({k: v for k, v in data.items() if isinstance(v, bool)})
                _FEATURES = base
    except Exception as e:
        _err("feature flags gagal dibaca: %r" % e)
    # override env (dipakai pemilik saat mau paksa)
    if os.environ.get("SWARM_DISABLE_3D") == "0":
        _FEATURES["3d"] = True
    if os.environ.get("SWARM_DISABLE_3D") == "1":
        _FEATURES["3d"] = False


_load_features()


def feature_enabled(name: str) -> bool:
    with _FLOCK:
        return bool(_FEATURES.get(name, True))


def gate_3d(tool_name: str, fn: Callable) -> Callable:
    """Bungkus tool 3D: kalau flag 3d OFF -> pesan jelas, tidak dieksekusi."""
    def wrapper(a: Optional[dict] = None) -> Any:
        if not feature_enabled("3d") and not (tool_name == "swarm_kaggle" and feature_enabled("kaggle")):
            return ("DITOLAK: Tool 3D '%s' SEDANG DIMATIKAN oleh pemilik (lagi cari ide 3D). "
                    "Aktifkan kembali: swarm_features {action:'set', name:'3d', enabled:true} "
                    "atau set SWARM_DISABLE_3D=0 lalu restart. "
                    "Kemampuan VISUAL (swarm_web, swarm_vision, screenshot) TETAP AKTIF.") % tool_name
        return fn(a or {})
    wrapper.__name__ = "gate_" + tool_name
    return wrapper


# ======================================================================
# VS Code bridge (Simple Browser) — "AI & user lihat web di VS Code"
# ======================================================================
def _code_bin() -> Optional[str]:
    for cand in (os.environ.get("SWARM_VSCODE_BIN"), "code", "code-oss", "codium"):
        if cand and shutil.which(cand):
            return shutil.which(cand)
    return None


def vscode_show_url(url: str) -> Dict[str, Any]:
    """Buka URL di panel Simple Browser VS Code + kembalikan link chat."""
    uri = "vscode://vscode.simple-browser?url=" + urllib.parse.quote(url, safe="")
    exe = _code_bin()
    opened = False
    detail = ""
    if exe:
        try:
            r = subprocess.run([exe, "--open-url", uri], capture_output=True,
                               text=True, timeout=25)
            opened = r.returncode == 0
            detail = (r.stdout or r.stderr or "")[:200]
        except Exception as e:
            detail = str(e)[:200]
    return {"opened": opened, "vscode_uri": uri,
            "chat_link": "[Buka di VS Code Simple Browser](%s)" % uri,
            "detail": detail,
            "manual": "Kalau panel belum muncul: Ctrl+Shift+P -> 'Simple Browser: Show' -> tempel: " + url}


def vscode_open_file(path: str) -> Dict[str, Any]:
    exe = _code_bin()
    p = os.path.abspath(path)
    if not os.path.isfile(p):
        return {"opened": False, "error": "file tidak ada: %s" % p}
    if not exe:
        return {"opened": False, "error": "CLI 'code' tidak ditemukan di PATH"}
    try:
        subprocess.run([exe, p], capture_output=True, text=True, timeout=25)
        return {"opened": True, "path": p}
    except Exception as e:
        return {"opened": False, "error": str(e)[:200]}


# ======================================================================
# ARTIFACT STORE (Antigravity Artifacts + komentar/feedback)
# ======================================================================
_ART_TYPES = {"task_list", "plan", "walkthrough", "screenshot", "browser_recording",
              "verification_report", "code_review", "knowledge", "other"}


def _artifact_index() -> List[dict]:
    idx_path = os.path.join(ARTIFACT_DIR, "index.json")
    try:
        if os.path.isfile(idx_path):
            with open(idx_path, encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return []


def _artifact_save_index(idx: List[dict]) -> None:
    idx_path = os.path.join(ARTIFACT_DIR, "index.json")
    tmp = idx_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=1)
    os.replace(tmp, idx_path)


def artifact_create(type_: str, title: str, content: str = "",
                    file_path: Optional[str] = None, meta: Optional[dict] = None) -> dict:
    type_ = type_ if type_ in _ART_TYPES else "other"
    aid = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    adir = os.path.join(ARTIFACT_DIR, aid)
    os.makedirs(adir, exist_ok=True)
    rec = {"id": aid, "type": type_, "title": (title or type_)[:200],
           "created": _now_iso(), "created_ts": _ts(),
           "dir": adir, "comments": [], "meta": meta or {}}
    body = content or ""
    if file_path:
        src = os.path.abspath(file_path)
        if os.path.isfile(src):
            dst = os.path.join(adir, os.path.basename(src))
            shutil.copy2(src, dst)
            rec["file"] = dst
            if not body:
                try:
                    body = open(dst, encoding="utf-8", errors="replace").read()[:200000]
                except Exception:
                    body = ""
    if body:
        with open(os.path.join(adir, "content.md"), "w", encoding="utf-8") as f:
            f.write(body)
        rec["content_file"] = os.path.join(adir, "content.md")
    with open(os.path.join(adir, "artifact.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    idx = _artifact_index()
    idx.insert(0, {"id": aid, "type": type_, "title": rec["title"],
                   "created": rec["created"], "dir": adir,
                   "has_file": bool(rec.get("file")), "comments": 0})
    _artifact_save_index(idx)
    _fire_hook("on_artifact_created", {"id": aid, "type": type_, "title": rec["title"]})
    return rec


def artifact_comment(aid: str, text: str, author: str = "user") -> dict:
    apath = os.path.join(ARTIFACT_DIR, aid, "artifact.json")
    if not os.path.isfile(apath):
        raise FileNotFoundError("artifact tidak ditemukan: %s" % aid)
    with open(apath, encoding="utf-8") as f:
        rec = json.load(f)
    rec.setdefault("comments", []).append(
        {"ts": _now_iso(), "author": author, "text": (text or "")[:4000]})
    with open(apath, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
    for e in _artifact_index():
        if e.get("id") == aid:
            e["comments"] = len(rec["comments"])
            _artifact_save_index(_artifact_index())
            break
    return rec


# ======================================================================
# HOOKS (Claude Code hooks — automasi deterministik per event)
# ======================================================================
_HOOK_EVENTS = {"on_file_change", "on_job_done", "on_artifact_created",
                "on_session_start", "on_plan_updated", "on_demand"}


def _hooks_load() -> List[dict]:
    try:
        if os.path.isfile(HOOK_FILE):
            with open(HOOK_FILE, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        pass
    return []


def _hooks_save(hooks: List[dict]) -> None:
    tmp = HOOK_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(hooks, f, ensure_ascii=False, indent=1)
    os.replace(tmp, HOOK_FILE)


def _fire_hook(event: str, payload: dict) -> List[dict]:
    """Jalankan semua hook untuk event (shell command, env SWARM_HOOK_PAYLOAD)."""
    fired = []
    for h in _hooks_load():
        if not h.get("enabled", True) or h.get("event") != event:
            continue
        cmd = h.get("command") or ""
        if not cmd:
            continue
        env = {**os.environ, "SWARM_HOOK_EVENT": event,
               "SWARM_HOOK_NAME": h.get("name", "?"),
               "SWARM_HOOK_PAYLOAD": json.dumps(payload, ensure_ascii=False)[:60000]}
        try:
            subprocess.Popen(cmd, shell=True, env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            fired.append({"name": h.get("name"), "ok": True})
        except Exception as e:
            fired.append({"name": h.get("name"), "ok": False, "error": str(e)[:200]})
        h.setdefault("last_run", {})
        h["last_run"] = {"ts": _now_iso(), "event": event}
    if fired:
        _hooks_save(_hooks_load())  # persist last_run tidak menimpa definisi
    return fired


def _hook_file_watcher_loop() -> None:
    """Polling mtime utk hook on_file_change (ringan, tanpa watchdog)."""
    state: Dict[str, float] = {}
    while True:
        try:
            for h in _hooks_load():
                if not h.get("enabled", True) or h.get("event") != "on_file_change":
                    continue
                pat = h.get("path") or ""
                if not pat:
                    continue
                for p in _glob.glob(pat, recursive=True):
                    try:
                        m = os.path.getmtime(p)
                    except Exception:
                        continue
                    key = "%s|%s" % (h.get("name"), p)
                    if key in state and state[key] != m:
                        _fire_hook("on_file_change", {"file": p, "hook": h.get("name")})
                    state[key] = m
        except Exception:
            pass
        time.sleep(3.0)


def _start_hook_daemons() -> None:
    threading.Thread(target=_hook_file_watcher_loop, daemon=True).start()
    # on_session_start: MCP server baru jalan = session baru
    threading.Thread(target=lambda: (time.sleep(2.0),
                                     _fire_hook("on_session_start",
                                                {"ts": _now_iso(), "pid": os.getpid()})),
                     daemon=True).start()


# ======================================================================
# JOBS — background agents (Cursor Background Agents / Claude bg tasks /
# Antigravity Agent Manager) dengan inbox
# ======================================================================
_JOBS: Dict[str, dict] = {}
_JOBS_LOCK = threading.RLock()
_JOB_PROCS: Dict[str, subprocess.Popen] = {}


def _job_path(jid: str) -> str:
    return os.path.join(JOB_DIR, jid + ".json")


def _job_write(j: dict) -> None:
    tmp = _job_path(j["id"]) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(j, f, ensure_ascii=False, indent=1)
    os.replace(tmp, _job_path(j["id"]))


def _job_load(jid: str) -> Optional[dict]:
    p = _job_path(jid)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _job_list_all() -> List[dict]:
    out = []
    for p in sorted(_glob.glob(os.path.join(JOB_DIR, "*.json")), reverse=True):
        try:
            with open(p, encoding="utf-8") as f:
                out.append(json.load(f))
        except Exception:
            pass
    return out


def job_spawn(kind: str, name: str = "", command: str = "", prompt: str = "",
              model: str = "swarm:fast", cwd: Optional[str] = None,
              max_tokens: int = 4000) -> dict:
    jid = "job-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    j = {"id": jid, "kind": kind, "name": name or (command or prompt)[:80],
         "status": "running", "created": _now_iso(), "created_ts": _ts(),
         "read": False, "result": None, "error": None, "model": model if kind == "ai" else None}
    with _JOBS_LOCK:
        _JOBS[jid] = j
    _job_write(j)

    def run_shell():
        try:
            proc = subprocess.Popen(command, shell=True, cwd=cwd or SWARM_DIR,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace")
            with _JOBS_LOCK:
                _JOB_PROCS[jid] = proc
            out, _ = proc.communicate(timeout=600)
            j["status"] = "done" if proc.returncode == 0 else "failed"
            j["result"] = (out or "")[-8000:]
            j["exit_code"] = proc.returncode
        except subprocess.TimeoutExpired:
            proc.kill()
            j["status"] = "failed"
            j["error"] = "timeout 600s"
            j["result"] = (proc.stdout.read() if proc.stdout else "")[-8000:] if proc.stdout else ""
        except Exception as e:
            j["status"] = "failed"
            j["error"] = str(e)[:500]
        finally:
            j["finished"] = _now_iso()
            with _JOBS_LOCK:
                _JOBS.pop(jid, None)
                _JOB_PROCS.pop(jid, None)
            _job_write(j)
            _fire_hook("on_job_done", {"id": jid, "kind": kind, "status": j["status"],
                                       "name": j["name"]})

    def run_ai():
        try:
            txt = _router_chat(
                [{"role": "system", "content": "Kamu subagent swarm di background. "
                   "Kerjakan tugas dan kembalikan hasil ringkas dan berbukti."},
                 {"role": "user", "content": prompt}],
                model=model, max_tokens=max_tokens, timeout=900.0)
            j["status"] = "done"
            j["result"] = txt
        except Exception as e:
            j["status"] = "failed"
            j["error"] = str(e)[:500]
        finally:
            j["finished"] = _now_iso()
            with _JOBS_LOCK:
                _JOBS.pop(jid, None)
            _job_write(j)
            _fire_hook("on_job_done", {"id": jid, "kind": kind, "status": j["status"],
                                       "name": j["name"]})

    target = run_shell if kind == "shell" else run_ai
    threading.Thread(target=target, daemon=True).start()
    return j


_start_hook_daemons()


# ======================================================================
# VISUAL WEB ENGINE (Playwright) — Copilot browser + Antigravity browser
# control: AI membuka, MELIHAT (VLM), berinteraksi, merekam; user melihat
# panel yang sama di VS Code Simple Browser.
# ======================================================================
_PW = None            # sync_playwright handle
_PW_ERROR = ""
_WEB_LOCK = threading.RLock()
_WEB_SESSIONS: Dict[str, dict] = {}   # session_id -> meta {url, elements, ctx, page, recording}
_ELE_SELECTORS: Dict[str, Dict[str, str]] = {}  # session -> {elem_id: css}


def _pw_init():
    """Lazy-init Playwright sync (satu browser per session, lazy)."""
    global _PW, _PW_ERROR
    if _PW is not None:
        return _PW
    try:
        from playwright.sync_api import sync_playwright  # type: ignore
        _PW = sync_playwright().start()
        return _PW
    except Exception as e:
        _PW_ERROR = str(e)
        return None


class _HTMLTextExtractor(html.parser.HTMLParser):
    _SKIP = {"script", "style", "noscript", "template"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.links: List[dict] = []
        self._skip_depth = 0
        self._a = None

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        if tag == "a":
            d = dict(attrs)
            self._a = {"href": d.get("href", ""), "text": ""}
        if tag in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "section"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        if tag == "a" and self._a is not None:
            t = self._a["text"].strip()
            if t and self._a["href"]:
                self.links.append({"text": t[:120], "href": self._a["href"][:500]})
            self._a = None

    def handle_data(self, data):
        if self._skip_depth:
            return
        if self._a is not None:
            self._a["text"] += data
        self.parts.append(data)

    def text(self) -> str:
        out = re.sub(r"[ \t]+", " ", "".join(self.parts))
        out = re.sub(r"\n\s*\n+", "\n", out)
        return out.strip()


def _web_fallback_fetch(url: str) -> dict:
    """Tanpa Playwright: ambil HTML via urllib, ekstrak teks/link/meta."""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (kilo-swarm)"})
        with urllib.request.urlopen(req, timeout=45) as r:
            raw = r.read(3_000_000).decode("utf-8", "replace")
        ex = _HTMLTextExtractor()
        ex.feed(raw)
        title = ""
        m = re.search(r"(?is)<title[^>]*>(.*?)</title>", raw)
        if m:
            title = re.sub(r"\s+", " ", m.group(1)).strip()
        desc = ""
        m = re.search(r'(?is)<meta[^>]+name=["\']description["\'][^>]+content=["\'](.*?)["\']', raw)
        if m:
            desc = m.group(1).strip()
        return {"ok": True, "mode": "html_fallback", "url": url, "title": title,
                "description": desc, "text": ex.text()[:12000], "links": ex.links[:60]}
    except Exception as e:
        return {"ok": False, "url": url, "error": "fallback HTML gagal: %s" % e}


def _web_shot_path(session: str, tag: str = "") -> str:
    d = os.path.join(ARTIFACT_DIR, "web")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "%s-%s%s.png" % (datetime.now().strftime("%Y%m%d-%H%M%S"),
                                            session[:16], ("-" + tag) if tag else ""))


def _web_attach_listeners(page, sid: str) -> None:
    sess = _WEB_SESSIONS.setdefault(sid, {"console": [], "network": [], "requests": 0})
    page.on("console", lambda m: (sess["console"].append({"type": m.type, "text": (m.text or "")[:500]})
                                  if len(sess["console"]) < 200 else None))
    page.on("pageerror", lambda e: sess["console"].append({"type": "error", "text": str(e)[:500]}))
    page.on("request", lambda r: (sess.__setitem__("requests", sess["requests"] + 1),
                                  sess["network"].append({"method": r.method, "url": r.url[:300]})
                                  if len(sess["network"]) < 300 else None))


def _web_collect_elements(page, limit: int = 40) -> Dict[str, Any]:
    """Kumpulkan elemen interaktif -> {elem_N: css selector} (visual grounding)."""
    js = """
    () => {
      const sels = ['a[href]','button','input','select','textarea','[role=button]',
                    '[role=link]','[role=tab]','[onclick]','[contenteditable=true]'];
      const seen = new Set(); const out = [];
      for (const sel of sels) {
        document.querySelectorAll(sel).forEach(el => {
          if (out.length >= 60 || seen.has(el)) return;
          seen.add(el);
          const r = el.getBoundingClientRect();
          if (r.width < 2 || r.height < 2) return;
          const txt = (el.innerText || el.value || el.placeholder || el.getAttribute('aria-label') || '')
                      .trim().slice(0,80);
          out.push({tag: el.tagName.toLowerCase(), text: txt, id: el.id || '',
                    href: (el.getAttribute('href')||'').slice(0,160),
                    x: Math.round(r.x), y: Math.round(r.y),
                    w: Math.round(r.width), h: Math.round(r.height)});
        });
      }
      return out;
    }
    """
    try:
        items = page.evaluate(js) or []
    except Exception:
        items = []
    mapping: Dict[str, str] = {}
    infos = []
    for i, it in enumerate(items[:limit]):
        eid = "elem_%d" % i
        css = None
        if it.get("id"):
            clean = re.sub(r"[^A-Za-z0-9_-]", "", it["id"])
            if clean:
                css = "#" + clean
        if not css and it.get("text"):
            t = it["text"][:40]
            css = "%s:has-text(%s)" % (it["tag"], json.dumps(t, ensure_ascii=False))
        if not css:
            css = "%s >> nth=%d" % (it["tag"], i)
        mapping[eid] = css
        infos.append({"id": eid, "tag": it["tag"], "text": it["text"],
                      "id_attr": it.get("id", ""), "href": it.get("href", ""),
                      "bbox": [it["x"], it["y"], it["w"], it["h"]]})
    return {"mapping": mapping, "elements": infos}


def _web_state(page, sid: str, include_text: bool = False) -> dict:
    try:
        url = page.url
        title = page.title()
    except Exception:
        url, title = "", ""
    sess = _WEB_SESSIONS.get(sid, {})
    st = {"session": sid, "url": url, "title": title,
          "console_errors": sum(1 for c in sess.get("console", []) if c.get("type") == "error"),
          "requests": sess.get("requests", 0)}
    if include_text:
        try:
            st["text_preview"] = (page.inner_text("body") or "")[:3000]
        except Exception:
            st["text_preview"] = ""
    return st


def web_open(url: str, session: str = "main", headless: bool = True,
             viewport: Optional[dict] = None, ask_ai: bool = True,
             show_in_vscode: bool = True, wait_ms: int = 1200,
             question: str = "", full_page: bool = False) -> dict:
    """Buka URL: screenshot -> AI lihat (VLM) + user lihat (VS Code panel)."""
    if not re.match(r"(?i)^https?://", url or ""):
        return {"ok": False, "error": "URL harus diawali http:// atau https://"}
    pw = _pw_init()
    if pw is None:
        fb = _web_fallback_fetch(url)
        fb["note"] = ("Playwright belum terpasang — mode teks saja. Pasang: "
                      "pip install playwright && playwright install chromium "
                      "(lalu restart MCP) agar AI bisa MELIHAT halaman (screenshot).")
        if show_in_vscode:
            fb["vscode"] = vscode_show_url(url)
        return fb
    try:
        with _WEB_LOCK:
            old = _WEB_SESSIONS.get(session)
            if old:
                for k in ("page", "ctx", "browser"):
                    try:
                        if old.get(k):
                            old[k].close()
                    except Exception:
                        pass
            browser = pw.chromium.launch(headless=headless)
            ctx = browser.new_context(viewport=viewport or {"width": 1280, "height": 800})
            page = ctx.new_page()
            _WEB_SESSIONS[session] = {"page": page, "ctx": ctx, "browser": browser,
                                      "url": url, "console": [], "network": [], "requests": 0}
            _web_attach_listeners(page, session)
            page.goto(url, wait_until="domcontentloaded", timeout=45000)
            try:
                page.wait_for_load_state("networkidle", timeout=min(wait_ms * 10, 15000))
            except Exception:
                page.wait_for_timeout(wait_ms)
        shot = _web_shot_path(session)
        page.screenshot(path=shot, full_page=full_page)
        ele = _web_collect_elements(page)
        _ELE_SELECTORS[session] = ele["mapping"]
        st = _web_state(page, session, include_text=True)
        ai_desc = ""
        ai_error = ""
        if ask_ai:
            try:
                q = question or ("Deskripsikan halaman web ini secara detail untuk developer: "
                                 "layout, konten utama, form/tombol/link penting, dan jika ada "
                                 "masalah visual (error, layout rusak, elemen overlap).")
                ai_desc = _router_vision(shot, q)
            except Exception as e:
                ai_error = "VLM gagal (%s) — screenshot tetap tersimpan di %s" % (e, shot)
        vs = vscode_show_url(url) if show_in_vscode else None
        art = artifact_create("screenshot", "Web: %s" % (st.get("title") or url)[:80],
                              content="URL: %s\nJudul: %s\n\nAnalisis AI:\n%s" % (url, st.get("title"), ai_desc or "-"),
                              file_path=shot, meta={"url": url, "session": session})
        return {"ok": True, "mode": "playwright", **st,
                "ai_vision": ai_desc, "ai_vision_error": ai_error,
                "elements": ele["elements"], "screenshot": shot,
                "artifact_id": art["id"], "vscode": vs}
    except Exception as e:
        fb = _web_fallback_fetch(url)
        if fb.get("ok"):
            fb["note"] = "Playwright gagal (%s) — fallback mode teks." % str(e)[:150]
            return fb
        return {"ok": False, "error": "gagal membuka %s: %s" % (url, e)}


def _web_page(session: str = "main"):
    sess = _WEB_SESSIONS.get(session)
    if not sess or not sess.get("page"):
        raise RuntimeError("session browser '%s' belum ada — panggil swarm_web {action:'open'} dulu" % session)
    return sess["page"]


def web_act(action: str, session: str = "main", element: str = "",
            selector: str = "", text: str = "", key: str = "",
            direction: str = "down", amount: int = 600,
            url: str = "", ask_ai: bool = False, full_page: bool = False,
            wait_ms: int = 800) -> dict:
    """Aksi visual pada session: click/type/press/scroll/hover/navigate/extract/..."""
    try:
        page = _web_page(session)
    except RuntimeError as e:
        return {"ok": False, "error": str(e)}
    sel = selector or _ELE_SELECTORS.get(session, {}).get(element, "")
    if action in ("click", "type", "press", "hover") and not sel:
        return {"ok": False, "error": "berikan 'element' (elem_N dari open/elements) atau 'selector' CSS"}
    before_url = page.url
    try:
        if action == "click":
            page.click(sel, timeout=8000)
            page.wait_for_timeout(wait_ms)
        elif action == "type":
            page.fill(sel, text or "", timeout=8000)
            if key:
                page.press(sel, key)
            page.wait_for_timeout(wait_ms)
        elif action == "press":
            page.keyboard.press(key or "Enter")
            page.wait_for_timeout(wait_ms)
        elif action == "hover":
            page.hover(sel, timeout=8000)
        elif action == "scroll":
            page.mouse.wheel(0, amount if direction == "down" else -amount)
            page.wait_for_timeout(300)
        elif action == "navigate":
            if not re.match(r"(?i)^https?://", url or ""):
                return {"ok": False, "error": "URL tidak valid"}
            page.goto(url, wait_until="domcontentloaded", timeout=45000)
            page.wait_for_timeout(wait_ms)
        elif action == "extract":
            mode = (text or "text").lower()
            if mode == "links":
                items = page.evaluate(
                    "() => Array.from(document.querySelectorAll('a[href]')).slice(0,120)"
                    ".map(a => ({text:(a.innerText||'').trim().slice(0,100), href:a.href.slice(0,300)}))"
                    ".filter(x => x.text)")
                return {"ok": True, **_web_state(page, session), "links": items}
            if mode == "tables":
                tables = page.evaluate(
                    "() => Array.from(document.querySelectorAll('table')).slice(0,10).map(t => "
                    "Array.from(t.querySelectorAll('tr')).slice(0,30).map(r => "
                    "Array.from(r.querySelectorAll('th,td')).map(c => (c.innerText||'').trim().slice(0,80))))")
                return {"ok": True, **_web_state(page, session), "tables": tables}
            body = page.inner_text("body") or ""
            return {"ok": True, **_web_state(page, session), "text": body[:20000]}
        elif action == "elements":
            ele = _web_collect_elements(page)
            _ELE_SELECTORS[session] = ele["mapping"]
            return {"ok": True, **_web_state(page, session), "elements": ele["elements"]}
        elif action == "screenshot":
            shot = _web_shot_path(session)
            page.screenshot(path=shot, full_page=full_page)
            desc = ""
            if ask_ai:
                try:
                    desc = _router_vision(shot, text or "Deskripsikan screenshot ini secara detail.")
                except Exception as e:
                    desc = "VLM gagal: %s" % e
            art = artifact_create("screenshot", "Web shot: %s" % page.url[:80],
                                  content=desc or "-", file_path=shot,
                                  meta={"url": page.url, "session": session})
            return {"ok": True, **_web_state(page, session), "screenshot": shot,
                    "ai_vision": desc, "artifact_id": art["id"],
                    "vscode": vscode_open_file(shot)}
        else:
            return {"ok": False, "error": "action tidak dikenal: %s" % action}
    except Exception as e:
        return {"ok": False, "error": "%s gagal: %s" % (action, e), "session": session}
    # setelah aksi: refresh state + elements + screenshot
    try:
        shot = _web_shot_path(session, tag=action)
        page.screenshot(path=shot)
    except Exception:
        shot = ""
    ele = _web_collect_elements(page)
    _ELE_SELECTORS[session] = ele["mapping"]
    ai_desc = ""
    if ask_ai and shot:
        try:
            ai_desc = _router_vision(shot, "Apa yang berubah/setelah aksi '%s' pada halaman ini? "
                                          "Deskripsikan kondisi sekarang." % action)
        except Exception:
            pass
    if action in ("click", "type", "press") and page.url != before_url:
        try:
            vscode_show_url(page.url)
        except Exception:
            pass
    return {"ok": True, "action": action, **_web_state(page, session),
            "elements": ele["elements"], "screenshot": shot, "ai_vision": ai_desc}


def web_record(action: str, session: str = "main", url: str = "") -> dict:
    """Browser recording (Antigravity artifact: browser_recording)."""
    if action == "start":
        if not url:
            return {"ok": False, "error": "record start butuh 'url'"}
        pw = _pw_init()
        if pw is None:
            return {"ok": False, "error": "Playwright belum terpasang: %s" % _PW_ERROR}
        vdir = os.path.join(ARTIFACT_DIR, "web", "videos")
        os.makedirs(vdir, exist_ok=True)
        with _WEB_LOCK:
            old = _WEB_SESSIONS.get(session)
            if old:
                for k in ("page", "ctx", "browser"):
                    try:
                        if old.get(k):
                            old[k].close()
                    except Exception:
                        pass
            browser = pw.chromium.launch(headless=True)
            ctx = browser.new_context(viewport={"width": 1280, "height": 800},
                                      record_video_dir=vdir,
                                      record_video_size={"width": 1280, "height": 800})
            page = ctx.new_page()
            _WEB_SESSIONS[session] = {"page": page, "ctx": ctx, "browser": browser,
                                      "url": url, "recording": True,
                                      "console": [], "network": [], "requests": 0}
            _web_attach_listeners(page, session)
            page.goto(url, wait_until="domcontentloaded", timeout=45000)
            _ELE_SELECTORS[session] = _web_collect_elements(page)["mapping"]
        return {"ok": True, "session": session, "recording": True, "url": page.url,
                "note": "rekaman jalan — lakukan aksi via swarm_web, lalu record_stop."}
    if action == "stop":
        sess = _WEB_SESSIONS.get(session)
        if not sess or not sess.get("ctx"):
            return {"ok": False, "error": "session rekaman tidak ada"}
        vpath = ""
        try:
            vpath = sess["page"].video.path()
        except Exception:
            pass
        try:
            sess["ctx"].close()
        except Exception:
            pass
        try:
            sess["browser"].close()
        except Exception:
            pass
        _WEB_SESSIONS.pop(session, None)
        _ELE_SELECTORS.pop(session, None)
        if vpath and os.path.isfile(vpath):
            art = artifact_create("browser_recording", "Recording: %s" % (url or vpath)[:80],
                                  content="Video rekaman sesi browser.",
                                  file_path=vpath, meta={"session": session})
            return {"ok": True, "video": vpath, "artifact_id": art["id"],
                    "note": "video .webm — konversi ke mp4: ffmpeg -i in.webm out.mp4"}
        return {"ok": True, "video": vpath, "note": "video tersimpan (bisa kosong bila terlalu pendek)"}
    return {"ok": False, "error": "action record harus 'start' atau 'stop'"}


def web_close(session: str = "main", all_sessions: bool = False) -> dict:
    closed = []
    targets = list(_WEB_SESSIONS.keys()) if all_sessions else ([session] if session in _WEB_SESSIONS else [])
    for sid in targets:
        sess = _WEB_SESSIONS.pop(sid, None)
        if not sess:
            continue
        for k in ("page", "ctx", "browser"):
            try:
                if sess.get(k):
                    sess[k].close()
            except Exception:
                pass
        closed.append(sid)
        _ELE_SELECTORS.pop(sid, None)
    return {"ok": True, "closed": closed}


# ======================================================================
# PLAN (Claude Code Plan Mode + Antigravity implementation plan/task list)
# ======================================================================
def plan_create(title: str, steps: List[str], notes: str = "",
                as_artifact: bool = True) -> dict:
    pid = "plan-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    p = {"id": pid, "title": (title or "plan")[:200], "notes": notes,
         "created": _now_iso(), "updated": _now_iso(),
         "steps": [{"n": i + 1, "desc": s, "status": "todo"}
                   for i, s in enumerate(steps or [])]}
    path = os.path.join(PLAN_DIR, pid + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=1)
    art_id = None
    if as_artifact:
        body = "# Plan: %s\n\n%s\n" % (p["title"], notes or "")
        for s in p["steps"]:
            body += "- [ ] %s\n" % s["desc"]
        art = artifact_create("plan", "Plan: %s" % p["title"], content=body,
                              meta={"plan_id": pid})
        art_id = art["id"]
        p["artifact_id"] = art_id
        with open(path, "w", encoding="utf-8") as f:
            json.dump(p, f, ensure_ascii=False, indent=1)
    _fire_hook("on_plan_updated", {"plan": pid, "event": "create"})
    return {"ok": True, **p}


def _plan_load(pid: str) -> Optional[dict]:
    path = os.path.join(PLAN_DIR, pid + ".json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _plan_save(p: dict) -> None:
    p["updated"] = _now_iso()
    with open(os.path.join(PLAN_DIR, p["id"] + ".json"), "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=1)


def plan_update(pid: str, step: int = 0, status: str = "done",
                add_steps: Optional[List[str]] = None,
                set_notes: str = "", title: str = "") -> dict:
    p = _plan_load(pid)
    if not p:
        return {"ok": False, "error": "plan tidak ditemukan: %s (lihat action:'list')" % pid}
    if title:
        p["title"] = title[:200]
    if set_notes:
        p["notes"] = set_notes
    if add_steps:
        for s in add_steps:
            p["steps"].append({"n": len(p["steps"]) + 1, "desc": s, "status": "todo"})
    if step >= 1:
        found = False
        for st in p["steps"]:
            if st["n"] == step:
                st["status"] = status if status in ("todo", "doing", "done", "skipped") else "done"
                found = True
        if not found:
            return {"ok": False, "error": "langkah #%d tidak ada (langkah valid: %s)"
                    % (step, [s["n"] for s in p["steps"]])}
    _plan_save(p)
    _fire_hook("on_plan_updated", {"plan": pid, "event": "update", "step": step})
    done = sum(1 for s in p["steps"] if s["status"] == "done")
    return {"ok": True, "id": pid, "progress": "%d/%d" % (done, len(p["steps"])), "steps": p["steps"]}


def plan_list() -> List[dict]:
    out = []
    for fp in sorted(_glob.glob(os.path.join(PLAN_DIR, "plan-*.json")), reverse=True):
        try:
            with open(fp, encoding="utf-8") as f:
                p = json.load(f)
            done = sum(1 for s in p.get("steps", []) if s.get("status") == "done")
            out.append({"id": p["id"], "title": p.get("title"), "updated": p.get("updated"),
                        "progress": "%d/%d" % (done, len(p.get("steps", [])))})
        except Exception:
            pass
    return out


# ======================================================================
# CHECKPOINT (Claude Code checkpoints/undo — snapshot & restore file)
# ======================================================================
def _ckpt_manifest(cid: str) -> str:
    return os.path.join(CKPT_DIR, cid, "manifest.json")


def ckpt_create(paths: Optional[List[str]] = None, note: str = "",
                auto_git: bool = True) -> dict:
    """Snapshot file sebelum diedit. auto_git=True -> ambil file berubah dari git."""
    repo = SWARM_DIR
    if paths is None and auto_git:
        try:
            r = subprocess.run(["git", "status", "--porcelain"], cwd=repo,
                               capture_output=True, text=True, timeout=20)
            paths = [ln[3:].strip() for ln in (r.stdout or "").splitlines()
                     if ln.strip() and not ln[3:].strip().startswith(("artifacts/", "logs/"))][:50]
        except Exception:
            paths = []
    paths = [p for p in (paths or []) if os.path.isfile(os.path.join(repo, p) if not os.path.isabs(p) else p)]
    if not paths:
        return {"ok": False, "error": "tidak ada file untuk di-snapshot (berikan paths atau "
                                      "jalankan di dalam repo git yang berubah)"}
    cid = "ckpt-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    cdir = os.path.join(CKPT_DIR, cid)
    os.makedirs(os.path.join(cdir, "files"), exist_ok=True)
    saved = []
    for p in paths:
        full = p if os.path.isabs(p) else os.path.join(repo, p)
        rel = os.path.relpath(full, repo)
        dst = os.path.join(cdir, "files", rel.replace(os.sep, "__"))
        try:
            shutil.copy2(full, dst)
            saved.append(rel)
        except Exception:
            pass
    man = {"id": cid, "created": _now_iso(), "note": note, "repo": repo, "files": saved}
    with open(_ckpt_manifest(cid), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    return {"ok": True, "id": cid, "files": saved, "note": note,
            "hint": "restore kapan saja: swarm_checkpoint {action:'restore', id:'%s'}" % cid}


def ckpt_list() -> List[dict]:
    out = []
    for fp in sorted(_glob.glob(os.path.join(CKPT_DIR, "ckpt-*", "manifest.json")), reverse=True)[:40]:
        try:
            with open(fp, encoding="utf-8") as f:
                out.append(json.load(f))
        except Exception:
            pass
    return out


def ckpt_restore(cid: str) -> dict:
    man_path = _ckpt_manifest(cid)
    if not os.path.isfile(man_path):
        return {"ok": False, "error": "checkpoint tidak ditemukan: %s" % cid}
    with open(man_path, encoding="utf-8") as f:
        man = json.load(f)
    repo = man.get("repo") or SWARM_DIR
    pre_dir = os.path.join(os.path.dirname(man_path), "pre_restore_" + uuid.uuid4().hex[:6])
    os.makedirs(pre_dir, exist_ok=True)
    restored, backed_up = [], []
    for rel in man.get("files", []):
        src = os.path.join(os.path.dirname(man_path), "files", rel.replace(os.sep, "__"))
        dst = os.path.join(repo, rel)
        if not os.path.isfile(src):
            continue
        try:
            if os.path.isfile(dst):
                shutil.copy2(dst, os.path.join(pre_dir, os.path.basename(src)))
                backed_up.append(rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            restored.append(rel)
        except Exception:
            pass
    return {"ok": True, "id": cid, "restored": restored,
            "current_backed_up_to": pre_dir,
            "note": "versi sebelum restore dibackup di pre_restore agar aman (undo of undo)."}


# ======================================================================
# MEMORY + LESSONS (Cursor Memories / riset self-evolving & ACE)
# ======================================================================
def _jsonl_append(path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _jsonl_read(path: str, limit: int = 2000) -> List[dict]:
    if not os.path.isfile(path):
        return []
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    out.append(json.loads(ln))
                except Exception:
                    continue
    except Exception:
        pass
    return out[-limit:]


_STOPWORDS = set("the a an of to in on for and or is are with by ini itu di ke dari untuk "
                 "dan atau yang dengan pada adalah itu ini how what why cara".split())


def _score_match(query: str, rec: dict) -> float:
    q = {w for w in re.findall(r"[a-zA-Z0-9_]+", (query or "").lower()) if w not in _STOPWORDS}
    if not q:
        return 0.0
    hay = " ".join([str(rec.get("key", "")), str(rec.get("title", "")),
                    str(rec.get("content", "")), " ".join(rec.get("tags") or [])]).lower()
    hits = sum(1 for w in q if w in hay)
    key_hits = sum(1 for w in q if w in str(rec.get("key", "")).lower())
    age_days = max(0.0, (_ts() - float(rec.get("ts", 0))) / 86400.0)
    return hits * 2.0 + key_hits * 3.0 + max(0.0, 5.0 - age_days * 0.1)


def memory_remember(category: str, key: str, content: str,
                    tags: Optional[List[str]] = None) -> dict:
    rec = {"id": _uid("mem-"), "ts": _ts(), "category": category or "general",
           "key": key[:120], "content": content[:8000], "tags": tags or []}
    _jsonl_append(MEMORY_FILE, rec)
    return {"ok": True, "id": rec["id"], "note": "tersimpan di memori jangka panjang swarm "
            "(swarm_memory recall untuk mengambil kembali)"}


def memory_recall(query: str, limit: int = 5, category: str = "") -> dict:
    recs = _jsonl_read(MEMORY_FILE)
    if category:
        recs = [r for r in recs if r.get("category") == category]
    scored = sorted(((_score_match(query, r), r) for r in recs), key=lambda x: -x[0])
    top = [{"score": round(s, 1), **{k: r.get(k) for k in ("id", "category", "key", "content", "tags", "ts")}}
           for s, r in scored if s > 0][:limit]
    if not top:
        return {"ok": True, "results": [], "note": "tidak ada memori yang cocok — simpan dulu "
                "dengan action:'remember'."}
    return {"ok": True, "results": top}


def memory_list(category: str = "", limit: int = 20) -> dict:
    recs = _jsonl_read(MEMORY_FILE)
    if category:
        recs = [r for r in recs if r.get("category") == category]
    return {"ok": True, "total": len(recs),
            "items": [{k: r.get(k) for k in ("id", "category", "key", "tags")}
                      for r in recs[-limit:]]}


def memory_forget(id_or_key: str) -> dict:
    recs = _jsonl_read(MEMORY_FILE)
    keep = [r for r in recs if not (r.get("id") == id_or_key or r.get("key") == id_or_key)]
    removed = len(recs) - len(keep)
    if removed:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"ok": True, "removed": removed}


def lesson_save(kind: str, title: str, content: str,
                tags: Optional[List[str]] = None, rule_worthy: bool = False) -> dict:
    rec = {"id": _uid("les-"), "ts": _ts(), "created": _now_iso(),
           "kind": kind if kind in ("lesson", "pattern", "mistake", "preference") else "lesson",
           "title": title[:200], "content": content[:8000],
           "tags": tags or [], "rule_worthy": bool(rule_worthy)}
    _jsonl_append(LESSON_FILE, rec)
    return {"ok": True, "id": rec["id"],
            "note": ("pelajaran tersimpan; sinkronkan ke rules (.kilo/rules) via "
                     "swarm_rules {action:'sync'} agar semua sesi berikutnya otomatis tahu.")
                     if rule_worthy else "pelajaran tersimpan."}


def lesson_search(query: str, limit: int = 5) -> dict:
    recs = _jsonl_read(LESSON_FILE)
    scored = sorted(((_score_match(query, r), r) for r in recs), key=lambda x: -x[0])
    top = [{"score": round(s, 1), **{k: r.get(k) for k in ("id", "kind", "title", "content", "rule_worthy")}}
           for s, r in scored if s > 0][:limit]
    return {"ok": True, "results": top}


# ======================================================================
# RULES dinamis (CLAUDE.md/AGENTS.md + .kilo/rules) — ACE: konteks berevolusi
# ======================================================================
_AGENTS_MD = os.path.join(SWARM_DIR, "AGENTS.md")
_CLAUDE_MD = os.path.join(SWARM_DIR, "CLAUDE.md")


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9-]+", "-", (name or "").lower()).strip("-")
    return s[:60] or "rule"


def rules_list() -> dict:
    files = []
    for p in sorted(_glob.glob(os.path.join(RULES_DIR, "*.md"))):
        try:
            head = open(p, encoding="utf-8", errors="replace").read()[:160].replace("\n", " ")
        except Exception:
            head = ""
        files.append({"name": os.path.basename(p), "path": p, "preview": head})
    return {"ok": True, "rules_dir": RULES_DIR,
            "agents_md": os.path.isfile(_AGENTS_MD), "claude_md": os.path.isfile(_CLAUDE_MD),
            "rules": files}


def rules_add(name: str, content: str, force: bool = False) -> dict:
    path = os.path.join(RULES_DIR, _slug(name) + ".md")
    if os.path.isfile(path) and not force:
        return {"ok": False, "error": "rule sudah ada (%s) — pakai force:true untuk menimpa" % path}
    with open(path, "w", encoding="utf-8") as f:
        f.write(content if content.endswith("\n") else content + "\n")
    return {"ok": True, "path": path,
            "note": "Kilo Code memuat .kilo/rules otomatis — mulai sesi baru agar aktif."}


def rules_remove(name: str) -> dict:
    path = os.path.join(RULES_DIR, _slug(name) + ".md")
    if not os.path.isfile(path):
        return {"ok": False, "error": "rule tidak ada: %s" % path}
    os.remove(path)
    return {"ok": True, "removed": path}


def rules_sync() -> dict:
    """ACE (Agentic Context Engineering): pelajaran -> konteks/rules yang berevolusi."""
    recs = [r for r in _jsonl_read(LESSON_FILE) if r.get("rule_worthy")][-15:]
    if not recs:
        return {"ok": True, "synced": 0, "note": "belum ada pelajaran rule_worthy "
                "(simpan via swarm_learn dengan rule_worthy:true)."}
    body = ["# Auto-synced lessons (ACE)", "",
            "<!-- dibuat otomatis swarm_rules sync; jangan edit manual -->", ""]
    for r in recs:
        body.append("## [%s] %s" % (r.get("kind", "lesson"), r.get("title", "")))
        body.append("")
        body.append(str(r.get("content", "")))
        body.append("")
    path = os.path.join(RULES_DIR, "auto-lessons.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(body))
    # sinkron juga ke AGENTS.md / CLAUDE.md (section bertanda)
    for md in (_AGENTS_MD, _CLAUDE_MD):
        if not os.path.isfile(md):
            continue
        try:
            txt = open(md, encoding="utf-8", errors="replace").read()
            sec = "\n## Lessons (auto-sync)\n\nLihat .kilo/rules/auto-lessons.md — pelajaran "
            "terbaru dari pekerjaan swarm.\n"
            marker = "## Lessons (auto-sync)"
            if marker in txt:
                txt = txt.split(marker)[0].rstrip() + "\n" + sec
            else:
                txt = txt.rstrip() + "\n" + sec
            with open(md, "w", encoding="utf-8") as f:
                f.write(txt)
        except Exception:
            pass
    return {"ok": True, "synced": len(recs), "rule_file": path,
            "note": "pelajaran menjadi konteks permanen — sesi baru otomatis lebih pintar."}


# ======================================================================
# DIAGNOSTICS (OpenCode LSP-style) — error terstruktur untuk auto-fix loop
# ======================================================================
def _run(cmd: List[str], cwd: str, timeout: float = 120.0) -> Tuple[int, str]:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                           errors="replace", timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "timeout setelah %ss" % timeout
    except Exception as e:
        return 1, str(e)


def _parse_issues(output: str, tool: str) -> List[dict]:
    issues = []
    pats = [
        # path:line:col: severity msg  (eslint/many linters)
        re.compile(r"^(?P<f>[^\s:][^:\n]*):(?P<l>\d+):(?P<c>\d+):\s*(?P<s>warning|error|info)?\s*(?P<m>.+)$"),
        # path:line: msg (pyflakes & co)
        re.compile(r"^(?P<f>[^\s:][^:\n]*):(?P<l>\d+):\s*(?P<m>.+)$"),
        # File "path", line N (py_compile)
        re.compile(r'^\s*File "(?P<f>[^"]+)", line (?P<l>\d+)'),
    ]
    for ln in (output or "").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        for pat in pats:
            m = pat.match(ln)
            if m:
                sev = (m.groupdict().get("s") or "error").lower()
                issues.append({"file": m.group("f"), "line": int(m.group("l")),
                               "col": int(m.groupdict().get("c") or 0) or 0,
                               "severity": "error" if sev == "error" else sev,
                               "tool": tool, "message": (m.group("m") or ln)[:300]})
                break
        if len(issues) >= 200:
            break
    return issues


def diagnostics_run(path: str = "", deep: bool = False) -> dict:
    root = os.path.abspath(path or SWARM_DIR)
    py_files = []
    if os.path.isfile(root):
        py_files = [root]
        root = os.path.dirname(root) or "."
    else:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in
                           (".git", "node_modules", "__pycache__", ".venv", "venv",
                            "checkpoints", "artifacts", "logs", "mcp_run", "quarantine")]
            for fn in filenames:
                if fn.endswith(".py"):
                    py_files.append(os.path.join(dirpath, fn))
            if len(py_files) > (400 if deep else 120):
                break
    all_issues: List[dict] = []
    tools_used = []
    # 1) py_compile (selalu ada, cepat, tangkap syntax error)
    if py_files:
        rc, out = _run([sys.executable, "-m", "py_compile"] + py_files[:120], root, timeout=180)
        if out.strip():
            issues = _parse_issues(out, "py_compile")
            if issues:
                tools_used.append("py_compile")
                all_issues.extend(issues)
    # 2) pyflakes (kalau ada)
    try:
        import pyflakes  # noqa: F401
        rc, out = _run([sys.executable, "-m", "pyflakes"] + py_files[:200], root, timeout=180)
        if out.strip():
            issues = _parse_issues(out, "pyflakes")
            if issues:
                tools_used.append("pyflakes")
                all_issues.extend(issues)
    except ImportError:
        pass
    # 3) pyright (kalau ada di PATH)
    if shutil.which("pyright"):
        rc, out = _run(["pyright", "--outputjson"], root, timeout=240)
        try:
            data = json.loads(out[out.index("{"):])
            diags = data.get("generalDiagnostics", [])
            if diags:
                tools_used.append("pyright")
                for d in diags:
                    all_issues.append({"file": d.get("file", ""),
                                       "line": d.get("range", {}).get("start", {}).get("line", 0) + 1,
                                       "col": d.get("range", {}).get("start", {}).get("character", 0),
                                       "severity": d.get("severity", "error"),
                                       "message": d.get("message", "")[:300], "tool": "pyright"})
        except Exception:
            issues = _parse_issues(out, "pyright")
            if issues:
                tools_used.append("pyright")
                all_issues.extend(issues)
    # 4) tsc utk proyek TS/JS
    if os.path.isfile(os.path.join(root, "tsconfig.json")) and os.path.isfile(os.path.join(root, "package.json")):
        rc, out = _run(["npx", "--no-install", "tsc", "--noEmit"], root, timeout=240)
        issues = _parse_issues(out, "tsc")
        if issues:
            tools_used.append("tsc")
            all_issues.extend(issues)
    seen = set()
    uniq = []
    for i in all_issues:
        k = (i["file"], i["line"], i.get("col", 0), i["message"][:80])
        if k not in seen:
            seen.add(k)
            uniq.append(i)
    by_sev = {}
    for i in uniq:
        by_sev[i["severity"]] = by_sev.get(i["severity"], 0) + 1
    return {"ok": True, "root": root, "tools_used": tools_used,
            "total_issues": len(uniq), "by_severity": by_sev,
            "issues": uniq[:80],
            "note": "berikan issues ini ke swarm_dev_loop utk auto-fix, atau perbaiki manual."}


# ======================================================================
# CODEBASE SEARCH (Copilot #codebase — agentic search: symbol+grep+repomap)
# ======================================================================
_IGNORE_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist",
                "build", "artifacts", "logs", "checkpoints", "mcp_run", "quarantine",
                ".pytest_cache", ".kilo", "test_output", "images"}


def _iter_files(root: str, exts: Optional[set] = None, limit: int = 4000) -> List[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _IGNORE_DIRS]
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            if exts and not fn.endswith(tuple(exts)):
                continue
            out.append(fp)
            if len(out) >= limit:
                return out
    return out


def codebase_search(query: str, path: str = "", limit: int = 15) -> dict:
    root = os.path.abspath(path or SWARM_DIR)
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "parameter 'query' wajib"}
    ql = q.lower()
    results = []
    files = _iter_files(root)
    # 1) nama file cocok
    for fp in files:
        base = os.path.basename(fp).lower()
        if ql in base:
            results.append({"file": os.path.relpath(fp, root), "line": 0, "why": "nama file",
                            "snippet": ""})
    # 2) symbol (def/class/function/const) + 3) isi file (greedy tapi dibatasi)
    sym_re = re.compile(r"^(?:\s*)(?:def|class|async def|function|const|let|var|type|interface|struct|fn|func)\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
    content_re = re.compile(re.escape(ql), re.I)
    for fp in files:
        if len(results) >= limit * 4:
            break
        try:
            if os.path.getsize(fp) > 400_000:
                continue
            txt = open(fp, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        rel = os.path.relpath(fp, root)
        for m in sym_re.finditer(txt):
            if m.group(1).lower() == ql or ql in m.group(1).lower():
                ln = txt[:m.start()].count("\n") + 1
                results.append({"file": rel, "line": ln, "why": "simbol: " + m.group(1),
                                "snippet": m.group(0).strip()[:160]})
                break
        if len([r for r in results if r["why"].startswith("simbol")]) >= limit:
            continue
        for m in list(content_re.finditer(txt))[:3]:
            ln = txt[:m.start()].count("\n") + 1
            lines = txt.splitlines()
            snip = " ".join((lines[ln - 1] if ln - 1 < len(lines) else "")).strip()[:200]
            results.append({"file": rel, "line": ln, "why": "isi file", "snippet": snip})
    # dedup + rank: nama file > simbol > isi
    rank = {"nama file": 0, "simbol": 1}
    seen, final = set(), []
    for r in sorted(results, key=lambda r: rank.get(r["why"].split(":")[0], 2)):
        k = (r["file"], r["line"])
        if k in seen:
            continue
        seen.add(k)
        final.append(r)
        if len(final) >= limit:
            break
    return {"ok": True, "root": root, "query": q, "results": final,
            "note": "pakai juga action:'map' untuk repo map, dan action:'recent' untuk perubahan terbaru."}


def codebase_map(path: str = "", max_files: int = 120) -> dict:
    root = os.path.abspath(path or SWARM_DIR)
    try:
        sys.path.insert(0, root)
        from ast_repomap import ASTRepoMap  # type: ignore
        rm = ASTRepoMap()
        out = rm.generate(root) if hasattr(rm, "generate") else str(rm)
        return {"ok": True, "engine": "ast_repomap", "map": str(out)[:12000]}
    except Exception as e:
        pass
    # fallback: peta ringan sendiri
    lines = []
    for fp in _iter_files(root, exts={".py", ".js", ".ts", ".tsx", ".go", ".rs", ".md"}, limit=max_files):
        rel = os.path.relpath(fp, root)
        syms = []
        try:
            txt = open(fp, encoding="utf-8", errors="replace").read(200_000)
            for m in re.finditer(r"^\s*(?:class|def|async def|function|func|fn)\s+([A-Za-z_][A-Za-z0-9_]*)", txt, re.M):
                syms.append(m.group(1))
                if len(syms) >= 12:
                    break
        except Exception:
            pass
        lines.append("%s%s" % (rel, ("  ->  " + ", ".join(syms[:8])) if syms else ""))
    return {"ok": True, "engine": "fallback", "files": len(lines), "map": "\n".join(lines)[:12000]}


def codebase_recent(path: str = "", n: int = 10) -> dict:
    root = os.path.abspath(path or SWARM_DIR)
    commits, changed = [], []
    try:
        r = subprocess.run(["git", "log", "--oneline", "-n", str(n)], cwd=root,
                           capture_output=True, text=True, timeout=20)
        commits = (r.stdout or "").splitlines()
    except Exception:
        pass
    try:
        r = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                           capture_output=True, text=True, timeout=20)
        changed = [ln for ln in (r.stdout or "").splitlines() if ln.strip()][:40]
    except Exception:
        pass
    return {"ok": True, "recent_commits": commits, "working_tree": changed,
            "note": "konteks cepat 'apa yang baru terjadi' (Cursor context awareness)."}


# ======================================================================
# DEV LOOP (Copilot agent mode: run -> error -> fix -> rerun, otomatis)
# ======================================================================
_SEARCH_REPLACE = re.compile(r"<<<<<<< SEARCH\s*\n(.*?)\n=======\s*\n(.*?)\n>>>>>>> REPLACE", re.S)


def _apply_search_replace(file_path: str, blocks: List[Tuple[str, str]]) -> List[str]:
    applied = []
    txt = open(file_path, encoding="utf-8", errors="replace").read()
    for old, new in blocks:
        if old in txt:
            txt = txt.replace(old, new, 1)
            applied.append("ok: %s" % old.splitlines()[0][:60])
        else:
            applied.append("SKIP (tidak ketemu): %s" % old.splitlines()[0][:60])
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(txt)
    return applied


def dev_loop_run(command: str, cwd: str = "", max_iterations: int = 3,
                 fix: bool = True, model: str = "swarm:fast",
                 timeout_s: float = 180.0) -> dict:
    """Jalankan perintah; kalau gagal, AI menganalisis error, memberi patch
    SEARCH/REPLACE, diterapkan, lalu diulang — sampai lulus atau max iterasi."""
    root = os.path.abspath(cwd or SWARM_DIR)
    log = []
    changed_files = set()
    for i in range(1, max(1, max_iterations) + 1):
        rc, out = _run(["bash", "-lc", command], root, timeout=timeout_s)
        tail = (out or "")[-4000:]
        if rc == 0:
            log.append({"iteration": i, "exit_code": 0, "result": "LULUS", "output_tail": tail[-800:]})
            return {"ok": True, "passed": True, "iterations": i, "log": log,
                    "changed_files": sorted(changed_files)}
        log.append({"iteration": i, "exit_code": rc, "output_tail": tail})
        if not fix or i == max_iterations:
            break
        # kumpulkan file relevan dari error
        issues = _parse_issues(out, "run") or []
        rel_files = sorted({x["file"] for x in issues if os.path.isfile(os.path.join(root, x["file"]))})[:5]
        ctx = ""
        for rf in rel_files:
            try:
                content = open(os.path.join(root, rf), encoding="utf-8", errors="replace").read(60_000)
                ctx += "\n\n### FILE: %s\n```\n%s\n```" % (rf, content)
            except Exception:
                pass
        if not ctx and not tail:
            break
        prompt = (
            "Perintah berikut gagal di repo %s:\n\n$ %s\n\nOUTPUT:\n%s%s\n\n"
            "Perbaiki. Jawab HANYA dengan blok patch per file dalam format persis:\n"
            "### FILE: path/relatif.py\n<<<<<<< SEARCH\nkode lama persis\n=======\n"
            "kode baru\n>>>>>>> REPLACE\n"
            "Gunakan blok SEARCH sesingkat mungkin tapi unik. Tanpa penjelasan lain."
            % (root, command, tail[:3000], ctx[:60000]))
        try:
            reply = _router_chat([{"role": "user", "content": prompt}],
                                 model=model, max_tokens=3000)
        except Exception as e:
            log.append({"iteration": i, "fix_error": "AI gagal: %s" % e})
            break
        # parse blok ### FILE + SEARCH/REPLACE
        applied_any = False
        for fm in re.finditer(r"### FILE:\s*(\S+)\s*\n(.*?)(?=### FILE:|$)", reply, re.S):
            fpath, body = fm.group(1), fm.group(2)
            full = os.path.join(root, fpath)
            blocks = _SEARCH_REPLACE.findall(body)
            if not blocks or not os.path.isfile(full):
                continue
            if full not in changed_files:
                ckpt_create(paths=[fpath], note="dev_loop auto sebelum fix %s" % fpath, auto_git=False)
            res = _apply_search_replace(full, blocks)
            applied_any = applied_any or any(r.startswith("ok") for r in res)
            changed_files.add(fpath)
            log.append({"iteration": i, "patch": fpath, "applied": res})
        if not applied_any:
            log.append({"iteration": i, "fix_error": "AI tidak memberikan patch yang bisa diterapkan",
                        "reply_head": reply[:400]})
            break
    return {"ok": True, "passed": False, "iterations": max(1, max_iterations),
            "log": log, "changed_files": sorted(changed_files),
            "note": "belum lulus — cek log; checkpoint otomatis dibuat sebelum tiap patch "
                    "(swarm_checkpoint list). Bisa ulangi dengan max_iterations lebih besar."}


# ======================================================================
# REVIEW (Cursor BugBot / Copilot PR review) — diff -> temuan terstruktur
# ======================================================================
def review_diff(repo: str = "", base: str = "HEAD", staged: bool = False,
                files: Optional[List[str]] = None, focus: str = "",
                model: str = "swarm:fast") -> dict:
    root = os.path.abspath(repo or SWARM_DIR)
    diff = ""
    try:
        if files:
            r = subprocess.run(["git", "diff", "--"] + files, cwd=root,
                               capture_output=True, text=True, timeout=30)
            diff = r.stdout or ""
        elif staged:
            r = subprocess.run(["git", "diff", "--cached"], cwd=root,
                               capture_output=True, text=True, timeout=30)
            diff = r.stdout or ""
        else:
            r = subprocess.run(["git", "diff", base], cwd=root,
                               capture_output=True, text=True, timeout=30)
            diff = r.stdout or ""
            if not diff.strip():
                r = subprocess.run(["git", "diff", "HEAD~1", "HEAD"], cwd=root,
                                   capture_output=True, text=True, timeout=30)
                diff = r.stdout or ""
    except Exception as e:
        return {"ok": False, "error": "git gagal: %s" % e}
    if not diff.strip():
        return {"ok": False, "error": "tidak ada diff untuk direview (kerja bersih? commit dulu "
                "atau pakai staged:true / files:[...])"}
    prompt = (
        "Kamu reviewer kode ketat tapi adil (ala BugBot). Review diff berikut.\n"
        "Fokus khusus: %s\n\n"
        "Kembalikan HANYA JSON valid:\n"
        '{"findings": [{"severity": "critical|warning|info", "file": "...", "line": 0, '
        '"title": "...", "detail": "...", "suggestion": "..."}], "summary": "..."}\n\n'
        "Diff:\n```diff\n%s\n```" % (focus or "bug, keamanan, performa, kejelasan", diff[:100_000]))
    try:
        reply = _router_chat([{"role": "user", "content": prompt}],
                             model=model, max_tokens=3000)
    except Exception as e:
        return {"ok": False, "error": "review AI gagal: %s" % e}
    data = _json_loose(reply)
    findings = (data or {}).get("findings") if isinstance(data, dict) else None
    if findings is None:
        return {"ok": False, "error": "AI tidak mengembalikan JSON valid", "reply_head": reply[:600]}
    sev_rank = {"critical": 0, "warning": 1, "info": 2}
    findings.sort(key=lambda f: sev_rank.get(str(f.get("severity", "info")).lower(), 3))
    body = "# Code Review\n\n%s\n\n" % ((data or {}).get("summary", ""))
    for f in findings:
        body += "- **[%s]** %s:%s — %s\n  %s\n  Saran: %s\n" % (
            f.get("severity", "info"), f.get("file", "?"), f.get("line", "?"),
            f.get("title", ""), f.get("detail", ""), f.get("suggestion", ""))
    art = artifact_create("code_review", "Review: %s" % base, content=body,
                          meta={"base": base, "findings": len(findings)})
    return {"ok": True, "findings": findings[:40],
            "summary": (data or {}).get("summary", ""),
            "artifact_id": art["id"], "total": len(findings)}


# ======================================================================
# VERIFY (Antigravity: bukti kerja — tests+build+lint+web smoke -> report)
# ======================================================================
def verify_run(repo: str = "", commands: Optional[List[str]] = None,
               web_url: str = "", timeout_s: float = 240.0,
               model: str = "swarm:fast") -> dict:
    root = os.path.abspath(repo or SWARM_DIR)
    checks = []

    def run_check(name: str, cmd: Optional[List[str]]):
        if cmd is None:
            return
        rc, out = _run(cmd, root, timeout=timeout_s)
        checks.append({"name": name, "cmd": " ".join(cmd), "passed": rc == 0,
                       "exit_code": rc, "output_tail": (out or "")[-1200:]})

    if commands:
        for i, c in enumerate(commands):
            run_check("custom-%d" % (i + 1), ["bash", "-lc", c])
    else:
        # auto-detect test/build
        if os.path.isfile(os.path.join(root, "pytest.ini")) or _glob.glob(os.path.join(root, "test_*.py")) or _glob.glob(os.path.join(root, "**", "test_*.py"), recursive=True)[:1]:
            run_check("pytest", ["bash", "-lc", "python -m pytest -x -q 2>&1 | tail -40"])
        pkg = os.path.join(root, "package.json")
        if os.path.isfile(pkg):
            try:
                scripts = json.load(open(pkg, encoding="utf-8")).get("scripts", {})
                if "test" in scripts:
                    run_check("npm test", ["bash", "-lc", "npm test --silent 2>&1 | tail -40"])
                if "build" in scripts:
                    run_check("npm build", ["bash", "-lc", "npm run build --silent 2>&1 | tail -40"])
            except Exception:
                pass
        if os.path.isfile(os.path.join(root, "Makefile")):
            run_check("make", ["bash", "-lc", "make -n >/dev/null 2>&1 && echo ok"])
    # lint via diagnostics
    diag = diagnostics_run(root)
    if diag.get("total_issues"):
        checks.append({"name": "diagnostics", "cmd": "py_compile/pyflakes/pyright",
                       "passed": False, "exit_code": 1,
                       "output_tail": json.dumps(diag.get("by_severity")) + " — "
                       + "; ".join("%s:%s %s" % (i["file"], i["line"], i["message"][:60])
                                   for i in diag.get("issues", [])[:10])})
    else:
        checks.append({"name": "diagnostics", "cmd": "py_compile/pyflakes/pyright",
                       "passed": True, "exit_code": 0, "output_tail": "bersih"})
    # web smoke
    web_evidence = None
    if web_url:
        w = web_open(web_url, session="verify", ask_ai=False, show_in_vscode=False)
        if w.get("ok") and w.get("mode") == "playwright":
            ai = ""
            try:
                ai = _router_vision(w["screenshot"],
                                    "Apakah halaman ini tampak rusak/error? Jawab singkat: "
                                    "SEHAT atau RUSAK + alasan.")
            except Exception:
                pass
            web_evidence = {"url": web_url, "screenshot": w["screenshot"],
                            "console_errors": w.get("console_errors", 0),
                            "ai_verdict": ai}
            checks.append({"name": "web-smoke", "cmd": "swarm_web open " + web_url,
                           "passed": w.get("console_errors", 0) == 0 and "RUSAK" not in (ai or "").upper(),
                           "exit_code": 0, "output_tail": ai or "screenshot ok"})
        else:
            checks.append({"name": "web-smoke", "cmd": "swarm_web open " + web_url,
                           "passed": False, "exit_code": 1,
                           "output_tail": (w.get("error") or w.get("note") or "gagal")[:300]})
        web_close(session="verify")
    passed = sum(1 for c in checks if c["passed"])
    status = "PASS" if passed == len(checks) and checks else "FAIL"
    body = "# Verification Report\n\nStatus: **%s** (%d/%d lulus)\n\n" % (status, passed, len(checks))
    for c in checks:
        body += "## %s — %s\n`%s`\n\n```\n%s\n```\n\n" % (
            c["name"], "LULUS" if c["passed"] else "GAGAL", c["cmd"], c["output_tail"][-800:])
    if web_evidence:
        body += "## Bukti visual\n\nScreenshot: %s\n\nVerdict AI: %s\n" % (
            web_evidence["screenshot"], web_evidence["ai_verdict"])
    art = artifact_create("verification_report", "Verify: %s [%s]" % (os.path.basename(root), status),
                          content=body, file_path=web_evidence["screenshot"] if web_evidence else None,
                          meta={"status": status, "checks": len(checks), "passed": passed})
    return {"ok": True, "status": status, "passed": passed, "total": len(checks),
            "checks": checks, "web": web_evidence, "artifact_id": art["id"],
            "note": "laporan lengkap tersimpan sebagai artifact — bukti kerja, bukan klaim."}


# ======================================================================
# TOOL HANDLERS (dipanggil swarm_mcp) + REGISTRASI TOOLS_AGENT
# ======================================================================
def t_swarm_web(a: dict):
    """swarm_web — browser visual: buka & LIHAT web, interaksi, rekam, tampil di VS Code."""
    act = str(a.get("action") or "open").lower()
    session = str(a.get("session") or "main")
    try:
        if act == "open":
            return web_open(
                url=str(a.get("url") or ""),
                session=session,
                headless=bool(a.get("headless", True)),
                viewport=a.get("viewport") if isinstance(a.get("viewport"), dict) else None,
                ask_ai=bool(a.get("ask_ai", True)),
                show_in_vscode=bool(a.get("show_in_vscode", True)),
                wait_ms=int(a.get("wait_ms") or 1200),
                question=str(a.get("question") or ""),
                full_page=bool(a.get("full_page", False)))
        if act in ("click", "type", "press", "hover", "scroll", "navigate",
                   "extract", "elements", "screenshot"):
            return web_act(
                action=act, session=session,
                element=str(a.get("element") or ""),
                selector=str(a.get("selector") or ""),
                text=str(a.get("text") or ""),
                key=str(a.get("key") or ""),
                direction=str(a.get("direction") or "down"),
                amount=int(a.get("amount") or 600),
                url=str(a.get("url") or ""),
                ask_ai=bool(a.get("ask_ai", False)),
                full_page=bool(a.get("full_page", False)),
                wait_ms=int(a.get("wait_ms") or 800))
        if act == "record":
            return web_record(str(a.get("record_action") or "start"), session,
                              str(a.get("url") or ""))
        if act == "console":
            sess = _WEB_SESSIONS.get(session, {})
            return {"ok": True, "session": session,
                    "console": (sess.get("console") or [])[-50:]}
        if act == "network":
            sess = _WEB_SESSIONS.get(session, {})
            return {"ok": True, "session": session,
                    "requests": sess.get("requests", 0),
                    "network": (sess.get("network") or [])[-60:]}
        if act == "close":
            return web_close(session, bool(a.get("all_sessions", False)))
        if act == "sessions":
            return {"ok": True,
                    "sessions": [{"session": k, "url": v.get("url"),
                                  "recording": bool(v.get("recording"))}
                                 for k, v in _WEB_SESSIONS.items()]}
        if act == "vscode":
            url = str(a.get("url") or "")
            if not url:
                return {"ok": False, "error": "url wajib untuk action vscode"}
            return {"ok": True, **vscode_show_url(url)}
        return {"ok": False, "error": ("action tidak dikenal. Gunakan: open, click, type, press, "
                "hover, scroll, navigate, extract (text/links/tables via 'text'), elements, "
                "screenshot, record (record_action start/stop), console, network, sessions, "
                "vscode, close.")}
    except Exception as e:
        return {"ok": False, "error": "swarm_web %s gagal: %s" % (act, e)}


def t_swarm_artifact(a: dict):
    act = str(a.get("action") or "list").lower()
    try:
        if act == "create":
            return artifact_create(str(a.get("type") or "other"),
                                   str(a.get("title") or ""),
                                   str(a.get("content") or ""),
                                   a.get("file") if isinstance(a.get("file"), str) else None,
                                   a.get("meta") if isinstance(a.get("meta"), dict) else None)
        if act == "list":
            typ = str(a.get("type") or "")
            items = [e for e in _artifact_index() if not typ or e.get("type") == typ]
            return {"ok": True, "total": len(items), "artifacts": items[:50]}
        if act == "read":
            aid = str(a.get("id") or "")
            p = os.path.join(ARTIFACT_DIR, aid, "artifact.json")
            if not os.path.isfile(p):
                return {"ok": False, "error": "artifact tidak ada: %s" % aid}
            rec = json.load(open(p, encoding="utf-8"))
            content = ""
            if rec.get("content_file") and os.path.isfile(rec["content_file"]):
                content = open(rec["content_file"], encoding="utf-8", errors="replace").read()[:8000]
            return {"ok": True, **{k: rec.get(k) for k in ("id", "type", "title", "created",
                                                           "comments", "file")},
                    "content": content}
        if act == "comment":
            return artifact_comment(str(a.get("id") or ""), str(a.get("text") or ""),
                                    str(a.get("author") or "user"))
        return {"ok": False, "error": "action: create | list | read | comment"}
    except Exception as e:
        return {"ok": False, "error": "swarm_artifact %s gagal: %s" % (act, e)}


def t_swarm_jobs(a: dict):
    act = str(a.get("action") or "list").lower()
    try:
        if act == "spawn":
            kind = str(a.get("kind") or "shell")
            if kind not in ("shell", "ai"):
                return {"ok": False, "error": "kind harus 'shell' atau 'ai'"}
            if kind == "shell" and not (a.get("command") or "").strip():
                return {"ok": False, "error": "command wajib utk kind=shell"}
            if kind == "ai" and not (a.get("prompt") or "").strip():
                return {"ok": False, "error": "prompt wajib utk kind=ai"}
            j = job_spawn(kind, name=str(a.get("name") or ""),
                          command=str(a.get("command") or ""),
                          prompt=str(a.get("prompt") or ""),
                          model=str(a.get("model") or "swarm:fast"),
                          cwd=a.get("cwd") if isinstance(a.get("cwd"), str) else None,
                          max_tokens=int(a.get("max_tokens") or 4000))
            return {"ok": True, **{k: j.get(k) for k in ("id", "kind", "name", "status")},
                    "note": "job jalan di background — cek dengan action:'status'. Lanjutkan "
                            "pekerjaan lain; hasil masuk inbox (action:'inbox')."}
        if act == "status":
            jid = str(a.get("id") or "")
            if jid:
                j = _job_load(jid)
                return j or {"ok": False, "error": "job tidak ditemukan: %s" % jid}
            running = [j for j in _job_list_all() if j.get("status") == "running"]
            return {"ok": True, "running": [{"id": j["id"], "kind": j.get("kind"),
                                             "name": j.get("name")} for j in running],
                    "total_running": len(running)}
        if act == "result":
            jid = str(a.get("id") or "")
            j = _job_load(jid)
            if not j:
                return {"ok": False, "error": "job tidak ditemukan: %s" % jid}
            j["read"] = True
            _job_write(j)
            return {"ok": True, **{k: j.get(k) for k in ("id", "kind", "name", "status",
                                                         "result", "error", "exit_code")}}
        if act == "inbox":
            unread = [j for j in _job_list_all() if j.get("status") != "running" and not j.get("read")]
            return {"ok": True, "unread": len(unread),
                    "items": [{k: j.get(k) for k in ("id", "kind", "name", "status")}
                              for j in unread[:20]]}
        if act == "list":
            items = _job_list_all()[:30]
            return {"ok": True, "jobs": [{k: j.get(k) for k in ("id", "kind", "name", "status",
                                                                "created")} for j in items]}
        if act == "cancel":
            jid = str(a.get("id") or "")
            with _JOBS_LOCK:
                proc = _JOB_PROCS.pop(jid, None)
            if proc:
                try:
                    proc.kill()
                    return {"ok": True, "cancelled": jid}
                except Exception as e:
                    return {"ok": False, "error": str(e)}
            return {"ok": False, "error": "job shell tidak aktif / job ai tidak bisa dibatalkan "
                    "(tunggu selesai)."}
        return {"ok": False, "error": "action: spawn | status | result | inbox | list | cancel"}
    except Exception as e:
        return {"ok": False, "error": "swarm_jobs %s gagal: %s" % (act, e)}


def t_swarm_hooks(a: dict):
    act = str(a.get("action") or "list").lower()
    try:
        if act == "add":
            event = str(a.get("event") or "")
            if event not in _HOOK_EVENTS:
                return {"ok": False, "error": "event harus salah satu: %s" % sorted(_HOOK_EVENTS)}
            hooks = _hooks_load()
            name = str(a.get("name") or ("hook-" + _uid()[:6]))
            if any(h.get("name") == name for h in hooks):
                return {"ok": False, "error": "hook bernama sama sudah ada: %s" % name}
            hooks.append({"name": name, "event": event,
                          "command": str(a.get("command") or ""),
                          "path": str(a.get("path") or ""),
                          "enabled": True, "created": _now_iso()})
            _hooks_save(hooks)
            return {"ok": True, "name": name, "note": "hook aktif — dieksekusi deterministik "
                    "setiap event terjadi (bukan sekadar instruksi LLM)."}
        if act == "list":
            return {"ok": True, "hooks": _hooks_load(), "events": sorted(_HOOK_EVENTS)}
        if act == "remove":
            name = str(a.get("name") or "")
            hooks = [h for h in _hooks_load() if h.get("name") != name]
            _hooks_save(hooks)
            return {"ok": True, "removed": name}
        if act == "run":
            return {"ok": True, "fired": _fire_hook("on_demand", {"manual": True,
                                                                   "name": a.get("name")})}
        return {"ok": False, "error": "action: add | list | remove | run"}
    except Exception as e:
        return {"ok": False, "error": "swarm_hooks %s gagal: %s" % (act, e)}


def t_swarm_plan(a: dict):
    act = str(a.get("action") or "list").lower()
    try:
        if act == "create":
            steps = a.get("steps")
            if not isinstance(steps, list) or not steps:
                return {"ok": False, "error": "steps (array string) wajib"}
            return plan_create(str(a.get("title") or "plan"),
                               [str(s) for s in steps], str(a.get("notes") or ""))
        if act == "update":
            pid = str(a.get("id") or "")
            add = a.get("add_steps") if isinstance(a.get("add_steps"), list) else None
            return plan_update(pid, int(a.get("step") or 0),
                               str(a.get("status") or "done"),
                               [str(s) for s in add] if add else None,
                               str(a.get("notes") or ""), str(a.get("title") or ""))
        if act == "get":
            pid = str(a.get("id") or "")
            p = _plan_load(pid)
            return p or {"ok": False, "error": "plan tidak ditemukan: %s" % pid}
        if act == "list":
            return {"ok": True, "plans": plan_list()}
        return {"ok": False, "error": "action: create | update | get | list"}
    except Exception as e:
        return {"ok": False, "error": "swarm_plan %s gagal: %s" % (act, e)}


def t_swarm_checkpoint(a: dict):
    act = str(a.get("action") or "list").lower()
    try:
        if act == "create":
            paths = a.get("paths") if isinstance(a.get("paths"), list) else None
            return ckpt_create([str(p) for p in paths] if paths else None,
                               str(a.get("note") or ""), bool(a.get("auto_git", True)))
        if act == "list":
            return {"ok": True, "checkpoints": ckpt_list()}
        if act == "restore":
            return ckpt_restore(str(a.get("id") or ""))
        return {"ok": False, "error": "action: create | list | restore"}
    except Exception as e:
        return {"ok": False, "error": "swarm_checkpoint %s gagal: %s" % (act, e)}


def t_swarm_memory(a: dict):
    act = str(a.get("action") or "recall").lower()
    try:
        if act == "remember":
            if not (a.get("key") or "").strip() or not (a.get("content") or "").strip():
                return {"ok": False, "error": "key dan content wajib"}
            tags = a.get("tags") if isinstance(a.get("tags"), list) else []
            return memory_remember(str(a.get("category") or "general"),
                                   str(a.get("key")), str(a.get("content")),
                                   [str(t) for t in tags])
        if act == "recall":
            q = str(a.get("query") or a.get("key") or "")
            if not q:
                return {"ok": False, "error": "query wajib"}
            return memory_recall(q, int(a.get("limit") or 5),
                                 str(a.get("category") or ""))
        if act == "list":
            return memory_list(str(a.get("category") or ""), int(a.get("limit") or 20))
        if act == "forget":
            return memory_forget(str(a.get("id") or a.get("key") or ""))
        return {"ok": False, "error": "action: remember | recall | list | forget"}
    except Exception as e:
        return {"ok": False, "error": "swarm_memory %s gagal: %s" % (act, e)}


def t_swarm_rules(a: dict):
    act = str(a.get("action") or "list").lower()
    try:
        if act == "add":
            if not (a.get("name") or "").strip() or not (a.get("content") or "").strip():
                return {"ok": False, "error": "name dan content wajib"}
            return rules_add(str(a.get("name")), str(a.get("content")),
                             bool(a.get("force", False)))
        if act == "list":
            return rules_list()
        if act == "remove":
            return rules_remove(str(a.get("name") or ""))
        if act == "sync":
            return rules_sync()
        return {"ok": False, "error": "action: add | list | remove | sync"}
    except Exception as e:
        return {"ok": False, "error": "swarm_rules %s gagal: %s" % (act, e)}


def t_swarm_diagnostics(a: dict):
    try:
        return diagnostics_run(str(a.get("path") or ""), bool(a.get("deep", False)))
    except Exception as e:
        return {"ok": False, "error": "swarm_diagnostics gagal: %s" % e}


def t_swarm_codebase(a: dict):
    act = str(a.get("action") or "search").lower()
    try:
        if act == "search":
            if not (a.get("query") or "").strip():
                return {"ok": False, "error": "query wajib"}
            return codebase_search(str(a.get("query")), str(a.get("path") or ""),
                                   int(a.get("limit") or 15))
        if act == "map":
            return codebase_map(str(a.get("path") or ""), int(a.get("max_files") or 120))
        if act == "recent":
            return codebase_recent(str(a.get("path") or ""), int(a.get("n") or 10))
        return {"ok": False, "error": "action: search | map | recent"}
    except Exception as e:
        return {"ok": False, "error": "swarm_codebase %s gagal: %s" % (act, e)}


def t_swarm_dev_loop(a: dict):
    cmd = str(a.get("command") or "").strip()
    if not cmd:
        return {"ok": False, "error": "command wajib (mis. 'python -m pytest -x -q')"}
    try:
        return dev_loop_run(cmd, str(a.get("cwd") or ""),
                            int(a.get("max_iterations") or 3),
                            bool(a.get("fix", True)),
                            str(a.get("model") or "swarm:fast"),
                            float(a.get("timeout_s") or 180.0))
    except Exception as e:
        return {"ok": False, "error": "swarm_dev_loop gagal: %s" % e}


def t_swarm_review(a: dict):
    try:
        files = a.get("files") if isinstance(a.get("files"), list) else None
        return review_diff(str(a.get("repo") or ""), str(a.get("base") or "HEAD"),
                           bool(a.get("staged", False)),
                           [str(f) for f in files] if files else None,
                           str(a.get("focus") or ""), str(a.get("model") or "swarm:fast"))
    except Exception as e:
        return {"ok": False, "error": "swarm_review gagal: %s" % e}


def t_swarm_verify(a: dict):
    try:
        cmds = a.get("commands") if isinstance(a.get("commands"), list) else None
        return verify_run(str(a.get("repo") or ""),
                          [str(c) for c in cmds] if cmds else None,
                          str(a.get("web_url") or ""),
                          float(a.get("timeout_s") or 240.0),
                          str(a.get("model") or "swarm:fast"))
    except Exception as e:
        return {"ok": False, "error": "swarm_verify gagal: %s" % e}


def t_swarm_learn(a: dict):
    act = str(a.get("action") or "save").lower()
    try:
        if act == "save":
            if not (a.get("title") or "").strip() or not (a.get("content") or "").strip():
                return {"ok": False, "error": "title dan content wajib"}
            tags = a.get("tags") if isinstance(a.get("tags"), list) else []
            return lesson_save(str(a.get("kind") or "lesson"), str(a.get("title")),
                               str(a.get("content")), [str(t) for t in tags],
                               bool(a.get("rule_worthy", False)))
        if act == "search":
            q = str(a.get("query") or "")
            if not q:
                return {"ok": False, "error": "query wajib"}
            return lesson_search(q, int(a.get("limit") or 5))
        if act == "recent":
            recs = _jsonl_read(LESSON_FILE)[-int(a.get("limit") or 10):]
            return {"ok": True, "lessons": [{k: r.get(k) for k in ("id", "kind", "title",
                                                                   "rule_worthy")} for r in recs]}
        return {"ok": False, "error": "action: save | search | recent"}
    except Exception as e:
        return {"ok": False, "error": "swarm_learn %s gagal: %s" % (act, e)}


def t_swarm_features(a: dict):
    act = str(a.get("action") or "get").lower()
    global _FEATURES
    try:
        if act == "get":
            with _FLOCK:
                return {"ok": True, "features": dict(_FEATURES),
                        "gated_tools": sorted(_3D_TOOL_NAMES),
                        "note": "3d=false berarti seluruh tool 3D dimatikan (kebijakan owner, "
                                "cari ide dulu). Visual (swarm_web/swarm_vision) TETAP jalan."}
        if act == "set":
            name = str(a.get("name") or "")
            enabled = bool(a.get("enabled", True))
            with _FLOCK:
                if name not in _FEATURES:
                    return {"ok": False, "error": "fitur tidak dikenal: %s (yang ada: %s)"
                            % (name, sorted(_FEATURES))}
                _FEATURES[name] = enabled
                with open(FEATURE_FILE, "w", encoding="utf-8") as f:
                    json.dump(_FEATURES, f, ensure_ascii=False, indent=1)
            return {"ok": True, "features": dict(_FEATURES),
                    "note": "berlaku LANGSUNG (runtime) — tidak perlu restart."}
        if act == "reset":
            with _FLOCK:
                _FEATURES = {"3d": False, "kaggle": False, "visual": True, "web": True}
                with open(FEATURE_FILE, "w", encoding="utf-8") as f:
                    json.dump(_FEATURES, f, ensure_ascii=False, indent=1)
            return {"ok": True, "features": dict(_FEATURES)}
        return {"ok": False, "error": "action: get | set | reset"}
    except Exception as e:
        return {"ok": False, "error": "swarm_features %s gagal: %s" % (act, e)}


_3D_TOOL_NAMES = {"swarm_nai_3d", "swarm_render3d", "swarm_mesh", "swarm_blender",
                  "swarm_3d_gen", "swarm_3d_make", "swarm_3d_status", "swarm_kaggle",
                  "swarm_ai_3d_pipeline"}



TOOLS_AGENT = [
    ("swarm_web",
     "BROWSER VISUAL ALA COPILOT/ANTIGRAVITY — AI membuka URL, MELIHAT halaman lewat "
     "screenshot (VLM otomatis), mengambil daftar elemen interaktif (elem_0..N), dan "
     "MENAMPILKAN halaman yang sama ke user di panel VS Code (Simple Browser). "
     "action: open (url, question?, full_page?), click/type/press/hover (element/selector), "
     "scroll, navigate, extract (text/links/tables via 'text'), elements, screenshot, "
     "record (record_action:start/stop -> video artifact), console, network, sessions, "
     "vscode (url), close. WAJIB dipakai saat user memberi link/web untuk dilihat, "
     "cek hasil render UI, atau testing web visual. Butuh: pip install playwright && "
     "playwright install chromium (fallback teks otomatis kalau belum ada).",
     {"type": "object", "properties": {
         "action": {"type": "string",
                    "enum": ["open", "click", "type", "press", "hover", "scroll",
                             "navigate", "extract", "elements", "screenshot", "record",
                             "console", "network", "sessions", "vscode", "close"]},
         "url": {"type": "string"}, "session": {"type": "string", "default": "main"},
         "element": {"type": "string", "description": "elem_N dari open/elements"},
         "selector": {"type": "string", "description": "selector CSS (alternatif element)"},
         "text": {"type": "string", "description": "teks utk type / mode utk extract (text|links|tables)"},
         "key": {"type": "string", "description": "tombol utk press (Enter, Escape, ...)"},
         "direction": {"type": "string", "enum": ["up", "down"]},
         "amount": {"type": "number"}, "question": {"type": "string"},
         "ask_ai": {"type": "boolean"}, "show_in_vscode": {"type": "boolean", "default": True},
         "full_page": {"type": "boolean"}, "headless": {"type": "boolean", "default": True},
         "record_action": {"type": "string", "enum": ["start", "stop"]},
         "all_sessions": {"type": "boolean"}},
      "required": ["action"]}, t_swarm_web),
    ("swarm_artifact",
     "ARTIFACTS ala ANTIGRAVITY — deliverable nyata yang mudah divalidasi user: task_list, "
     "plan, walkthrough, screenshot, browser_recording, verification_report, code_review, "
     "knowledge. action: create (type,title,content/file), list (type?), read (id), "
     "comment (id,text) — komentar/feedback user tersimpan pada artifact. Gunakan setiap "
     "menyelesaikan potongan kerja yang layak ditunjukkan (bukti, bukan klaim).",
     {"type": "object", "properties": {
         "action": {"type": "string", "enum": ["create", "list", "read", "comment"]},
         "type": {"type": "string", "enum": sorted(_ART_TYPES)},
         "title": {"type": "string"}, "content": {"type": "string"},
         "file": {"type": "string", "description": "path file pendukung (gambar, video, dll)"},
         "meta": {"type": "object"}, "id": {"type": "string"}, "text": {"type": "string"}},
      "required": ["action"]}, t_swarm_artifact),
    ("swarm_jobs",
     "BACKGROUND AGENTS ala CURSOR/CLAUDE CODE/ANTIGRAVITY — jalankan tugas di background "
     "(kind=shell command ATAU kind=ai prompt->router), non-blokir. action: spawn, status "
     "(id/kosong=running), result (id, tandai terbaca), inbox (hasil selesai yang belum "
     "dibaca), list, cancel. Pola: spawn -> kerjakan hal lain -> cek inbox -> ambil result.",
     {"type": "object", "properties": {
         "action": {"type": "string", "enum": ["spawn", "status", "result", "inbox", "list", "cancel"]},
         "kind": {"type": "string", "enum": ["shell", "ai"]},
         "name": {"type": "string"}, "command": {"type": "string"},
         "prompt": {"type": "string"}, "model": {"type": "string"},
         "cwd": {"type": "string"}, "id": {"type": "string"},
         "max_tokens": {"type": "number"}},
      "required": ["action"]}, t_swarm_jobs),
    ("swarm_hooks",
     "HOOKS ala CLAUDE CODE — automasi DETERMINISTIK per event (dijalankan sistem, bukan "
     "instruksi LLM yang bisa dilanggar). event: on_file_change (path glob), on_job_done, "
     "on_artifact_created, on_session_start, on_plan_updated, on_demand. action: add "
     "(name,event,command,path?), list, remove, run. Payload tersedia via env "
     "SWARM_HOOK_PAYLOAD. Contoh: auto-format setelah file berubah.",
     {"type": "object", "properties": {
         "action": {"type": "string", "enum": ["add", "list", "remove", "run"]},
         "name": {"type": "string"},
         "event": {"type": "string", "enum": ["on_file_change", "on_job_done",
                                              "on_artifact_created", "on_session_start",
                                              "on_plan_updated", "on_demand"]},
         "command": {"type": "string"}, "path": {"type": "string"}},
      "required": ["action"]}, t_swarm_hooks),
    ("swarm_plan",
     "PLAN MODE ala CLAUDE CODE — rencana persisten antar-sesi (plans/). action: create "
     "(title, steps[], notes), update (id, step N, status todo|doing|done|skipped, "
     "add_steps?, notes?), get (id), list. Buat plan SEBELUM kerja besar, update tiap "
     "langkah selesai — kemajuan terlihat dan bisa dilanjutkan sesi berikutnya.",
     {"type": "object", "properties": {
         "action": {"type": "string", "enum": ["create", "update", "get", "list"]},
         "id": {"type": "string"}, "title": {"type": "string"},
         "steps": {"type": "array", "items": {"type": "string"}},
         "add_steps": {"type": "array", "items": {"type": "string"}},
         "step": {"type": "number"}, "status": {"type": "string"},
         "notes": {"type": "string"}},
      "required": ["action"]}, t_swarm_plan),
    ("swarm_checkpoint",
     "CHECKPOINT/UNDO ala CLAUDE CODE — snapshot file SEBELUM edit berisiko; restore "
     "kapan saja. action: create (paths[] atau auto_git:true ambil file berubah dari git), "
     "list, restore (id; versi sekarang dibackup dulu — aman). Tool lain (swarm_dev_loop) "
     "otomatis bikin checkpoint sebelum menambal kode.",
     {"type": "object", "properties": {
         "action": {"type": "string", "enum": ["create", "list", "restore"]},
         "paths": {"type": "array", "items": {"type": "string"}},
         "note": {"type": "string"}, "auto_git": {"type": "boolean", "default": True},
         "id": {"type": "string"}},
      "required": ["action"]}, t_swarm_checkpoint),
    ("swarm_memory",
     "MEMORI JANGKA PANJANG ala CURSOR MEMORIES — ingat preferensi/keputusan/fakta proyek "
     "antar-sesi. action: remember (category, key, content, tags[]), recall (query) — "
     "pencarian skor relevansi+recency, list, forget. Panggil recall di awal tugas untuk "
     "mengingat konteks; remember saat ada keputusan penting.",
     {"type": "object", "properties": {
         "action": {"type": "string", "enum": ["remember", "recall", "list", "forget"]},
         "category": {"type": "string"}, "key": {"type": "string"},
         "content": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}},
         "query": {"type": "string"}, "limit": {"type": "number"},
         "id": {"type": "string"}},
      "required": ["action"]}, t_swarm_memory),
    ("swarm_rules",
     "RULES/KONTEKS BEREVOLUSI (riset ACE — Agentic Context Engineering, ala CLAUDE.md/"
     "AGENTS.md + .kilo/rules dinamis). action: add (name, content) -> .kilo/rules/*.md "
     "dimuat otomatis Kilo Code, list, remove, sync (pelajaran rule_worthy dari swarm_learn "
     "-> auto-lessons.md + AGENTS.md/CLAUDE.md). Sistem belajar dari pengalaman dan menjadi "
     "permanen di konteks sesi berikutnya.",
     {"type": "object", "properties": {
         "action": {"type": "string", "enum": ["add", "list", "remove", "sync"]},
         "name": {"type": "string"}, "content": {"type": "string"},
         "force": {"type": "boolean"}},
      "required": ["action"]}, t_swarm_rules),
    ("swarm_diagnostics",
     "DIAGNOSTICS ala OPENCODE (LSP) — kumpulkan error/warning terstruktur (file, line, "
     "col, severity, message) dari py_compile + pyflakes + pyright + tsc. Lebih murah & "
     "deterministik daripada minta LLM menebak. Pakai sebelum/ sesudah edit kode, lalu "
     "umpankan ke swarm_dev_loop untuk auto-fix.",
     {"type": "object", "properties": {
         "path": {"type": "string", "description": "file atau direktori (default repo swarm)"},
         "deep": {"type": "boolean", "description": "scan lebih banyak file"}},
      "required": []}, t_swarm_diagnostics),
    ("swarm_codebase",
     "SEARCH AGENTIC ala COPILOT #CODEBASE — action: search (query: nama file/simbol "
     "def-class-func/isi; hasil diranking+snippet), map (repo map: AST repomap bila ada, "
     "fallback simbol ringan), recent (commit terakhir + working tree). Pakai untuk "
     "menemukan kode relevan tanpa membaca seluruh repo.",
     {"type": "object", "properties": {
         "action": {"type": "string", "enum": ["search", "map", "recent"]},
         "query": {"type": "string"}, "path": {"type": "string"},
         "limit": {"type": "number"}, "max_files": {"type": "number"},
         "n": {"type": "number"}},
      "required": ["action"]}, t_swarm_codebase),
    ("swarm_dev_loop",
     "AUTO-CORRECT LOOP ala COPILOT AGENT MODE — jalankan perintah (test/build); kalau "
     "gagal: error diparse, AI memberi patch SEARCH/REPLACE, checkpoint otomatis dibuat, "
     "patch diterapkan, perintah diulang — sampai LULUS atau max_iterations. Ini loop "
     "'run -> error -> fix -> rerun' yang bikin agent mandiri.",
     {"type": "object", "properties": {
         "command": {"type": "string", "description": "perintah bash (mis. python -m pytest -x -q)"},
         "cwd": {"type": "string"}, "max_iterations": {"type": "number", "default": 3},
         "fix": {"type": "boolean", "default": True}, "model": {"type": "string"},
         "timeout_s": {"type": "number", "default": 180}},
      "required": ["command"]}, t_swarm_dev_loop),
    ("swarm_review",
     "CODE REVIEW ala CURSOR BUGBOT / COPILOT PR REVIEW — review diff (working tree, "
     "staged, base, atau files tertentu) -> temuan terstruktur (severity, file, line, "
     "saran) + artifact code_review. Pakai sebelum commit/push atau saat minta 'review "
     "kodenya'.",
     {"type": "object", "properties": {
         "repo": {"type": "string"}, "base": {"type": "string", "default": "HEAD"},
         "staged": {"type": "boolean"}, "files": {"type": "array", "items": {"type": "string"}},
         "focus": {"type": "string", "description": "fokus review (mis. keamanan, performa)"},
         "model": {"type": "string"}},
      "required": []}, t_swarm_review),
    ("swarm_verify",
     "VERIFICATION WORKFLOWS ala ANTIGRAVITY — BUKTI kerja, bukan klaim: auto-detect & "
     "jalankan test/build (pytest/npm/make atau commands custom), lint (diagnostics), web "
     "smoke test (web_url: buka halaman + screenshot + verdict VLM) -> laporan "
     "verification_report artifact. Panggil di akhir tugas coding sebelum bilang 'selesai'.",
     {"type": "object", "properties": {
         "repo": {"type": "string"}, "commands": {"type": "array", "items": {"type": "string"}},
         "web_url": {"type": "string"}, "timeout_s": {"type": "number"},
         "model": {"type": "string"}},
      "required": []}, t_swarm_verify),
    ("swarm_learn",
     "KNOWLEDGE BASE ala ANTIGRAVITY + riset self-improving agents — simpan pelajaran "
     "dari pekerjaan (kind: lesson/pattern/mistake/preference; rule_worthy:true jika "
     "layak jadi aturan permanen), search, recent. Lalu swarm_rules {action:'sync'} "
     "mengubah pelajaran menjadi konteks aktif — sistem makin pintar seiring pemakaian.",
     {"type": "object", "properties": {
         "action": {"type": "string", "enum": ["save", "search", "recent"]},
         "kind": {"type": "string", "enum": ["lesson", "pattern", "mistake", "preference"]},
         "title": {"type": "string"}, "content": {"type": "string"},
         "tags": {"type": "array", "items": {"type": "string"}},
         "rule_worthy": {"type": "boolean"}, "query": {"type": "string"},
         "limit": {"type": "number"}},
      "required": ["action"]}, t_swarm_learn),
    ("swarm_features",
     "SAKLER FITUR RUNTIME — get/set/reset flag. Saat ini: 3d=false (SEMUA tool 3D "
     "dimatikan sesuai kebijakan pemilik yang sedang mencari ide 3D; aktifkan kapan "
     "pun: set name=3d enabled=true), kaggle=false, visual/web=true (browser visual & "
     "VLM tetap jalan untuk melihat web). Perubahan berlaku langsung tanpa restart.",
     {"type": "object", "properties": {
         "action": {"type": "string", "enum": ["get", "set", "reset"]},
         "name": {"type": "string", "enum": ["3d", "kaggle", "visual", "web"]},
         "enabled": {"type": "boolean"}},
      "required": ["action"]}, t_swarm_features),
]

_err("swarm_agent_tools siap: %d tool agent-parity v10 | router=%s | 3d=%s"
     % (len(TOOLS_AGENT), ROUTER_URL, _FEATURES.get("3d")))


# ------------------------------------------------------------------
# Serialisasi hasil: swarm_mcp str()-kan return tool -> pastikan dict/list
# dikembalikan sebagai JSON string yang rapi di chat Kilo Code.
# ------------------------------------------------------------------
def _ret(x: Any) -> Any:
    if isinstance(x, (dict, list)):
        try:
            return json.dumps(x, ensure_ascii=False, indent=1)
        except Exception:
            return str(x)
    return x


def _wrap_ret(fn: Callable) -> Callable:
    def w(a):
        return _ret(fn(a if isinstance(a, dict) else {}))
    w.__name__ = getattr(fn, "__name__", "wrapped")
    return w


TOOLS_AGENT = [(n, d, s, _wrap_ret(f)) for n, d, s, f in TOOLS_AGENT]

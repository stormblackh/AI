#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kilo-swarm MCP SERVER — 15 tool serbaguna untuk Kilo Code (stdio JSON-RPC).
Agent Kilo bisa: eksekusi shell, tulis/sunting file, websearch, HTTP semua metode,
git, database, generate gambar, deploy, cron, file-watcher, cek status swarm.
Semua log ke stderr (stdout khusus protokol MCP).

Env: SWARM_DIR (wajib — dipakai untuk .env, cron.json, logs), SWARM_ROUTER_URL,
     SWARM_ROUTER_KEY (atau dibaca otomatis dari $SWARM_DIR/.env).
     SWARM_HTTP_ALLOW_METADATA=1 menonaktifkan pembatasan tujuan metadata/
     link-local/unspecified/multicast pada swarm_http (tetap hanya http/https).
CLI tambahan: `swarm_mcp.py --run-entry NAMA`  → jalankan entri cron sekali lalu keluar
              (dipakai crontab sistem supaya tugas berjalan walau VS Code tertutup).
"""
import asyncio
import fcntl
import fnmatch
import hashlib
import importlib
import importlib.util
import ipaddress
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    import aiohttp
    import yaml
except ImportError:
    aiohttp = None
    yaml = None

# ------------------------------------------------------------------ Google Drive auto-discovery
_GDRIVE_PROVIDER = None
_GDRIVE_INITIALIZED = False

async def _init_gdrive_provider():
    """Initialize Google Drive provider if credentials available."""
    global _GDRIVE_PROVIDER, _GDRIVE_INITIALIZED
    if _GDRIVE_INITIALIZED:
        return _GDRIVE_PROVIDER
    
    creds_json = os.environ.get('GOOGLE_DRIVE_CREDENTIALS_JSON')
    token_json = os.environ.get('GOOGLE_DRIVE_TOKEN_JSON')
    
    if not creds_json:
        _err("Google Drive: credentials not found in GOOGLE_DRIVE_CREDENTIALS_JSON")
        _GDRIVE_INITIALIZED = True
        return None
    
    try:
        # Import here to avoid hard dependency
        from mcp_servers.google_drive_mcp.google_drive_mcp import GoogleDriveProvider
        _GDRIVE_PROVIDER = GoogleDriveProvider(_err)
        await _GDRIVE_PROVIDER.initialize(creds_json, token_json)
        _err("Google Drive provider initialized successfully")
    except ImportError as e:
        _err(f"Google Drive provider not available: {e}")
    except Exception as e:
        _err(f"Google Drive init failed: {e}")
    
    _GDRIVE_INITIALIZED = True
    return _GDRIVE_PROVIDER

def _get_gdrive_provider():
    """Get Google Drive provider (sync wrapper for tools)."""
    if _GDRIVE_PROVIDER is None:
        # Try to initialize synchronously
        try:
            import asyncio
            asyncio.run(_init_gdrive_provider())
        except Exception:
            pass
    return _GDRIVE_PROVIDER

# ------------------------------------------------------------------ setup
SWARM_DIR = os.environ.get("SWARM_DIR") or os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.join(SWARM_DIR, "logs")
CRON_FILE = os.path.join(SWARM_DIR, "swarm_cron.json")
WATCH_FILE = os.path.join(SWARM_DIR, "swarm_watch.json")
STATE_LOCK = threading.RLock()

os.makedirs(LOGDIR, exist_ok=True)

CONFIG = {"router_url": os.environ.get("SWARM_ROUTER_URL", "http://127.0.0.1:8100"),
          "router_key": os.environ.get("SWARM_ROUTER_KEY", "")}


def _load_env_file():
    try:
        p = os.path.join(SWARM_DIR, ".env")
        if not os.path.isfile(p):
            return
        with open(p, encoding="utf-8") as f:
            lines = list(f)
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k == "SWARM_ROUTER_URL":
                CONFIG["router_url"] = v
            elif k == "SWARM_ROUTER_KEY":
                CONFIG["router_key"] = v
            elif k == "SWARM_PORT" and not v.startswith("http"):
                CONFIG["router_url"] = f"http://127.0.0.1:{v}"
    except Exception as e:
        _err(f"baca .env gagal: {e}")


_load_env_file()


def _err(msg):
    sys.stderr.write(f"[swarm-mcp] {msg}\n")
    sys.stderr.flush()


def _out(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


# ------------------------------------------------------------------ util http
try:
    import httpx

    def _http(method, url, headers=None, json_body=None, data=None, timeout=60.0):
        r = httpx.request(method, url, headers=headers, json=json_body, data=data,
                           timeout=timeout, follow_redirects=True)
        return r
except ImportError:  # pragma: no cover
    import urllib.request
    import urllib.error

    def _http(method, url, headers=None, json_body=None, data=None, timeout=60.0):
        req = urllib.request.Request(url, method=method.upper(), data=data,
                                     headers=headers or {})
        if json_body is not None:
            req.add_header("Content-Type", "application/json")
            req.data = json.dumps(json_body).encode()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                class _R:
                    status_code = r.status
                    headers = dict(r.headers)
                    text = r.read().decode("utf-8", "replace")
                    content = None
                return _R()
        except urllib.error.HTTPError as e:
            with e:
                class _E:
                    status_code = e.code
                    headers = dict(e.headers or {})
                    text = e.read().decode("utf-8", "replace")
                    content = None
                return _E()


# ------------------------------------------------------------------ guard
BLOCK_PATH_PREFIXES = ("/etc/", "/boot/", "/usr/", "/bin/", "/sbin/", "/lib", "/lib64/",
                       "/sys/", "/proc/", "/dev/", "/run/", "/root/", "/var/")

DANGER_SHELL = [
    r"\brm\s+(-[a-zA-Z]*\s+)*-{1,2}[a-zA-Z]*[rR][a-zA-Z]*[fF][a-zA-Z]*\s+/(?:\s|$|\*)",
    r"\bmkfs\b", r"\bdd\b[^|]*of=/dev/(?:sd|nvme|vd|hd)",
    r":\(\)\s*\{.*\};\s*:", r"\b(shutdown|reboot|poweroff|halt)\b",
    r"chmod\s+-R\s+777\s+/\s*$", r"chown\s+-R\s+\S+\s+/\s*$",
    r">\s*/dev/(?:sd|nvme|vd|hd)a",
]


def _norm_path(p: str) -> str:
    """Canonicalisasi path sebelum validasi/akses; realpath menutup bypass symlink."""
    if not p:
        return ""
    return os.path.realpath(os.path.abspath(os.path.expanduser(p)))


def _path_ok(p: str) -> bool:
    p = _norm_path(p)
    if not p or p == os.sep:
        return False
    parts = p.split(os.sep)
    base = parts[-1]
    if ".ssh" in parts or base == ".env" or base.startswith(".env."):
        return False
    if base.startswith("kilo.jsonc.bak-"):
        return False
    if base in ("id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"):
        return False
    for blocked in BLOCK_PATH_PREFIXES:
        root = blocked.rstrip(os.sep)
        if p == root or p.startswith(root + os.sep):
            return False
    return True


def _shell_ok(cmd: str):
    for pat in DANGER_SHELL:
        if re.search(pat, cmd):
            return False
    return True


# ------------------------------------------------------------------ cron engine
@contextmanager
def _state_file_lock(path, operation):
    """Kunci sidecar stabil; inode file JSON boleh berubah saat os.replace."""
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    with open(path + ".lock", "a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), operation)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _read_json_file(path, default):
    try:
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        _err(f"baca {path}: {e}")
    return default


def _write_json_file(path, obj):
    """Tulis di direktori yang sama lalu replace; caller wajib memegang lock."""
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=os.path.dirname(path) or ".",
                prefix=".swarm-state-", delete=False) as f:
            tmp = f.name
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass


def _read_json(path, default):
    # Urutan lock selalu STATE_LOCK -> flock; jangan menumpuk operasi state.
    with STATE_LOCK:
        with _state_file_lock(path, fcntl.LOCK_SH):
            return _read_json_file(path, default)


def _write_json(path, obj):
    with STATE_LOCK:
        with _state_file_lock(path, fcntl.LOCK_EX):
            _write_json_file(path, obj)


def _update_json(path, default, update):
    """Read-modify-write atomik lintas proses; callback tidak boleh memanggil state I/O."""
    with STATE_LOCK:
        with _state_file_lock(path, fcntl.LOCK_EX):
            obj = _read_json_file(path, default)
            result = update(obj)
            _write_json_file(path, obj)
            return result


def _cron_log(line):
    with open(os.path.join(LOGDIR, "cron.log"), "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} {line}\n")


def _cron_match_field(field, val):
    """Satu field cron: *, */n, a-b, a,b, n. (dow: 0/7=Minggu)."""
    for part in field.split(","):
        part = part.strip()
        if part == "*":
            return True
        if "/" in part:
            base, step = part.split("/", 1)
            try:
                step = int(step)
                if base == "*":
                    if val % step == 0:
                        return True
                else:
                    lo, hi = base.split("-") if "-" in base else (base, base)
                    if int(lo) <= val <= int(hi) and (val - int(lo)) % step == 0:
                        return True
            except ValueError:
                continue
        elif "-" in part:
            try:
                lo, hi = part.split("-", 1)
                if int(lo) <= val <= int(hi):
                    return True
            except ValueError:
                continue
        else:
            try:
                if int(part) == val:
                    return True
            except ValueError:
                continue
    return False


def _cron_due(expr, now: datetime):
    try:
        parts = expr.split()
        if len(parts) != 5:
            return False
        return (_cron_match_field(parts[0], now.minute) and
                _cron_match_field(parts[1], now.hour) and
                _cron_match_field(parts[2], now.day) and
                _cron_match_field(parts[3], now.month) and
                _cron_match_field(parts[4], (now.weekday() + 1) % 7))  # cron: Ahad=0
    except Exception:
        return False


def run_cron_entry(entry):
    """Jalankan satu entri cron (shell atau ai)."""
    name = entry.get("name", "?")
    t0 = time.time()
    try:
        if entry.get("type") == "ai":
            body = {"model": entry.get("model", "swarm:fast"),
                    "messages": [{"role": "user", "content": entry.get("prompt", "")}],
                    "max_tokens": 800}
            r = _http("POST", CONFIG["router_url"] + "/v1/chat/completions",
                      headers={"Authorization": f"Bearer {CONFIG['router_key']}",
                               "Content-Type": "application/json"},
                      json_body=body, timeout=300.0)
            txt = ""
            try:
                txt = (r.json() or {}).get("choices", [{}])[0].get("message", {}).get("content", "")
            except Exception:
                txt = getattr(r, "text", "")[:2000]
            _cron_log(f"[{name}] ai http={r.status_code} jawaban: {str(txt)[:1200]}")
        else:
            cmd = entry.get("command", "true")
            if not _shell_ok(cmd):
                _cron_log(f"[{name}] DITOLAK: command melewati guard shell")
                return round(time.time() - t0, 1)
            pr = subprocess.run(["bash", "-lc", cmd], capture_output=True, timeout=600,
                                env={**os.environ, "SWARM_DIR": SWARM_DIR,
                                     "SWARM_ROUTER_URL": CONFIG["router_url"],
                                     "SWARM_ROUTER_KEY": CONFIG["router_key"]})
            _cron_log(f"[{name}] shell exit={pr.returncode} "
                      f"out={pr.stdout.decode('utf-8', 'replace')[:600]} "
                      f"err={pr.stderr.decode('utf-8', 'replace')[:300]}")
    except Exception as e:
        _cron_log(f"[{name}] GAGAL: {e}")
    return round(time.time() - t0, 1)


def _run_cron_exclusive(entry):
    """Run non-overlap per nama, lintas thread/proses; lock tidak menunggu."""
    name = str(entry.get("name", "?"))
    digest = hashlib.sha256(name.encode("utf-8", "replace")).hexdigest()
    lock_path = os.path.join(LOGDIR, f"cron-run-{digest}.lock")
    try:
        lock = open(lock_path, "a", encoding="utf-8")
    except Exception as e:
        _err(f"cron run [{name}] lock: {e}")
        return None
    try:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _err(f"cron run [{name}] dilewati: run sebelumnya masih aktif")
            return None
        try:
            return run_cron_entry(entry)
        except Exception as e:
            # Termasuk kegagalan logging tak terduga: selalu bersihkan lock.
            _err(f"cron run [{name}]: {type(e).__name__}: {e}")
            return 0.0
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    finally:
        lock.close()


def _cron_loop():
    last_minute = ""
    while True:
        try:
            now = datetime.now()
            minute_key = now.strftime("%Y-%m-%d %H:%M")
            for entry in _read_json(CRON_FILE, []):
                if not isinstance(entry, dict) or entry.get("paused"):
                    continue
                try:
                    sched = str(entry.get("schedule", ""))
                    last = entry.get("_last_run", 0)
                    if sched.startswith("every:"):
                        interval = int(sched.split(":", 1)[1])
                        if time.time() - last >= interval:
                            _mark_run(entry)
                            threading.Thread(target=_run_cron_exclusive,
                                             args=(entry,), daemon=True).start()
                    elif sched.startswith("once:"):
                        if not entry.get("_done"):
                            try:
                                due = datetime.fromisoformat(sched.split(":", 1)[1])
                                if now >= due:
                                    _mark_run(entry, done=True)
                                    threading.Thread(target=_run_cron_exclusive,
                                                     args=(entry,), daemon=True).start()
                            except ValueError:
                                pass
                    else:  # cron 5-field — cek sekali per menit
                        if minute_key != last_minute and _cron_due(sched, now):
                            if entry.get("_last_minute") != minute_key:
                                _mark_run(entry, minute=minute_key)
                                threading.Thread(target=_run_cron_exclusive,
                                                 args=(entry,), daemon=True).start()
                except Exception as e:
                    _err(f"cron entry [{entry.get('name', '?')}]: {e}")
            last_minute = minute_key
        except Exception as e:
            _err(f"cron loop: {e}")
        time.sleep(1.0)


def _mark_run(entry, done=False, minute=None):
    def mark(entries):
        for e in entries:
            if isinstance(e, dict) and e.get("name") == entry.get("name"):
                e["_last_run"] = time.time()
                if done:
                    e["_done"] = True
                if minute:
                    e["_last_minute"] = minute
    _update_json(CRON_FILE, [], mark)


# ------------------------------------------------------------------ watcher
SKIP_DIRS = {".git", "node_modules", ".venv", "__pycache__", "logs", "backups",
             "dist", "target", ".next", "build"}


def _snapshot(path, depth=0):
    out = {}
    if depth > 4 or not os.path.isdir(path):
        return out
    try:
        for name in os.listdir(path):
            if name in SKIP_DIRS or name.startswith(".#"):
                continue
            fp = os.path.join(path, name)
            try:
                st = os.stat(fp)
            except OSError:
                continue
            if os.path.isdir(fp):
                out.update(_snapshot(fp, depth + 1))
            else:
                out[fp] = (st.st_mtime, st.st_size)
    except OSError:
        pass
    return out


def _watch_loop():
    while True:
        try:
            for entry in _read_json(WATCH_FILE, []):
                if not isinstance(entry, dict) or entry.get("paused"):
                    continue
                path = entry.get("path")
                if not path or not os.path.isdir(path):
                    continue
                pats = entry.get("patterns") or ["*"]
                snap = {p: v for p, v in _snapshot(path).items()
                        if any(fnmatch.fnmatch(os.path.basename(p), pt) for pt in pats)}
                # nilai lama tersimpan sbg list di JSON — samakan ke tuple
                old = {p: tuple(v) for p, v in (entry.get("_snap") or {}).items()}
                events = []
                for p, v in snap.items():
                    if p not in old:
                        events.append({"event": "created", "path": p})
                    elif tuple(old[p]) != tuple(v):
                        events.append({"event": "modified", "path": p})
                for p in old:
                    if p not in snap:
                        events.append({"event": "removed", "path": p})
                changed_at = entry.get("_changed_at", 0)
                dirty = False
                if events:
                    entry["_changed_at"] = changed_at = time.time()
                    entry["_snap"] = snap
                    dirty = True
                elif changed_at and time.time() - changed_at >= 1.0:
                    # stabil — kalau ada perubahan yang belum dicatat, catat sekarang
                    pend = entry.get("_pending") or []
                    if pend:
                        _fire_watch(entry, pend)
                    entry["_pending"] = []
                    entry["_changed_at"] = 0.0
                    entry["_snap"] = snap
                    dirty = True
                if events:
                    entry["_pending"] = (entry.get("_pending") or []) + events
                    entry["_snap"] = snap
                if dirty:
                    def save_watch(entries):
                        for e in entries:
                            if isinstance(e, dict) and e.get("name") == entry.get("name"):
                                e.update({k: v for k, v in entry.items() if k.startswith("_")})
                    _update_json(WATCH_FILE, [], save_watch)
        except Exception as e:
            _err(f"watch loop: {e}")
        time.sleep(1.0)


def _fire_watch(entry, events):
    name = entry.get("name", "?")
    with open(os.path.join(LOGDIR, "watch.jsonl"), "a", encoding="utf-8") as f:
        for ev in events[:20]:
            f.write(json.dumps({"ts": datetime.now().isoformat(timespec="seconds"),
                                "watch": name, **ev}, ensure_ascii=False) + "\n")
    cmd = entry.get("on_change")
    if cmd:
        if not _shell_ok(cmd):
            _err(f"watch cmd [{name}] DITOLAK oleh guard shell")
            return
        try:
            pr = subprocess.run(["bash", "-lc", cmd], capture_output=True, timeout=120)
            with open(os.path.join(LOGDIR, "watch_cmd.log"), "a", encoding="utf-8") as f:
                f.write(f"{datetime.now().isoformat(timespec='seconds')} [{name}] "
                        f"exit={pr.returncode} out={pr.stdout.decode('utf-8', 'replace')[:600]}\n")
        except Exception as e:
            _err(f"watch cmd [{name}]: {e}")


# ------------------------------------------------------------------ tools
def t_swarm_shell(a):
    cmd = str(a.get("command", "")).strip()
    if not cmd:
        return "command kosong"
    if not _shell_ok(cmd):
        return "DITOLAK: perintah berpotensi merusak sistem (rm -rf /, mkfs, dd ke disk, shutdown, dsb). Jalankan versi amannya."
    timeout = min(float(a.get("timeout_s", 180)), 600)
    cwd = a.get("cwd") or None
    env = {**os.environ, "SWARM_DIR": SWARM_DIR, "SWARM_ROUTER_URL": CONFIG["router_url"],
           "SWARM_ROUTER_KEY": CONFIG["router_key"]}
    pr = subprocess.run(["bash", "-lc", cmd], capture_output=True, timeout=timeout,
                        cwd=cwd, env=env)
    out = pr.stdout.decode("utf-8", "replace")[:30000]
    errm = pr.stderr.decode("utf-8", "replace")[:8000]
    return f"exit={pr.returncode}\n--- stdout ---\n{out}\n--- stderr ---\n{errm}"


def t_swarm_write_file(a):
    path = _norm_path(str(a.get("path", "")))
    if not path:
        return "path kosong"
    if not _path_ok(path):
        return f"DITOLAK: path sistem terlindungi: {path}"
    content = str(a.get("content", ""))
    append = bool(a.get("append"))
    if a.get("create_dirs", True):
        os.makedirs(os.path.dirname(path) or "/", exist_ok=True)
    mode = "a" if append else "w"
    with open(path, mode, encoding="utf-8") as f:
        f.write(content)
    return f"OK {'append ke' if append else 'tulis'} {path} ({len(content)} char)"


def t_swarm_read_file(a):
    path = _norm_path(str(a.get("path", "")))
    if not _path_ok(path):
        return f"DITOLAK: path sistem/secret terlindungi: {path}"
    if not os.path.isfile(path):
        return f"file tidak ada: {path}"
    with open(path, "rb") as f:
        head = f.read(8192)
    if b"\0" in head:
        return f"file biner (tidak dibaca): {path}"
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read(200000)
    note = " (dipotong 200KB)" if len(txt) == 200000 else ""
    return f"{path}{note}\n---\n{txt}"


def t_swarm_edit_file(a):
    path = _norm_path(str(a.get("path", "")))
    old, new = str(a.get("old_str", "")), str(a.get("new_str", ""))
    if not _path_ok(path):
        return f"DITOLAK: path sistem/secret terlindungi: {path}"
    if not os.path.isfile(path):
        return f"file tidak ada: {path}"
    with open(path, encoding="utf-8", errors="replace") as f:
        txt = f.read()
    n = txt.count(old)
    if n == 0:
        return f"old_str tidak ditemukan di {path}"
    if n > 1 and not a.get("replace_all"):
        return f"old_str muncul {n}x — tambahkan replace_all=true atau perpanjang old_str"
    if a.get("replace_all"):
        txt = txt.replace(old, new)
    else:
        txt = txt.replace(old, new, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    return f"OK edit {path} ({n} penggantian)"


UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def _search_ddg(base, q, n):
    r = _http("GET", base + q, headers={"User-Agent": UA}, timeout=25.0)
    if r.status_code != 200:
        return []
    html = getattr(r, "text", "")[:600000]
    from urllib.parse import unquote
    items = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', html, re.S)
    snips = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', html, re.S)
    out = []
    for i, (href, title) in enumerate(items[:n * 2]):
        url = href
        m = re.search(r"[?&]uddg=([^&]+)", href)
        if m:
            url = unquote(m.group(1))
        title = re.sub(r"<[^>]+>", "", title).strip()
        snip = re.sub(r"<[^>]+>", "", snips[i]).strip() if i < len(snips) else ""
        if title and url.startswith("http"):
            out.append({"title": title, "url": url, "snippet": snip})
        if len(out) >= n:
            break
    return out


def _bing_decode(href):
    """Dekode URL redirect bing.com/ck/a?...&u=a1<base64> → URL asli."""
    import base64
    import html as _h
    href = _h.unescape(href)
    m = re.search(r"[?&]u=a1([A-Za-z0-9_-]+)", href)
    if not m:
        return href
    b = m.group(1)
    b += "=" * (-len(b) % 4)
    try:
        return base64.urlsafe_b64decode(b).decode("utf-8", "replace")
    except Exception:
        return href


def _search_bing(q, n):
    r = _http("GET", "https://www.bing.com/search?q=" + q,
              headers={"User-Agent": UA}, timeout=25.0)
    if r.status_code != 200:
        return []
    import html as _h
    text = getattr(r, "text", "")[:600000]
    out = []
    for chunk in text.split('class="b_algo"')[1:n + 6]:
        m = re.search(r'<h2[^>]*><a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', chunk, re.S)
        if not m:
            continue
        url = _bing_decode(m.group(1))
        title = _h.unescape(re.sub(r"<[^>]+>", "", m.group(2))).strip()
        sn = re.search(r"<p[^>]*>(.*?)</p>", chunk, re.S)
        snippet = _h.unescape(re.sub(r"<[^>]+>", "", sn.group(1))).strip() if sn else ""
        if title and url.startswith("http") and "bing.com" not in url[:40]:
            out.append({"title": title, "url": url, "snippet": snippet[:300]})
        if len(out) >= n:
            break
    return out


def t_swarm_websearch(a):
    q = str(a.get("query", "")).strip()
    n = int(a.get("max_results", 8))
    if not q:
        return "query kosong"
    from urllib.parse import quote_plus
    qe = quote_plus(q)
    results, engine = [], "?"
    for label, fn in (("duckduckgo", lambda: _search_ddg("https://html.duckduckgo.com/html/?q=", qe, n)),
                      ("duckduckgo-lite", lambda: _search_ddg("https://lite.duckduckgo.com/lite/?q=", qe, n)),
                      ("bing", lambda: _search_bing(qe, n))):
        try:
            got = fn()
        except Exception as e:
            _err(f"websearch[{label}]: {e}")
            got = []
        if got:
            results, engine = got, label
            break
    if not results:
        return ("websearch gagal (semua mesin diblokir/tidak dapat jaringan). "
                "Coba lagi, atau swarm_http ke mesin pencari lain.")
    return f"[via {engine}]\n" + "\n".join(
        f"{i+1}. {r['title']}\n   {r['url']}\n   {r['snippet'][:220]}"
        for i, r in enumerate(results[:n]))


_METADATA_HOSTS = frozenset({
    "metadata", "metadata.internal", "metadata.google", "metadata.google.internal",
    "metadata.azure.com", "metadata.packet.net", "instance-data",
    "instance-data.ec2.internal",
})
_METADATA_IPS = frozenset(ipaddress.ip_address(value) for value in (
    "100.100.100.200", "169.254.169.254", "169.254.170.2", "fd00:ec2::254",
))


def _http_url_error(url):
    """Validasi literal/nama metadata umum; bukan pengganti egress firewall."""
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(url)
        if parts.scheme.lower() not in ("http", "https"):
            return "hanya http/https (file:// ditolak)"
        host = (parts.hostname or "").lower().rstrip(".")
        if not host:
            return "DITOLAK: URL http/https harus memiliki hostname"
        parts.port  # validasi port sebelum library HTTP membuka koneksi
    except (ValueError, UnicodeError) as e:
        return f"DITOLAK: URL tidak valid: {e}"
    if os.environ.get("SWARM_HTTP_ALLOW_METADATA") == "1":
        return None
    if any(host == name or host.endswith("." + name) for name in _METADATA_HOSTS):
        return f"DITOLAK: hostname metadata terlarang: {host}"
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        try:
            # inet_aton juga mengenali literal IPv4 desimal/heksadesimal non-standar.
            ip = ipaddress.ip_address(socket.inet_aton(host))
        except (OSError, ValueError):
            return None
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    if ip in _METADATA_IPS or ip.is_link_local or ip.is_unspecified or ip.is_multicast:
        return f"DITOLAK: alamat metadata/link-local/unspecified/multicast: {host}"
    return None


def t_swarm_http(a):
    url = str(a.get("url", "")).strip()
    method = str(a.get("method", "GET")).upper()
    url_error = _http_url_error(url)
    if url_error:
        return url_error
    if method not in ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"):
        return f"metode {method} tidak dikenal"
    headers = dict(a.get("headers") or {})
    body = a.get("body")
    timeout = min(float(a.get("timeout_s", 60)), 300)
    try:
        if body is not None and isinstance(body, (dict, list)):
            r = _http(method, url, headers=headers, json_body=body, timeout=timeout)
        else:
            r = _http(method, url, headers=headers,
                      data=(str(body).encode() if body is not None else None),
                      timeout=timeout)
    except Exception as e:
        return f"gagal: {type(e).__name__}: {e}"
    text = getattr(r, "text", "")
    trunc = f" (dipotong dari {len(text)} char)" if len(text) > 20000 else ""
    hs = "\n".join(f"{k}: {v}" for k, v in list(dict(r.headers).items())[:12])
    return f"HTTP {r.status_code}\n{hs}\n\n{text[:20000]}{trunc}"


GIT_ACTIONS = {"init", "clone", "add", "commit", "push", "pull", "checkout", "switch", "branch", "diff",
               "log", "status", "stash", "merge", "rebase", "fetch", "tag", "mv", "rm",
               "restore", "revert", "show", "remote", "config"}


def t_swarm_git(a):
    repo = _norm_path(str(a.get("repo", ".")))
    action = str(a.get("action", "status")).lower()
    args = [str(x) for x in (a.get("args") or [])]
    if action not in GIT_ACTIONS:
        return f"aksi git '{action}' tidak diizinkan. Pilihan: {sorted(GIT_ACTIONS)}"
    if action in ("clone", "init"):
        cmd = ["git", action] + args
    else:
        if not os.path.isdir(repo):
            return f"folder repo tidak ada: {repo}"
        cmd = ["git", "-C", repo, action] + args
    env = {**os.environ,
           "GIT_AUTHOR_NAME": os.environ.get("GIT_AUTHOR_NAME", "kilo-swarm"),
           "GIT_AUTHOR_EMAIL": os.environ.get("GIT_AUTHOR_EMAIL", "swarm@local"),
           "GIT_COMMITTER_NAME": os.environ.get("GIT_COMMITTER_NAME", "kilo-swarm"),
           "GIT_COMMITTER_EMAIL": os.environ.get("GIT_COMMITTER_EMAIL", "swarm@local")}
    pr = subprocess.run(cmd, capture_output=True, timeout=120, env=env, cwd=repo)
    out = pr.stdout.decode("utf-8", "replace")[:20000]
    errm = pr.stderr.decode("utf-8", "replace")[:4000]
    return f"$ git {' '.join(cmd[1:])}\nexit={pr.returncode}\n--- stdout ---\n{out}\n--- stderr ---\n{errm}"


def t_swarm_db_query(a):
    engine = str(a.get("engine", "sqlite")).lower()
    target = str(a.get("target", ""))
    query = str(a.get("query", ""))
    params = a.get("params") or []
    if not query:
        return "query kosong"
    if engine == "sqlite":
        import sqlite3
        if target == ":memory:":
            tgt = target
        else:
            tgt = _norm_path(target) if target and not target.startswith("file:") else (
                target.replace("file:", "") or "")
            tgt = _norm_path(tgt or os.path.join(SWARM_DIR, "data.db"))
            if not _path_ok(tgt):
                return f"DITOLAK: path db terlindungi: {tgt}"
            os.makedirs(os.path.dirname(tgt) or "/", exist_ok=True)
        con = sqlite3.connect(tgt, timeout=30)
        try:
            cur = con.cursor()
            if len(params) > 0:
                cur.execute(query, params)
            else:
                cur.execute(query)
            if query.strip().lower().lstrip("(").startswith("select") or "pragma" in query.lower():
                rows = cur.fetchmany(200)
                cols = [d[0] for d in cur.description] if cur.description else []
                return f"OK {len(rows)} baris (max 200) | kolom: {cols}\n" + "\n".join(
                    json.dumps(r, ensure_ascii=False, default=str) for r in rows)
            con.commit()
            return f"OK rowcount={cur.rowcount} (sqlite:{tgt})"
        finally:
            con.close()
    if engine in ("postgres", "postgresql"):
        try:
            import psycopg
        except ImportError:
            try:
                import psycopg2 as psycopg
            except ImportError:
                return "driver postgres belum terpasang: pip install psycopg psycopg2 (atau psycopg2-binary)"
        dsn = target if target.startswith("postgres") else os.environ.get(target, target)
        q2 = query.replace("?", "%s") if "?" in query else query
        with psycopg.connect(dsn) as con:
            with con.cursor() as cur:
                cur.execute(q2, params)
                if cur.description:
                    rows = cur.fetchmany(200)
                    return f"OK {len(rows)} baris\n" + "\n".join(
                        json.dumps([str(x) for x in r], ensure_ascii=False) for r in rows)
                con.commit()
                return f"OK rowcount={cur.rowcount} (postgres)"
    if engine in ("mysql", "mariadb"):
        try:
            import pymysql
        except ImportError:
            return "driver mysql belum terpasang: pip install pymysql"
        dsn = target if target.startswith("mysql") else os.environ.get(target, target)
        import urllib.parse as up
        u = up.urlparse(dsn)
        con = pymysql.connect(host=u.hostname or "127.0.0.1", port=u.port or 3306,
                               user=u.username or "root", password=u.password or "",
                               database=(u.path or "/")[1:])
        try:
            cur = con.cursor()
            cur.execute(query, params)
            if cur.description:
                rows = cur.fetchmany(200)
                return f"OK {len(rows)} baris\n" + "\n".join(
                    json.dumps(r, ensure_ascii=False, default=str) for r in rows)
            con.commit()
            return f"OK rowcount={cur.rowcount} (mysql)"
        finally:
            con.close()
    if engine == "mongodb":
        try:
            import pymongo
        except ImportError:
            return "driver mongodb belum terpasang: pip install pymongo"
        uri = target if target.startswith("mongodb") else os.environ.get(target, target)
        q = a.get("query") if isinstance(a.get("query"), dict) else {}
        coll = q.get("collection", "")
        if not coll:
            return "utk mongodb, field 'query' harus objek {collection, op, filter?, doc?}"
        cli = pymongo.MongoClient(uri, serverSelectionTimeoutMS=8000)
        try:
            db = cli[q.get("db", "default")]
            op = q.get("op", "find")
            if op == "find":
                docs = list(db[coll].find(q.get("filter", {})).limit(200))
                return f"OK {len(docs)} doc\n" + "\n".join(
                    json.dumps(d, ensure_ascii=False, default=str) for d in docs)
            if op == "insert":
                r = db[coll].insert_many(q.get("doc") or q.get("docs") or [])
                return f"OK insert {len(r.inserted_ids)} doc"
            if op == "count":
                return f"OK count={db[coll].count_documents(q.get('filter', {}))}"
            if op == "delete":
                return f"OK delete={db[coll].delete_many(q.get('filter', {})).deleted_count}"
            return f"op '{op}' belum didukung (find/insert/count/delete)"
        finally:
            cli.close()
    return f"engine '{engine}' tidak dikenal (sqlite|postgres|mysql|mongodb)"


def t_swarm_db_schema(a):
    engine = str(a.get("engine", "sqlite")).lower()
    target = str(a.get("target", ""))
    if engine == "sqlite":
        return t_swarm_db_query({"engine": "sqlite", "target": target,
                                 "query": "SELECT name, type, sql FROM sqlite_master "
                                          "WHERE type IN ('table','index') AND name NOT LIKE 'sqlite_%'"})
    if engine in ("postgres", "postgresql"):
        return t_swarm_db_query({"engine": "postgres", "target": target,
                                 "query": "SELECT table_name, column_name, data_type "
                                          "FROM information_schema.columns "
                                          "WHERE table_schema='public' LIMIT 300"})
    if engine == "mysql":
        return t_swarm_db_query({"engine": "mysql", "target": target,
                                 "query": "SELECT table_name, column_name, data_type "
                                          "FROM information_schema.columns "
                                          "WHERE table_schema=DATABASE() LIMIT 300"})
    return "engine tidak dikenal (sqlite|postgres|mysql)"


def t_swarm_image_gen(a):
    """v5 — N-AI image generation. Engine default '3d' (permintaan user):
    prompt -> model 3D (mesin N-AI) -> render 2D — hasil TANPA watermark.
    Engine 'pollinations' tetap tersedia sebagai fallback (nologo=true)."""
    from urllib.parse import quote
    prompt = str(a.get("prompt", "")).strip()
    if not prompt:
        return "prompt kosong"
    engine = str(a.get("engine") or "3d").lower()
    size = str(a.get("size", "1024x1024"))
    try:
        w, h = size.lower().split("x")
        w, h = int(w), int(h)
    except ValueError:
        w, h = 1024, 1024
    out = _norm_path(str(a.get("out_path") or os.path.join(SWARM_DIR, "images",
                                                            f"gen_{int(time.time())}.png")))
    if not _path_ok(out):
        return f"DITOLAK: path output terlindungi: {out}"
    os.makedirs(os.path.dirname(out) or "/", exist_ok=True)

    if engine in ("3d", "render3d", "nai", "auto"):
        try:
            import importlib.util
            here = os.path.dirname(os.path.abspath(__file__))
            nai_path = None
            for cand in (os.path.join(SWARM_DIR, "nai_3d.py"), os.path.join(here, "nai_3d.py")):
                if os.path.isfile(cand):
                    nai_path = cand
                    break
            if not nai_path:
                raise FileNotFoundError("nai_3d.py tidak ditemukan di %s / %s" % (SWARM_DIR, here))
            spec = importlib.util.spec_from_file_location("nai_3d", nai_path)
            nai = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(nai)
            res = nai.render3d_image(prompt, out, size=max(w, h),
                                      quality=str(a.get("quality") or "high"))
            if res.get("image"):
                return (f"OK gambar 3D->2D TANPA WATERMARK ({os.path.getsize(res['image'])} byte) "
                        f"→ {res['image']} | model 3D: {res.get('glb')} "
                        f"| render: {res.get('render')} | backend: {res.get('backend')}")
            note = "mesin 3D gagal (%s) — coba engine pollinations" % res.get("error", "?")
            _err(note)
        except Exception as e:
            _err(f"nai_3d gagal: {type(e).__name__}: {e}")

    # Fallback: pollinations dengan nologo (meski watermark kadang masih muncul,
    # ini hanya jalur cadangan — jalur utama 3D->2D bebas watermark).
    url = (f"https://image.pollinations.ai/prompt/{quote(prompt)}?"
           f"width={w}&height={h}&nologo=true&model=flux&seed={int(time.time()) % 100000}")
    try:
        r = _http("GET", url, timeout=180.0)
        if r.status_code != 200:
            return f"gagal HTTP {r.status_code}"
        content = getattr(r, "content", None)
        if content is None:
            import urllib.request
            with urllib.request.urlopen(url, timeout=180) as response:
                content = response.read()
        if not content or len(content) < 500:
            return "respons bukan gambar"
        with open(out, "wb") as f:
            f.write(content)
        return f"OK gambar {len(content)} byte → {out} (fallback pollinations)"
    except Exception as e:
        return f"gagal: {type(e).__name__}: {e}"


def _vision_ollama(raw, mime, q):
    """Fallback vision LOKAL via Ollama (env SWARM_OLLAMA_URL, default
    http://127.0.0.1:11434; model SWARM_OLLAMA_VISION, default qwen2.5-vl:3b).
    Dipakai bila rute router gagal/kosong — supaya 'lihat gambar' tetap jalan."""
    import base64
    base = os.environ.get("SWARM_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    model = os.environ.get("SWARM_OLLAMA_VISION", "qwen2.5-vl:3b")
    if not raw:
        return None
    b64 = base64.b64encode(raw).decode("ascii")
    body = {"model": model, "stream": False,
            "messages": [{"role": "user", "content": q, "images": [b64]}]}
    try:
        r = _http("POST", base + "/api/chat", json_body=body, timeout=180.0)
        if r.status_code != 200:
            _err(f"ollama vision HTTP {r.status_code}")
            return None
        data = r.json() or {}
        text = str((data.get("message") or {}).get("content") or "").strip()
        return text or None
    except Exception as e:
        _err(f"ollama vision gagal: {type(e).__name__}: {e}")
        return None


def t_swarm_vision(a):
    """Lihat gambar/screenshot (path lokal ATAU URL) via model vision -> teks.
    Rute: router swarm (VLM pilihan otomatis) -> fallback Ollama lokal.
    (patched-by:patch_swarm_v5-nai)"""
    import base64
    import mimetypes
    q = str(a.get("question") or a.get("prompt") or "").strip()
    if not q:
        q = "Deskripsikan isi gambar ini secara detail."
    img = str(a.get("image") or a.get("image_path") or a.get("image_url") or "").strip()
    if not img:
        return "parameter 'image' wajib: path file gambar lokal (png/jpg/webp) ATAU URL http(s)"
    model = str(a.get("model") or "swarm:visual")
    raw = None
    mime = "image/png"
    if re.match(r"(?i)^https?://", img):
        part = {"type": "image_url", "image_url": {"url": img}}
        try:
            r = _http("GET", img, timeout=120.0)
            if r.status_code == 200 and getattr(r, "content", None):
                raw = r.content
            elif r.status_code == 200:
                raw = (r.text or "").encode("utf-8", "replace")
        except Exception:
            raw = None
    else:
        p = _norm_path(img)
        if not os.path.isfile(p):
            return "file tidak ditemukan: " + p
        if not _path_ok(p):
            return "DITOLAK: path terlindungi: " + p
        try:
            with open(p, "rb") as fh:
                raw = fh.read()
        except OSError as e:
            return "gagal baca file: " + str(e)
        mime = mimetypes.guess_type(p)[0] or "image/png"
        if len(raw) > 1600000:
            try:
                from PIL import Image
                import io as _io
                buf = _io.BytesIO()
                with Image.open(p) as im2:
                    im2.thumbnail((1568, 1568))
                    im2.convert("RGB").save(buf, format="JPEG", quality=88)
                raw = buf.getvalue()
                mime = "image/jpeg"
            except Exception:
                pass
        if len(raw) > 12000000:
            return ("gambar terlalu besar (~" + str(len(raw) // 1000000)
                    + "MB) - kecilkan dulu atau pasang Pillow untuk auto-resize")
        part = {"type": "image_url",
                "image_url": {"url": "data:" + mime + ";base64,"
                                    + base64.b64encode(raw).decode("ascii")}}
    body = {"model": model,
            "messages": [{"role": "user",
                          "content": [{"type": "text", "text": q}, part]}],
            "max_tokens": 1200}
    router_note = ""
    try:
        r = _http("POST", CONFIG["router_url"] + "/v1/chat/completions",
                  headers={"Authorization": "Bearer " + CONFIG["router_key"],
                           "Content-Type": "application/json"},
                  json_body=body, timeout=300.0)
        if r.status_code == 200:
            data = r.json() or {}
            used = str(data.get("model", model))
            msg = ((data.get("choices") or [{}])[0].get("message") or {})
            out = msg.get("content", "")
            if isinstance(out, list):
                out = " ".join(str(x.get("text", "")) if isinstance(x, dict) else str(x)
                               for x in out)
            if out:
                return "[vision:" + used + "] " + str(out)
            router_note = f"router menjawab kosong (model terpakai: {used})"
            _err(router_note)
        else:
            router_note = f"router HTTP {r.status_code}: " + str(getattr(r, "text", ""))[:200]
            _err(router_note)
    except Exception as e:
        router_note = "gagal rute router: " + type(e).__name__ + ": " + str(e)
        _err(router_note)
    # Fallback lokal: Ollama vision (bila terpasang)
    local = _vision_ollama(raw, mime, q)
    if local:
        return ("[vision:ollama-local] " + local
                + f"\n(rute router dilewati: {router_note[:120]})")
    return ("semua rute vision gagal. Router: " + router_note[:200]
            + ". Fallback Ollama tidak tersedia/berhasil — pastikan "
              "`ollama pull qwen2.5-vl:3b` atau cek SWARM_OLLAMA_URL.")


def t_swarm_ai_3d_pipeline(a):
    """Jalankan AI 3D Pipeline: buat 3D model dari prompt atau parameter.
    Mendukung: robot low-poly, anime character, organic creature, custom params.
    Output: GLB, FBX, MP4, PNG (toon shader)."""
    import json
    import subprocess
    import sys
    import tempfile
    import os
    
    prompt = str(a.get("prompt", "")).strip()
    params_file = str(a.get("params_file", "")).strip()
    params_json = a.get("params_json", {})
    max_iter = int(a.get("max_iter", 3))
    output_dir = str(a.get("output_dir", "")).strip()
    example = str(a.get("example", "")).strip()
    
    # Build command (v5: path relatif SWARM_DIR, bukan hardcoded mesin lama)
    skill_dir = os.path.join(SWARM_DIR, ".kilo", "skill", "ai-3d-pipeline")
    if not os.path.exists(skill_dir):
        skill_dir = os.path.join(SWARM_DIR, ".kilo", "skill", "ai-3d-pipeline")
        return "Skill directory not found: " + skill_dir + " (cek struktur .kilo/skill/ai-3d-pipeline)"
    
    cmd = [sys.executable, os.path.join(skill_dir, "orchestrator.py")]
    
    if params_file:
        cmd.extend(["--params", params_file])
    elif params_json:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(params_json, f)
            temp_params = f.name
        cmd.extend(["--params", temp_params])
    elif example:
        example_map = {
            "robot_lowpoly": "robot_lowpoly.yaml",
            "anime_character": "anime_character.yaml", 
            "organic_creature": "organic_creature.yaml"
        }
        if example in example_map:
            cmd.extend(["--params", os.path.join(skill_dir, "examples", example_map[example])])
    elif prompt:
        # Map prompt to example
        if "anime" in prompt.lower():
            cmd.extend(["--params", os.path.join(skill_dir, "examples", "anime_character.yaml")])
        elif "organic" in prompt.lower() or "creature" in prompt.lower():
            cmd.extend(["--params", os.path.join(skill_dir, "examples", "organic_creature.yaml")])
        else:
            cmd.extend(["--params", os.path.join(skill_dir, "examples", "robot_lowpoly.yaml")])
    else:
        cmd.extend(["--params", os.path.join(skill_dir, "examples", "robot_lowpoly.yaml")])
    
    if max_iter != 3:
        cmd.extend(["--max-iter", str(max_iter)])
    
    if output_dir:
        cmd.extend(["--output-dir", output_dir])
    
    # Set Blender path (hanya bila belum ada di env mesin)
    env = os.environ.copy()
    env.setdefault("SWARM_BLENDER_BIN", os.path.expanduser("~/blender-4.2.3-linux-x64/blender"))

    # Run pipeline
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env)
        return result.stdout + "\n" + result.stderr
    except subprocess.TimeoutExpired:
        return "Pipeline timeout (600s)"
    except Exception as e:
        return "gagal: " + type(e).__name__ + ": " + str(e)


# ---- Google Drive tool implementations ----

def _gdrive_tool_wrapper(fn_name, a, required_args=None):
    """Wrapper to run async Google Drive tool synchronously."""
    import asyncio
    
    async def run_async():
        provider = await _init_gdrive_provider()
        if not provider:
            return "DITOLAK: Google Drive not configured. Set GOOGLE_DRIVE_CREDENTIALS_JSON"
        
        # Check required args
        if required_args:
            for arg in required_args:
                if not a.get(arg):
                    return f"DITOLAK: {arg} is required"
        
        fn = getattr(provider, fn_name)
        return await fn(a)
    
    try:
        # Run in new event loop if needed
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Already running in event loop, create task
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, run_async())
                    return future.result(timeout=120)
            else:
                return loop.run_until_complete(run_async())
        except RuntimeError:
            # No event loop
            return asyncio.run(run_async())
    except Exception as e:
        return f"gagal: {type(e).__name__}: {e}"


def t_swarm_gdrive_list(a):
    """List files in Google Drive folder."""
    return _gdrive_tool_wrapper('list_files', a)


def t_swarm_gdrive_read(a):
    """Read file from Google Drive."""
    return _gdrive_tool_wrapper('read_file', a, required_args=['file_id'])


def t_swarm_gdrive_write(a):
    """Write content to Google Drive file."""
    return _gdrive_tool_wrapper('write_file', a, required_args=['file_id', 'content'])


def t_swarm_gdrive_search(a):
    """Search Google Drive files."""
    return _gdrive_tool_wrapper('search_files', a, required_args=['query'])


def t_swarm_gdrive_download(a):
    """Download Google Drive file to local path."""
    return _gdrive_tool_wrapper('download_file', a, required_args=['file_id'])


def t_swarm_gdrive_upload(a):
    """Upload local file to Google Drive."""
    return _gdrive_tool_wrapper('upload_file', a, required_args=['local_path'])


def t_swarm_gdrive_mkdir(a):
    """Create folder in Google Drive."""
    return _gdrive_tool_wrapper('create_folder', a, required_args=['name'])


def t_swarm_gdrive_delete(a):
    """Delete (trash) file/folder in Google Drive."""
    return _gdrive_tool_wrapper('delete_file', a, required_args=['file_id'])


def t_swarm_gdrive_share(a):
    """Share Google Drive file with permissions."""
    return _gdrive_tool_wrapper('share_file', a, required_args=['file_id', 'role', 'type'])


def t_swarm_gdrive_changes(a):
    """Get Google Drive changes since page token."""
    return _gdrive_tool_wrapper('get_changes', a)


def t_swarm_deploy(a):
    kind = str(a.get("kind", "")).lower()
    if kind == "ssh":
        host = str(a.get("host", ""))
        cmd = str(a.get("command", "echo ok"))
        if not host:
            return "host kosong"
        argv = ["ssh", "-o", "StrictHostKeyChecking=accept-new"]
        if a.get("port"):
            argv += ["-p", str(a["port"])]
        if a.get("user"):
            host = f"{a['user']}@{host}"
        argv += [host, cmd]
    elif kind in ("rsync", "rsync_up"):
        if not (a.get("host") and a.get("local") and a.get("remote")):
            return "butuh host, local, remote"
        argv = ["rsync", "-az", "--stats"]
        if a.get("delete"):
            argv.append("--delete")
        for ex in (a.get("exclude") or []):
            argv += ["--exclude", str(ex)]
        host = a["host"]
        if a.get("user"):
            host = f"{a['user']}@{host}"
        sshpart = "ssh"
        if a.get("port"):
            sshpart = f"ssh -p {a['port']}"
        argv += ["-e", sshpart, a["local"], f"{host}:{a['remote']}"]
    elif kind in ("compose", "docker_compose"):
        acts = {"up": ["up", "-d"], "down": ["down"], "build": ["build"],
                "ps": ["ps"], "logs": ["logs", "--tail=100"], "restart": ["restart"]}
        sub = acts.get(str(a.get("action", "up")).lower())
        if sub is None:
            return f"aksi compose tidak dikenal: {a.get('action')}"
        argv = ["docker", "compose"] + (["-f", a["file"]] if a.get("file") else []) + sub
    elif kind == "docker":
        argv = ["docker"] + [str(x) for x in (a.get("args") or [])]
        if len(argv) == 1:
            return "butuh args (mis. ['ps'])"
    else:
        return "kind tidak dikenal: ssh | rsync | compose | docker"
    timeout = min(float(a.get("timeout_s", 300)), 900)
    try:
        pr = subprocess.run(argv, capture_output=True, timeout=timeout)
    except FileNotFoundError:
        return f"binary '{argv[0]}' tidak terpasang di mesin ini"
    except subprocess.TimeoutExpired:
        return f"timeout {timeout}s: {' '.join(argv[:6])}"
    return (f"$ {' '.join(argv[:8])}\nexit={pr.returncode}\n"
            f"--- stdout ---\n{pr.stdout.decode('utf-8', 'replace')[:15000]}\n"
            f"--- stderr ---\n{pr.stderr.decode('utf-8', 'replace')[:4000]}")


def t_swarm_cron(a):
    action = str(a.get("action", "list")).lower()
    entries = _read_json(CRON_FILE, [])
    if action == "list":
        if not entries:
            return "belum ada tugas cron. Tambahkan: {action:add, name, schedule, type, command|prompt}"
        return "\n".join(
            f"- {e.get('name')}: schedule={e.get('schedule')} type={e.get('type')} "
            f"paused={bool(e.get('paused'))} last_run={e.get('_last_run', 0)}" +
            (f" cmd={e.get('command')}" if e.get("command") else f" prompt={str(e.get('prompt'))[:80]}")
            for e in entries if isinstance(e, dict))
    if action == "add":
        name = str(a.get("name", "")).strip()
        sched = str(a.get("schedule", "")).strip()
        typ = str(a.get("type", "shell")).lower()
        if not name or not sched:
            return "butuh name & schedule (cron 5-field | every:DETIK | once:ISO)"
        if typ not in ("shell", "ai"):
            return "type harus shell|ai"
        if any(isinstance(e, dict) and e.get("name") == name for e in entries):
            return f"nama '{name}' sudah ada (hapus dulu atau pakai nama lain)"
        entry = {"name": name, "schedule": sched, "type": typ,
                 "created": datetime.now().isoformat(timespec="seconds"), "_last_run": 0}
        if typ == "ai":
            entry["prompt"] = str(a.get("prompt", "")).strip() or "ringkas status hari ini"
            if a.get("model"):
                entry["model"] = str(a["model"])
        else:
            entry["command"] = str(a.get("command", "true"))
            if not _shell_ok(entry["command"]):
                return "DITOLAK: command cron melewati guard shell"
        if a.get("system"):
            return _cron_install_system(entry)
        def add_entry(current):
            if any(isinstance(e, dict) and e.get("name") == name for e in current):
                return False
            current.append(entry)
            return True
        if not _update_json(CRON_FILE, [], add_entry):
            return f"nama '{name}' sudah ada (hapus dulu atau pakai nama lain)"
        return f"OK cron '{name}' ditambahkan ({sched}, {typ})"
    if action == "remove":
        name = str(a.get("name", ""))

        def remove_entry(current):
            n0 = len(current)
            current[:] = [e for e in current
                          if not (isinstance(e, dict) and e.get("name") == name)]
            return n0 - len(current)
        removed = _update_json(CRON_FILE, [], remove_entry)
        _cron_remove_system(name)
        return f"OK dihapus {removed} entri ('{name}')"
    if action == "run_now":
        name = str(a.get("name", ""))
        for e in entries:
            if isinstance(e, dict) and e.get("name") == name:
                dt = _run_cron_exclusive(e)
                if dt is None:
                    return f"cron '{name}' masih berjalan; run baru dilewati"
                return f"OK '{name}' dijalankan ({dt}s) — lihat logs/cron.log"
        return f"entri '{name}' tidak ada"
    if action == "pause":
        name = str(a.get("name", ""))

        def pause_entry(current):
            for e in current:
                if isinstance(e, dict) and e.get("name") == name:
                    e["paused"] = not e.get("paused")
                    return e["paused"]
            return None
        paused = _update_json(CRON_FILE, [], pause_entry)
        if paused is None:
            return f"entri '{name}' tidak ada"
        return f"OK '{name}' paused={paused}"
    return "action tidak dikenal: list|add|remove|run_now|pause"


def _cron_install_system(entry):
    """Pasang ke crontab user supaya jalan walau VS Code tertutup."""
    runner = os.path.join(SWARM_DIR, "swarm_cron_runner.sh")
    with open(runner, "w", encoding="utf-8") as f:
        f.write("#!/usr/bin/env bash\n"
                'NAME="$1"\n'
                f'exec "{sys.executable}" "{os.path.abspath(__file__)}" --run-entry "$NAME"\n')
    os.chmod(runner, 0o755)
    name = entry["name"]

    def ensure_entry(entries):
        if not any(isinstance(e, dict) and e.get("name") == name for e in entries):
            entries.append(entry)
    _update_json(CRON_FILE, [], ensure_entry)
    sched = entry["schedule"]
    if not re.fullmatch(r"[0-9*/,\-\s]+", sched):
        return f"schedule '{sched}' bukan cron 5-field standar — pasang manual: crontab -e → '{sched} {runner} {name}'"
    try:
        cur = subprocess.run(["crontab", "-l"], capture_output=True, text=True).stdout or ""
    except FileNotFoundError:
        cur = ""
    lines = [ln for ln in cur.splitlines()
             if f"{runner} {name}" not in ln and ln.strip() and not ln.startswith("#")]
    lines.append(f"{sched} {runner} {name}  # swarm-cron:{name}")
    new = "\n".join(lines) + "\n"
    pr = subprocess.run(["crontab", "-"], input=new, capture_output=True, text=True)
    if pr.returncode != 0:
        return f"gagal pasang crontab: {pr.stderr[:300]}"
    return (f"OK cron sistem '{name}' terpasang ({sched}) + internal tetap jalan "
            f"saat VS Code terbuka. Runner: {runner}")


def _cron_remove_system(name):
    try:
        cur = subprocess.run(["crontab", "-l"], capture_output=True, text=True).stdout or ""
    except FileNotFoundError:
        return
    if "swarm-cron:" not in cur:
        return
    lines = [ln for ln in cur.splitlines() if f"swarm-cron:{name}" not in ln]
    subprocess.run(["crontab", "-"], input="\n".join(lines) + "\n",
                   capture_output=True, text=True)


def t_swarm_watch(a):
    action = str(a.get("action", "list")).lower()
    entries = _read_json(WATCH_FILE, [])
    if action == "list":
        if not entries:
            return "belum ada watcher. add: {action:add, name, path, on_change?, patterns?}"
        return "\n".join(f"- {e.get('name')}: path={e.get('path')} patterns={e.get('patterns', ['*'])} "
                         f"on_change={e.get('on_change', '-')}" for e in entries if isinstance(e, dict))
    if action == "add":
        name = str(a.get("name", "")).strip()
        path = _norm_path(str(a.get("path", "")))
        if not name or not os.path.isdir(path):
            return "butuh name & path (folder yang ada)"
        if any(isinstance(e, dict) and e.get("name") == name for e in entries):
            return f"nama '{name}' sudah ada"
        entry = {"name": name, "path": path, "patterns": a.get("patterns") or ["*"]}
        if a.get("on_change"):
            entry["on_change"] = str(a["on_change"])
            if not _shell_ok(entry["on_change"]):
                return "DITOLAK: on_change melewati guard shell"
        def add_entry(current):
            if any(isinstance(e, dict) and e.get("name") == name for e in current):
                return False
            current.append(entry)
            return True
        if not _update_json(WATCH_FILE, [], add_entry):
            return f"nama '{name}' sudah ada"
        return f"OK watcher '{name}' aktif di {path} (event → logs/watch.jsonl)"
    if action == "remove":
        name = str(a.get("name", ""))

        def remove_entry(current):
            n0 = len(current)
            current[:] = [e for e in current
                          if not (isinstance(e, dict) and e.get("name") == name)]
            return n0 - len(current)
        removed = _update_json(WATCH_FILE, [], remove_entry)
        return f"OK dihapus {removed} watcher"
    if action == "events":
        path = os.path.join(LOGDIR, "watch.jsonl")
        if not os.path.isfile(path):
            return "belum ada event"
        with open(path, encoding="utf-8") as f:
            lines = f.read().strip().splitlines()
        n = int(a.get("last", 50))
        return "\n".join(lines[-n:]) or "kosong"
    return "action tidak dikenal: list|add|remove|events"


def t_swarm_status(a):
    try:
        r = _http("GET", CONFIG["router_url"] + "/status", timeout=8.0,
                  headers={"Authorization": f"Bearer {CONFIG['router_key']}"})
        if r.status_code != 200:
            return f"router merespons HTTP {r.status_code} — cek swarmctl status"
        d = r.json()
        lines = [f"router OK di {CONFIG['router_url']} | cap/key={d.get('cap_per_key')}",
                 f"model live: {d.get('models')}"]
        for k in d.get("keys", []):
            lines.append(f"- {k['key']:26s} idle={str(k['idle']):5s} in_flight={k['in_flight']} "
                         f"cooldown={k['cooldown_s']}s total={k['total']} ok={k['ok']} "
                         f"429={k['e429']} 5xx={k['e5xx']}")
        lines.append("hint: alias swarm:code|heavy|visual|fast|reason|auto → key nganggur yang dipilih")
        return "\n".join(lines)
    except Exception as e:
        return (f"router TIDAK jalan di {CONFIG['router_url']} ({type(e).__name__}). "
                f"Jalankan: {SWARM_DIR}/swarmctl.sh start")


TOOLS = [
    ("swarm_shell", "Jalankan perintah bash langsung (curl, pip, npm, git, pytest, swarmctl, dll). "
                    "Mengembalikan exit code + stdout + stderr. Untuk tugas berat/sampingan, tetap "
                    "pertimbangkan dispatch ke subagent agar tidak memblokir percakapan. "
                    "UNTUK GENERATE 3D LAMA (>2 menit): PAKAI swarm_3d_make / swarm_nai_3d (background mode), BUKAN shell.",
     {"type": "object", "properties": {
         "command": {"type": "string", "description": "perintah bash lengkap"},
         "cwd": {"type": "string", "description": "direktori kerja (opsional)"},
         "timeout_s": {"type": "number", "description": "timeout detik (default 180, max 600)"}},
         "required": ["command"]}, t_swarm_shell),
    ("swarm_write_file", "Tulis/append file apa pun yang diizinkan (kode, config, catatan). "
                         "Jangan dipakai untuk path sistem.",
     {"type": "object", "properties": {
         "path": {"type": "string"}, "content": {"type": "string"},
         "append": {"type": "boolean", "description": "true = tambahkan di akhir file"},
         "create_dirs": {"type": "boolean", "default": True}},
         "required": ["path", "content"]}, t_swarm_write_file),
    ("swarm_edit_file", "Sunting file: ganti old_str dengan new_str (pertama, atau semua dengan replace_all).",
     {"type": "object", "properties": {
         "path": {"type": "string"}, "old_str": {"type": "string"},
         "new_str": {"type": "string"}, "replace_all": {"type": "boolean"}},
         "required": ["path", "old_str", "new_str"]}, t_swarm_edit_file),
    ("swarm_read_file", "Baca file teks (maks 200KB) — melengkapi tool baca bawaan.",
     {"type": "object", "properties": {"path": {"type": "string"}},
         "required": ["path"]}, t_swarm_read_file),
    ("swarm_websearch", "Cari di web (DuckDuckGo, tanpa API key). Hasil: judul, URL, snippet. "
                        "Untuk dokumentasi/library/solusi yang URL-nya belum diketahui.",
     {"type": "object", "properties": {
         "query": {"type": "string"}, "max_results": {"type": "number", "default": 8}},
         "required": ["query"]}, t_swarm_websearch),
    ("swarm_http", "HTTP client semua metode (GET/POST/PUT/PATCH/DELETE/HEAD/OPTIONS) — "
                   "panggil API, webhook, deploy endpoint, router swarm sendiri.",
     {"type": "object", "properties": {
         "method": {"type": "string"}, "url": {"type": "string"},
         "headers": {"type": "object", "additionalProperties": {"type": "string"}},
         "body": {"description": "string atau objek JSON"},
         "timeout_s": {"type": "number", "default": 60}},
         "required": ["url"]}, t_swarm_http),
    ("swarm_git", "Operasi git di repo mana pun: add, commit, push, pull, branch, checkout, diff, log, status, "
                  "stash, merge, rebase, fetch, tag, restore, revert, show, remote, config.",
     {"type": "object", "properties": {
         "repo": {"type": "string", "description": "path folder repo"},
         "action": {"type": "string"}, "args": {"type": "array", "items": {"type": "string"}}},
         "required": ["repo", "action"]}, t_swarm_git),
    ("swarm_db_query", "Query database: sqlite (path file), postgres/mysql (DSN atau nama env var), "
                       "mongodb (URI; query={collection, op:find|insert|count|delete, filter?, doc?}). "
                       "SELECT dibatasi 200 baris. DDL/DML diizinkan (untuk migrasi).",
     {"type": "object", "properties": {
         "engine": {"type": "string", "enum": ["sqlite", "postgres", "mysql", "mongodb"]},
         "target": {"type": "string"}, "query": {"description": "SQL string, atau objek utk mongo"},
         "params": {"type": "array"}},
         "required": ["engine", "query"]}, t_swarm_db_query),
    ("swarm_db_schema", "Inspeks skema database (tabel + kolom) utk sqlite/postgres/mysql.",
     {"type": "object", "properties": {
         "engine": {"type": "string", "enum": ["sqlite", "postgres", "mysql"]},
         "target": {"type": "string"}},
         "required": ["engine"]}, t_swarm_db_schema),
    ("swarm_image_gen", "v5 N-AI image generation — dua engine: '3d' (DEFAULT, sesuai "
                        "kebijakan user: prompt -> model 3D via mesin N-AI -> render 2D, "
                        "HASIL TANPA WATERMARK) dan 'pollinations' (cadangan, nologo=true; "
                        "watermark kadang masih muncul). Output PNG ke images/.",
     {"type": "object", "properties": {
         "prompt": {"type": "string"}, "size": {"type": "string", "default": "1024x1024"},
         "engine": {"type": "string", "enum": ["3d", "pollinations"],
                     "description": "default 3d (bebas watermark)"},
         "quality": {"type": "string", "enum": ["high", "draft"], "default": "high"},
         "out_path": {"type": "string", "description": "path file output (mis. images/x.png)"}},
         "required": ["prompt"]}, t_swarm_image_gen),
    ("swarm_vision", "LIHAT gambar/screenshot (path file lokal ATAU URL http) -> teks. "
                     "Rute v5: router swarm memilih model VLM OTOMATIS (request bergambar "
                     "tidak pernah jatuh ke model teks), fallback Ollama vision lokal. "
                     "Wajib untuk cek hasil render halaman web (screenshot), membaca "
                     "diagram/chart/foto, atau OCR konten visual.",
     {"type": "object", "properties": {
         "image": {"type": "string",
                   "description": "path file gambar lokal (png/jpg/webp) ATAU URL http(s)"},
         "question": {"type": "string",
                      "description": "pertanyaan tentang gambar (default: deskripsi detail)"},
         "model": {"type": "string",
                   "description": "default swarm:visual; atau nama model vision literal"}},
         "required": ["image"]}, t_swarm_vision),
    ("swarm_deploy", "Deploy/ops: kind=ssh (host,user,port,command), rsync (host,local,remote,delete,exclude), "
                    "compose (action:up|down|build|ps|logs|restart, file), docker (args[]).",
     {"type": "object", "properties": {
         "kind": {"type": "string", "enum": ["ssh", "rsync", "compose", "docker"]},
         "host": {"type": "string"}, "user": {"type": "string"}, "port": {"type": "number"},
         "command": {"type": "string"}, "local": {"type": "string"}, "remote": {"type": "string"},
         "delete": {"type": "boolean"}, "exclude": {"type": "array", "items": {"type": "string"}},
         "file": {"type": "string"}, "action": {"type": "string"}, "args": {"type": "array"},
         "timeout_s": {"type": "number"}},
         "required": ["kind"]}, t_swarm_deploy),
    ("swarm_cron", "Penjadwalan: list|add|remove|run_now|pause. schedule = cron 5-field, "
                   "every:DETIK, atau once:ISO. type=shell (command) atau ai (prompt → dikirim ke "
                   "router swarm, hasil di logs/cron.log). system:true → pasang juga ke crontab OS.",
     {"type": "object", "properties": {
         "action": {"type": "string"}, "name": {"type": "string"},
         "schedule": {"type": "string"}, "type": {"type": "string", "enum": ["shell", "ai"]},
         "command": {"type": "string"}, "prompt": {"type": "string"},
         "model": {"type": "string"}, "system": {"type": "boolean"}},
         "required": ["action"]}, t_swarm_cron),
    ("swarm_watch", "File watcher: add (name, path, on_change: perintah saat berubah, patterns), "
                   "list, remove, events (baca event terakhir dari logs/watch.jsonl).",
     {"type": "object", "properties": {
         "action": {"type": "string"}, "name": {"type": "string"}, "path": {"type": "string"},
         "on_change": {"type": "string"}, "patterns": {"type": "array", "items": {"type": "string"}},
         "last": {"type": "number", "default": 50}},
         "required": ["action"]}, t_swarm_watch),
    ("swarm_status", "Dashboard router swarm: key mana yang idle/in_flight/cooldown — dipakai "
                    "sebelum men-dispatch gelombang subagent besar.",
      {"type": "object", "properties": {}, "required": []}, t_swarm_status),
    ("swarm_ai_3d_pipeline", "Jalankan AI 3D Pipeline: buat 3D model dari prompt atau parameter. "
                              "Mendukung: robot low-poly, anime character, organic creature, custom params. "
                              "Output: GLB, FBX, MP4, PNG (toon shader).",
      {"type": "object", "properties": {
          "prompt": {"type": "string", "description": "Natural language prompt (contoh: 'buat robot low-poly proporsi 1:2:1')"},
          "params_file": {"type": "string", "description": "Path ke file parameter YAML/JSON"},
          "params_json": {"type": "object", "description": "Parameter dict langsung (object_type, style, proportions, dll)"},
          "max_iter": {"type": "integer", "description": "Max iterasi evaluator (default 3)", "default": 3},
          "output_dir": {"type": "string", "description": "Direktori output custom"},
          "example": {"type": "string", "enum": ["robot_lowpoly", "anime_character", "organic_creature"], "description": "Gunakan preset example"} },
          "required": []}, t_swarm_ai_3d_pipeline),

    # ---- Google Drive tools (backward compat + unified_fs integration) ----
    ("swarm_gdrive_list", "List files in Google Drive folder (gdrive://folder_id/)",
      {"type": "object", "properties": {
          "folder_id": {"type": "string", "description": "Folder ID (default: root)", "default": "root"},
          "page_size": {"type": "integer", "description": "Max files (default: 100)", "default": 100},
          "query": {"type": "string", "description": "Additional query filter"}},
          "required": []}, t_swarm_gdrive_list),
    ("swarm_gdrive_read", "Read file from Google Drive (auto-exports Google Docs/Sheets/Slides)",
      {"type": "object", "properties": {
          "file_id": {"type": "string", "description": "File ID"},
          "export_format": {"type": "string", "description": "Export format for Google Workspace files"}},
          "required": ["file_id"]}, t_swarm_gdrive_read),
    ("swarm_gdrive_write", "Write content to Google Drive file",
      {"type": "object", "properties": {
          "file_id": {"type": "string", "description": "File ID"},
          "content": {"type": "string", "description": "Text content"},
          "mode": {"type": "string", "enum": ["overwrite", "append"], "default": "overwrite"}},
          "required": ["file_id", "content"]}, t_swarm_gdrive_write),
    ("swarm_gdrive_search", "Search Google Drive files by query",
      {"type": "object", "properties": {
          "query": {"type": "string", "description": "Search query"},
          "page_size": {"type": "integer", "default": 100}},
          "required": ["query"]}, t_swarm_gdrive_search),
    ("swarm_gdrive_download", "Download Google Drive file to local path",
      {"type": "object", "properties": {
          "file_id": {"type": "string", "description": "File ID"},
          "local_path": {"type": "string", "description": "Local save path (optional)"}},
          "required": ["file_id"]}, t_swarm_gdrive_download),
    ("swarm_gdrive_upload", "Upload local file to Google Drive",
      {"type": "object", "properties": {
          "local_path": {"type": "string", "description": "Local file path"},
          "folder_id": {"type": "string", "description": "Destination folder (default: root)", "default": "root"},
          "name": {"type": "string", "description": "File name in Drive (optional)"}},
          "required": ["local_path"]}, t_swarm_gdrive_upload),
    ("swarm_gdrive_mkdir", "Create folder in Google Drive",
      {"type": "object", "properties": {
          "name": {"type": "string", "description": "Folder name"},
          "parent_id": {"type": "string", "description": "Parent folder (default: root)", "default": "root"}},
          "required": ["name"]}, t_swarm_gdrive_mkdir),
    ("swarm_gdrive_delete", "Delete (trash) file/folder in Google Drive",
      {"type": "object", "properties": {
          "file_id": {"type": "string", "description": "File/folder ID"}},
          "required": ["file_id"]}, t_swarm_gdrive_delete),
    ("swarm_gdrive_share", "Share Google Drive file with permissions",
      {"type": "object", "properties": {
          "file_id": {"type": "string", "description": "File ID"},
          "role": {"type": "string", "enum": ["owner", "organizer", "fileOrganizer", "writer", "commenter", "reader"]},
          "type": {"type": "string", "enum": ["user", "group", "domain", "anyone"]},
          "email": {"type": "string", "description": "Email for user/group"},
          "domain": {"type": "string", "description": "Domain for domain type"}},
          "required": ["file_id", "role", "type"]}, t_swarm_gdrive_share),
    ("swarm_gdrive_changes", "Get Google Drive changes since page token",
      {"type": "object", "properties": {
          "page_token": {"type": "string", "description": "Page token (optional)"}},
          "required": []}, t_swarm_gdrive_changes),
]
TOOL_MAP = {name: (schema, fn) for name, desc, schema, fn in TOOLS}

# ---- upgrade-3d: tool tambahan (mesh, blender, image_proc, 3d_gen) ----
try:
    from swarm_extra_tools import TOOLS_EXTRA
    TOOLS = TOOLS + TOOLS_EXTRA
    TOOL_MAP.update({n: (s, f) for n, _d, s, f in TOOLS_EXTRA})
    _err("swarm_extra_tools dimuat: +%d tool" % len(TOOLS_EXTRA))
except Exception as _e:
    _err("swarm_extra_tools gagal dimuat: %r" % _e)

# ---- v10 AGENT PARITY (GitHub Copilot / Claude Code / Cursor / Antigravity /
# OpenCode + riset: ACE, self-improving agents) — semua tetap di Kilo Code ----
try:
    from swarm_agent_tools import TOOLS_AGENT, gate_3d, feature_enabled
    TOOLS = TOOLS + TOOLS_AGENT
    TOOL_MAP.update({n: (s, f) for n, _d, s, f in TOOLS_AGENT})
    _err("swarm_agent_tools dimuat: +%d tool (agent-parity v10)" % len(TOOLS_AGENT))
    # 3D SHUTDOWN (kebijakan pemilik: lagi cari ide 3D) — gate runtime per-panggilan;
    # kemampuan VISUAL (swarm_web / swarm_vision / screenshot) TETAP jalan.
    for _n in ("swarm_nai_3d", "swarm_render3d", "swarm_mesh", "swarm_blender",
               "swarm_3d_gen", "swarm_3d_make", "swarm_3d_status", "swarm_kaggle",
               "swarm_ai_3d_pipeline"):
        if _n in TOOL_MAP:
            _s, _f = TOOL_MAP[_n]
            TOOL_MAP[_n] = (_s, gate_3d(_n, _f))
    # swarm_image_gen: saat 3D off, engine '3d' otomatis dialihkan ke 'pollinations'
    # (generate gambar 2D tetap bisa, tanpa menyentuh jalur 3D yang sedang diistirahatkan)
    if "swarm_image_gen" in TOOL_MAP:
        _s_img, _f_img = TOOL_MAP["swarm_image_gen"]

        def _img_gen_2d_guard(a, _f_img=_f_img):
            a = dict(a or {})
            if not feature_enabled("3d") and str(a.get("engine") or "3d") == "3d":
                a["engine"] = "pollinations"
                r = _f_img(a)
                if isinstance(r, str):
                    return r + " [catatan: engine 3d dimatikan sementara -> pollinations]"
                return r
            return _f_img(a)

        TOOL_MAP["swarm_image_gen"] = (_s_img, _img_gen_2d_guard)
except Exception as _e:
    _err("swarm_agent_tools gagal dimuat: %r" % _e)


# ---- v11 RENCANA UPGRADE (10 teknik inti + 20 aspek x 15 teknik) ----
# 16 paket baru: av_intelligence, creative_studio, live_assistant, generative_ui,
# knowledge_twin, commerce_iot, edge_cloud, game_design, formal_math, research_ds,
# sci_discovery, adaptive_tutor, cad_engineering (gate 3D), fast_context,
# swe_lifecycle, sec_ops + 18 modul baru di paket lama (orchestration, reasoning,
# self_healing, os_control). Lihat UPGRADE_NOTES_v11.md & COVERAGE_MATRIX.md.
try:
    from swarm_v11_tools import TOOLS_V11
    TOOLS = TOOLS + TOOLS_V11
    TOOL_MAP.update({n: (s, f) for n, _d, s, f in TOOLS_V11})
    _err("swarm_v11_tools dimuat: +%d tool (rencana-upgrade v11, 300 teknik)" % len(TOOLS_V11))
except Exception as _e:
    _err("swarm_v11_tools gagal dimuat: %r" % _e)


# ======================================================================
# MCPLoader - Dynamic MCP server loader (P1-T5)
# ======================================================================
class MCPLoader:
    """
    Dynamic MCP server loader.
    
    Features:
    - Scan mcp_servers/ directory on startup
    - Dynamic import of each server module
    - Register tools to gateway
    - Proxy calls via gateway
    - Hot-reload on file change (watchdog)
    """
    
    def __init__(
        self,
        servers_dir: str = "mcp_servers",
        config_path: str = "mcp_config.yaml",
        gateway_url: str = "http://127.0.0.1:8080",
        api_key: Optional[str] = None,
    ):
        self.servers_dir = Path(servers_dir)
        self.config_path = Path(config_path)
        self.gateway_url = gateway_url.rstrip("/")
        self.api_key = api_key
        
        self._loaded_servers: Dict[str, Any] = {}
        self._server_modules: Dict[str, Any] = {}
        self._watch_task: Optional[asyncio.Task] = None
        self._running = False
        self._session: Optional[aiohttp.ClientSession] = None
        self._file_hashes: Dict[str, str] = {}
        
        # Gateway proxy tools
        self._proxy_tools: Dict[str, Callable] = {}
    
    async def start(self):
        """Start the loader."""
        self._running = True
        self._session = aiohttp.ClientSession()
        
        # Initial scan and load
        await self.scan_and_load()
        
        # Start file watcher
        self._watch_task = asyncio.create_task(self._watch_loop())
        
        _err(f"MCPLoader started: {len(self._loaded_servers)} servers loaded")
    
    async def stop(self):
        """Stop the loader."""
        self._running = False
        
        if self._watch_task:
            self._watch_task.cancel()
            try:
                await self._watch_task
            except asyncio.CancelledError:
                pass
        
        if self._session:
            await self._session.close()
        
        _err("MCPLoader stopped")
    
    async def scan_and_load(self) -> Dict[str, Any]:
        """Scan servers directory and load all servers."""
        if not self.servers_dir.exists():
            _err(f"Servers directory not found: {self.servers_dir}")
            return {}
        
        loaded = {}
        
        for server_dir in self.servers_dir.iterdir():
            if not server_dir.is_dir():
                continue
            
            # Look for manifest.yaml first
            manifest_path = server_dir / "manifest.yaml"
            if not manifest_path.exists():
                continue
            
            try:
                with open(manifest_path, 'r') as f:
                    manifest = yaml.safe_load(f) or {}
                
                server_name = manifest.get("name", server_dir.name)
                
                # Check if already loaded and unchanged
                if server_name in self._loaded_servers:
                    current_hash = self._get_dir_hash(server_dir)
                    if current_hash == self._file_hashes.get(server_name):
                        _err(f"Server {server_name} unchanged, skipping")
                        continue
                
                # Load server module
                await self._load_server(server_dir, manifest)
                loaded[server_name] = manifest
                
            except Exception as e:
                _err(f"Failed to load server from {server_dir}: {e}")
        
        self._loaded_servers.update(loaded)
        return loaded
    
    def _get_dir_hash(self, path: Path) -> str:
        """Compute hash of directory contents."""
        hasher = hashlib.md5()
        for file_path in sorted(path.rglob("*")):
            if file_path.is_file() and not file_path.name.startswith("."):
                try:
                    hasher.update(file_path.read_bytes())
                except Exception:
                    pass
        return hasher.hexdigest()
    
    async def _load_server(self, server_dir: Path, manifest: Dict):
        """Load a single server module."""
        server_name = manifest.get("name", server_dir.name)
        
        # Find the main module file (*_mcp.py)
        mcp_files = list(server_dir.glob("*_mcp.py"))
        if not mcp_files:
            _err(f"No *_mcp.py found in {server_dir}")
            return
        
        mcp_file = mcp_files[0]
        
        try:
            # Dynamic import
            spec = importlib.util.spec_from_file_location(f"mcp_{server_name}", mcp_file)
            module = importlib.util.module_from_spec(spec)
            
            # Add to sys.modules for proper imports
            sys.modules[f"mcp_{server_name}"] = module
            
            # Execute module
            spec.loader.exec_module(module)
            
            # Store module reference
            self._server_modules[server_name] = module
            
            # Register tools if module has TOOLS or register function
            if hasattr(module, "TOOLS"):
                await self._register_server_tools(server_name, module.TOOLS)
            elif hasattr(module, "register_tools"):
                tools = module.register_tools()
                await self._register_server_tools(server_name, tools)
            
            # Update file hash
            self._file_hashes[server_name] = self._get_dir_hash(server_dir)
            
            _err(f"Loaded MCP server: {server_name} from {mcp_file}")
            
        except Exception as e:
            _err(f"Failed to load {server_name}: {e}")
            if f"mcp_{server_name}" in sys.modules:
                del sys.modules[f"mcp_{server_name}"]
    
    async def _register_server_tools(self, server_name: str, tools: List):
        """Register tools from a server module."""
        for tool in tools:
            if len(tool) >= 4:
                name, desc, schema, fn = tool[0], tool[1], tool[2], tool[3]
                
                # Create proxy function that forwards to gateway
                async def make_proxy(srv_name, tool_name, tool_fn):
                    async def proxy(args):
                        return await self._call_gateway_tool(srv_name, tool_name, args)
                    return proxy
                
                proxy_fn = await make_proxy(server_name, name, fn)
                
                # Add to TOOLS and TOOL_MAP
                global TOOLS, TOOL_MAP
                TOOLS.append((name, desc, schema, proxy_fn))
                TOOL_MAP[name] = (schema, proxy_fn)
                
                _err(f"Registered proxied tool: {name} (from {server_name})")
    
    async def _call_gateway_tool(self, server_name: str, tool_name: str, args: Dict) -> str:
        """Call tool via gateway."""
        if not self._session:
            return "gagal: gateway session not initialized"
        
        url = f"{self.gateway_url}/mcp"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        
        payload = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": args}
        }
        
        try:
            async with self._session.post(url, json=payload, headers=headers, timeout=60) as resp:
                data = await resp.json()
                
                if "error" in data:
                    return f"gagal: {data['error'].get('message', 'Unknown error')}"
                
                result = data.get("result", {})
                content = result.get("content", [])
                if content and isinstance(content, list):
                    return content[0].get("text", str(result))
                return str(result)
                
        except asyncio.TimeoutError:
            return "gagal: gateway timeout"
        except Exception as e:
            return f"gagal: {type(e).__name__}: {e}"
    
    async def _watch_loop(self):
        """Watch for file changes and hot-reload."""
        while self._running:
            try:
                await self.scan_and_load()
            except Exception as e:
                _err(f"Watch loop error: {e}")
            await asyncio.sleep(5)  # Check every 5 seconds
    
    def get_loaded_servers(self) -> Dict[str, Any]:
        """Get list of loaded servers."""
        return dict(self._loaded_servers)
    
    def get_server_module(self, name: str) -> Optional[Any]:
        """Get loaded server module."""
        return self._server_modules.get(name)
    
    async def reload_server(self, server_name: str) -> bool:
        """Manually reload a specific server."""
        server_dir = self.servers_dir / server_name
        if not server_dir.exists():
            # Try to find by manifest name
            for d in self.servers_dir.iterdir():
                if d.is_dir():
                    manifest_path = d / "manifest.yaml"
                    if manifest_path.exists():
                        with open(manifest_path) as f:
                            m = yaml.safe_load(f) or {}
                        if m.get("name") == server_name:
                            server_dir = d
                            break
        
        if not server_dir.exists():
            _err(f"Server directory not found for {server_name}")
            return False
        
        manifest_path = server_dir / "manifest.yaml"
        if not manifest_path.exists():
            return False
        
        with open(manifest_path) as f:
            manifest = yaml.safe_load(f) or {}
        
        # Unload old
        if server_name in self._server_modules:
            mod_name = f"mcp_{server_name}"
            if mod_name in sys.modules:
                del sys.modules[mod_name]
            del self._server_modules[server_name]
        
        if server_name in self._loaded_servers:
            del self._loaded_servers[server_name]
        
        if server_name in self._file_hashes:
            del self._file_hashes[server_name]
        
        # Reload
        await self._load_server(server_dir, manifest)
        self._loaded_servers[server_name] = manifest
        
        return True


# Global loader instance (initialized on demand)
_global_loader: Optional[MCPLoader] = None


def get_mcp_loader(
    servers_dir: str = "mcp_servers",
    config_path: str = "mcp_config.yaml",
    gateway_url: str = "http://127.0.0.1:8080",
    api_key: Optional[str] = None,
) -> MCPLoader:
    """Get or create global MCPLoader instance."""
    global _global_loader
    if _global_loader is None:
        _global_loader = MCPLoader(servers_dir, config_path, gateway_url, api_key)
    return _global_loader


async def init_mcp_loader(
    servers_dir: str = "mcp_servers",
    config_path: str = "mcp_config.yaml",
    gateway_url: str = "http://127.0.0.1:8080",
    api_key: Optional[str] = None,
) -> MCPLoader:
    """Initialize and start global MCPLoader."""
    loader = get_mcp_loader(servers_dir, config_path, gateway_url, api_key)
    await loader.start()
    return loader


# ------------------------------------------------------------------ JSON-RPC
def handle(msg):
    if not isinstance(msg, dict):
        return None
    method = msg.get("method", "")
    msg_id = msg.get("id")
    if method == "initialize":
        pv = msg.get("params", {}).get("protocolVersion", "2024-11-05")
        return {"jsonrpc": "2.0", "id": msg_id, "result": {
            "protocolVersion": pv,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "swarm-mcp", "version": "3.0"}}}
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {
            "tools": [{"name": n, "description": d, "inputSchema": s}
                      for n, d, s, fn in TOOLS]}}
    if method == "tools/call":
        params = msg.get("params", {}) or {}
        name = params.get("name", "")
        args = params.get("arguments") or {}
        if name not in TOOL_MAP:
            return {"jsonrpc": "2.0", "id": msg_id, "error": {
                "code": -32602, "message": f"tool '{name}' tidak ada"}}
        schema, fn = TOOL_MAP[name]
        try:
            text = fn(args if isinstance(args, dict) else {})
            is_err = isinstance(text, str) and (text.startswith("DITOLAK") or text.startswith("gagal"))
            return {"jsonrpc": "2.0", "id": msg_id, "result": {
                "content": [{"type": "text", "text": str(text)[:60000]}],
                "isError": bool(is_err)}}
        except Exception as e:
            return {"jsonrpc": "2.0", "id": msg_id, "result": {
                "content": [{"type": "text",
                             "text": f"tool error: {type(e).__name__}: {e}"}],
                "isError": True}}
    if msg_id is None:
        return None
    return {"jsonrpc": "2.0", "id": msg_id, "error": {
        "code": -32601, "message": f"method '{method}' tidak dikenal"}}


def _run_entry_cli(name):
    for e in _read_json(CRON_FILE, []):
        if isinstance(e, dict) and e.get("name") == name:
            dt = _run_cron_exclusive(e)
            if dt is None:
                print(f"entri '{name}' masih berjalan; run baru dilewati")
            else:
                print(f"entri '{name}' selesai dalam {dt}s — lihat logs/cron.log")
            return 0
    print(f"entri '{name}' tidak ada di {CRON_FILE}")
    return 1


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--run-entry":
        sys.exit(_run_entry_cli(sys.argv[2]))
    threading.Thread(target=_cron_loop, daemon=True).start()
    threading.Thread(target=_watch_loop, daemon=True).start()
    _err(f"swarm-mcp siap | tools={len(TOOLS)} | dir={SWARM_DIR} | router={CONFIG['router_url']}")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            _err(f"baris bukan JSON: {line[:120]}")
            continue
        resp = handle(msg)
        if resp is not None:
            _out(resp)


if __name__ == "__main__":
    main()


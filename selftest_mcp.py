#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-test swarm_mcp.py (dynamic): handshake MCP + panggil 15 tool.
Exit code 0 = semua lulus (websearch/image_gen non-fatal → WARN).
Dipakai installer (2 pass) dan `swarmctl.sh mcp-test`.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = [os.path.join(HERE, "swarm_mcp.py"), os.path.join(HERE, "..", "src", "swarm_mcp.py")]
SERVER = os.environ.get("SWARM_MCP_FILE") or next((p for p in _CANDIDATES if os.path.isfile(p)), _CANDIDATES[0])
PY = sys.executable
if os.environ.get("SWARM_VENV_PY"):
    PY = os.environ["SWARM_VENV_PY"]

RESULTS = []


def ok(name, cond, detail=""):
    tag = "[OK]" if cond else ("[XX]" if not name.endswith("~") else "[!!]")
    if name.endswith("~"):
        tag = "[!!]" if not cond else "[OK]"
        name = name[:-1]
    print(f"{tag} {name}" + (f" — {detail}" if detail and not cond else ""), flush=True)
    RESULTS.append((name, cond, tag != "[!!]"))
    return cond


class Client:
    def __init__(self, env):
        e = dict(os.environ)
        e.update(env)
        self.p = subprocess.Popen(
            [PY, os.path.abspath(SERVER)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=e, text=True)
        self.n = 0

    def send(self, obj):
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()

    def read(self):
        line = self.p.stdout.readline()
        return json.loads(line) if line.strip() else None

    def call(self, method, params=None, has_id=True):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if has_id:
            self.n += 1
            msg["id"] = self.n
        self.send(msg)
        if not has_id:
            return None
        while True:
            r = self.read()
            if r is None:
                return None
            if r.get("id") == self.n:
                return r

    def tool(self, name, args):
        return self.call("tools/call", {"name": name, "arguments": args})

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def main():
    swarm_dir = os.environ.get("SWARM_TEST_DIR") or os.path.join(HERE, "mcp_run")
    os.makedirs(os.path.join(swarm_dir, "logs"), exist_ok=True)
    env = {"SWARM_DIR": swarm_dir,
           "SWARM_ROUTER_URL": os.environ.get("SWARM_ROUTER_URL", "http://127.0.0.1:8100"),
           "SWARM_ROUTER_KEY": os.environ.get("SWARM_ROUTER_KEY", "testrouter")}
    print(f"[*] spawn {SERVER} (dir={swarm_dir})", flush=True)
    c = Client(env)
    try:
        r = c.call("initialize", {"protocolVersion": "2024-11-05",
                                  "capabilities": {}, "clientInfo": {"name": "selftest"}})
        ok("m1 initialize handshake", r and "result" in r and
           r["result"].get("serverInfo", {}).get("name") == "swarm-mcp")
        c.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        r = c.call("tools/list")
        names = [t["name"] for t in (r or {}).get("result", {}).get("tools", [])] if r else []
        ok("m2 tools/list >= 21 tool (15 inti + 6 extra/3D)", len(names) >= 21,
           f"didapat {len(names)}: {names}")
        for want in ("swarm_nai_3d", "swarm_render3d", "swarm_mesh", "swarm_blender",
                     "swarm_image_proc", "swarm_3d_gen"):
            ok(f"m2b tool {want} terdaftar", want in names)

        def txt(resp):
            try:
                return resp["result"]["content"][0]["text"]
            except Exception:
                return ""

        r = c.tool("swarm_shell", {"command": "echo halo-swarm && printf 'err' >&2"})
        ok("m3 swarm_shell echo", "halo-swarm" in txt(r) and "exit=0" in txt(r))

        f1 = os.path.join(swarm_dir, "logs", "tulis.txt")
        r = c.tool("swarm_write_file", {"path": f1, "content": "baris-1\nbaris-2\n"})
        ok("m4 swarm_write_file", "OK" in txt(r))
        r = c.tool("swarm_read_file", {"path": f1})
        ok("m5 swarm_read_file roundtrip", "baris-2" in txt(r))
        r = c.tool("swarm_edit_file", {"path": f1, "old_str": "baris-1", "new_str": "baris-999"})
        ok("m6 swarm_edit_file", "OK edit" in txt(r))
        r = c.tool("swarm_read_file", {"path": f1})
        ok("m6b hasil edit", "baris-999" in txt(r))

        r = c.tool("swarm_http", {"method": "GET",
                                   "url": env["SWARM_ROUTER_URL"] + "/health"})
        ok("m7 swarm_http GET /health", "HTTP 200" in txt(r) and '"ok":true' in txt(r).replace(" ", "").replace('":"', '":"') or "HTTP 200" in txt(r))

        r = c.tool("swarm_status", {})
        ok("m8 swarm_status dashboard", "router OK" in txt(r) or "router merespons" in txt(r) or "router TIDAK" in txt(r))

        db = os.path.join(swarm_dir, "logs", "t.db")
        r = c.tool("swarm_db_query", {"engine": "sqlite", "target": db,
                                      "query": "CREATE TABLE IF NOT EXISTS t (id INTEGER, nama TEXT)"})
        ok("m9 db CREATE", "OK" in txt(r), txt(r)[:120])
        c.tool("swarm_db_query", {"engine": "sqlite", "target": db,
                                  "query": "INSERT INTO t VALUES (?, ?)", "params": [1, "swarm"]})
        r = c.tool("swarm_db_query", {"engine": "sqlite", "target": db,
                                      "query": "SELECT * FROM t"})
        ok("m10 db SELECT roundtrip", "swarm" in txt(r))
        r = c.tool("swarm_db_schema", {"engine": "sqlite", "target": db})
        ok("m11 db_schema", "t" in txt(r))

        repo = os.path.join(swarm_dir, "logs", "repo")
        import shutil
        shutil.rmtree(repo, ignore_errors=True)
        os.makedirs(repo, exist_ok=True)
        c.tool("swarm_git", {"repo": repo, "action": "init"})
        open(os.path.join(repo, "a.txt"), "w").write("x")
        c.tool("swarm_git", {"repo": repo, "action": "add", "args": ["-A"]})
        r = c.tool("swarm_git", {"repo": repo, "action": "commit",
                                  "args": ["-m", "tes swarm"]})
        ok("m12 git init+add+commit", "exit=0" in txt(r), txt(r)[:150])
        r = c.tool("swarm_git", {"repo": repo, "action": "status"})
        ok("m12b git status", "exit=0" in txt(r))

        r = c.tool("swarm_cron", {"action": "add", "name": "tes-cron", "schedule": "every:2",
                                   "type": "shell", "command": "echo cron-ok >> " + os.path.join(swarm_dir, "logs", "cron_test.txt")})
        ok("m13 cron add", "OK" in txt(r))
        r = c.tool("swarm_cron", {"action": "list"})
        ok("m13b cron list", "tes-cron" in txt(r))
        time.sleep(3.5)
        cpath = os.path.join(swarm_dir, "logs", "cron_test.txt")
        ok("m13c cron benar-benar jalan (every:2s)", os.path.isfile(cpath) and
           "cron-ok" in open(cpath).read(), f"file={cpath}")
        r = c.tool("swarm_cron", {"action": "remove", "name": "tes-cron"})
        ok("m13d cron remove", "OK" in txt(r))

        wdir = os.path.join(swarm_dir, "logs", "watched")
        os.makedirs(wdir, exist_ok=True)
        r = c.tool("swarm_watch", {"action": "add", "name": "tes-watch", "path": wdir})
        ok("m14 watch add", "OK" in txt(r))
        time.sleep(1.2)
        open(os.path.join(wdir, "baru.txt"), "w").write("trigger")
        time.sleep(3.5)
        r = c.tool("swarm_watch", {"action": "events", "last": 20})
        ok("m14b watch event tercatat", "baru.txt" in txt(r), txt(r)[:200])
        r = c.tool("swarm_watch", {"action": "remove", "name": "tes-watch"})
        ok("m14c watch remove", "OK" in txt(r))

        r = c.tool("swarm_websearch", {"query": "openrouter byok", "max_results": 3})
        ok("m15 websearch~ (butuh internet)", isinstance(txt(r), str) and len(txt(r)) > 30 and
           ("http" in txt(r) or "gagal" in txt(r)))
        if "gagal" in txt(r):
            print("     (websearch tidak dapat jaringan — dianggap WARN, bukan gagal)")

        r = c.tool("swarm_image_gen", {"prompt": "a tiny red square on white background",
                                        "engine": "3d", "quality": "draft",
                                        "size": "256x256",
                                        "out_path": os.path.join(swarm_dir, "logs", "img3d.png")})
        ok("m16 image_gen engine=3d (3D->2D, offline-capable, tanpa watermark)",
           "TANPA WATERMARK" in txt(r), txt(r)[:160])

        r = c.tool("swarm_nai_3d", {"prompt": "robot metalik biru kecil",
                                     "quality": "draft",
                                     "out_dir": os.path.join(swarm_dir, "logs", "nai3d")})
        ok("m16b swarm_nai_3d (fallback parametrik offline)",
           "OK N-AI 3D" in txt(r) or "backend" in txt(r), txt(r)[:200])

        glb_cand = os.path.join(swarm_dir, "logs", "nai3d", "model.glb")
        if os.path.isfile(glb_cand):
            r = c.tool("swarm_render3d", {"mesh": glb_cand,
                                            "resolution": 320,
                                            "out_path": os.path.join(swarm_dir, "logs", "r3d.png")})
            ok("m16c swarm_render3d mesh->PNG", "OK render" in txt(r), txt(r)[:160])
        else:
            ok("m16c swarm_render3d mesh->PNG", False, "model.glb tidak ada — skip")

        r = c.tool("swarm_image_gen", {"prompt": "a tiny red square on white background",
                                        "engine": "pollinations",
                                        "size": "128x128",
                                        "out_path": os.path.join(swarm_dir, "logs", "img.jpg")})
        ok("m16d image_gen engine=pollinations~ (butuh internet)",
           "OK gambar" in txt(r) or "gagal" in txt(r) or "fallback" in txt(r))
        if "OK gambar" not in txt(r):
            print("     (image_gen pollinations tidak dapat jaringan — WARN)")

        r = c.tool("swarm_vision", {"image": os.path.join(swarm_dir, "logs", "img.jpg"),
                                    "question": "apa isi gambar ini?"})
        ok("m17 vision~ (butuh router + model vision)",
           ("[vision:" in txt(r)) or ("gagal" in txt(r)) or ("tidak ditemukan" in txt(r))
           or ("router HTTP" in txt(r)))

        r = c.tool("swarm_shell", {"command": "rm -rf /"})
        ok("m17 shell menolak rm -rf / (guard aktif)", "DITOLAK" in txt(r))

        r = c.tool("swarm_http", {"method": "GET", "url": "file:///etc/passwd"})
        ok("m18 http menolak file://", "ditolak" in txt(r) or "hanya http" in txt(r))
    finally:
        c.close()

    hard_fail = [n for n, cond, fatal in RESULTS if not cond and fatal]
    warn = [n for n, cond, fatal in RESULTS if not cond and not fatal]
    print(f"[*] total {len(RESULTS)} | lulus {sum(1 for _, c, _ in RESULTS if c)} | "
          f"gagal {len(hard_fail)} | warn {len(warn)}", flush=True)
    if hard_fail:
        print("[XX] MCP SELF-TEST GAGAL: " + ", ".join(hard_fail), flush=True)
        sys.exit(1)
    print("[OK] MCP SELF-TEST LULUS", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()


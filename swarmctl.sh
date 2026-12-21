#!/usr/bin/env bash
# swarmctl v2 — manajemen router + MCP kilo-swarm
set -u
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SELF_DIR/.env"
LOG_DIR="$SELF_DIR/logs"
PID_FILE="$SELF_DIR/router.pid"
PY="$SELF_DIR/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
mkdir -p "$LOG_DIR" 2>/dev/null

# muat .env (tanpa override env yang sudah ada)
_env() { grep -m1 "^$1=" "$ENV_FILE" 2>/dev/null | cut -d= -f2-; }
PORT="$(_env SWARM_PORT)"; PORT="${PORT:-8100}"
RKEY="$(_env SWARM_ROUTER_KEY)"
BASE="http://127.0.0.1:$PORT"
# v5.2: proxy pihak ke-3 di Windows/WSL jangan membajak call ke router lokal
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
AUTH=(-H "Authorization: Bearer $RKEY")

router_pid() { [ -f "$PID_FILE" ] && cat "$PID_FILE" 2>/dev/null; }

pid_is_router() {
  local pid="$1" cmd cwd
  [ -n "$pid" ] && [ -r "/proc/$pid/cmdline" ] || return 1
  cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)"
  [[ "$cmd" == *nvidia_key_router.py* ]] || return 1
  cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null)"
  [ "$cwd" = "$SELF_DIR" ] || [[ "$cmd" == *"$SELF_DIR/nvidia_key_router.py"* ]]
}

router_pids() {
  {
    router_pid
    ss -ltnp "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]\+' | cut -d= -f2
  } | sort -n -u | while read -r pid; do
    [ -n "$pid" ] && pid_is_router "$pid" && echo "$pid"
  done
}

is_up() { curl -fsS -m 3 "$BASE/health" >/dev/null 2>&1; }

start() {
  local pids
  pids=($(router_pids))
  if is_up; then
    [ "${#pids[@]}" -gt 0 ] || { echo "[XX] $BASE ditempati proses tidak dikenal"; return 1; }
    echo "${pids[0]}" > "$PID_FILE"
    echo "router sudah jalan (pid ${pids[0]})"; return 0
  fi
  if [ "${#pids[@]}" -gt 0 ]; then
    kill "${pids[@]}" 2>/dev/null || true
    for _ in $(seq 1 20); do ! is_up && break; sleep 0.25; done
  fi
  ! is_up || { echo "[XX] router lama tidak berhenti"; return 1; }
  rm -f "$PID_FILE"
  ( cd "$SELF_DIR" && nohup "$PY" "$SELF_DIR/nvidia_key_router.py" >> "$LOG_DIR/router.log" 2>&1 & echo $! > "$PID_FILE" )
  for _ in $(seq 1 20); do is_up && break; sleep 1; done
  if is_up; then
    pids=($(router_pids))
    [ "${#pids[@]}" -eq 0 ] || echo "${pids[0]}" > "$PID_FILE"
    echo "router jalan di $BASE (pid $(router_pid))"
  else echo "[XX] router gagal start — cek: tail -30 $LOG_DIR/router.log"; return 1; fi
}

stop() {
  local pids stopped=0
  pids=($(router_pids))
  if [ "${#pids[@]}" -eq 0 ]; then
    rm -f "$PID_FILE"
    if is_up; then echo "[XX] $BASE ditempati proses yang tidak dikenal"; return 1; fi
    echo "tidak ada proses router"; return 0
  fi
  kill "${pids[@]}" 2>/dev/null || true
  for _ in $(seq 1 40); do
    if ! is_up; then stopped=1; break; fi
    sleep 0.25
  done
  if [ "$stopped" = "1" ]; then
    rm -f "$PID_FILE"
    echo "router dihentikan (pid ${pids[*]})"; return 0
  fi
  echo "[XX] router tidak berhenti; restart dibatalkan"; return 1
}

status() {
  if ! is_up; then echo "router MATI — jalankan: $0 start"; return 1; fi
  curl -s "${AUTH[@]}" "$BASE/status" | "$PY" -c '
import json,sys
d=json.load(sys.stdin)
print("router OK | cap/key=", d.get("cap_per_key"), "| model:", d.get("models"))
for k in d.get("keys", []):
    cd=(" COOLDOWN %ss" % k["cooldown_s"]) if k["cooldown_s"]>0 else ""
    print("  %-26s idle=%-5s fly=%s total=%4s ok=%4s 429=%s 5xx=%s other=%s%s" % (
        k["key"], str(k["idle"]), k["in_flight"], k["total"], k["ok"],
        k["e429"], k["e5xx"], k["eother"], cd))
'
}

logs() { tail -n "${2:-50}" "$LOG_DIR/router.log" 2>/dev/null; }

doctor() {
  local bad=0
  echo "== swarmctl doctor =="
  if is_up; then echo "[OK] router hidup di $BASE"; else echo "[XX] router mati"; bad=1; fi
  [ -x "$SELF_DIR/.venv/bin/python" ] && echo "[OK] venv siap" || { echo "[XX] venv hilang"; bad=1; }
  if [ -f "$ENV_FILE" ]; then
    perms=$(stat -L -c %a "$ENV_FILE" 2>/dev/null)
    if [ "$perms" = "600" ]; then
      if [ -L "$ENV_FILE" ]; then
        echo "[OK] .env → symlink ke $(readlink -f "$ENV_FILE") (perm 600)"
      else
        echo "[OK] .env ada (perm $perms)"
      fi
    else
      echo "[!!] .env perm $perms (sebaiknya 600; di mount Windows/WSL chmod diabaikan — akses diatur ACL Windows)"
    fi
    nv=$(grep -cE "^SWARM_NV_KEY_[0-9]+=" "$ENV_FILE" || true)
    ork=$(grep -c "^SWARM_OR_KEY=" "$ENV_FILE" || true)
    echo "[OK] .env: $nv key NVIDIA + $ork key OpenRouter"
  else echo "[XX] .env tidak ada"; bad=1; fi
  KILORC="${KILO_CONFIG:-$HOME/.config/kilo/kilo.jsonc}"
  if [ -f "$KILORC" ]; then
    "$PY" - "$KILORC" "$SELF_DIR" <<'PYEOF'
import json,sys
sys.path.insert(0, sys.argv[2])
from patch_kilo_config import strip_jsonc
t = open(sys.argv[1], encoding="utf-8", errors="replace").read()
try:
    c = json.loads(strip_jsonc(t) or "{}")
    agents = c.get("agent", {}); servers = (c.get("mcp") or {}).get("servers", {})
    print(f"[OK] kilo.jsonc: {len(agents)} agent, {len(servers)} mcp "
          f"(swarm: {'ada' if 'swarm' in servers else 'TIDAK ADA'})")
    assert "swarm" in servers and len(agents) >= 10
    assert str(c.get("model", "")).startswith("swarm/")
except Exception as e:
    print(f"[XX] kilo.jsonc rusak: {e}"); sys.exit(1)
PYEOF
    [ $? -ne 0 ] && bad=1
  else echo "[!!] kilo.jsonc tidak di $KILORC (jalankan ulang installer)"; fi
  [ -f "$SELF_DIR/swarm_mcp.py" ] && echo "[OK] swarm_mcp.py ada" || { echo "[XX] swarm_mcp.py hilang"; bad=1; }
  command -v npx >/dev/null && echo "[OK] npx ada (MCP filesystem/memory/context7)" || echo "[!!] npx tidak ada"
  [ "$bad" = "0" ] && echo "== SEMUA SEHAT ==" || { echo "== ADA MASALAH — lihat di atas =="; return 1; }
}

one_test() {
  local model="$1"
  curl -s -m 120 "${AUTH[@]}" -H 'Content-Type: application/json' \
    "$BASE/v1/chat/completions" -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"balas satu kata: ok\"}],\"max_tokens\":16}" \
    | "$PY" -c 'import json,sys
try:
    d=json.load(sys.stdin)
    ch=d.get("choices")
    if ch: print("[OK] jawaban:", str(ch[0].get("message",{}).get("content",""))[:80])
    else: print("[XX]", json.dumps(d)[:200])
except Exception as e: print("[XX] parse:", e)'
}

test_router() {
  is_up || { echo "router mati — start dulu"; return 1; }
  echo "== tes router (1 chat kecil per alias) =="
  for a in swarm:main swarm:refine swarm:code swarm:heavy swarm:visual swarm:fast swarm:reason swarm:auto; do
    printf '%-14s ' "$a"; one_test "$a"; sleep 1
  done
  echo "== tes failover: cooldown NV 15s → harus jatuh ke OpenRouter =="
  curl -s -X POST "${AUTH[@]}" -H 'Content-Type: application/json' "$BASE/admin/cooldown" -d '{"provider":"nvidia","seconds":15}' >/dev/null
  printf '%-14s ' "swarm:code"; one_test "swarm:code"
  curl -s -X POST "${AUTH[@]}" "$BASE/admin/reset" >/dev/null
  echo "[OK] cooldown direset"
}

mcp_test() {
  echo "== tes MCP swarm-mcp (15 tool) =="
  SWARM_MCP_FILE="$SELF_DIR/swarm_mcp.py" \
  SWARM_VENV_PY="$PY" \
  SWARM_TEST_DIR="$SELF_DIR/logs/mcp_test" \
  SWARM_ROUTER_URL="$BASE" SWARM_ROUTER_KEY="$RKEY" \
  "$PY" "$SELF_DIR/selftest_mcp.py"
}

reset_keys() {
  curl -s -X POST "${AUTH[@]}" "$BASE/admin/reset" >/dev/null && echo "[OK] semua cooldown dibersihkan"
}

refresh() {
  curl -s -X POST "${AUTH[@]}" "$BASE/admin/refresh" | "$PY" -m json.tool
}

cooldown_all() { # arg1 detik, arg2 provider(optional)
  curl -s -X POST "${AUTH[@]}" -H 'Content-Type: application/json' "$BASE/admin/cooldown" \
    -d "{\"seconds\":${1:-30},\"provider\":\"${2:-all}\"}" | "$PY" -m json.tool
}

env_print() {
  grep -E "^SWARM_(PORT|DIR)=" "$ENV_FILE" 2>/dev/null | sed 's/^/export /'
  echo "export SWARM_ROUTER_KEY='$RKEY'"
}

usage() {
  cat <<'U'
swarmctl v2 — manajemen router & MCP kilo-swarm
  start            mulai router (nohup → logs/router.log)
  stop             hentikan router
  restart          stop + start
  status           dashboard per-key (idle/fly/total/429/5xx/cooldown)
  logs [N]         tail N baris log router (default 50)
  env              export env untuk shell: eval "$($0 env)" atau source <($0 env)
  doctor           cek: router, venv, .env, kilo.jsonc, MCP, npx
  test             1 chat kecil per alias + simulasi failover ke OpenRouter
  mcp-test         self-test 15 tool MCP (shell, file, db, git, cron, watch, ...)
  selftest         test_router + mcp_test sekaligus
  reset            bersihkan semua cooldown key
  refresh          tarik ulang daftar model live dari NVIDIA & OpenRouter
  cooldown S [P]   paksa cooldown S detik (provider: nvidia|openrouter|all)
U
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  restart) stop && sleep 1 && start ;;
  status) status ;;
  logs) logs "$@" ;;
  env) env_print ;;
  doctor) doctor ;;
  test) test_router ;;
  mcp-test) mcp_test ;;
  selftest) test_router && mcp_test ;;
  reset) reset_keys ;;
  refresh) refresh ;;
  cooldown) cooldown_all "${2:-30}" "${3:-all}" ;;
  *) usage ;;
esac


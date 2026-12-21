#!/usr/bin/env bash
# install_nai.sh — upgrade N-AI v5 ke instalasi kilo-swarm yang sudah ada.
# Yang dibawa: router v5 (alias N_ai + vision-aware + auto-continue), mesin 3D
# nai_3d.py (multi-backend + concept-image-first), swarm_image_gen 3D->2D,
# swarm_vision dengan fallback Ollama, config kilo SATU model N_ai.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PY=python3
if [[ -x .venv/bin/python ]]; then
    PY=.venv/bin/python
    echo "[*] memakai venv: $PY"
fi

echo "[1] Install/cek dependensi (termasuk matplotlib utk render offline)..."
$PY -m pip install -q -r requirements.txt matplotlib fast_simplification 2>/dev/null \
  || $PY -m pip install -q -r requirements.txt matplotlib || true

echo "[2] Kompilasi cek semua file inti..."
$PY -m py_compile nvidia_key_router.py swarm_mcp.py swarm_extra_tools.py \
    nai_3d.py patch_kilo_config.py quota_scheduler.py selftest_mcp.py
echo "    OK"

echo "[3] Self-test mesin 3D offline (parametrik + render fallback)..."
SWARM_DIR="$ROOT_DIR" $PY nai_3d.py --selftest

echo "[4] Restart router (swarmctl)..."
if [[ -x ./swarmctl.sh ]]; then
    ./swarmctl.sh stop >/dev/null 2>&1 || true
    ./swarmctl.sh start || echo "    (start router manual bila gagal — cek .env)"
    ./swarmctl.sh doctor || true
else
    echo "    swarmctl.sh tidak ada — jalankan router manual: $PY nvidia_key_router.py &"
fi

echo "[5] Tulis config kilo — SATU model N_ai di picker..."
CFG="${KILO_CONFIG:-$HOME/.config/kilo/kilo.jsonc}"
if [[ -x .venv/bin/python ]]; then
    VENVPY="$ROOT_DIR/.venv/bin/python"
else
    VENVPY="$PY"
fi
$PY patch_kilo_config.py --config "$CFG" --swarm-dir "$ROOT_DIR" \
    --venv-python "$VENVPY" --autoapprove 1 ${CONTEXT7:+--context7 1}

echo "[6] Self-test MCP (router harus jalan)..."
SWARM_ROUTER_URL="${SWARM_ROUTER_URL:-http://127.0.0.1:8100}" \
    $PY selftest_mcp.py || echo "    (selftest MCP non-fatal bila router belum stabil)"

echo
echo "[OK] Upgrade N-AI v5 selesai. Restart Kilo CLI/VS Code supaya config kebaca."
echo "     Pilihan model di kilo sekarang: N-AI (N_ai) — satu-satunya."
echo "     Uji cepat:"
echo "       python3 nai_3d.py --selftest          # mesin 3D offline"
echo "       python3 nai_3d.py --prompt 'robot merah'   # generate 3D + render"
echo "     Upgrade kualitas 3D selanjutnya (GRATIS, kelas riset — butuh GPU):"
echo "       docs/N_AI_UPGRADE.md  → bagian 'Backend lokal TRELLIS / Hunyuan3D'"

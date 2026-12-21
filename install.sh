#!/usr/bin/env bash
# install.sh — setup cepat kilo-swarm di mesin baru (portable, tidak hardcode path)
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "[*] Membuat virtual environment .venv..."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip >/dev/null
pip install -r requirements.txt

if [[ ! -f .env ]]; then
    cp .env.example .env
    # generate router key
    KEY=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")
    sed -i "s|^SWARM_ROUTER_KEY=.*|SWARM_ROUTER_KEY=$KEY|" .env
    chmod 600 .env
    echo "[*] .env dibuat dengan SWARM_ROUTER_KEY acak. EDIT .env dan isi SWARM_NV_KEY_1..5, SWARM_OR_KEY."
else
    echo "[*] .env sudah ada, dilewatkan."
fi

mkdir -p logs models images

echo "[*] Selesai. Selanjutnya:"
echo "  1. Edit .env (wajib: SWARM_NV_KEY_1..5, SWARM_OR_KEY)"
echo "  2. Jalankan: ./swarmctl.sh start && ./swarmctl.sh doctor && ./swarmctl.sh test"
echo "  3. (opsional) Konfigurasi Kilo: python3 patch_kilo_config.py --config ~/.config/kilo/kilo.jsonc --swarm-dir $ROOT_DIR --venv-python $ROOT_DIR/.venv/bin/python"

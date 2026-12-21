#!/usr/bin/env bash
# setup_triposr.sh — siapkan backend "tripo_sr" (TripoSR lokal, CPU/GPU, offline).
# Dipakai oleh nai_3d.py sebagai fallback neural TANPA key/GPU sebelum parametrik.
# Sekali jalan: buat venv terisolasi + klon repo + unduh bobot (±1.6 GB) + stamp .ready.
set -euo pipefail

TRIPOSR_DIR="${SWARM_TRIPOSR_DIR:-$HOME/kilo-swarm-triposr}"
mkdir -p "$TRIPOSR_DIR"
cd "$TRIPOSR_DIR"

PY=python3
if ! $PY -c "import sys; sys.exit(0 if sys.version_info >= (3,9) and sys.version_info < (3,13) else 1)" 2>/dev/null; then
  echo "[setup] python3.9-3.12 disarankan (roda torch CPU stabil); lanjut dengan $PY"
fi

# 1) venv terisolasi (tidak menyentuh .venv utama kilo-swarm)
if [ ! -x venv/bin/python ]; then
  $PY -m venv venv
fi
./venv/bin/pip install --upgrade pip -q

# 2) dependensi inti (torch CPU ringan; ganti sendiri bila ada CUDA)
if [ -f /proc/driver/nvidia/version ]; then
  ./venv/bin/pip install torch torchvision timm einops omegaconf transformers==4.46.3 \
    scikit-image trimesh pillow huggingface_hub safetensors
else
  ./venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
  ./venv/bin/pip install timm einops omegaconf transformers==4.46.3 scikit-image \
    trimesh pillow huggingface_hub safetensors
fi

# 3) klon repo TripoSR (kode saja, bobot di-cache HF)
if [ ! -d TripoSR ]; then
  git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR.git
fi

# 4) prefetch bobot (mmap saat runtime — RAM aman ±2 GB)
./venv/bin/python - <<'EOF'
from huggingface_hub import hf_hub_download
import os
for f in ("model.ckpt", "config.yaml"):
    p = hf_hub_download("stabilityai/TripoSR", f)
    print("ok", f, os.path.getsize(p) // 1048576, "MB")
EOF

# 5) uji jalan sekali (gambar contoh bawaan repo)
./venv/bin/python "$(dirname "$0")/tripo_sr_worker.py" \
  --image TripoSR/examples/chair-1.jpg --out "$TRIPOSR_DIR/selftest.glb" \
  --repo "$TRIPOSR_DIR/TripoSR" --res 128 || { echo "[setup] selftest GAGAL"; exit 1; }

date +%s > "$TRIPOSR_DIR/.ready"
echo "[setup] SELESAI — backend tripo_sr siap. Set SWARM_TRIPOSR_DIR=$TRIPOSR_DIR"

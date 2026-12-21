#!/usr/bin/env python3
"""
Kaggle GPU Tool for swarm - Run TripoSR/TRELLIS.2 on Kaggle GPU via API
Usage: swarm_kaggle {action: "generate", prompt: "...", image: "...", model: "triposr|trellis2"}
"""

import json
import os
import subprocess
import time
import uuid
from pathlib import Path

KAGGLE_KEY = os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY")
KAGGLE_USERNAME = os.environ.get("KAGGLE_USERNAME", "eniyang")

if not KAGGLE_KEY:
    print("KAGGLE_API_TOKEN not set")
    exit(1)

def kaggle_cmd(args, env=None):
    """Run kaggle CLI with auth"""
    e = os.environ.copy()
    e["KAGGLE_API_TOKEN"] = KAGGLE_KEY
    if env:
        e.update(env)
    result = subprocess.run(["kaggle"] + args, capture_output=True, text=True, env=e)
    return result.returncode, result.stdout, result.stderr

def create_dataset(image_path, dataset_name="dragon-reference-3d"):
    """Create or update Kaggle dataset with reference image"""
    tmp_dir = f"/tmp/kaggle_dataset_{uuid.uuid4().hex[:8]}"
    os.makedirs(tmp_dir, exist_ok=True)
    
    # Copy image
    import shutil
    shutil.copy2(image_path, f"{tmp_dir}/concept.png")
    
    # Create metadata
    meta = {
        "title": dataset_name,
        "id": f"{KAGGLE_USERNAME}/{dataset_name}",
        "licenses": [{"name": "CC0-1.0"}]
    }
    with open(f"{tmp_dir}/dataset-metadata.json", "w") as f:
        json.dump(meta, f)
    
    # Create or version dataset
    code, out, err = kaggle_cmd(["datasets", "status", f"{KAGGLE_USERNAME}/{dataset_name}"])
    if code == 0:
        code, out, err = kaggle_cmd(["datasets", "version", "-p", tmp_dir, "-m", "Updated reference"])
    else:
        code, out, err = kaggle_cmd(["datasets", "create", "-p", tmp_dir, "--public"])
    
    return code == 0

def push_kernel(kernel_type="triposr"):
    """Push notebook to Kaggle"""
    kernel_slug = f"{kernel_type}-dragon-3d"
    kernel_dir = f"/tmp/kaggle_kernel_{kernel_slug}"
    os.makedirs(kernel_dir, exist_ok=True)
    
    # Select notebook
    if kernel_type == "trellis2":
        src = "/mnt/DATA/sendiri/Making-Ai/AI-swarm/kaggle_trellis2.ipynb"
    else:
        src = "/mnt/DATA/sendiri/Making-Ai/AI-swarm/kaggle_triposr.ipynb"
    
    import shutil
    shutil.copy2(src, f"{kernel_dir}/{kernel_slug}.ipynb")
    
    # Kernel metadata
    meta = {
        "id": f"{KAGGLE_USERNAME}/{kernel_slug}",
        "title": f"{kernel_type.upper()}-Dragon-3D",
        "code_file": f"{kernel_slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{KAGGLE_USERNAME}/dragon-reference-3d"],
        "kernel_sources": [],
        "competition_sources": []
    }
    with open(f"{kernel_dir}/kernel-metadata.json", "w") as f:
        json.dump(meta, f)
    
    code, out, err = kaggle_cmd(["kernels", "push", "-p", kernel_dir, "--accelerator", "NvidiaTeslaT4"])
    return code == 0, kernel_slug

def run_kernel(kernel_slug, timeout=3600):
    """Run kernel and wait for completion"""
    code, out, err = kaggle_cmd(["kernels", "run", f"{KAGGLE_USERNAME}/{kernel_slug}", "--timeout", str(timeout)])
    if code != 0:
        return False, err
    
    # Poll status
    for _ in range(timeout // 30):
        time.sleep(30)
        code, out, err = kaggle_cmd(["kernels", "status", f"{KAGGLE_USERNAME}/{kernel_slug}"])
        if "complete" in out.lower():
            return True, None
        if "error" in out.lower() or "failed" in out.lower():
            return False, out
    return False, "Timeout"

def download_output(kernel_slug, output_path):
    """Download generated GLB"""
    tmp_out = f"/tmp/kaggle_out_{uuid.uuid4().hex[:8]}"
    os.makedirs(tmp_out, exist_ok=True)
    
    code, out, err = kaggle_cmd(["kernels", "output", f"{KAGGLE_USERNAME}/{kernel_slug}", "-p", tmp_out, "--force"])
    if code != 0:
        return False
    
    # Find GLB
    for glb in Path(tmp_out).rglob("*.glb"):
        shutil.copy2(glb, output_path)
        return True
    return False

def delete_kernel(kernel_slug):
    """Clean up kernel"""
    kaggle_cmd(["kernels", "delete", f"{KAGGLE_USERNAME}/{kernel_slug}", "--yes"])

def generate(action_params):
    """Main entry point for tool"""
    action = action_params.get("action", "generate")
    
    if action == "generate":
        prompt = action_params.get("prompt", "")
        image = action_params.get("image", "")
        model = action_params.get("model", "triposr")  # triposr or trellis2
        output = action_params.get("output", f"models/dragon_kaggle_{model}.glb")
        
        if not image:
            return {"error": "image parameter required (path to reference image)"}
        if not os.path.isfile(image):
            return {"error": f"image not found: {image}"}
        
        print(f"[Kaggle] Creating dataset with {image}...")
        if not create_dataset(image):
            return {"error": "Failed to create dataset"}
        
        print(f"[Kaggle] Pushing {model} kernel...")
        ok, kernel_slug = push_kernel(model)
        if not ok:
            return {"error": "Failed to push kernel"}
        
        print(f"[Kaggle] Running kernel {kernel_slug}...")
        ok, err = run_kernel(kernel_slug)
        if not ok:
            delete_kernel(kernel_slug)
            return {"error": f"Kernel failed: {err}"}
        
        print(f"[Kaggle] Downloading output...")
        if not download_output(kernel_slug, output):
            delete_kernel(kernel_slug)
            return {"error": "No GLB output found"}
        
        delete_kernel(kernel_slug)
        return {"success": True, "glb": output, "kernel": kernel_slug}
    
    elif action == "status":
        kernel_slug = action_params.get("kernel")
        code, out, err = kaggle_cmd(["kernels", "status", f"{KAGGLE_USERNAME}/{kernel_slug}"])
        return {"status": out.strip()}
    
    return {"error": f"Unknown action: {action}"}

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        params = json.loads(sys.argv[1])
    else:
        params = {"action": "generate", "model": "triposr", "image": "models/dragon_east_final2/concept.png"}
    
    result = generate(params)
    print(json.dumps(result, ensure_ascii=False))

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tripo_sr_worker.py — worker TripoSR lokal (CPU/GPU, offline, gratis).

Dipanggil oleh nai_3d.py (backend "tripo_sr") lewat subprocess dengan venv
terpisah yang dibuat ./setup_triposr.sh. Input: satu gambar (konsep/ref);
output: mesh GLB dgn vertex colors — jaringan saraf image-to-3D ASLI
(StabilityAI/TripoSR), bukan primitif.

Jalur CPU tanpa CUDA: torchmcubes (ekstensi CUDA) diganti fungsi marching
cubes skimage; modul rembg/imageio yang tidak terpakai di-stub supaya
import tsr tetap jalan (latar seragam dihapus via threshold batas-xfbordes).

CLI:
    python3 tripo_sr_worker.py --image ref.png --out model.glb \
        --repo /path/ke/TripoSR [--res 160] [--fg-ratio 0.85]
"""
import argparse
import os
import sys
import time


def _install_compat_patches(have_rembg):
    """Patch ringan agar repo TripoSR jalan di CPU tanpa rembg/torchmcubes CUDA."""
    import types
    for name in ("imageio", "rembg"):
        if name == "rembg" and have_rembg:
            continue  # punya rembg asli — jangan di-stub
        if name not in sys.modules and _import_ok(name) is None:
            sys.modules[name] = types.ModuleType(name)
    # torchmcubes: pakai skimage.measure.marching_cubes
    if _import_ok("torchmcubes") is None:
        import numpy as _np
        import torch as _torch
        from skimage import measure as _skm
        _tm = types.ModuleType("torchmcubes")

        def _marching_cubes(level, threshold=0.0):
            lev = level.detach().cpu().numpy()
            verts, faces, _, _ = _skm.marching_cubes(lev, float(threshold))
            # balik urutan kolom: helper tsr menukar [2,1,0] sesudahnya
            v = _torch.from_numpy(verts[:, ::-1].copy()).float()
            f = _torch.from_numpy(faces.astype(_np.int64))
            return v, f

        _tm.marching_cubes = _marching_cubes
        sys.modules["torchmcubes"] = _tm


def _import_ok(name):
    try:
        __import__(name)
        return sys.modules[name]
    except Exception:
        return None


def _have_rembg():
    try:
        import rembg  # noqa: F401
        return True
    except Exception:
        return False


def prep_threshold(src, dst, fg_ratio=0.85):
    """Tanpa rembg: latar dideteksi dgn LOKAL-median (median filter jendela
    besar) — robust utk latar gradien/vinyet, tidak hanya latar datar.
    Subyek = residu terhadap latar lokal; bbox subyek ditempatkan di kanvas
    abu 0.5 dgn fg-ratio. Fallback latar-rata bila mask hampir kosong."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    im = Image.open(src).convert("RGB")
    small = im.copy()
    small.thumbnail((320, 320))            # mask dihitung di resolusi rendah
    a_small = np.asarray(small).astype(np.float32) / 255.0
    bg_local = np.stack([ndimage.median_filter(a_small[:, :, c], size=21)
                         for c in range(3)], axis=2)
    d_small = np.linalg.norm(a_small - bg_local, axis=2)
    mask_small = d_small > 0.16
    if mask_small.mean() < 0.02:           # fallback: jarak ke latar rata
        border = np.concatenate([a_small[0], a_small[-1], a_small[:, 0],
                                 a_small[:, -1]]).reshape(-1, 3)
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(a_small - bg, axis=2)
        mask_small = dist > 0.13
        if mask_small.mean() < 0.02:
            mask_small = dist > max(dist.max() * 0.5, 0.05)
    # skala mask ke resolusi asli
    a = np.asarray(im).astype(np.float32) / 255.0
    mask = np.asarray(Image.fromarray((mask_small * 255).astype(np.uint8))
                      .resize(im.size, Image.BILINEAR)) > 127
    # perluas mask sedikit supaya tepi subyek tidak terpotong
    mask = ndimage.binary_dilation(mask, iterations=3)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    fg = a[y0:y1, x0:x1].copy()
    m = mask[y0:y1, x0:x1][:, :, None]
    # piksel non-mask di dalam bbox diblank abu 0.5 -> ring/halo/dekorasi latar hilang
    fg = fg * m + 0.5 * (1.0 - m)
    side = int(max(fg.shape[0], fg.shape[1]) / fg_ratio)
    canvas = np.full((side, side, 3), 0.5, dtype=np.float32)
    oy = (side - fg.shape[0]) // 2
    ox = (side - fg.shape[1]) // 2
    canvas[oy:oy + fg.shape[0], ox:ox + fg.shape[1]] = fg
    Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8)).save(dst)
    return dst


def prep_rembg(src, dst, fg_ratio=0.85):
    """Dengan rembg: hapus latar apa pun, komposit abu 0.5 (jalur resmi run.py)."""
    import numpy as np
    from PIL import Image
    from tsr.utils import resize_foreground
    import rembg
    session = rembg.new_session()
    image = rembg.remove(Image.open(src), session=session)
    image = resize_foreground(image, fg_ratio)
    a = np.array(image).astype(np.float32) / 255.0
    a = a[:, :, :3] * a[:, :, 3:4] + (1 - a[:, :, 3:4]) * 0.5
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(dst)
    return dst


def main():
    ap = argparse.ArgumentParser(description="TripoSR worker (image -> GLB)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", required=True, help="direktori repo TripoSR")
    ap.add_argument("--res", type=int, default=int(os.environ.get("SWARM_TRIPOSR_RES", "160")))
    ap.add_argument("--fg-ratio", type=float, default=0.85)
    ap.add_argument("--steps", type=int, default=0, help="0 = default model")
    args = ap.parse_args()

    have_rembg = _have_rembg()
    _install_compat_patches(have_rembg)
    sys.path.insert(0, os.path.abspath(args.repo))

    t0 = time.time()
    try:
        if have_rembg:
            prep = prep_rembg(args.image, args.image + ".prep.png", args.fg_ratio)
        else:
            prep = prep_threshold(args.image, args.image + ".prep.png", args.fg_ratio)
    except Exception as e:
        print("[prep] gagal (%s: %s) — pakai gambar asli" % (type(e).__name__, e), flush=True)
        prep = args.image
    print("[prep] %.1fs -> %s" % (time.time() - t0, prep), flush=True)

    import torch
    from omegaconf import OmegaConf
    from huggingface_hub import hf_hub_download
    from tsr.system import TSR

    torch.set_num_threads(max(2, os.cpu_count() or 2))
    t1 = time.time()
    cfg = OmegaConf.load(hf_hub_download("stabilityai/TripoSR", "config.yaml"))
    OmegaConf.resolve(cfg)
    model = TSR(cfg)
    ckpt = torch.load(hf_hub_download("stabilityai/TripoSR", "model.ckpt"),
                      map_location="cpu", mmap=True)
    model.load_state_dict(ckpt)
    del ckpt
    model.renderer.set_chunk_size(8192)
    model.to("cpu").eval()
    print("[model] %.1fs" % (time.time() - t1), flush=True)

    from PIL import Image
    t2 = time.time()
    image = Image.open(prep).convert("RGB")
    with torch.no_grad():
        scene_codes = model([image], device="cpu")
    print("[encode] %.1fs" % (time.time() - t2), flush=True)

    t3 = time.time()
    meshes = model.extract_mesh(scene_codes, True, resolution=max(64, args.res))
    mesh = meshes[0]
    try:
        if mesh.volume < 0:
            mesh.invert()
    except Exception:
        pass
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    mesh.export(args.out)
    print("[mesh] %.1fs" % (time.time() - t3), flush=True)

    import trimesh
    m = trimesh.load(args.out, force="mesh", process=False)
    print("[RESULT] verts=%d faces=%d watertight=%s size_kb=%d total=%.1fs" % (
        len(m.vertices), len(m.faces), m.is_watertight,
        os.path.getsize(args.out) // 1024, time.time() - t0), flush=True)
    return 0 if os.path.isfile(args.out) else 1


if __name__ == "__main__":
    sys.exit(main())

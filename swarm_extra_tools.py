"""swarm_extra_tools.py — 4 tool tambahan untuk kilo-swarm (swarm_mcp.py):

  swarm_mesh        : 3D modeling konstruktif via trimesh (buat primitif, konversi
                      format, info, transform, merge, boolean union/subtract/intersect)
  swarm_blender    : jalankan Blender headless (script bpy custom ATAU preset:
                      render_image / material_color / subdivide)
  swarm_image_proc  : image processing deterministik dengan Pillow + OpenCV
                      (resize, crop, edges, threshold, watermark, convert, dll) — 0 token LLM
  swarm_3d_gen     : text/image -> model 3D via API (Tripo / 3DAIStudio / Meshy)

CARA INTEGRASI
  1. Letakkan file ini satu folder dengan swarm_mcp.py (mis. folder swarm kamu).
  2. Di swarm_mcp.py, SETELAH baris `TOOL_MAP = {name: (schema, fn) ...}` tambahkan:
       try:
           from swarm_extra_tools import TOOLS_EXTRA
           TOOLS = TOOLS + TOOLS_EXTRA
           TOOL_MAP.update({n: (s, f) for n, _d, s, f in TOOLS_EXTRA})
       except Exception as _e:
           _err("swarm_extra_tools gagal dimuat: %r" % _e)
  3. Restart MCP (Kilo Code reload / swarmctl restart).

DEPENDENSI (per tool, opsional — modul tetap bisa dimuat walau ada yang kurang):
  pip install trimesh numpy scipy pillow opencv-python
  pip install manifold3d        # hanya untuk action "boolean" swarm_mesh
  Blender di PATH atau env SWARM_BLENDER_BIN   # untuk swarm_blender

ENV TAMBUHAN:
  SWARM_TRIPO_KEY        # API key Tripo (openapi.tripo3d.ai) — free 200 kredit/bln
  SWARM_3DAISTUDIO_KEY   # API key 3dai.studio (agregator Tripo, kredit murah)
  SWARM_MESHY_KEY        # API key Meshy (API butuh plan Pro)

CATATAN AKURASI (Des 2026):
  - Tripo: POST /v3/generation/text-to-model sesuai docs resmi; path polling tidak
    dipublikasikan lengkap di halaman yang dibaca, jumat tool mencoba beberapa
    kandidat path (v3/task/{id} dll). Kalau 404, cek platform.tripo3d.ai/api-reference.
  - Meshy endpoint terverifikasi dari docs.meshy.ai (v2) — tapi API hanya utk plan Pro.
  - 3DAIStudio endpoint terverifikasi penuh (create + poll + asset_url).
"""

import glob
import json
import os
import re
import subprocess
import sys
import time

SWARM_DIR = os.environ.get("SWARM_DIR") or os.path.dirname(os.path.abspath(__file__))
_SYS_PREFIXES = ("/etc/", "/boot/", "/usr/", "/bin/", "/sbin/", "/lib", "/lib64/",
                 "/proc/", "/sys/", "/dev/", "/root/")


def _nai():
    """Muat mesin N-AI 3D (nai_3d.py) — cari di SWARM_DIR lalu di folder file ini."""
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(SWARM_DIR, "nai_3d.py"), os.path.join(here, "nai_3d.py")):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("nai_3d", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError("nai_3d.py tidak ditemukan di %s maupun %s" % (SWARM_DIR, here))


def _load_dotenv_keys():
    """Baca $SWARM_DIR/.env utk kunci opsional tool 3D (menang hanya bila env belum ada)."""
    try:
        p = os.path.join(SWARM_DIR, ".env")
        if not os.path.isfile(p):
            return
        wanted = {}
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            wanted[k.strip()] = v.strip().strip('"').strip("'")
        # Load all known GPU/3D keys
        for k in ("SWARM_BLENDER_BIN", "SWARM_TRIPO_KEY",
                  "SWARM_3DAISTUDIO_KEY", "SWARM_MESHY_KEY",
                  "SWARM_NV_KEY", "SWARM_HF_TOKEN"):
            v = wanted.get(k)
            if v and not os.environ.get(k):
                os.environ[k] = v
        # Also load numbered variants: SWARM_NV_KEY_1..N, SWARM_HF_TOKEN_1..N
        for i in range(1, 65):
            for prefix in ("SWARM_NV_KEY", "SWARM_HF_TOKEN"):
                key = f"{prefix}_{i}"
                v = wanted.get(key)
                if v and not os.environ.get(key):
                    os.environ[key] = v
    except Exception:
        pass


_load_dotenv_keys()


def _norm(p):
    p = str(p or "").strip()
    if not p:
        return ""
    p = os.path.expanduser(p)
    if not os.path.isabs(p):
        p = os.path.join(SWARM_DIR, p)
    return os.path.abspath(p)


def _safe(p):
    p = _norm(p)
    if not p or p.startswith(_SYS_PREFIXES):
        return None
    return p


def _http_raw(method, url, headers=None, json_body=None, data=None, timeout=180.0):
    import urllib.request
    import urllib.error
    req = urllib.request.Request(url, method=str(method).upper())
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    body = None
    if json_body is not None:
        body = json.dumps(json_body).encode()
        req.add_header("Content-Type", "application/json")
    elif data is not None:
        body = data
    try:
        with urllib.request.urlopen(req, body, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        return 0, str(e).encode()


def _walk(obj, fn):
    if isinstance(obj, dict):
        for k, v in obj.items():
            fn(k, v)
            _walk(v, fn)
    elif isinstance(obj, list):
        for it in obj:
            _walk(it, fn)


# ------------------------------------------------------------------ swarm_mesh
def _mesh_load(path):
    import trimesh
    m = trimesh.load(path, process=False)
    if isinstance(m, trimesh.Scene):
        geoms = [g for g in m.geometry.values() if hasattr(g, "faces")]
        m = trimesh.util.concatenate(geoms) if geoms else None
    if m is None or not hasattr(m, "faces"):
        raise ValueError("file tidak berisi mesh: " + path)
    return m


def _mesh_export(m, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    m.export(out)
    return out


def t_swarm_mesh(a):
    action = str(a.get("action") or "create").lower()
    try:
        import trimesh
    except Exception as e:
        return "trimesh belum terpasang: pip install trimesh numpy scipy (%s)" % e

    out = _safe(a.get("out_path") or os.path.join("models", "mesh_%d" % int(time.time())))
    if out is None:
        return "DITOLAK: path output terlindungi"
    if "." not in os.path.basename(out):
        out += "." + str(a.get("format") or "glb").lower()

    try:
        if action == "create":
            shape = str(a.get("shape") or "box").lower()
            r = float(a.get("radius") or 1.0)
            if shape == "box":
                m = trimesh.creation.box(extents=a.get("extents", [1.0, 1.0, 1.0]))
            elif shape == "icosphere":
                m = trimesh.creation.icosphere(subdivisions=int(a.get("subdivisions") or 3), radius=r)
            elif shape == "sphere":
                m = trimesh.creation.icosphere(subdivisions=int(a.get("subdivisions") or 4), radius=r)
            elif shape == "cylinder":
                m = trimesh.creation.cylinder(radius=r, height=float(a.get("height") or 2.0),
                                              sections=int(a.get("sections") or 32))
            elif shape == "cone":
                m = trimesh.creation.cone(radius=r, height=float(a.get("height") or 2.0),
                                           sections=int(a.get("sections") or 32))
            elif shape == "torus":
                m = trimesh.creation.torus(major_radius=float(a.get("major_radius") or 1.0),
                                           minor_radius=float(a.get("minor_radius") or 0.35),
                                           major_sections=int(a.get("major_sections") or 40),
                                           minor_sections=int(a.get("minor_sections") or 20))
            elif shape == "capsule":
                m = trimesh.creation.capsule(radius=float(a.get("radius") or 0.5),
                                            height=float(a.get("height") or 1.5))
            else:
                return "shape tidak dikenal: box|icosphere|sphere|cylinder|cone|torus|capsule"
            _mesh_export(m, out)
            return ("OK dibuat %s → %s | v=%d f=%d watertight=%s" %
                    (shape, out, len(m.vertices), len(m.faces), m.is_watertight))

        if action == "info":
            p = _safe(a.get("in_path") or a.get("path"))
            if not p or not os.path.isfile(p):
                return "file mesh tidak ditemukan: %s" % (a.get("in_path") or a.get("path"))
            m = _mesh_load(p)
            return ("mesh %s | v=%d f=%d watertight=%s volume=%.3f bounds=%s" %
                    (p, len(m.vertices), len(m.faces), m.is_watertight,
                     float(m.volume), [round(x, 3) for x in m.bounds.flatten().tolist()]))

        if action == "convert":
            p = _safe(a.get("in_path"))
            if not p or not os.path.isfile(p):
                return "file mesh tidak ditemukan: %s" % a.get("in_path")
            _mesh_export(_mesh_load(p), out)
            return "OK konversi %s → %s" % (p, out)

        if action == "transform":
            p = _safe(a.get("in_path"))
            if not p or not os.path.isfile(p):
                return "file mesh tidak ditemukan: %s" % a.get("in_path")
            m = _mesh_load(p)
            tr_ = a.get("translate")
            if tr_:
                m.apply_translation([float(x) for x in tr_])
            rot = a.get("rotate_deg")
            if rot:
                m.apply_euler([float(x) for x in rot])
            sc = a.get("scale")
            if sc:
                if isinstance(sc, (int, float)):
                    m.apply_scale(float(sc))
                else:
                    m.apply_scale([float(x) for x in sc])
            _mesh_export(m, out)
            return "OK transform → %s" % out

        if action == "merge":
            paths = a.get("paths") or []
            if isinstance(paths, str):
                paths = [x.strip() for x in paths.split(",") if x.strip()]
            if not paths and a.get("in_path"):
                paths = [a.get("in_path")]
            if not paths:
                return "parameter paths (list) atau in_path wajib"
            meshes = []
            for x in paths:
                px = _safe(x)
                if not px or not os.path.isfile(px):
                    return "file mesh tidak ditemukan: %s" % x
                meshes.append(_mesh_load(px))
            _mesh_export(trimesh.util.concatenate(meshes), out)
            return "OK merge %d mesh → %s" % (len(meshes), out)

        if action == "boolean":
            pa, pb = _safe(a.get("in_path")), _safe(a.get("in_path_b"))
            if not pa or not pb or not os.path.isfile(pa) or not os.path.isfile(pb):
                return "in_path dan in_path_b wajib berupa file mesh yang ada"
            op = str(a.get("op") or "union").lower()
            try:
                ma, mb = _mesh_load(pa), _mesh_load(pb)
                if op == "union":
                    m = trimesh.boolean.union([ma, mb])
                elif op in ("subtract", "difference"):
                    m = trimesh.boolean.difference([ma, mb])
                elif op == "intersect":
                    m = trimesh.boolean.intersection([ma, mb])
                else:
                    return "op tidak dikenal: union|subtract|intersect"
            except Exception as e:
                return ("boolean gagal (%s) — pasang dulu: pip install manifold3d" %
                        type(e).__name__)
            _mesh_export(m, out)
            return "OK boolean %s → %s" % (op, out)

        return "action tidak dikenal: create|info|convert|transform|merge|boolean"
    except Exception as e:
        return "gagal: %s: %s" % (type(e).__name__, e)


# ---------------------------------------------------------- swarm_image_proc
def t_swarm_image_proc(a):
    p = _safe(a.get("image") or a.get("in_path"))
    if not p or not os.path.isfile(p):
        return "file gambar tidak ditemukan: %s" % (a.get("image") or a.get("in_path"))
    op = str(a.get("op") or a.get("action") or "info").lower()
    try:
        from PIL import Image, ImageEnhance, ImageFilter, ImageDraw
    except Exception as e:
        return "Pillow belum terpasang: pip install pillow (%s)" % e
    try:
        im = Image.open(p)
        if op == "info":
            return "gambar %s | mode=%s size=%dx%d format=%s" % (p, im.mode, im.size[0], im.size[1], im.format)
        ext_out = str(a.get("format") or os.path.splitext(p)[1].lstrip(".") or "png").lower()
        out = _safe(a.get("out_path") or os.path.join("images", "proc_%d.%s" % (int(time.time()), ext_out)))
        if out is None:
            return "DITOLAK: path output terlindungi"
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

        if op == "resize":
            im = im.resize((int(a.get("width") or 1024), int(a.get("height") or 1024)))
        elif op == "thumbnail":
            im.thumbnail((int(a.get("max") or 512), int(a.get("max") or 512)))
        elif op == "crop":
            x, y = int(a.get("x") or 0), int(a.get("y") or 0)
            w, h = int(a.get("width") or im.size[0]), int(a.get("height") or im.size[1])
            im = im.crop((x, y, x + w, y + h))
        elif op == "rotate":
            im = im.rotate(float(a.get("angle") or 90), expand=bool(a.get("expand", True)))
        elif op == "flip":
            im = im.transpose(Image.FLIP_LEFT_RIGHT if str(a.get("mode") or "h") == "h" else Image.FLIP_TOP_BOTTOM)
        elif op == "grayscale":
            im = im.convert("L")
        elif op == "brightness":
            im = ImageEnhance.Brightness(im).enhance(float(a.get("value") or 1.2))
        elif op == "contrast":
            im = ImageEnhance.Contrast(im).enhance(float(a.get("value") or 1.2))
        elif op == "blur":
            im = im.filter(ImageFilter.GaussianBlur(float(a.get("value") or 2.0)))
        elif op == "sharpen":
            im = im.filter(ImageFilter.SHARPEN)
        elif op in ("edges", "threshold"):
            try:
                import cv2
                import numpy as np
            except Exception as e:
                return "opencv belum terpasang: pip install opencv-python (%s)" % e
            arr = np.asarray(im.convert("RGB"))
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            if op == "edges":
                res = cv2.Canny(gray, float(a.get("low") or 40), float(a.get("high") or 120))
                from PIL import Image as _I
                im = _I.fromarray(res)
            else:
                v = a.get("value")
                if v is None or str(v).lower() in ("otsu", "auto", ""):
                    _t, res = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                else:
                    _t, res = cv2.threshold(gray, float(v), 255, cv2.THRESH_BINARY)
                from PIL import Image as _I
                im = _I.fromarray(res)
        elif op == "watermark":
            d = ImageDraw.Draw(im)
            text = str(a.get("text") or "swarm")
            pos = str(a.get("position") or "corner")
            w, h = im.size
            xy = (w - 8 * len(text), h - 20) if pos == "corner" else (10, 10)
            d.text(xy, text, fill=(255, 255, 255, 128))
        elif op == "convert":
            fmt = str(a.get("format") or "png").lower()
            out = os.path.splitext(out)[0] + "." + fmt
            if fmt in ("jpg", "jpeg"):
                im = im.convert("RGB")
            im.save(out, fmt.upper().replace("JPG", "JPEG"), quality=int(a.get("quality") or 88))
            return "OK convert → %s (%d bytes)" % (out, os.path.getsize(out))
        else:
            return ("op tidak dikenal: info|resize|thumbnail|crop|rotate|flip|grayscale|"
                    "brightness|contrast|blur|sharpen|edges|threshold|watermark|convert")
        fmt = os.path.splitext(out)[1].lstrip(".").lower()
        if fmt in ("jpg", "jpeg") and im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        im.save(out)
        return "OK %s → %s (%dx%d, %d bytes)" % (op, out, im.size[0], im.size[1], os.path.getsize(out))
    except Exception as e:
        return "gagal: %s: %s" % (type(e).__name__, e)


# ------------------------------------------------------------- swarm_blender
_B_RENDER = """
import bpy, math
bpy.ops.wm.read_factory_settings(use_empty=True)
try:
    bpy.ops.wm.obj_import(filepath="{{IN}}")
except Exception:
    bpy.ops.import_scene.obj(filepath="{{IN}}")
mesh_obj = None
for o in bpy.context.scene.objects:
    if o.type == 'MESH':
        mesh_obj = o
if mesh_obj is None:
    raise SystemExit("tidak ada objek MESH setelah import")
bpy.ops.object.select_all(action='DESELECT')
mesh_obj.select_set(True)
bpy.context.view_layer.objects.active = mesh_obj
try:
    bpy.ops.object.shade_smooth()
except Exception:
    pass
cam_data = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cam_data)
cam.location = ({{CX}}, {{CY}}, {{CZ}})
cam.rotation_euler = (math.radians(72), 0, math.radians(45))
bpy.context.scene.collection.objects.link(cam)
bpy.context.scene.camera = cam
sun_data = bpy.data.lights.new("sun", 'SUN')
sun_data.energy = 3.0
sun = bpy.data.objects.new("sun", sun_data)
sun.location = (4, -4, 6)
bpy.context.scene.collection.objects.link(sun)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.samples = {{SAMPLES}}
sc.cycles.device = 'CPU'
sc.render.resolution_x = {{RES}}
sc.render.resolution_y = {{RES}}
sc.render.filepath = "{{OUT}}"
bpy.ops.render.render(write_still=True)
"""

_B_MATERIAL = """
import bpy
try:
    bpy.ops.wm.obj_import(filepath="{{IN}}")
except Exception:
    bpy.ops.import_scene.obj(filepath="{{IN}}")
mat = bpy.data.materials.new("swarm_mat")
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF")
if bsdf:
    bsdf.inputs["Base Color"].default_value = ({{R}}, {{G}}, {{B}}, 1.0)
    bsdf.inputs["Roughness"].default_value = {{ROUGH}}
for o in bpy.context.scene.objects:
    if o.type == 'MESH':
        o.data.materials.clear()
        o.data.materials.append(mat)
bpy.ops.export_scene.gltf(filepath="{{OUT}}", export_format='GLB')
"""

_B_SUBDIV = """
import bpy
try:
    bpy.ops.wm.obj_import(filepath="{{IN}}")
except Exception:
    bpy.ops.import_scene.obj(filepath="{{IN}}")
for o in bpy.context.scene.objects:
    if o.type == 'MESH':
        m = o.modifiers.new("sub", 'SUBSURF')
        m.levels = {{LEVELS}}
        m.render_levels = {{LEVELS}}
        bpy.context.view_layer.objects.active = o
        o.select_set(True)
        bpy.ops.object.modifier_apply(modifier=m.name)
bpy.ops.export_scene.gltf(filepath="{{OUT}}", export_format='GLB')
"""


def t_swarm_blender(a):
    script = str(a.get("script") or "").strip()
    preset = str(a.get("preset") or "").strip().lower()
    in_path = _safe(a.get("in_path"))
    out_path = _safe(a.get("out_path"))
    timeout_s = min(float(a.get("timeout_s") or 420), 1200)
    blend = _safe(a.get("blend_file"))

    if not script and not preset:
        return ("berikan 'script' (kode bpy bebas) ATAU 'preset' "
                "(render_image|material_color|subdivide) + in_path/out_path")
    if preset and (not in_path or not os.path.isfile(in_path)):
        return "preset butuh in_path file mesh (obj direkomendasikan): %s" % a.get("in_path")

    os.makedirs(os.path.join(SWARM_DIR, "models"), exist_ok=True)
    tmp_py = os.path.join(SWARM_DIR, "models", "_blender_%d.py" % int(time.time()))

    if script:
        code = script
    else:
        if not out_path:
            out_path = os.path.join(SWARM_DIR, "models", "blend_%d" % int(time.time()))
        if preset == "render_image":
            out_path += ".png" if not out_path.endswith(".png") else ""
            code = (_B_RENDER.replace("{{IN}}", in_path).replace("{{OUT}}", out_path)
                    .replace("{{CX}}", str(a.get("cam_x") or 3.6))
                    .replace("{{CY}}", str(a.get("cam_y") or -3.6))
                    .replace("{{CZ}}", str(a.get("cam_z") or 2.6))
                    .replace("{{SAMPLES}}", str(int(a.get("samples") or 48)))
                    .replace("{{RES}}", str(int(a.get("resolution") or 1024))))
        elif preset == "material_color":
            out_path += ".glb" if not out_path.endswith(".glb") else ""
            code = (_B_MATERIAL.replace("{{IN}}", in_path).replace("{{OUT}}", out_path)
                    .replace("{{R}}", str(a.get("r") or 0.2))
                    .replace("{{G}}", str(a.get("g") or 0.5))
                    .replace("{{B}}", str(a.get("b") or 0.9))
                    .replace("{{ROUGH}}", str(a.get("roughness") or 0.35)))
        elif preset == "subdivide":
            out_path += ".glb" if not out_path.endswith(".glb") else ""
            code = (_B_SUBDIV.replace("{{IN}}", in_path).replace("{{OUT}}", out_path)
                    .replace("{{LEVELS}}", str(int(a.get("levels") or 2))))
        else:
            return "preset tidak dikenal: render_image|material_color|subdivide"

    with open(tmp_py, "w", encoding="utf-8") as f:
        f.write(code)

    exe = os.environ.get("SWARM_BLENDER_BIN") or None
    if not exe:
        import shutil
        exe = shutil.which("blender")
    if exe:
        cmd = [exe, "-b"]
        if blend:
            cmd.append(blend)
        cmd += ["-P", tmp_py]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            tail = ((r.stdout or "") + (r.stderr or ""))[-1200:]
            produced = os.path.isfile(out_path) if out_path else False
            return ("[blender exit %d] %s\n%s" %
                    (r.returncode, ("OK output: " + out_path) if produced else
                     "output belum ada — cek log", tail))
        except subprocess.TimeoutExpired:
            return "blender timeout %ss — kecilkan samples/resolution atau pecah kerjaan" % timeout_s
        except Exception as e:
            return "gagal menjalankan blender: %s: %s" % (type(e).__name__, e)

    try:
        import bpy  # noqa: F401 — modul pip (python 3.11)
        g = {"__file__": tmp_py}
        exec(compile(open(tmp_py, encoding="utf-8").read(), tmp_py, "exec"), g)
        return "[bpy in-proc] OK — cek output %s" % (out_path or tmp_py)
    except ImportError:
        return ("Blender tidak ditemukan. Instal salah satu:\n"
                "  a) pasang Blender lalu set env SWARM_BLENDER_BIN=/path/blender "
                "(headless: blender -b -P script.py)\n"
                "  b) pip install bpy (hanya untuk Python 3.11: python3.11 -m venv .venv-bpy)")
    except Exception as e:
        return "gagal (mode bpy): %s: %s" % (type(e).__name__, e)


# -------------------------------------------------------------- swarm_3d_gen
def t_swarm_3d_gen(a):
    """v5: jalur default 'auto' = mesin N-AI 3D (concept-image-first + failover
    multi-backend + post-process + render). Provider lama tetap bisa dipilih
    eksplisit utk jalur API langsung."""
    provider = str(a.get("provider") or "auto").lower()
    timeout_s = min(float(a.get("timeout_s") or 900), 1800)

    if provider in ("auto", "nai"):
        try:
            nai = _nai()
        except Exception as e:
            return "nai_3d.py gagal dimuat: %s: %s" % (type(e).__name__, e)
        image = str(a.get("image") or a.get("image_url") or "").strip()
        out_dir = _safe(a.get("out_dir") or "")
        res = nai.generate(str(a.get("prompt") or "", ), image=image,
                           quality=str(a.get("quality") or "high"),
                           backend="auto",
                           out_dir=_norm(out_dir) if out_dir else None,
                           render=True)
        if res.get("error"):
            return ("N-AI 3D gagal (%s) | backend tersedia: %s | catatan: %s"
                    % (res["error"], json.dumps(res.get("available", {})),
                       "; ".join(res.get("notes", [])[:4])))
        return ("OK N-AI 3D [backend=%s] → %s | stats=%s | hero=%s | turntable=%d | %s"
                % (res.get("backend"), res.get("glb"), json.dumps(res.get("stats", {})),
                   res.get("render"), len(res.get("turntable") or []),
                   "; ".join(res.get("notes", [])[:5])))
    if provider not in ("tripo", "3daistudio", "meshy"):
        return "provider tidak dikenal: auto|nai|tripo|3daistudio|meshy"
    env_name = {"tripo": "SWARM_TRIPO_KEY", "3daistudio": "SWARM_3DAISTUDIO_KEY",
                "meshy": "SWARM_MESHY_KEY"}[provider]
    key = str(a.get("api_key") or os.environ.get(env_name) or "")
    if not key:
        return "API key belum diset (env %s atau parameter api_key)" % env_name

    image_url = str(a.get("image_url") or "").strip()
    prompt = str(a.get("prompt") or "").strip()
    if not image_url and not prompt:
        return "berikan 'prompt' (text-to-3D) dan/atau 'image_url' (image-to-3D)"

    out = _safe(a.get("out_path") or os.path.join("models", "gen3d_%d.glb" % int(time.time())))
    if out is None:
        return "DITOLAK: path output terlindungi"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    headers = {"Authorization": "Bearer " + key}
    timeout_s = min(float(a.get("timeout_s") or 600), 1200)

    if provider == "tripo":
        base = "https://openapi.tripo3d.ai"
        if image_url:
            body, path = {"image_url": image_url}, "/v3/generation/image-to-model"
        else:
            body, path = {"prompt": prompt, "texture": True, "pbr": True}, \
                         "/v3/generation/text-to-model"
        poll_paths = ["/v3/task/%s", "/v3/tasks/%s", "/v3/generation/task/%s"]
    elif provider == "3daistudio":
        base = "https://api.3daistudio.com"
        if image_url:
            body, path = {"image": image_url}, "/v1/3d-models/tripo/image-to-3d/p2/"
        else:
            body, path = {"prompt": prompt, "enable_pbr": True}, \
                         "/v1/3d-models/tripo/text-to-3d/p2/"
        poll_paths = ["/v1/generation-request/%s/status/"]
    else:  # meshy
        base = "https://api.meshy.ai"
        if image_url:
            body, path = {"image_url": image_url}, "/openapi/v2/image-to-3d"
        else:
            body, path = {"prompt": prompt, "enable_pbr": True,
                          "target_formats": ["glb"]}, "/openapi/v2/text-to-3d"
        poll_paths = ["/openapi/v2/tasks/%s"]

    st, raw = _http_raw("POST", base + path, headers, json_body=body, timeout=90)
    if st != 200:
        return "create gagal HTTP %d: %s" % (st, raw[:300].decode("utf-8", "replace"))
    try:
        data = json.loads(raw)
    except Exception:
        return "respons create bukan JSON: %s" % raw[:200]
    task_id = {}

    def _find_id(k, v):
        if k in ("task_id", "id") and v and not isinstance(v, (dict, list)) and "task_id" not in task_id:
            task_id["task_id"] = str(v)
    _walk(data, _find_id)
    tid = task_id.get("task_id")
    if not tid:
        return "task_id tidak ditemukan di respons: %s" % json.dumps(data)[:300]

    deadline = time.time() + timeout_s
    final = None
    while time.time() < deadline:
        time.sleep(6)
        for tpl in poll_paths:
            st, raw = _http_raw("GET", base + (tpl % tid), headers, timeout=60)
            if st == 200:
                break
        if st != 200:
            continue
        try:
            final = json.loads(raw)
        except Exception:
            continue
        status = {}

        def _find_status(k, v):
            if k == "status" and isinstance(v, str):
                status["v"] = v.lower()
        _walk(final, _find_status)
        s = status.get("v", "")
        if s in ("success", "succeeded", "done", "complete", "completed", "finished"):
            break
        if s in ("failed", "error", "cancelled", "canceled"):
            return "task gagal (%s): %s" % (s, json.dumps(final)[:300])
    if final is None:
        return "timeout menunggu task %s — coba lagi / naikkan timeout_s" % tid

    urls = []

    def _find_url(k, v):
        if isinstance(v, str) and v.startswith("http") and (
                ".glb" in v or k in ("asset_url", "model_url", "output_url", "pbr_model")):
            urls.append(v)
    _walk(final, _find_url)
    if not urls:
        return ("task selesai tapi URL model tidak ketemu; respons: %s "
                "(task_id=%s — mungkin perlu format conversion endpoint)" %
                (json.dumps(final)[:400], tid))
    st, content = _http_raw("GET", urls[0], timeout=300)
    if st != 200 or not content:
        return "download model gagal HTTP %s: %s" % (st, urls[0])
    with open(out, "wb") as f:
        f.write(content)
    return "OK model 3D (%d bytes) → %s | task=%s" % (len(content), out, tid)


# ------------------------------------------------------------ swarm_nai_3d
# ---------------------------------------------------------------- job store
_JOB_STORE = {}  # job_id -> {pid, out_dir, start, args, proc}
_JOB_COUNTER = 0


def _new_job_id():
    global _JOB_COUNTER
    _JOB_COUNTER += 1
    return "job_%d_%d" % (int(time.time()), _JOB_COUNTER)


def _spawn_nai_job(prompt, image, quality, backend, out_dir, render, face_budget, bestof):
    """Spawn nai_3d.py as subprocess, return (job_id, out_dir)."""
    job_id = _new_job_id()
    # create unique out_dir if not provided
    if not out_dir:
        out_dir = _norm(os.path.join("models", "nai_%s" % job_id))
    else:
        out_dir = _norm(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    # build CLI args
    cmd = [sys.executable, os.path.join(SWARM_DIR, "nai_3d.py"),
           "--prompt", prompt,
           "--quality", quality,
           "--backend", backend,
           "--out-dir", out_dir]
    if image:
        cmd += ["--image", image]
    if not render:
        cmd += ["--no-render"]
    if face_budget:
        cmd += ["--face-budget", str(face_budget)]
    # Note: bestof is handled via env or we skip for now (CLI doesn't have it yet)
    proc = subprocess.Popen(cmd, cwd=SWARM_DIR,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _JOB_STORE[job_id] = {"pid": proc.pid, "out_dir": out_dir,
                          "start": time.time(), "args": {"prompt": prompt, "image": image, "quality": quality, "backend": backend, "out_dir": out_dir, "render": render, "face_budget": face_budget, "bestof": bestof}, "proc": proc}
    return job_id, out_dir


def _poll_job(job_id):
    """Check job status, return dict with state and result if done."""
    if job_id not in _JOB_STORE:
        return {"state": "not_found", "job_id": job_id}
    job = _JOB_STORE[job_id]
    proc = job["proc"]
    out_dir = job["out_dir"]
    # check if process finished
    ret = proc.poll()
    if ret is None:
        return {"state": "running", "job_id": job_id, "out_dir": out_dir,
                "elapsed_sec": int(time.time() - job["start"])}
    # process finished, read result.json
    result_json = os.path.join(out_dir, "result.json")
    if os.path.isfile(result_json):
        try:
            with open(result_json, encoding="utf-8") as f:
                res = json.load(f)
        except Exception:
            res = {}
    else:
        # fallback: check for glb/hero manually
        res = {}
        glb_path = os.path.join(out_dir, "model.glb")
        hero_path = os.path.join(out_dir, "hero.png")
        if os.path.isfile(glb_path):
            res["glb"] = glb_path
        if os.path.isfile(hero_path):
            res["render"] = hero_path
        tt_dir = os.path.join(out_dir, "turntable")
        if os.path.isdir(tt_dir):
            res["turntable"] = sorted(glob.glob(os.path.join(tt_dir, "*.png")))
    res["state"] = "done" if ret == 0 else "failed"
    res["job_id"] = job_id
    res["out_dir"] = out_dir
    res["exit_code"] = ret
    res["elapsed_sec"] = int(time.time() - job["start"])
    # auto vision description if done and has render
    if res.get("state") == "done" and res.get("render"):
        try:
            # try to get vision description via swarm_vision if available
            pass  # skip for now, can be added later
        except Exception:
            pass
    return res


def _list_jobs():
    """List all jobs with their status."""
    jobs = []
    for jid, job in _JOB_STORE.items():
        proc = job["proc"]
        ret = proc.poll()
        state = "running" if ret is None else ("done" if ret == 0 else "failed")
        jobs.append({"job_id": jid, "state": state, "out_dir": job["out_dir"],
                     "elapsed_sec": int(time.time() - job["start"])})
    return jobs


def t_swarm_nai_3d(a):
    """Generate 3D kualitas tinggi via mesin N-AI (nai_3d.py v7).
    Tool MCP — AI memanggil ini LANGSUNG dari folder mana pun; TIDAK perlu
    menjalankan python CLI. Output berisi path absolut GLB + hero + stats
    supaya bisa dipakai langkah berikutnya (swarm_render3d / swarm_vision).
    
    Mode background (default): spawn proses terpisah, return job_id <1 detik.
    Poll hasil dengan swarm_3d_status {job_id: ...} atau swarm_3d_status {latest: true}.
    Mode sync: background=false -> tunggu selesai (bisa >5 menit, kena timeout MCP)."""
    prompt = str(a.get("prompt") or "").strip()
    image = str(a.get("image") or "").strip()
    if not prompt and not image:
        return "berikan 'prompt' dan/atau 'image'"
    background = bool(a.get("background", True))  # default background mode
    try:
        nai = _nai()
    except Exception as e:
        return "nai_3d.py gagal dimuat: %s: %s" % (type(e).__name__, e)
    out_dir = _safe(a.get("out_dir") or "")
    try:
        bestof = int(a.get("bestof") or 0) or None
    except Exception:
        bestof = None
    quality = str(a.get("quality") or "high")
    backend = str(a.get("backend") or "auto")
    render = not bool(a.get("no_render"))
    face_budget = int(a.get("face_budget") or 0) or None
    
    if background:
        # spawn background job
        job_id, out_dir = _spawn_nai_job(prompt, image, quality, backend, out_dir, render, face_budget, bestof)
        return ("OK job started: %s | out_dir=%s | poll dengan swarm_3d_status {job_id: \"%s\"} tiap 30-60 detik"
                % (job_id, out_dir, job_id))
    else:
        # synchronous (old behavior, may timeout)
        res = nai.generate(prompt, image=image,
                           quality=quality,
                           backend=backend,
                           out_dir=_norm(out_dir) if out_dir else None,
                           render=render,
                           face_budget=face_budget,
                           bestof=bestof)
        if res.get("error"):
            return ("N-AI 3D gagal (%s) | backend tersedia: %s | catatan: %s"
                    % (res["error"], json.dumps(res.get("available", {})),
                       "; ".join(res.get("notes", [])[:4])))
        return ("OK N-AI 3D [backend=%s] → %s | stats=%s | hero=%s | turntable=%d gambar | notes: %s"
                % (res.get("backend"), res.get("glb"), json.dumps(res.get("stats", {})),
                   res.get("render"), len(res.get("turntable") or []),
                   "; ".join(res.get("notes", [])[:8])))


def t_swarm_3d_status(a):
    """Poll status job 3D background.
    - job_id: cek job spesifik
    - latest: true -> ambil job terbaru
    - (kosong) -> list semua job"""
    job_id = a.get("job_id")
    latest = bool(a.get("latest"))
    if job_id:
        return json.dumps(_poll_job(job_id), ensure_ascii=False, indent=1, default=str)
    elif latest:
        jobs = _list_jobs()
        if not jobs:
            return "belum ada job"
        return json.dumps(_poll_job(jobs[-1]["job_id"]), ensure_ascii=False, indent=1, default=str)
    else:
        return json.dumps({"jobs": _list_jobs()}, ensure_ascii=False, indent=1, default=str)


def t_swarm_3d_make(a):
    """Alias untuk swarm_nai_3d background mode — mulai job 3D, return job_id.
    Parameter sama dengan swarm_nai_3d."""
    a["background"] = True
    return t_swarm_nai_3d(a)


# ---------------------------------------------------------- swarm_kaggle
def t_swarm_kaggle(a):
    """Generate 3D via Kaggle GPU (TripoSR/TRELLIS.2 image-to-3D).
    Auto: upload image → push kernel → run → download GLB → DELETE KERNEL (save quota).
    Parameters:
    - prompt: text prompt (used in notebook)
    - image: path to reference image (required)
    - model: 'triposr' (fast, ~30s) or 'trellis2' (high quality, ~3min)
    - output: output GLB path (default models/dragon_kaggle_<model>.glb)
    """
    import json
    import subprocess
    import os
    import time
    import uuid
    import shutil
    from pathlib import Path
    
    prompt = str(a.get("prompt") or "").strip()
    image = str(a.get("image") or "").strip()
    model = str(a.get("model") or "triposr").strip().lower()
    output = str(a.get("output") or f"models/dragon_kaggle_{model}.glb")
    
    if not image:
        return "parameter 'image' wajib: path gambar referensi"
    if not os.path.isfile(image):
        return f"file tidak ditemukan: {image}"
    if model not in ("triposr", "trellis2"):
        return "model harus 'triposr' atau 'trellis2'"
    
    KAGGLE_KEY = os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY")
    KAGGLE_USERNAME = os.environ.get("KAGGLE_USERNAME", "eniyang")
    if not KAGGLE_KEY:
        return "KAGGLE_API_TOKEN tidak diset (env KAGGLE_API_TOKEN atau KAGGLE_KEY)"
    
    def kaggle_cmd(args):
        e = os.environ.copy()
        e["KAGGLE_API_TOKEN"] = KAGGLE_KEY
        result = subprocess.run(["kaggle"] + args, capture_output=True, text=True, env=e)
        return result.returncode, result.stdout, result.stderr
    
    dataset_name = "dragon-reference-3d"
    
    # 1. Create/update dataset with reference image
    tmp_dir = f"/tmp/kaggle_dataset_{uuid.uuid4().hex[:8]}"
    os.makedirs(tmp_dir, exist_ok=True)
    shutil.copy2(image, f"{tmp_dir}/concept.png")
    meta = {"title": dataset_name, "id": f"{KAGGLE_USERNAME}/{dataset_name}", "licenses": [{"name": "CC0-1.0"}]}
    with open(f"{tmp_dir}/dataset-metadata.json", "w") as f:
        json.dump(meta, f)
    
    code, out, err = kaggle_cmd(["datasets", "status", f"{KAGGLE_USERNAME}/{dataset_name}"])
    if code == 0:
        code, out, err = kaggle_cmd(["datasets", "version", "-p", tmp_dir, "-m", "Updated reference"])
    else:
        code, out, err = kaggle_cmd(["datasets", "create", "-p", tmp_dir, "--public"])
    if code != 0:
        return f"Dataset gagal: {err}"
    
    # 2. Push kernel
    kernel_slug = f"{model}-dragon-3d"
    kernel_dir = f"/tmp/kaggle_kernel_{kernel_slug}"
    os.makedirs(kernel_dir, exist_ok=True)
    
    src = f"/mnt/DATA/sendiri/Making-Ai/AI-swarm/kaggle_{model}.ipynb"
    shutil.copy2(src, f"{kernel_dir}/{kernel_slug}.ipynb")
    
    kmeta = {
        "id": f"{KAGGLE_USERNAME}/{kernel_slug}",
        "title": f"{model.upper()}-Dragon-3D",
        "code_file": f"{kernel_slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{KAGGLE_USERNAME}/{dataset_name}"],
        "kernel_sources": [],
        "competition_sources": []
    }
    with open(f"{kernel_dir}/kernel-metadata.json", "w") as f:
        json.dump(kmeta, f)
    
    # 3. Push & run kernel (push with timeout runs the kernel)
    code, out, err = kaggle_cmd(["kernels", "push", "-p", kernel_dir, "--accelerator", "NvidiaTeslaT4", "-t", "3600"])
    if code != 0:
        kaggle_cmd(["kernels", "delete", f"{KAGGLE_USERNAME}/{kernel_slug}", "--yes"])
        return f"Kernel push/run gagal: {err}"
    
    # 4. Poll status
    for _ in range(120):  # max 1 hour
        time.sleep(30)
        code, out, err = kaggle_cmd(["kernels", "status", f"{KAGGLE_USERNAME}/{kernel_slug}"])
        if "complete" in out.lower():
            break
        if "error" in out.lower() or "failed" in out.lower():
            kaggle_cmd(["kernels", "delete", f"{KAGGLE_USERNAME}/{kernel_slug}", "--yes"])
            return f"Kernel error: {out}"
    else:
        kaggle_cmd(["kernels", "delete", f"{KAGGLE_USERNAME}/{kernel_slug}", "--yes"])
        return "Timeout menunggu kernel"
    
    # 5. Download output
    tmp_out = f"/tmp/kaggle_out_{uuid.uuid4().hex[:8]}"
    os.makedirs(tmp_out, exist_ok=True)
    code, out, err = kaggle_cmd(["kernels", "output", f"{KAGGLE_USERNAME}/{kernel_slug}", "-p", tmp_out, "--force"])
    if code != 0:
        kaggle_cmd(["kernels", "delete", f"{KAGGLE_USERNAME}/{kernel_slug}", "--yes"])
        return f"Download gagal: {err}"
    
    glb_found = None
    for glb in Path(tmp_out).rglob("*.glb"):
        glb_found = str(glb)
        break
    
    if not glb_found:
        kaggle_cmd(["kernels", "delete", f"{KAGGLE_USERNAME}/{kernel_slug}", "--yes"])
        return "Tidak ada GLB output"
    
    # Copy to final location
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    shutil.copy2(glb_found, output)
    
    # 6. DELETE KERNEL (save quota!)
    kaggle_cmd(["kernels", "delete", f"{KAGGLE_USERNAME}/{kernel_slug}", "--yes"])
    
    return f"OK Kaggle {model} → {output} (kernel deleted, quota saved)"


# ---------------------------------------------------------- swarm_render3d
def t_swarm_render3d(a):
    """Mesh 3D -> gambar PNG (Blender bila ada; fallback matplotlib)."""
    mesh = _safe(a.get("mesh") or a.get("in_path"))
    if not mesh or not os.path.isfile(mesh):
        return "file mesh tidak ditemukan: %s" % (a.get("mesh") or a.get("in_path"))
    try:
        nai = _nai()
    except Exception as e:
        return "nai_3d.py gagal dimuat: %s: %s" % (type(e).__name__, e)
    ext = os.path.splitext(mesh)[1].lower()
    if ext in (".obj", ".stl", ".ply"):
        # konversi dulu ke GLB supaya render seragam
        try:
            import trimesh
            glb = mesh.rsplit(".", 1)[0] + ".glb"
            loaded = trimesh.load(mesh, process=False)
            if isinstance(loaded, trimesh.Scene):
                geoms = [g for g in loaded.geometry.values() if hasattr(g, "faces")]
                loaded = trimesh.util.concatenate(geoms) if geoms else None
            if loaded is None or not hasattr(loaded, "faces"):
                return "file tidak berisi mesh: " + mesh
            loaded.export(glb)
            mesh = glb
        except Exception as e:
            return "konversi ke GLB gagal (%s: %s) — berikan GLB" % (type(e).__name__, e)
    out = _safe(a.get("out_path") or os.path.join("images", "render3d_%d.png" % int(time.time())))
    if out is None:
        return "DITOLAK: path output terlindungi"
    png, engine = nai.render_hero(mesh, out,
                                   resolution=int(a.get("resolution") or 1024),
                                   prompt=str(a.get("prompt") or ""),
                                   azimuth=float(a.get("azimuth") or 28))
    if not png:
        return "render gagal (Blender & matplotlib tidak tersedia/error)"
    return "OK render via %s → %s (%d bytes)" % (engine, png, os.path.getsize(png))


TOOLS_EXTRA = [
    ("swarm_nai_3d", "N-AI 3D ENGINE v7 (utama): prompt teks ATAU image -> "
                     "model 3D kelas riset via concept-image-first + failover "
                     "multi-backend + post-process + render. Urutan v7: "
                     "TRELLIS.2/Hunyuan3D HF Space (image-to-3D, gratis dgn "
                     "SWARM_HF_TOKEN) -> TRELLIS NIM self-host -> TRELLIS NVIDIA "
                     "hosted (TEXT-only, prompt<=77 char, vision-enriched dari "
                     "konsep + best-of-N via vision) -> TripoSR offline -> "
                     "parametrik. Output: models/nai_*/ absolut (GLB + hero.png "
                     "+ turntable/) + stats. GUNAKAN TOOL INI (bukan python CLI).",
     {"type": "object", "properties": {
         "prompt": {"type": "string", "description": "deskripsi objek 3D yang diinginkan"},
         "image": {"type": "string", "description": "path/URL gambar referensi (image-to-3D)"},
         "quality": {"type": "string", "enum": ["high", "draft"], "default": "high",
                     "description": "high: konsep+vision+bestof; draft: cepat"},
         "bestof": {"type": "number", "default": 2,
                    "description": "jumlah kandidat seed utk jalur NVIDIA (1-4)"},
         "out_dir": {"type": "string"},
         "face_budget": {"type": "number", "default": 60000},
         "no_render": {"type": "boolean", "default": False}},
         "required": ["prompt"]}, t_swarm_nai_3d),
    ("swarm_render3d", "Render model 3D -> gambar 2D (tanpa watermark): mesh GLB/OBJ -> "
                       "PNG hero shot bershading. Blender (PBR + 3-point lighting) bila "
                       "tersedia, else fallback matplotlib. Ini JUGA jantung image-generation "
                       "3D->2D milik swarm_image_gen.",
     {"type": "object", "properties": {
         "mesh": {"type": "string", "description": "path file mesh (glb/obj)"},
         "out_path": {"type": "string", "description": "PNG output (default images/render3d_*.png)"},
         "resolution": {"type": "number", "default": 1024},
         "azimuth": {"type": "number", "default": 28, "description": "sudut kamera horizontal (derajat)"},
         "prompt": {"type": "string", "description": "deskripsi (untuk material/warna otomatis)"}},
         "required": ["mesh"]}, t_swarm_render3d),
    ("swarm_mesh", "3D modeling konstruktif via trimesh (TANPA LLM token berat): "
                   "action=create (box/icosphere/cylinder/cone/torus/capsule), info, convert "
                   "(obj<->glb/stl/ply), transform (translate/rotate/scale), merge, boolean "
                   "(union/subtract/intersect). Output ke models/.",
     {"type": "object", "properties": {
         "action": {"type": "string",
                     "description": "create|info|convert|transform|merge|boolean"},
         "shape": {"type": "string"}, "extents": {"type": "array", "items": {"type": "number"}},
         "radius": {"type": "number"}, "height": {"type": "number"},
         "major_radius": {"type": "number"}, "minor_radius": {"type": "number"},
         "subdivisions": {"type": "number"}, "sections": {"type": "number"},
         "in_path": {"type": "string"}, "in_path_b": {"type": "string"},
         "paths": {"type": "array", "items": {"type": "string"}},
         "translate": {"type": "array", "items": {"type": "number"}},
         "rotate_deg": {"type": "array", "items": {"type": "number"}},
         "scale": {"description": "number atau [sx,sy,sz]"},
         "op": {"type": "string", "description": "union|subtract|intersect"},
         "out_path": {"type": "string"}, "format": {"type": "string"}},
         "required": ["action"]}, t_swarm_mesh),
    ("swarm_blender", "Jalankan Blender headless untuk 3D berat: render fotorealistik "
                      "(preset render_image), material warna PBR (material_color), subdivide "
                      "mesh (subdivide), ATAU script bpy custom. Output PNG/GLB ke models/. "
                      "Butuh Blender di PATH atau env SWARM_BLENDER_BIN.",
     {"type": "object", "properties": {
         "script": {"type": "string", "description": "kode python bpy bebas (opsional)"},
         "preset": {"type": "string",
                    "description": "render_image|material_color|subdivide"},
         "in_path": {"type": "string", "description": "mesh input (OBJ disarankan)"},
         "out_path": {"type": "string"},
         "blend_file": {"type": "string", "description": "buka .blend tertentu (opsional)"},
         "r": {"type": "number"}, "g": {"type": "number"}, "b": {"type": "number"},
         "roughness": {"type": "number"}, "levels": {"type": "number"},
         "samples": {"type": "number"}, "resolution": {"type": "number"},
         "cam_x": {"type": "number"}, "cam_y": {"type": "number"}, "cam_z": {"type": "number"},
         "timeout_s": {"type": "number"}},
         "required": []}, t_swarm_blender),
    ("swarm_image_proc", "Image processing deterministik (Pillow+OpenCV) — 0 token LLM per "
                         "operasi: resize, crop, rotate, flip, grayscale, brightness, contrast, "
                         "blur, sharpen, edges (Canny), threshold (otsu), watermark, convert, "
                         "info. Pakai ini SEBELUM swarm_vision untuk preprocessing.",
     {"type": "object", "properties": {
         "image": {"type": "string"}, "op": {"type": "string"},
         "width": {"type": "number"}, "height": {"type": "number"},
         "x": {"type": "number"}, "y": {"type": "number"},
         "angle": {"type": "number"}, "value": {"description": "number atau 'otsu'"},
         "low": {"type": "number"}, "high": {"type": "number"},
         "text": {"type": "string"}, "max": {"type": "number"},
         "format": {"type": "string"}, "quality": {"type": "number"},
         "out_path": {"type": "string"}},
         "required": ["image", "op"]}, t_swarm_image_proc),
    ("swarm_3d_gen", "Text/URL-gambar -> model 3D. provider=auto (default) = mesin N-AI "
                     "multi-backend berkualitas (lihat swarm_nai_3d); tripo (free kredit/bln), "
                     "3daistudio, meshy = jalur API langsung. Polling otomatis + download GLB.",
     {"type": "object", "properties": {
         "provider": {"type": "string", "enum": ["auto", "nai", "tripo", "3daistudio", "meshy"]},
         "prompt": {"type": "string"}, "image": {"type": "string"},
         "image_url": {"type": "string"},
         "quality": {"type": "string", "enum": ["high", "draft"]},
         "out_dir": {"type": "string"},
         "api_key": {"type": "string"}, "out_path": {"type": "string"},
         "timeout_s": {"type": "number"}},
         "required": ["prompt"]}, t_swarm_3d_gen),
    ("swarm_3d_make", "Mulai job 3D background (alias swarm_nai_3d background mode). "
                      "Return job_id <1 detik. Parameter sama dengan swarm_nai_3d. "
                      "Poll hasil dengan swarm_3d_status.",
     {"type": "object", "properties": {
         "prompt": {"type": "string", "description": "deskripsi objek 3D yang diinginkan"},
         "image": {"type": "string", "description": "path/URL gambar referensi (image-to-3D)"},
         "quality": {"type": "string", "enum": ["high", "draft"], "default": "high"},
         "bestof": {"type": "number", "default": 2,
                    "description": "jumlah kandidat seed utk jalur NVIDIA (1-4)"},
         "out_dir": {"type": "string"},
         "face_budget": {"type": "number", "default": 60000},
         "no_render": {"type": "boolean", "default": False}},
         "required": ["prompt"]}, t_swarm_3d_make),
    ("swarm_3d_status", "Cek status job 3D background. job_id: cek job spesifik; latest: true -> ambil job terbaru; (kosong) -> list semua job",
     {"type": "object", "properties": {
         "job_id": {"type": "string", "description": "ID job dari swarm_3d_make/swarm_nai_3d"},
         "latest": {"type": "boolean", "description": "ambil job terbaru"}},
         "required": []}, t_swarm_3d_status),
    ("swarm_kaggle", "Generate 3D via Kaggle GPU (TripoSR/TRELLIS.2 image-to-3D). Auto: upload image → push kernel → run → download GLB → DELETE KERNEL (save quota).",
     {"type": "object", "properties": {
         "prompt": {"type": "string", "description": "text prompt"},
         "image": {"type": "string", "description": "path gambar referensi (wajib)"},
         "model": {"type": "string", "enum": ["triposr", "trellis2"], "default": "triposr", "description": "triposr (fast ~30s) atau trellis2 (high quality ~3min)"},
         "output": {"type": "string", "description": "output GLB path"}},
         "required": ["image"]}, t_swarm_kaggle),
]

if __name__ == "__main__":
    print("TOOLS_EXTRA:", [t[0] for t in TOOLS_EXTRA])

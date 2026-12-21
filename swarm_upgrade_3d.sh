#!/usr/bin/env bash
# ================================================================
#  SWARM UPGRADE 3D/IMAGE  v1.0  (untuk kilo-swarm v5.2)
#  - tulis  swarm_extra_tools.py  (4 tool MCP baru):
#      swarm_mesh        3D modeling: primitif, konversi format, transform,
#                        merge, boolean union/subtract/intersect (trimesh)
#      swarm_blender    Blender headless: render Cycles, material PBR,
#                        subdivide, atau script bpy custom
#      swarm_image_proc  image processing Pillow+OpenCV (0 token LLM)
#      swarm_3d_gen     text/URL-gambar -> model 3D (Tripo/3DAIStudio/Meshy)
#  - patch swarm_mcp.py otomatis (backup ke backups/ dulu; idempotent)
#  - pasang dependensi python yang kurang (di venv swarm)
#  - selftest: import + buat mesh box + verifikasi patch
#  PAKAI :  bash swarm_upgrade_3d.sh  [folder-swarm]
#  SETELAH: reload Kilo Code (restart MCP swarm) — router TIDAK perlu restart.
# ================================================================
set -u
say() { printf '%s\n' "$*"; }
ok()  { printf '[OK] %s\n' "$*"; }
warn(){ printf '[!!] %s\n' "$*"; }
die() { printf '[XX] %s\n' "$*"; exit 1; }

SWARM_DIR="${1:-${SWARM_DIR:-}}"
if [ -z "$SWARM_DIR" ]; then
  if [ -f "$PWD/swarmctl.sh" ] || [ -f "$PWD/swarm_mcp.py" ]; then SWARM_DIR="$PWD";
  else SWARM_DIR="$HOME/kilo-swarm"; fi
fi
[ -d "$SWARM_DIR" ] || die "folder swarm tidak ada: $SWARM_DIR (beri argumen: bash swarm_upgrade_3d.sh /path)"
[ -f "$SWARM_DIR/swarm_mcp.py" ] || die "swarm_mcp.py tidak ada di $SWARM_DIR"
SWARM_DIR="$(cd "$SWARM_DIR" && pwd)"
PY="$SWARM_DIR/.venv/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || echo python3)"

say "== swarm upgrade 3D/image → $SWARM_DIR =="

# ---------- 1) backup swarm_mcp.py ----------
STAMP="$(date +%Y%m%d-%H%M%S)"
PRE="$SWARM_DIR/backups/pre-3d-$STAMP"; mkdir -p "$PRE"
cp "$SWARM_DIR/swarm_mcp.py" "$PRE/" 2>/dev/null && ok "backup swarm_mcp.py → $PRE"

# ---------- 2) tulis swarm_extra_tools.py ----------
say "[*] Menulis swarm_extra_tools.py ..."
cat > "$SWARM_DIR/swarm_extra_tools.py" <<'__EXTRA_TOOLS__'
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

import json
import os
import re
import subprocess
import time

SWARM_DIR = os.environ.get("SWARM_DIR") or os.path.dirname(os.path.abspath(__file__))
_SYS_PREFIXES = ("/etc/", "/boot/", "/usr/", "/bin/", "/sbin/", "/lib", "/lib64/",
                 "/proc/", "/sys/", "/dev/", "/root/")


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
        for k in ("SWARM_BLENDER_BIN", "SWARM_TRIPO_KEY",
                  "SWARM_3DAISTUDIO_KEY", "SWARM_MESHY_KEY"):
            v = wanted.get(k)
            if v and not os.environ.get(k):
                os.environ[k] = v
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
    provider = str(a.get("provider") or "tripo").lower()
    if provider not in ("tripo", "3daistudio", "meshy"):
        return "provider tidak dikenal: tripo|3daistudio|meshy"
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


TOOLS_EXTRA = [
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
    ("swarm_3d_gen", "Text/URL-gambar -> model 3D via API: provider=tripo (free 200 "
                     "kredit/bln, key openapi.tripo3d.ai), 3daistudio, atau meshy (Pro). "
                     "Polling otomatis + download GLB ke models/.",
     {"type": "object", "properties": {
         "provider": {"type": "string", "enum": ["tripo", "3daistudio", "meshy"]},
         "prompt": {"type": "string"}, "image_url": {"type": "string"},
         "api_key": {"type": "string"}, "out_path": {"type": "string"},
         "timeout_s": {"type": "number"}},
         "required": ["prompt"]}, t_swarm_3d_gen),
]

if __name__ == "__main__":
    print("TOOLS_EXTRA:", [t[0] for t in TOOLS_EXTRA])
__EXTRA_TOOLS__
ok "swarm_extra_tools.py ditulis ($(wc -l < "$SWARM_DIR/swarm_extra_tools.py") baris)"

# ---------- 3) patch swarm_mcp.py (idempotent) ----------
say "[*] Patch swarm_mcp.py (muat TOOLS_EXTRA setelah TOOL_MAP)..."
"$PY" - "$SWARM_DIR/swarm_mcp.py" <<'__PATCH__'
import sys
p = sys.argv[1]
src = open(p, encoding="utf-8").read()
if "swarm_extra_tools" in src:
    print("[OK] swarm_mcp.py sudah dipatch sebelumnya (idempotent)")
    sys.exit(0)
anchor = "TOOL_MAP = {name: (schema, fn) for name, desc, schema, fn in TOOLS}"
if anchor not in src:
    print("[XX] anchor TOOL_MAP tidak ketemu di swarm_mcp.py (versi berbeda?)")
    print("     patch manual: setelah baris 'TOOL_MAP = {...}' tambahkan:")
    print("       from swarm_extra_tools import TOOLS_EXTRA")
    print("       TOOLS = TOOLS + TOOLS_EXTRA")
    print("       TOOL_MAP.update({n: (s, f) for n, _d, s, f in TOOLS_EXTRA})")
    sys.exit(1)
block = anchor + '''

# ---- upgrade-3d: tool tambahan (mesh, blender, image_proc, 3d_gen) ----
try:
    from swarm_extra_tools import TOOLS_EXTRA
    TOOLS = TOOLS + TOOLS_EXTRA
    TOOL_MAP.update({n: (s, f) for n, _d, s, f in TOOLS_EXTRA})
    _err("swarm_extra_tools dimuat: +%d tool" % len(TOOLS_EXTRA))
except Exception as _e:
    _err("swarm_extra_tools gagal dimuat: %r" % _e)
'''
src = src.replace(anchor, block, 1)
open(p, "w", encoding="utf-8").write(src)
print("[OK] swarm_mcp.py dipatch — 4 tool baru diload saat MCP start")
__PATCH__
[ $? -ne 0 ] && die "patch swarm_mcp.py gagal"

# ---------- 4) dependensi python ----------
say "[*] Cek dependensi python (trimesh, numpy, scipy, pillow, opencv)..."
MISS="$("$PY" - <<'__DEPCHK__'
missing = []
for m in ("trimesh", "numpy", "scipy", "PIL", "cv2"):
    try:
        __import__(m)
    except Exception:
        missing.append({"trimesh": "trimesh", "numpy": "numpy", "scipy": "scipy",
                        "PIL": "pillow", "cv2": "opencv-python-headless"}[m])
print(" ".join(missing))
__DEPCHK__
)"
if [ -n "$MISS" ]; then
  say "[*] Memasang: $MISS"
  "$PY" -m pip install -q --disable-pip-version-check $MISS 2>&1 | tail -2
  ok "dependensi terpasang"
else
  ok "semua dependensi inti sudah ada"
fi
"$PY" -c "import manifold3d" >/dev/null 2>&1 \
  && ok "manifold3d ada (boolean mesh aktif)" \
  || warn "manifold3d belum ada — utk boolean mesh: $PY -m pip install manifold3d"

# ---------- 5) kunci opsional di .env ----------
ENVF="$SWARM_DIR/.env"
if [ -f "$ENVF" ] && ! grep -q "SWARM_TRIPO_KEY" "$ENVF"; then
  cat >> "$ENVF" <<'__ENVEOF__'
# --- upgrade-3d (opsional; buka '#' dan isi nilainya) ---
#SWARM_BLENDER_BIN=/mnt/c/Program Files/Blender Foundation/Blender 4.2/blender.exe
#SWARM_TRIPO_KEY=
#SWARM_3DAISTUDIO_KEY=
#SWARM_MESHY_KEY=
__ENVEOF__
  ok ".env diberi placeholder kunci 3D (terkomentar — swarm_extra_tools membacanya otomatis)"
fi

# ---------- 6) selftest ----------
say "[*] Selftest..."
SWARM_DIR="$SWARM_DIR" "$PY" - <<'__SELFTEST__'
import os, sys
sys.path.insert(0, os.environ["SWARM_DIR"])
import swarm_extra_tools as S
names = [t[0] for t in S.TOOLS_EXTRA]
assert len(names) == 4, names
print("[OK] import swarm_extra_tools:", ", ".join(names))
out = os.path.join(os.environ["SWARM_DIR"], "models", "selftest_box.glb")
r = S.t_swarm_mesh({"action": "create", "shape": "box",
                    "extents": [1.0, 2.0, 3.0], "out_path": out})
print(r)
assert str(r).startswith("OK"), r
print("[OK] selftest 3D lulus — tool MCP swarm kini 15 + 4 = 19")
__SELFTEST__
[ $? -ne 0 ] && die "selftest gagal — lihat pesan di atas"

command -v blender >/dev/null 2>&1 \
  && ok "blender ditemukan di PATH" \
  || warn "blender belum di PATH — set SWARM_BLENDER_BIN di .env utk tool swarm_blender"

say ""
say "== SELESAI =="
say "Langkah berikutnya:"
say "  1. Reload Kilo Code (restart MCP swarm) — router TIDAK perlu restart."
say "  2. Ganti ~/.config/kilo/kilo.jsonc dengan versi baru dari paket ini"
say "     (tool baru disebut di semua agent prompt + agent '3d' + timeout MCP 600s)."
say "  3. (opsional) taruh skills/3d-artist/SKILL.md dari paket ini."
say "  4. (opsional) isi SWARM_TRIPO_KEY di .env → 200 kredit 3D/bln gratis."

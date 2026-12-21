"""
Perenderan Kode Diagram/Flowchart Interaktif + Viewport 3D WebGL.

Rencana Upgrade — Aspek 14 (Interactive Generative UI & Live Artifact Canvas),
Teknik 14.5: Interactive Diagram & Flowchart Code Rendering
Teknik 14.11: Live 3D WebGL / Three.js Viewport Embed

Isi modul:
- Generator kode Mermaid dari daftar node/edge: ``flowchart_mermaid``,
  ``erd_mermaid``, ``mindmap_mermaid`` — plus ``validate_mermaid`` untuk
  pemeriksaan sintaks dasar (kutip/braket seimbang, endpoint edge dikenal).
- ``mermaid_html``: pembungkus HTML dengan mermaid.js CDN + pesan fallback
  offline otomatis bila CDN gagal dimuat.
- ``three_scene_html``: template scene Three.js dari spesifikasi JSON murni
  (primitif, lampu, kamera, OrbitControls, GLTF loader).

Murni Python stdlib saat import; CDN hanya dirujuk dalam HTML hasil.
"""
from __future__ import annotations

import html as _html
import json
import re
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "flowchart_mermaid", "erd_mermaid", "mindmap_mermaid", "validate_mermaid",
    "mermaid_html", "three_scene_html",
]

# ---------------------------------------------------------------- Teknik 14.5

_SHAPES = {"rect": "[%s]", "round": "(%s)", "diamond": "{%s}",
           "stadium": "([%s])", "db": "[(%s)]", "circle": "((%s))"}
_EDGES = {"solid": "-->", "dashed": ".->", "thick": "==>"}
_CARD_RE = re.compile(r"[{}()\[\]|]")

_IDENT_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _quote(label: str) -> str:
    """Escape label Mermaid: kutip bila mengandung karakter kartu."""
    label = label.replace('"', "'").strip()
    if label and not _CARD_RE.search(label):
        return label
    return '"%s"' % label


def flowchart_mermaid(nodes: List[Dict[str, Any]],
                      edges: List[Dict[str, Any]],
                      direction: str = "LR") -> str:
    """Kode Mermaid flowchart dari daftar node/edge.

    Node: ``{"id","label","shape"}`` (shape: rect/round/diamond/stadium/db).
    Edge: ``{"from","to","label"?,"style"?}`` (style: solid/dashed/thick).
    """
    if direction not in ("LR", "RL", "TB", "BT"):
        raise ValueError("direction harus LR/RL/TB/BT")
    ids = set()
    for n in nodes:
        if not _IDENT_RE.match(str(n.get("id", ""))):
            raise ValueError("id node tidak valid: %r" % n.get("id"))
        ids.add(n["id"])
    for e in edges:
        if e["from"] not in ids or e["to"] not in ids:
            raise ValueError("edge %r→%r merujuk node tak dikenal"
                             % (e["from"], e["to"]))
    lines = ["flowchart %s" % direction]
    for n in nodes:
        shape = _SHAPES.get(n.get("shape", "rect"), _SHAPES["rect"])
        lines.append("  %s%s" % (n["id"], shape % _quote(str(n.get("label", n["id"])))))
    for e in edges:
        arrow = _EDGES.get(e.get("style", "solid"), "-->")
        lbl = "|%s|" % _quote(str(e["label"])) if e.get("label") else ""
        lines.append("  %s %s%s %s" % (e["from"], arrow, lbl, e["to"]))
    return "\n".join(lines) + "\n"


def erd_mermaid(tables: List[Dict[str, Any]]) -> str:
    """Kode Mermaid erDiagram dari skema tabel.

    Tabel: ``{"name","columns":[{"name","type","pk"?,"fk"?}],
    "relations":[{"to","cardinality","label"}]}`` dengan cardinality
    salah satu: ``one-to-many`` / ``many-to-one`` / ``one-to-one``.
    """
    card_map = {"one-to-many": "||--o{", "many-to-one": "}o--||",
                "one-to-one": "||--||", "many-to-many": "}o--o{"}
    names = {t["name"].strip() for t in tables}
    lines = ["erDiagram"]
    for t in tables:
        for rel in t.get("relations", []):
            if rel["to"] not in names:
                raise ValueError("relasi ke tabel tak dikenal: %r" % rel["to"])
            card = card_map.get(rel.get("cardinality", "one-to-many"))
            if card is None:
                raise ValueError("cardinality tidak dikenal: %r"
                                 % rel["cardinality"])
            lines.append("  %s %s %s : %s" % (
                t["name"], card, rel["to"], _quote(str(rel.get("label", "relasi")))))
        cols = []
        for c in t.get("columns", []):
            attr = "%s %s" % (str(c["type"]).lower(), c["name"])
            if c.get("pk"):
                attr += " PK"
            elif c.get("fk"):
                attr += " FK"
            cols.append("    %s" % attr)
        if cols:
            lines.append("  %s {" % t["name"])
            lines.extend(cols)
            lines.append("  }")
    return "\n".join(lines) + "\n"


def mindmap_mermaid(root: str, branches: List[Any]) -> str:
    """Kode Mermaid mindmap; ``branches`` = daftar nested (str atau tuple)."""
    lines = ["mindmap", "  root((%s))" % _quote(root)]

    def walk(items: List[Any], depth: int) -> None:
        for it in items:
            if isinstance(it, (tuple, list)):
                seq = list(it)
                head = seq[0]
                children = seq[1] if len(seq) > 1 else []
            else:
                head, children = it, []
            lines.append("%s%s" % ("  " * (depth + 1), _quote(str(head))))
            if children:
                walk(children, depth + 1)

    walk(branches, 1)
    return "\n".join(lines) + "\n"


def validate_mermaid(code: str) -> Tuple[bool, List[str]]:
    """Validasi dasar kode Mermaid; kembalikan (ok, daftar masalah)."""
    issues: List[str] = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack: List[Tuple[str, int]] = []
    declared: set = set()
    in_flow = code.lstrip().startswith("flowchart")
    for ln, line in enumerate(code.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("%%"):
            continue
        if stripped.count('"') % 2 != 0:
            issues.append("baris %d: kutip ganda tidak berpasangan" % ln)
        m = re.match(r"^\s*([A-Za-z0-9_]+)", stripped)
        if m and not stripped.startswith(("flowchart", "erDiagram", "mindmap")):
            declared.add(m.group(1))
        for ch in stripped:
            if ch in pairs:
                stack.append((pairs[ch], ln))
            elif ch in ")]}" and (not stack or stack.pop()[0] != ch):
                issues.append("baris %d: braket '%s' tidak seimbang" % (ln, ch))
    if stack:
        issues.append("braket tidak tertutup hingga akhir: %s"
                      % ", ".join("%s(baris %d)" % (c, n) for c, n in stack))
    if in_flow:
        # Endpoint edge harus berupa id node yang dideklarasikan/dipakai.
        used = set()
        for a, b in re.findall(
                r"([A-Za-z0-9_]+)\s+(?:-{2,}>|={2,}>|\.-{2,}>)\s*(?:\|[^|]*\|\s*)?([A-Za-z0-9_]+)",
                code):
            used.update((a, b))
        unknown = used - declared
        if unknown:
            issues.append("edge merujuk node tak dideklarasikan: %s"
                          % sorted(unknown))
    return (len(issues) == 0), issues


def mermaid_html(code: str, title: str = "Diagram") -> str:
    """Pembungkus HTML: mermaid.js CDN + fallback offline + tombol salin kode."""
    ok, issues = validate_mermaid(code)
    warn = ("" if ok else
            '<div class="warn">Peringatan validasi: %s</div>'
            % _html.escape("; ".join(issues)))
    esc = code.replace("<", "&lt;").replace(">", "&gt;")
    return """<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<title>__TITLE__</title>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10.9.0/dist/mermaid.min.js"
 onerror="document.getElementById('offline').style.display='block'"></script>
<style>body{font:14px/1.5 sans-serif;margin:0;padding:16px;background:#f8fafc}
h1{font-size:18px}.diagram{background:#fff;border:1px solid #cbd5e1;
border-radius:8px;padding:12px;overflow:auto}
pre.code{background:#0f172a;color:#e2e8f0;border-radius:8px;padding:12px;
font:12px/1.5 monospace;white-space:pre-wrap}
#offline{display:none;background:#fef3c7;border:1px solid #d97706;
border-radius:8px;padding:10px;margin-bottom:10px}
.warn{background:#fee2e2;border:1px solid #dc2626;border-radius:8px;
padding:8px;margin-bottom:10px;color:#991b1b}</style></head><body>
<h1>__TITLE__</h1>
<div id="offline">Mode offline: mermaid.js CDN tidak dapat dimuat.
Diagram hanya tampil sebagai kode di bawah — unduh mermaid.min.js lalu
muat ulang dengan koneksi aktif.</div>__WARN__
<div class="diagram"><pre class="mermaid">__CODE__</pre></div>
<pre class="code">__CODE__</pre>
<script>if (window.mermaid) { mermaid.initialize({startOnLoad: true,
securityLevel: 'strict'}); }</script>
</body></html>""".replace("__TITLE__", _html.escape(title)).replace(
        "__WARN__", warn).replace("__CODE__", esc)


# --------------------------------------------------------------- Teknik 14.11

_THREE_TPL = """<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<title>__TITLE__</title>
<style>body{margin:0;overflow:hidden;background:#0b1220}
#stage{width:100vw;height:100vh}#hint{position:fixed;top:10px;left:10px;
color:#e2e8f0;font:13px sans-serif;background:#0009;padding:6px 10px;
border-radius:8px}#err{position:fixed;bottom:10px;left:10px;color:#fca5a5;
font:13px sans-serif;max-width:60vw}</style>
<script type="importmap">
{"imports": {
  "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
  "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
}}
</script></head><body>
<div id="hint">Seret = orbit • Gulir = zoom • Klik kanan = geser</div>
<div id="err"></div><div id="stage"></div>
<script type="application/json" id="scene-spec">__SPEC__</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
const SPEC = JSON.parse(document.getElementById('scene-spec').textContent);
const stage = document.getElementById('stage');
const renderer = new THREE.WebGLRenderer({antialias: true});
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
stage.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(SPEC.background || '#0b1220');
const cam = SPEC.camera || {};
const camera = new THREE.PerspectiveCamera(
  cam.fov || 60, innerWidth / innerHeight, 0.1, 2000);
camera.position.set(...(cam.position || [3, 2.5, 5]));
if (cam.look_at) { camera.lookAt(new THREE.Vector3(...cam.look_at)); }
(SPEC.lights || [{type: 'ambient', intensity: 0.7},
  {type: 'directional', intensity: 1.0, position: [5, 8, 4]}]).forEach(function (L) {
  var light;
  if (L.type === 'ambient') { light = new THREE.AmbientLight(L.color || 0xffffff, L.intensity ?? 1); }
  else if (L.type === 'point') { light = new THREE.PointLight(L.color || 0xffffff, L.intensity ?? 1, L.distance ?? 0);
    if (L.position) { light.position.set(...L.position); } }
  else { light = new THREE.DirectionalLight(L.color || 0xffffff, L.intensity ?? 1);
    if (L.position) { light.position.set(...L.position); } }
  scene.add(light);
});
(SPEC.objects || []).forEach(function (o) {
  var geo;
  if (o.type === 'sphere') { geo = new THREE.SphereGeometry(o.radius ?? 0.8, 32, 24); }
  else if (o.type === 'torus') { geo = new THREE.TorusGeometry(o.radius ?? 0.8, o.tube ?? 0.25, 24, 64); }
  else if (o.type === 'cylinder') { geo = new THREE.CylinderGeometry(o.radius ?? 0.5, o.radius ?? 0.5, o.height ?? 1.2, 32); }
  else if (o.type === 'plane') { geo = new THREE.PlaneGeometry(o.width ?? 10, o.depth ?? 10); }
  else { geo = new THREE.BoxGeometry(o.width ?? 1, o.height ?? 1, o.depth ?? 1); }
  var mat = new THREE.MeshStandardMaterial({color: o.color || '#7aa2ff',
    wireframe: !!o.wireframe, roughness: o.roughness ?? 0.45, metalness: o.metalness ?? 0.1});
  var mesh = new THREE.Mesh(geo, mat);
  if (o.position) { mesh.position.set(...o.position); }
  if (o.rotation) { mesh.rotation.set(...o.rotation); }
  mesh.userData.spin = o.spin || 0;
  scene.add(mesh);
});
if (SPEC.gltf && SPEC.gltf.url) {
  var loader = new GLTFLoader();
  loader.load(SPEC.gltf.url, function (g) { scene.add(g.scene); },
    undefined, function (e) {
      document.getElementById('err').textContent = 'GLTF gagal dimuat: ' + e;
    });
}
let controls = null;
if (SPEC.controls !== 'none') {
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(...((SPEC.controls_target) || [0, 0, 0]));
}
addEventListener('resize', function () {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
(function animate(t) {
  requestAnimationFrame(animate);
  scene.traverse(function (obj) {
    if (obj.userData && obj.userData.spin) { obj.rotation.y += obj.userData.spin * 0.01; }
  });
  if (controls) { controls.update(); }
  renderer.render(scene, camera);
})();
window.addEventListener('error', function (e) {
  document.getElementById('err').textContent = 'Galat runtime: ' + e.message;
});
</script></body></html>"""


def three_scene_html(spec: Dict[str, Any], title: str = "Viewport 3D") -> str:
    """HTML viewport Three.js dari spesifikasi scene JSON.

    Kunci spec: ``background``, ``camera`` (position/fov/look_at),
    ``lights`` (ambient/directional/point), ``objects``
    (box/sphere/torus/cylinder/plane + color/position/rotation/wireframe/spin),
    ``gltf`` (``{"url": ...}``), ``controls`` ("orbit"/"none").
    """
    if not isinstance(spec, dict):
        raise TypeError("spec harus dict")
    for o in spec.get("objects", []):
        if o.get("type") not in (None, "box", "sphere", "torus",
                                 "cylinder", "plane"):
            raise ValueError("tipe primitif tak dikenal: %r" % o.get("type"))
    payload = json.dumps(spec, ensure_ascii=False).replace("<", "\\u003c")
    return _THREE_TPL.replace("__TITLE__", _html.escape(title)).replace(
        "__SPEC__", payload)

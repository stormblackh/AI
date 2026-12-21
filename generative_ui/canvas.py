"""
Kanvas Artefak Generatif — pratinjau sandbox hot-reload + ekspor mandiri.

Rencana Upgrade — Aspek 14 (Interactive Generative UI & Live Artifact Canvas),
Teknik 14.1: Hot-Reloading Sandboxed React/HTML Canvas
Teknik 14.8: One-Click Standalone Export Bundler
Teknik 14.15: Responsive Mobile/Desktop Viewport Switcher

- ``ArtifactCanvas``: artefak HTML mandiri dengan tata letak berversi
  ``artifacts/canvas/<id>/index.html`` + ``versions/``, injeksi skrip
  live-reload (polling Last-Modified + fallback meta refresh), atribut
  sandbox iframe ketat, dan ``CanvasServer`` pratinjau http.server
  threading yang HANYA terikat 127.0.0.1:0.
- Bundler ekspor satu-klik: inline aset lokal → satu ``.html`` mandiri,
  header cetak PDF, dan paket ZIP proyek.
- ``viewport_switcher_html``: iframe srcdoc + toolbar preset 375/768/1280.

Seluruh logika murni Python stdlib; tidak ada akses jaringan saat import.
"""
from __future__ import annotations

import base64
import html as _html
import json
import re
import threading
import time
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

__all__ = [
    "ArtifactCanvas", "CanvasServer", "live_reload_js", "meta_refresh_tag",
    "inject_live_reload", "sandbox_iframe_attrs", "iframe_srcdoc",
    "inline_assets", "pdf_print_header", "export_standalone",
    "export_project_zip", "DEVICE_PRESETS", "viewport_switcher_html",
    "serve_preview",
]

# ---------------------------------------------------------------- Teknik 14.1

_LIVE_RELOAD_JS = """<script>
/* Skrip live-reload: polling header Last-Modified lalu reload otomatis. */
(function () {
  var last = null;
  function poll() {
    fetch(location.href, {method: 'HEAD', cache: 'no-store'})
      .then(function (r) {
        var m = r.headers.get('Last-Modified');
        if (last !== null && m && m !== last) { location.reload(); }
        last = m;
      }).catch(function () {});
  }
  setInterval(poll, __INTERVAL_MS__);
  poll();
})();
</script>"""

def live_reload_js(interval_ms: int = 1000) -> str:
    """Kembalikan snippet JS live-reload (polling HEAD Last-Modified).

    :param interval_ms: jeda polling dalam milidetik (minimum 250).
    :return: tag ``<script>`` siap disisipkan sebelum ``</body>``.
    """
    return _LIVE_RELOAD_JS.replace("__INTERVAL_MS__", str(max(250, int(interval_ms))))

def meta_refresh_tag(seconds: int = 2) -> str:
    """Fallback live-reload klasik via meta refresh (tanpa JavaScript)."""
    return '<meta http-equiv="refresh" content="%d">' % max(1, int(seconds))

def inject_live_reload(html_text: str, interval_ms: int = 1000,
                       meta_fallback: bool = True) -> str:
    """Sisipkan mekanisme live-reload ke dokumen HTML artefak."""
    tags = live_reload_js(interval_ms)
    if meta_fallback:
        tags += meta_refresh_tag(max(1, interval_ms // 1000))
    if "</body>" in html_text:
        return html_text.replace("</body>", tags + "\n</body>", 1)
    return html_text + tags

def sandbox_iframe_attrs(allow_scripts: bool = True, allow_forms: bool = False,
                         allow_modals: bool = False,
                         allow_same_origin: bool = False) -> str:
    """Bangun atribut ``sandbox`` iframe yang aman (default tanpa same-origin).

    Tanpa ``allow-same-origin`` kode di dalam iframe tidak dapat menyentuh
    cookie/DOM halaman induk — prinsip utama kanvas sandbox.
    """
    parts = []
    if allow_scripts:
        parts.append("allow-scripts")
    if allow_forms:
        parts.append("allow-forms")
    if allow_modals:
        parts.append("allow-modals")
    if allow_same_origin:
        parts.append("allow-same-origin")
    return 'sandbox="%s" referrerpolicy="no-referrer"' % " ".join(parts)

def iframe_srcdoc(html_content: str, attrs: Optional[str] = None) -> str:
    """Bungkus HTML menjadi ``<iframe srcdoc="...">`` yang di-escape aman."""
    esc = _html.escape(html_content, quote=True)
    return '<iframe srcdoc="%s" %s class="agent-canvas-frame"></iframe>' % (
        esc, attrs or sandbox_iframe_attrs())

class ArtifactCanvas:
    """Artefak kanvas dengan direktori berversi + hot-reload.

    Tata letak: ``<root>/artifacts/canvas/<id>/index.html`` untuk pratinjau
    terkini (dengan skrip live-reload), dan ``versions/vNNN.html`` (raw)
    beserta ``versions/dag.json`` untuk percabangan versi (lihat revision.py).
    """

    def __init__(self, root_dir: Path | str, canvas_id: Optional[str] = None,
                 title: str = "Artefak Kanvas") -> None:
        self.root = Path(root_dir).expanduser().resolve()
        self.canvas_id = canvas_id or ("cv-" + uuid.uuid4().hex[:10])
        self.title = title
        self.dir = self.root / "artifacts" / "canvas" / self.canvas_id
        self.versions_dir = self.dir / "versions"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.versions_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ penulisan
    def write(self, html_content: str, label: str = "revisi",
              reload_ms: int = 1000) -> str:
        """Tulis konten baru: simpan versi raw + perbarui index.html live.

        :return: ID versi (mis. ``v003``).
        """
        dag = self._load_dag()
        vid = "v%03d" % (len(dag["nodes"]) + 1)
        parent = dag.get("head")
        (self.versions_dir / (vid + ".html")).write_text(
            html_content, encoding="utf-8")
        dag["nodes"][vid] = {
            "parent": parent, "label": label,
            "ts": round(time.time(), 3), "title": self.title,
        }
        dag["head"] = vid
        self._save_dag(dag)
        # index.html = versi terkini + skrip live-reload terpasang
        (self.dir / "index.html").write_text(
            inject_live_reload(html_content, reload_ms), encoding="utf-8")
        return vid

    def read(self, version_id: Optional[str] = None) -> str:
        """Baca isi versi tertentu (default: head versi raw)."""
        if version_id is None:
            version_id = self._load_dag()["head"]
        return (self.versions_dir / (version_id + ".html")).read_text(
            encoding="utf-8")

    def versions(self) -> List[Dict]:
        """Daftar metadata versi (id, parent, label, ts) terurut waktu."""
        dag = self._load_dag()
        out = [{"id": v, **meta} for v, meta in dag["nodes"].items()]
        return sorted(out, key=lambda d: d.get("ts") or 0)

    def _dag_path(self) -> Path:
        return self.versions_dir / "dag.json"

    def _load_dag(self) -> Dict:
        p = self._dag_path()
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {"head": None, "nodes": {}}

    def _save_dag(self, dag: Dict) -> None:
        self._dag_path().write_text(
            json.dumps(dag, indent=2, ensure_ascii=False), encoding="utf-8")

class _CanvasHandler(BaseHTTPRequestHandler):
    """Handler file statis untuk CanvasServer (hanya baca, path dijaga)."""

    def do_GET(self) -> None:  # noqa: N802 (API http.server)
        root: Path = self.server.root  # type: ignore[attr-defined]
        raw = self.path.split("?", 1)[0].split("#", 1)[0]
        if raw in ("", "/"):
            listing = sorted(
                str(p.relative_to(root)) for p in root.rglob("index.html"))
            self._send(200, json.dumps(
                {"artifacts": listing}, ensure_ascii=False), "application/json")
            return
        target = (root / raw.lstrip("/")).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            self._send(403, '{"error": "path di luar root"}', "application/json")
            return
        if not target.is_file():
            self._send(404, '{"error": "tidak ditemukan"}', "application/json")
            return
        ctype = ("text/html; charset=utf-8" if target.suffix == ".html"
                 else "application/json" if target.suffix == ".json"
                 else "application/octet-stream")
        self._send(200, target.read_bytes(), ctype)

    def _send(self, code: int, body, ctype: str) -> None:
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")  # penting utk hot-reload
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args) -> None:  # senyapkan log default
        pass

class CanvasServer(ThreadingHTTPServer):
    """Server pratinjau threading, terikat ``127.0.0.1`` port acak (:0)."""

    daemon_threads = True

    def __init__(self, root_dir: Path | str, host: str = "127.0.0.1") -> None:
        self.root = Path(root_dir).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError("root_dir tidak ada: %s" % self.root)
        super().__init__((host, 0), _CanvasHandler)

    @property
    def url(self) -> str:
        """URL dasar pratinjau (mis. ``http://127.0.0.1:53112/``)."""
        host, port = self.server_address[:2]
        return "http://%s:%d/" % (host, port)

    def start(self) -> str:
        """Jalankan serve_forever di thread daemon; kembalikan URL."""
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self.url

    def stop(self) -> None:
        """Hentikan server dengan aman."""
        self.shutdown()
        self.server_close()


# ---------------------------------------------------------------- Teknik 14.8

_SCRIPT_RE = re.compile(
    r'<script([^>]*?)src="([^"]+)"([^>]*?)>\s*</script>', re.IGNORECASE)
_CSS_RE = re.compile(r'<link([^>]*?)href="([^"]+)"([^>]*?)>', re.IGNORECASE)
_IMG_RE = re.compile(r'<img([^>]*?)src="([^"]+)"([^>]*?)>', re.IGNORECASE)

def _read_local(base_dir: Path, url: str) -> Optional[bytes]:
    """Baca file lokal relatif base_dir; abaikan URL http/data/absolut."""
    if url.startswith(("http://", "https://", "data:", "//", "/")):
        return None
    p = (base_dir / url).resolve()
    try:
        p.relative_to(base_dir)
    except ValueError:
        return None
    return p.read_bytes() if p.is_file() else None

def inline_assets(html_text: str, base_dir: Path | str) -> str:
    """Inline-kan semua aset lokal (JS/CSS/img) ke dalam satu file HTML."""
    base = Path(base_dir).resolve()

    def sub_script(m: "re.Match[str]") -> str:
        data = _read_local(base, m.group(2))
        if data is None:
            return m.group(0)
        return "<script%s>%s</script>" % (
            (m.group(1) + " " + m.group(3)).strip(),
            data.decode("utf-8", "replace"))

    def sub_css(m: "re.Match[str]") -> str:
        data = _read_local(base, m.group(2))
        if data is None:
            return m.group(0)
        return "<style>%s</style>" % data.decode("utf-8", "replace")

    def sub_img(m: "re.Match[str]") -> str:
        data = _read_local(base, m.group(2))
        if data is None:
            return m.group(0)
        b64 = base64.b64encode(data).decode("ascii")
        ext = Path(m.group(2)).suffix.lstrip(".") or "bin"
        return '<img%ssrc="data:image/%s;base64,%s"%s>' % (
            m.group(1), ext, b64, m.group(3))

    html_text = _SCRIPT_RE.sub(sub_script, html_text)
    html_text = _CSS_RE.sub(sub_css, html_text)
    return _IMG_RE.sub(sub_img, html_text)

def pdf_print_header(title: str, subtitle: str = "") -> str:
    """Snippet header cetak-PDF: tampil hanya saat ``@media print``."""
    return (
        '<style>@media print{.print-header{display:block;position:fixed;'
        'top:0;left:0;right:0;font:600 12px/1.4 sans-serif;padding:6px 10px;'
        'border-bottom:1px solid #999}}.print-header{display:none}</style>'
        '<div class="print-header">%s%s</div>'
    ) % (_html.escape(title),
         (" — " + _html.escape(subtitle)) if subtitle else "")

def export_standalone(html_text: str, base_dir: Path | str, out_path: Path | str,
                      title: str = "Artefak", subtitle: str = "") -> Path:
    """Ekspor satu file HTML mandiri: aset lokal di-inline + header PDF."""
    bundled = inline_assets(html_text, base_dir)
    if "</body>" in bundled:
        bundled = bundled.replace(
            "</body>", pdf_print_header(title, subtitle) + "\n</body>", 1)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(bundled, encoding="utf-8")
    return out

def export_project_zip(artifact_dir: Path | str, out_path: Path | str) -> Path:
    """Kemas seluruh direktori proyek artefak menjadi satu berkas ZIP."""
    src = Path(artifact_dir).resolve()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(src))
    return out


# --------------------------------------------------------------- Teknik 14.15

DEVICE_PRESETS: List[Dict] = [
    {"name": "mobile", "label": "Ponsel", "width": 375, "height": 667},
    {"name": "tablet", "label": "Tablet", "width": 768, "height": 1024},
    {"name": "desktop", "label": "Desktop", "width": 1280, "height": 800},
]
"""Preset viewport: 375 / 768 / 1280 piksel (Teknik 14.15)."""

def viewport_switcher_html(content_html: str,
                           presets: Optional[List[Dict]] = None,
                           title: str = "Pratinjau Responsif") -> str:
    """Halaman pengujian viewport: toolbar preset + iframe srcdoc sandbox.

    Tombol preset mengubah lebar iframe sehingga tata letak responsif
    artefak dapat diperiksa langsung tanpa membuka DevTools peramban.
    """
    presets = presets or DEVICE_PRESETS
    buttons = "".join(
        '<button data-w="%d" class="vw-btn%s">%s<br><small>%d×%d</small>'
        "</button>" % (p["width"], " active" if i == len(presets) - 1 else "",
                       _html.escape(p["label"]), p["width"], p["height"])
        for i, p in enumerate(presets))
    tpl = """<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8">
<title>__TITLE__</title>
<style>
body{font:14px/1.45 sans-serif;margin:0;background:#f3f4f6}
.vw-bar{display:flex;gap:8px;padding:10px;background:#111827;color:#fff;
align-items:center;position:sticky;top:0;z-index:9}
.vw-bar strong{margin-right:auto}
.vw-btn{background:#374151;color:#e5e7eb;border:1px solid #4b5563;border-radius:8px;
padding:6px 12px;cursor:pointer;text-align:center;line-height:1.25}
.vw-btn.active{background:#2563eb;border-color:#60a5fa}
.vw-stage{display:flex;justify-content:center;padding:18px}
.vw-frame{background:#fff;border:1px solid #9ca3af;border-radius:8px;
box-shadow:0 8px 24px rgba(0,0,0,.15);transition:width .25s;height:__H__px;overflow:auto}
</style></head><body>
<div class="vw-bar"><strong>__TITLE__</strong>__BUTTONS__</div>
<div class="vw-stage"><iframe id="vw-frame" class="vw-frame" __ATTRS__
width="__W__" srcdoc="__CONTENT__"></iframe></div>
<script>
var frame = document.getElementById('vw-frame');
var btns = document.querySelectorAll('.vw-btn');
btns.forEach(function (b) {
  b.addEventListener('click', function () {
    btns.forEach(function (x) { x.classList.remove('active'); });
    b.classList.add('active');
    frame.width = b.getAttribute('data-w');
  });
});
</script></body></html>"""
    return (tpl.replace("__TITLE__", _html.escape(title))
               .replace("__BUTTONS__", buttons)
               .replace("__W__", str(presets[-1]["width"]))
               .replace("__H__", str(presets[-1]["height"]))
               .replace("__ATTRS__", sandbox_iframe_attrs())
               .replace("__CONTENT__", _html.escape(content_html, quote=True)))

def serve_preview(canvas: ArtifactCanvas, host: str = "127.0.0.1"
                  ) -> Tuple[CanvasServer, str]:
    """Mulai server pratinjau untuk sebuah kanvas; kembalikan (server, url)."""
    srv = CanvasServer(canvas.root, host=host)
    return srv, srv.start()

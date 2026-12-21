"""
Runtime Kanvas: Eksekusi Pyodide, Form Dinamis Skema, Tangkapan Galat.

Rencana Upgrade — Aspek 14 (Interactive Generative UI & Live Artifact Canvas),
Teknik 14.6: Client-Side WebAssembly (Pyodide) Execution
Teknik 14.9: Schema-Driven Dynamic Form Generator
Teknik 14.14: Console Error & Runtime Log Auto-Capture

- ``pyodide_html``: HTML menjalankan Python pengguna di Pyodide (WASM)
  dengan div penangkap stdout/stderr + pemuatan dari CDN.
- ``validate_python`` + ``SandboxRunner``: validasi ``ast.parse`` (allowlist
  impor) lalu eksekusi aman ber-thread + timeout + builtins terbatas.
- ``form_from_schema`` / ``validate_value``: JSON Schema → formulir HTML
  bersih + JS pengumpul nilai + validasi cermin batasan skema.
- ``error_capture_js`` / ``RuntimeLogCollector`` / ``make_log_handler``:
  penangkap ``window.onerror`` + hook console → POST ``/agent/log`` →
  kolektor JSONL + penganalisis galat berulang. Murni stdlib saat import;
  CDN hanya dirujuk di HTML hasil.
"""
from __future__ import annotations

import ast, html as _html, io, json, re, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["pyodide_html", "validate_python", "SandboxRunner",
           "form_from_schema", "validate_value", "error_capture_js",
           "RuntimeLogCollector", "make_log_handler", "start_log_server"]

# ------------------------------------------------------- Teknik 14.6/14.9/14.14

_PYODIDE_TPL = """<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<title>__TITLE__</title>
<script src="https://cdn.jsdelivr.net/pyodide/v0.25.0/full/pyodide.js"
 onerror="document.getElementById('py-err').textContent =
   'Pyodide CDN tidak dapat dimuat — periksa koneksi internet.'"></script>
<style>body{font:14px/1.5 sans-serif;margin:0;padding:16px;max-width:820px}h1{font-size:18px}
pre{background:#0f172a;color:#e2e8f0;border-radius:8px;padding:12px;min-height:60px;white-space:pre-wrap;font:12px/1.5 monospace}
.err{background:#450a0a;color:#fecaca}label{font-weight:600}#status{color:#64748b;font-size:12px}</style></head><body>
<h1>__TITLE__</h1><div id="status">memuat Pyodide (WebAssembly)…</div>
<label>Stdout</label><pre id="py-out"></pre><label>Stderr / Galat</label><pre id="py-err" class="err"></pre>
<script>
async function main() {
  var out = document.getElementById('py-out'), err = document.getElementById('py-err');
  var status = document.getElementById('status');
  try {
    var pyodide = await loadPyodide();
    pyodide.setStdout({batched: function (s) { out.textContent += s + "\\n"; }});
    pyodide.setStderr({batched: function (s) { err.textContent += s + "\\n"; }});
    if (__PACKAGES__.length) { status.textContent = 'memuat paket…';
      await pyodide.loadPackage(__PACKAGES__); }
    status.textContent = 'menjalankan skrip…';
    await pyodide.runPythonAsync(__CODE__);
    status.textContent = 'selesai pada ' + new Date().toLocaleTimeString();
  } catch (e) { err.textContent += String(e); status.textContent =
    'gagal — galat tercatat utk auto-perbaikan agen'; } }
main();
</script></body></html>"""

def pyodide_html(code: str, title: str = "Eksekusi Python (Pyodide)",
                 packages: Optional[List[str]] = None) -> str:
    """HTML yang menjalankan ``code`` di Pyodide dengan stdout terdokumentasi.

    ``code`` divalidasi ``validate_python`` dulu; ``packages`` = paket
    Pyodide opsional (mis. ``["numpy"]``).
    """
    ok, err = validate_python(code)
    if not ok:
        raise SyntaxError("kode tidak lolos validasi ast.parse: %s" % err)
    esc = json.dumps(code, ensure_ascii=False)  # aman utk disisipkan ke JS
    return (_PYODIDE_TPL.replace("__TITLE__", title)
            .replace("__PACKAGES__", json.dumps(packages or [])).replace("__CODE__", esc))


SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "int": int, "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "print": print, "range": range, "reversed": reversed,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "pow": pow, "True": True, "False": False,
    "None": None}
"""Subset builtins yang diizinkan di SandboxRunner (tanpa open/exec/eval)."""

def validate_python(code: str,
                    allowed_modules: Optional[set] = None) -> Tuple[bool, str]:
    """Validasi kode dengan ``ast.parse`` + allowlist modul; → (ok, pesan)."""
    allowed = (allowed_modules if allowed_modules is not None
               else set(SandboxRunner.DEFAULT_ALLOWED))
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, "SyntaxError: %s (baris %d)" % (e.msg, e.lineno or 0)
    for node in ast.walk(tree):
        names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                 else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        for name in names:
            root = (name or "").split(".")[0]
            if root and root not in allowed:
                return False, "ImportError: modul %r tidak diizinkan" % name
    return True, "ok"

class SandboxRunner:
    """Pelari kode sisi-server: validasi dulu (ast.parse), lalu eksekusi aman.

    Eksekusi berjalan di thread daemon dengan buffer stdout thread-aman dan
    timeout; builtins dibatasi ``SAFE_BUILTINS`` + ``__import__`` khusus.
    """

    DEFAULT_ALLOWED = {"math", "json", "statistics", "random", "itertools",
                       "functools", "re", "datetime", "time", "decimal"}

    def __init__(self, allowed_modules: Optional[set] = None, timeout_s: float = 2.0) -> None:
        self.allowed = set(allowed_modules or self.DEFAULT_ALLOWED)
        self.timeout_s = timeout_s

    def run(self, code: str) -> Dict[str, Any]:
        """Jalankan kode; kembalikan ``{ok, stdout, error, timed_out, ms}``."""
        ok, err = validate_python(code, self.allowed)
        if not ok:
            return {"ok": False, "stdout": "", "error": err, "timed_out": False, "ms": 0.0}
        import importlib

        def guarded_import(name: str, *a: Any, **k: Any) -> Any:
            root = name.split(".")[0]
            if root not in self.allowed:
                raise ImportError("modul %r tidak diizinkan" % name)
            return importlib.import_module(name)

        buf = io.StringIO()

        def sandbox_print(*args: Any, sep: str = " ", end: str = "\n",
                          **_kw: Any) -> None:
            # Pengganti print(): tulis ke buffer thread-aman. redirect_stdout
            # tidak dipakai karena ia memutasi sys.stdout global.
            buf.write(sep.join(str(a) for a in args) + end)

        g: Dict[str, Any] = {"__builtins__": {**SAFE_BUILTINS, "print": sandbox_print,
            "__import__": guarded_import, "__name__": "__sandbox__"}}
        result: Dict[str, Any] = {"ok": True, "stdout": "", "error": "",
                                  "timed_out": False, "ms": 0.0}

        def target() -> None:  # terima semua exception agar terlapor utuh
            try:
                exec(compile(code, "<sandbox>", "exec"), g)  # noqa: S102
            except BaseException as e:
                result["error"] = "%s: %s" % (type(e).__name__, e)
                result["ok"] = False

        t0 = time.monotonic()
        th = threading.Thread(target=target, daemon=True)
        th.start()
        th.join(self.timeout_s)
        result["ms"] = round((time.monotonic() - t0) * 1000, 2)
        if th.is_alive():  # thread daemon tak bisa dibunuh — tandai timeout
            result.update(ok=False, timed_out=True, error=(
                "TimeoutError: eksekusi melebihi %.1fs" % self.timeout_s))
        result["stdout"] = buf.getvalue()
        return result


_INPUT_TYPE = {"string": "text", "number": "number",
               "integer": "number", "boolean": "checkbox"}

def _h(s: str) -> str:
    """Escape HTML kecil untuk atribut/teks formulir."""
    return _html.escape(str(s), quote=True)

def _field_html(name: str, prop: Dict[str, Any], required: bool) -> str:
    """Render satu field formulir dari properti JSON Schema."""
    typ = prop.get("type", "string")
    label, req = prop.get("title", name), " required" if required else ""
    star = ' <span class="req">*</span>' if required else ""
    if "enum" in prop:
        opts = "".join('<option value="%s">%s</option>'
                       % (_h(v), _h(str(v))) for v in prop["enum"])
        return ('<div class="field"><label>%s%s</label><select name="%s" data-type="string"%s>'
                '<option value="">— pilih —</option>%s</select></div>'
                % (_h(label), star, name, req, opts))
    itype = _INPUT_TYPE.get(typ, "text")
    extra = ' step="1"' if typ == "integer" else ""
    if typ in ("number", "integer"):
        for attr, key in (("min", "minimum"), ("max", "maximum")):
            if key in prop:
                extra += ' %s="%s"' % (attr, prop[key])
    if "pattern" in prop and typ == "string":
        extra += ' pattern="%s"' % _h(str(prop["pattern"]))
    default = prop.get("default", "")
    if typ == "boolean":
        return ('<div class="field"><label>%s%s</label><input type="checkbox" name="%s" '
                'data-type="boolean"%s></div>'
                % (_h(label), star, name, " checked" if default else ""))
    return ('<div class="field"><label>%s%s</label><input type="%s" name="%s" '
            'data-type="%s" value="%s"%s></div>'
            % (_h(label), star, itype, name, typ, _h(str(default)), extra + req))

def form_from_schema(schema: Dict[str, Any]) -> str:
    """JSON Schema → formulir HTML bersih + JS kumpul & validasi cermin.

    Mendukung type/enum/minimum/maximum/pattern/required/default/title.
    ``collectForm()`` menghasilkan objek nilai; ``validateForm()``
    memeriksa batasan yang sama di browser.
    """
    props = schema.get("properties", {})
    required = set(schema.get("required", []))
    fields = "\n".join(_field_html(n, p, n in required)
                       for n, p in props.items())
    js_rules = json.dumps({n: {"type": p.get("type", "string"),
        "required": n in required, "minimum": p.get("minimum"),
        "maximum": p.get("maximum"), "pattern": p.get("pattern"),
        "enum": p.get("enum")} for n, p in props.items()}, ensure_ascii=False)
    return """<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<title>__TITLE__</title><style>
:root{--bd:#cbd5e1;--tx:#0f172a;--ac:#2563eb}
body{font:15px/1.5 sans-serif;margin:0;padding:20px;max-width:560px;color:var(--tx)}h1{font-size:19px}
.field{margin-bottom:14px}label{display:block;font-weight:600;margin-bottom:4px}
input,select{width:100%;padding:8px 10px;border:1px solid var(--bd);border-radius:8px;font:inherit;box-sizing:border-box}
input:focus,select:focus{outline:2px solid var(--ac);border-color:var(--ac)}.req{color:#dc2626}.msg{color:#dc2626;font-size:12px;min-height:14px}
button{background:var(--ac);color:#fff;border:0;border-radius:8px;padding:10px 18px;font:600 15px sans-serif;cursor:pointer}
#result{margin-top:14px;background:#f1f5f9;border-radius:8px;padding:10px;font:12px/1.5 monospace;white-space:pre-wrap}</style></head><body>
<h1>__TITLE__</h1><p class="desc">__DESC__</p>
<form id="agent-form" onsubmit="return false">__FIELDS__
<button id="send">Kirim ke Agen</button></form>
<div class="msg" id="msg"></div><div id="result"></div>
<script>
var RULES = __RULES__;
function collectForm() {
  var form = document.getElementById('agent-form'), out = {};
  Object.keys(RULES).forEach(function (n) {
    var el = form.elements[n]; if (!el) { return; }
    var t = RULES[n].type;
    if (t === 'boolean') { out[n] = el.checked; }
    else if (t === 'number' || t === 'integer') { out[n] = el.value === '' ? null : parseFloat(el.value); }
    else { out[n] = el.value; } });
  return out; }
function validateForm() {
  var form = document.getElementById('agent-form'), errs = [];
  Object.keys(RULES).forEach(function (n) {
    var el = form.elements[n]; if (!el) { return; }
    var r = RULES[n], v = el.value;
    if (r.required && (v === '' || (r.type === 'boolean' && !el.checked))) { errs.push(n + ' wajib diisi'); return; }
    if (r.type === 'number' || r.type === 'integer') {
      var num = parseFloat(v);
      if (v !== '' && isNaN(num)) { errs.push(n + ' harus angka'); return; }
      if (r.minimum !== undefined && num < r.minimum) { errs.push(n + ' < min ' + r.minimum); }
      if (r.maximum !== undefined && num > r.maximum) { errs.push(n + ' > maks ' + r.maximum); } }
    if (r.pattern && v !== '' && !(new RegExp(r.pattern)).test(v)) { errs.push(n + ' tidak sesuai pola ' + r.pattern); }
    if (r.enum && v !== '' && r.enum.indexOf(v) < 0 && r.enum.indexOf(Number(v)) < 0) { errs.push(n + ' harus salah satu ' + r.enum); } });
  return errs; }
document.getElementById('send').addEventListener('click', function () {
  var errs = validateForm();
  document.getElementById('msg').textContent = errs.length ? errs.join('; ') : '';
  var out = collectForm();
  document.getElementById('result').textContent = JSON.stringify(out, null, 2);
  if (!errs.length) { parent.postMessage({type: 'agent_form_submit', value: out}, '*'); } });
</script></body></html>""".replace(
        "__TITLE__", _h(schema.get("title", "Formulir Agen"))).replace(
        "__DESC__", _h(schema.get("description", ""))).replace(
        "__FIELDS__", fields).replace("__RULES__", js_rules)

def validate_value(name: str, value: Any, prop: Dict[str, Any]) -> List[str]:
    """Validasi satu nilai terhadap properti skema (cermin sisi Python)."""
    errs: List[str] = []
    typ = prop.get("type", "string")
    if typ in ("number", "integer"):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return ["%s harus angka" % name]
        if prop.get("minimum") is not None and value < prop["minimum"]:
            errs.append("%s < minimum %s" % (name, prop["minimum"]))
        if prop.get("maximum") is not None and value > prop["maximum"]:
            errs.append("%s > maximum %s" % (name, prop["maximum"]))
        if typ == "integer" and int(value) != value:
            errs.append("%s harus bilangan bulat" % name)
    elif typ == "boolean" and not isinstance(value, bool):
        errs.append("%s harus boolean" % name)
    elif "enum" in prop and value not in prop["enum"]:
        errs.append("%s harus salah satu %s" % (name, prop["enum"]))
    elif "pattern" in prop and isinstance(value, str):
        if not re.search(str(prop["pattern"]), value):
            errs.append("%s tidak sesuai pola %s" % (name, prop["pattern"]))
    return errs


_ERROR_CAPTURE_JS = """<script>
/* Teknik 14.14: tangkap window.onerror + hook console -> POST /agent/log. */
(function () {
  function post(rec) {
    rec.ts = Date.now(); rec.href = location.href;
    fetch('__ENDPOINT__', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(rec)}).catch(function () {}); }
  window.addEventListener('error', function (ev) {
    post({source: 'window.onerror', level: 'error', message: ev.message, file: ev.filename, line: ev.lineno,
      col: ev.colno, stack: ev.error && ev.error.stack ? String(ev.error.stack).slice(0, 4000) : null}); });
  window.addEventListener('unhandledrejection', function (ev) {
    post({source: 'unhandledrejection', level: 'error', message: String(ev.reason)}); });
  ['error', 'warn'].forEach(function (lvl) {
    var orig = console[lvl].bind(console);
    console[lvl] = function () {
      post({source: 'console.' + lvl, level: lvl, message: Array.from(arguments).map(String).join(' ')});
      orig.apply(null, arguments); }; });
})();
</script>"""

def error_capture_js(endpoint: str = "/agent/log") -> str:
    """Snippet penangkap galat JS → POST JSON ke endpoint kolektor."""
    return _ERROR_CAPTURE_JS.replace("__ENDPOINT__", endpoint)

class RuntimeLogCollector:
    """Kolektor log JSONL sisi-server + penganalisis galat berulang."""

    def __init__(self, jsonl_path: Path | str) -> None:
        self.path = Path(jsonl_path)
        if not self.path.parent.exists():  # siapkan direktori log
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Tambah satu rekaman log (ts diisi otomatis bila kosong)."""
        rec = dict(record)
        rec.setdefault("ts", int(time.time() * 1000))
        rec.setdefault("level", "error")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def records(self) -> List[Dict[str, Any]]:
        """Baca seluruh rekaman JSONL; baris korup dilewati."""
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # baris korup dilewati
        return out

    def analyze(self, min_repeat: int = 3) -> List[Dict[str, Any]]:
        """Tandai pesan galat yang berulang ≥ ``min_repeat`` kali."""
        counts: Dict[Tuple[str, str], int] = {}
        first_seen: Dict[Tuple[str, str], int] = {}
        for r in self.records():
            key = (str(r.get("source", "?")), str(r.get("message", ""))[:200])
            counts[key] = counts.get(key, 0) + 1
            first_seen.setdefault(key, r.get("ts", 0))
        flagged = []
        for (src, msg), n in sorted(counts.items(), key=lambda kv: -kv[1]):
            if n >= min_repeat:
                flagged.append({"source": src, "message": msg, "count": n,
                                "first_seen": first_seen[(src, msg)], "action":
                                "perbaiki otomatis: galat stabil berulang, "
                                "kandidat auto-fix"})
        return flagged

def make_log_handler(collector: RuntimeLogCollector, endpoint: str = "/agent/log") -> type:
    """Buat kelas handler HTTP POST endpoint log (untuk ThreadingHTTPServer)."""

    class _LogHandler(BaseHTTPRequestHandler):  # handler POST log kanvas
        def do_POST(self) -> None:  # noqa: N802 (API http.server)
            if self.path.split("?", 1)[0] != endpoint:  # bukan endpoint log
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                rec = json.loads(raw.decode("utf-8"))
                if not isinstance(rec, dict):
                    raise ValueError("body bukan objek JSON")
                stored = collector.append(rec)
                body, code = json.dumps({"ok": True, "ts": stored["ts"]}), 200
            except (ValueError, json.JSONDecodeError) as e:
                body, code = json.dumps({"ok": False, "error": str(e)}), 400
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args) -> None:
            pass  # senyap: log akses tidak menulis ke kolektor

    return _LogHandler

def start_log_server(collector: RuntimeLogCollector, endpoint: str = "/agent/log",
                     host: str = "127.0.0.1") -> Tuple[ThreadingHTTPServer, str]:
    """Jalankan server kolektor log di thread daemon; kembalikan (srv, url)."""
    srv = ThreadingHTTPServer((host, 0), make_log_handler(collector, endpoint))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://%s:%d%s" % (host, srv.server_address[1], endpoint)

"""
generative_ui — Interactive Generative UI & Live Artifact Canvas (Aspek 14).

Rencana Upgrade — Aspek 14 (Interactive Generative UI & Live Artifact Canvas):
paket yang menghadirkan kanvas artefak interaktif ala Claude Artifacts /
Gemini Canvas di samping obrolan agen.

Modul & teknik yang direalisasikan:
- canvas.py    — Teknik 14.1 Hot-Reloading Sandboxed Canvas,
                 Teknik 14.8 One-Click Standalone Export Bundler,
                 Teknik 14.15 Responsive Viewport Switcher.
- binding.py   — Teknik 14.2 Bidirectional UI-to-Agent State Binding,
                 Teknik 14.10 Visual DOM Element Inspector.
- revision.py  — Teknik 14.3 Inline Diff & Targeted Section Revision,
                 Teknik 14.7 Multi-Version Artifact Branching & Comparison.
- dashboards.py— Teknik 14.4 Live Data-Bound Dashboard Synthesis,
                 Teknik 14.13 Interactive Math & Equation Sandbox.
- diagrams.py  — Teknik 14.5 Interactive Diagram/Flowchart Rendering,
                 Teknik 14.11 Live 3D WebGL/Three.js Viewport Embed.
- runtime.py   — Teknik 14.6 Client-Side Pyodide Execution,
                 Teknik 14.9 Schema-Driven Dynamic Form Generator,
                 Teknik 14.14 Console Error & Runtime Log Auto-Capture.

Seluruh modul murni Python stdlib saat import (pustaka pihak-ketiga dan CDN
hanya dirujuk malas/di HTML hasil). Fungsi ``SMOKE()`` menjalankan uji cepat
tanpa dependensi eksternal sama sekali.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Tuple

__all__ = ["SMOKE"]

__version__ = "1.0.0"


def _t(name: str, fn) -> Tuple[str, bool, str]:
    """Bungkus satu uji SMOKE menjadi (nama, lolos, detail)."""
    try:
        detail = fn()
        return (name, True, detail or "ok")
    except Exception as e:  # noqa: BLE001 — laporan SMOKE harus tahan apa pun
        return (name, False, "%s: %s" % (type(e).__name__, e))


def SMOKE() -> List[Tuple[str, bool, str]]:
    """Uji asap seluruh modul; hanya stdlib + tempfile + socket localhost.

    :return: daftar ``(nama, lolos, detail)``.
    """
    from . import binding, canvas, dashboards, diagrams, revision, runtime

    results: List[Tuple[str, bool, str]] = []
    tmp = tempfile.TemporaryDirectory(prefix="gui-smoke-")
    tmpdir = Path(tmp.name)

    # ---- 14.1 kanvas berversi + hot-reload ---------------------------------
    def t_canvas():  # noqa: D401 — uji
        c = canvas.ArtifactCanvas(tmpdir, canvas_id="cv-test", title="Demo")
        v1 = c.write("<html><body><h1>Halo</h1></body></html>", "awal")
        v2 = c.write("<html><body><h1>Halo Dunia</h1></body></html>", "revisi")
        idx = (c.dir / "index.html").read_text(encoding="utf-8")
        assert (c.versions_dir / "v001.html").exists()
        assert "Last-Modified" in idx and "http-equiv" in idx
        assert c.read(v1) != c.read(v2) and c.read(v2).count("Dunia") == 1
        return "versi %s,%s + live-reload aktif di index.html" % (v1, v2)
    results.append(_t("14.1 canvas berversi + hot-reload", t_canvas))

    def t_sandbox():  # noqa: D401 — uji
        attrs = canvas.sandbox_iframe_attrs(allow_scripts=True)
        assert "allow-scripts" in attrs and "allow-same-origin" not in attrs
        frame = canvas.iframe_srcdoc('<script>alert(1)</script>')
        assert "&lt;script&gt;" in frame and 'sandbox="' in frame
        return "iframe sandbox ketat tanpa same-origin"
    results.append(_t("14.1 sandbox iframe", t_sandbox))

    def t_server():  # noqa: D401 — uji (socket loopback lokal saja)
        c = canvas.ArtifactCanvas(tmpdir, canvas_id="cv-test")
        c.write("<html><body>isi</body></html>", "uji")
        srv = canvas.CanvasServer(c.root)
        url = srv.start()
        try:
            body = urllib.request.urlopen(
                url + "artifacts/canvas/cv-test/index.html",
                timeout=5).read().decode()
            listing = json.loads(urllib.request.urlopen(url, timeout=5).read())
            assert "isi" in body and any("cv-test" in a for a in
                                         listing["artifacts"])
            try:
                urllib.request.urlopen(url + "../../etc/passwd", timeout=5)
                raise AssertionError("path traversal lolos")
            except urllib.error.HTTPError as trav:
                assert trav.code in (403, 404)
                return ("server localhost:0 hidup; traversal ditolak (HTTP %d)"
                        % trav.code)
            raise AssertionError("tidak tertangani")
        finally:
            srv.stop()
    results.append(_t("14.1 CanvasServer localhost:0", t_server))

    # ---- 14.8 bundler ekspor ------------------------------------------------
    def t_export():  # noqa: D401 — uji
        adir = tmpdir / "artifacts" / "canvas" / "cv-test"
        (adir / "app.js").write_text("console.log('inline');",
                                     encoding="utf-8")
        (adir / "style.css").write_text("b{color:red}", encoding="utf-8")
        html = ('<html><head><link href="style.css"></head><body>'
                '<script src="app.js"></script></body></html>')
        out = canvas.export_standalone(html, adir, tmpdir / "bundled.html",
                                       "Judul", "Subjudul")
        txt = out.read_text(encoding="utf-8")
        assert "console.log" in txt and "color:red" in txt
        assert 'src="app.js"' not in txt and "@media print" in txt
        z = canvas.export_project_zip(adir, tmpdir / "projek.zip")
        import zipfile as zf
        with zf.ZipFile(z) as f:
            names = f.namelist()
        assert "index.html" in names and "app.js" in names
        return "aset ter-inline, header PDF, ZIP %d berkas" % len(names)
    results.append(_t("14.8 export bundler mandiri", t_export))

    def t_viewport():  # noqa: D401 — uji
        page = canvas.viewport_switcher_html("<p>responsif</p>")
        for w in (375, 768, 1280):
            assert str(w) in page
        assert "srcdoc=" in page and "vw-btn" in page
        return "preset 375/768/1280 + toolbar aktif"
    results.append(_t("14.15 viewport switcher", t_viewport))

    # ---- 14.2 / 14.10 binding + inspektor -----------------------------------
    def t_binding():  # noqa: D401 — uji
        b = binding.Binding("slider-1", "threshold", "input", "number", "both")
        js = binding.bridge_js([b])
        assert "agent_state_delta" in js and '"stateKey"' in js
        store = binding.AgentStateStore({"threshold": 0})
        store.register([b])
        ok, _ = store.apply_delta({"key": "threshold", "value": "0.75",
                                   "elementId": "slider-1", "ts": 1})
        assert ok and store.get("threshold") == 0.75
        ok2, msg = store.apply_delta({"key": "threshold", "value": "abc"})
        assert not ok2 and len(store.history) == 1
        return "delta 0.75 diterapkan; nilai non-angka ditolak (%s)" % msg
    results.append(_t("14.2 binding dua-arah", t_binding))

    def t_inspector():  # noqa: D401 — uji
        html = '<input id="inp-a" type="range"><button id="btn-go">Go</button>'
        ann = binding.annotate_elements(
            html, {"inp-a": "slider-utama", "btn-go": "tombol-eksekusi"})
        assert 'data-agent-id="slider-utama"' in ann
        js = binding.inspector_js()
        assert "agent_element_feedback" in js and "getBoundingClientRect" in js
        assert "agent-inspect-focus" in binding.highlight_overlay_css()
        p = binding.build_feedback_payload("slider-utama", "input", "75")
        assert p["type"] == "agent_element_feedback"
        return "anotasi data-agent-id + payload JSON siap"
    results.append(_t("14.10 inspektor elemen visual", t_inspector))

    # ---- 14.3 / 14.7 revisi + percabangan -----------------------------------
    def t_revision():  # noqa: D401 — uji
        doc = revision.SectionedDocument(
            "<h1>Judul</h1><h2>Metode</h2><p>langkah lama</p><h2>Hasil</h2>")
        assert len(doc.ids()) >= 2
        sid = next(s.id for s in doc.sections if "langkah lama" in s.content)
        diff = revision.section_unified_diff(doc, sid, "<p>langkah baru</p>")
        assert "-<h2>Metode</h2>" in diff and "+<p>langkah baru</p>" in diff
        patched = revision.apply_section_patch(doc, sid, "<p>langkah baru</p>")
        assert "langkah baru" in patched.to_html()
        lain = next(s.id for s in doc.sections if s.id != sid)
        assert (patched.get(lain).content == doc.get(lain).content)
        ba = revision.before_after_html(doc.to_html(), patched.to_html())
        assert "Sebelum" in ba and "Sesudah" in ba
        return "diff seksi %r diterapkan terarah; seksi lain utuh" % sid
    results.append(_t("14.3 diff & revisi seksi", t_revision))

    def t_dag():  # noqa: D401 — uji
        dag = revision.VersionDAG(tmpdir / "vdir")
        v1 = dag.commit("<p>satu</p>", "awal")
        v2 = dag.commit("<p>dua</p>", "edit")
        v3 = dag.branch(v1, "cabang eksperimen")
        v4 = dag.revert_to(v1)
        assert dag.read(v4) == "<p>satu</p>" and dag.head == v4
        assert dag.ancestry(v3)[:1] == [v3] and v1 in dag.ancestry(v3)
        page = revision.compare_page(dag, v2, v3)
        assert v2 in page and v3 in page and "diff" in page
        return "DAG %s→%s, cabang %s, revert %s, halaman compare jadi" % (
            v1, v2, v3, v4)
    results.append(_t("14.7 branching & perbandingan versi", t_dag))

    # ---- 14.4 / 14.13 dashboard + sandbox matematika -------------------------
    def t_dash_csv():  # noqa: D401 — uji
        csvp = tmpdir / "data.csv"
        csvp.write_text("bulan,omzet\nJan,10\nFeb,25\nMar,18\n",
                        encoding="utf-8")
        out = dashboards.dashboard_from_csv(
            csvp, "bulan", ["omzet"], engine="chartjs",
            out_dir=tmpdir / "dash", title="Omzet")
        idx = (tmpdir / "dash" / "index.html").read_text(encoding="utf-8")
        assert "chart.umd.min.js" in idx and "data.json" in idx
        dj = dashboards.rewrite_data(tmpdir / "dash", ["Jan", "Feb"],
                                     [{"label": "omzet", "data": [1, 2]}])
        assert json.loads(dj.read_text(encoding="utf-8"))["labels"] == ["Jan", "Feb"]
        return "%s + data.json ditulis ulang utk auto-refresh" % out.name
    results.append(_t("14.4 dashboard dari CSV", t_dash_csv))

    def t_dash_sql():  # noqa: D401 — uji
        db = tmpdir / "dash.db"
        con = sqlite3.connect(str(db))
        con.execute("CREATE TABLE m(k TEXT, v REAL)")
        con.executemany("INSERT INTO m VALUES (?,?)", [("a", 1), ("b", 3)])
        con.commit()
        con.close()
        out = dashboards.dashboard_from_sqlite(
            db, "SELECT k, v FROM m", engine="echarts", out_dir=tmpdir / "dsql")
        txt = out.read_text(encoding="utf-8")
        assert "echarts.min.js" in txt and "refresh()" in txt
        return "dashboard ECharts dari SQLite terbangun"
    results.append(_t("14.4 dashboard dari SQLite", t_dash_sql))

    def t_math():  # noqa: D401 — uji
        page = dashboards.math_sandbox_html(
            "Grafik", ["y = a x^2 + b x"],
            [{"name": "a", "min": -3, "max": 3, "step": 0.1, "value": 1},
             {"name": "b", "min": 0, "max": 5, "step": 0.5, "value": 2}])
        assert "katex" in page and page.count('type="range"') >= 2
        assert "deployggb.js" in page
        return "KaTeX + GeoGebra + 2 slider parameter"
    results.append(_t("14.13 sandbox matematika", t_math))

    # ---- 14.5 / 14.11 diagram + 3D ------------------------------------------
    def t_mermaid():  # noqa: D401 — uji
        code = diagrams.flowchart_mermaid(
            [{"id": "a", "label": "Mulai", "shape": "round"},
             {"id": "b", "label": "Proses 'Inti'", "shape": "rect"},
             {"id": "c", "label": "Selesai", "shape": "round"}],
            [{"from": "a", "to": "b"}, {"from": "b", "to": "c", "label": "ok"}])
        ok, issues = diagrams.validate_mermaid(code)
        assert ok, issues
        try:
            diagrams.flowchart_mermaid(
                [{"id": "a", "label": "A"}], [{"from": "a", "to": "hantu"}])
            raise AssertionError("edge ke node hantu lolos generator")
        except ValueError:
            pass  # generator menolak endpoint tak dikenal — perilaku benar
        bad_code = code + "  a --> hantu\n"
        ok2, issues2 = diagrams.validate_mermaid(bad_code)
        assert not ok2 and any("hantu" in i for i in issues2)
        erd = diagrams.erd_mermaid([{
            "name": "USER", "columns": [{"name": "id", "type": "int", "pk": True}],
            "relations": [{"to": "USER", "cardinality": "one-to-one",
                           "label": "punya profil"}]}])
        assert "erDiagram" in erd and "||--||" in erd
        mm = diagrams.mindmap_mermaid("AI", [("NLP", ["tokenisasi"]), "etika"])
        assert "root((AI))" in mm and "tokenisasi" in mm
        page = diagrams.mermaid_html(code)
        assert "mermaid" in page and "offline" in page.lower()
        return "flowchart/ERD/mindmap valid; node hantu terdeteksi"
    results.append(_t("14.5 diagram Mermaid + validasi", t_mermaid))

    def t_three():  # noqa: D401 — uji
        spec = {"background": "#101828",
                "camera": {"position": [3, 2, 5], "fov": 55},
                "lights": [{"type": "ambient", "intensity": 0.6}],
                "objects": [{"type": "box", "color": "#4ade80", "spin": 2},
                            {"type": "sphere", "radius": 1.2}],
                "gltf": {"url": "model.glb"}}
        page = diagrams.three_scene_html(spec)
        assert "OrbitControls" in page and "GLTFLoader" in page
        assert "scene-spec" in page and "WebGLRenderer" in page
        try:
            diagrams.three_scene_html({"objects": [{"type": "pyramid"}]})
            raise AssertionError("tipe ilegal lolos")
        except ValueError:
            pass
        return "scene Three.js + OrbitControls + GLTF loader"
    results.append(_t("14.11 viewport 3D Three.js", t_three))

    # ---- 14.6 / 14.9 / 14.14 runtime ----------------------------------------
    def t_pyodide():  # noqa: D401 — uji
        page = runtime.pyodide_html("print(sum(range(10)))",
                                    packages=["numpy"])
        assert "pyodide.js" in page and "setStdout" in page
        assert '"print(sum(range(10)))"' in page and "numpy" in page
        try:
            runtime.pyodide_html("def broken(:")
            raise AssertionError("syntax error lolos validasi")
        except SyntaxError:
            pass
        return "HTML Pyodide + validasi ast.parse menolak syntax error"
    results.append(_t("14.6 eksekusi Pyodide", t_pyodide))

    def t_runner():  # noqa: D401 — uji
        r = runtime.SandboxRunner()
        res = r.run("import math\nprint(math.factorial(5))")
        assert res["ok"] and res["stdout"].strip() == "120", res
        bad = r.run("import os\nos.system('ls')")
        assert not bad["ok"] and "os" in bad["error"]
        slow = runtime.SandboxRunner(timeout_s=0.3)
        t = slow.run("import time\nwhile True: time.sleep(0.05)")
        assert t["timed_out"] and not t["ok"]
        return ("faktorial 120 ok; import os ditolak; loop terkunci "
                "timeout 0.3s")
    results.append(_t("14.6 sandbox runner sisi-server", t_runner))

    def t_form():  # noqa: D401 — uji
        schema = {
            "title": "Parameter Model", "required": ["nama", "iterasi"],
            "properties": {
                "nama": {"type": "string", "title": "Nama Model"},
                "iterasi": {"type": "integer", "minimum": 1, "maximum": 100},
                "mode": {"type": "string", "enum": ["cepat", "aman"]},
                "aktif": {"type": "boolean", "default": True}}}
        page = runtime.form_from_schema(schema)
        assert 'name="iterasi"' in page and "collectForm" in page
        assert 'value="cepat"' in page and 'pattern="' not in page
        errs = runtime.validate_value("iterasi", 500,
                                      schema["properties"]["iterasi"])
        assert any("maximum" in e for e in errs)
        return "form skema + validasi cermin (500 > maximum ditandai)"
    results.append(_t("14.9 form dinamis skema", t_form))

    def t_log():  # noqa: D401 — uji (POST loopback lokal)
        col = runtime.RuntimeLogCollector(tmpdir / "log.jsonl")
        for _ in range(4):
            col.append({"source": "console.error",
                        "message": "Cannot read property 'x' of undefined"})
        col.append({"source": "window.onerror", "message": "sekali saja"})
        flagged = col.analyze(min_repeat=3)
        assert len(flagged) == 1 and flagged[0]["count"] == 4
        srv, url = runtime.start_log_server(col)
        try:
            req = urllib.request.Request(
                url, data=json.dumps(
                    {"source": "console.warn", "message": "uji"}).encode(),
                headers={"Content-Type": "application/json"})
            resp = urllib.request.urlopen(req, timeout=5)
            assert resp.status == 200
            assert len(col.records()) == 6
        finally:
            srv.shutdown()
            srv.server_close()
        js = runtime.error_capture_js()
        assert "window.onerror" in js and "/agent/log" in js
        return "galat berulang 4x ditandai; server /agent/log menerima POST"
    results.append(_t("14.14 auto-capture & analisis galat", t_log))

    tmp.cleanup()
    return results


def main() -> int:
    """Cetak hasil SMOKE baris-per-baris; kembalikan 0 jika semua PASS."""
    rows = SMOKE()
    for name, ok, detail in rows:
        print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail))
    npass = sum(1 for _, ok, _ in rows if ok)
    print("SMOKE: %d/%d PASS" % (npass, len(rows)))
    return 0 if npass == len(rows) else 1


if __name__ == "__main__":  # python3 -m generative_ui (via __main__.py)
    raise SystemExit(main())

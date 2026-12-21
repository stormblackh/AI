"""
Sintesis Dashboard Terikat-Data Langsung + Sandbox Matematika Interaktif.

Rencana Upgrade — Aspek 14 (Interactive Generative UI & Live Artifact Canvas),
Teknik 14.4: Live Data-Bound Dashboard Synthesis
Teknik 14.13: Interactive Math & Equation Sandbox

Isi modul:
- ``read_csv`` / ``read_sqlite``: pembacaan data lokal murni stdlib
  (csv / sqlite3) tanpa pustaka pihak-ketiga.
- ``dashboard_html``: generator dashboard HTML dengan data ter-embed
  (Chart.js / ECharts / Plotly via CDN) + template auto-refresh yang
  mengambil ulang ``data.json`` — file yang ditulis ulang oleh alat ini
  melalui ``rewrite_data`` sehingga grafik hidup tanpa regenerasi HTML.
- ``dashboard_from_csv`` / ``dashboard_from_sqlite``: pipeline lengkap
  (data → index.html + data.json).
- ``math_sandbox_html``: sandbox persamaan dengan KaTeX + GeoGebra/Desmos
  dan slider parameter yang terikat ke ekspresi.

Murni Python stdlib saat import; CDN hanya direferensikan di HTML hasil.
"""
from __future__ import annotations

import csv
import html as _html
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "read_csv", "read_sqlite", "dashboard_html", "dashboard_from_csv",
    "dashboard_from_sqlite", "rewrite_data", "math_sandbox_html",
]

# ---------------------------------------------------------------- Teknik 14.4

CDN = {
    "chartjs": "https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js",
    "echarts": "https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js",
    "plotly": "https://cdn.plot.ly/plotly-2.27.0.min.js",
}


def read_csv(path: Path | str) -> Tuple[List[str], List[Dict[str, str]]]:
    """Baca CSV stdlib → (header, baris-dict)."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), [dict(r) for r in reader]


def read_sqlite(db_path: Path | str, query: str) -> Tuple[List[str], List[List[Any]]]:
    """Jalankan query SQLite → (kolom, baris)."""
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.execute(query)
        cols = [d[0] for d in cur.description or []]
        return cols, [list(r) for r in cur.fetchall()]
    finally:
        con.close()


def _series_from_columns(labels: Sequence[Any], cols: List[str],
                         rows: Sequence[Sequence[Any]]) -> List[Dict[str, Any]]:
    """Susun dataset: kolom pertama = label sumbu-X, sisanya = seri Y."""
    out = []
    for ci, cname in enumerate(cols[1:], start=1):
        try:
            data = [float(r[ci]) for r in rows]
        except (TypeError, ValueError):
            data = [str(r[ci]) for r in rows]
        out.append({"label": cname, "data": data})
    return out


_JS_FETCH_REFRESH = """
function refresh() {
  fetch('__DATA_URL__', {cache: 'no-store'})
    .then(function (r) { return r.json(); })
    .then(function (d) { __UPDATE__ })
    .catch(function (e) {
      document.getElementById('net-err').textContent =
        'Gagal memuat data.json: ' + e;
    });
}
setInterval(refresh, __REFRESH_MS__);
refresh();"""


def _chartjs_update() -> str:
    return ("chart.data.labels = d.labels; chart.data.datasets = d.datasets;"
            " chart.update();")


def _echarts_update() -> str:
    return ("chart.setOption({xAxis: {data: d.labels}, series: "
            "d.datasets.map(function (s) { return {name: s.label, type: 'line', data: s.data}; })});")


def _plotly_update() -> str:
    return ("var traces = d.datasets.map(function (s, i) {"
            " return {x: d.labels, y: s.data, name: s.label, type: 'scatter', mode: 'lines+markers'}; });"
            "Plotly.react('chart', traces, layout);")


def dashboard_html(engine: str, title: str, labels: List[Any],
                   datasets: List[Dict[str, Any]], data_url: str = "data.json",
                   refresh_sec: int = 30) -> str:
    """Bangun HTML dashboard dengan data ter-embed + auto-refresh fetch.

    :param engine: ``chartjs`` | ``echarts`` | ``plotly``.
    :param labels: label sumbu-X.
    :param datasets: daftar ``{"label", "data"}``.
    :param data_url: URL file data yang ditulis ulang ``rewrite_data``.
    :param refresh_sec: jeda auto-refresh detik.
    """
    if engine not in CDN:
        raise ValueError("engine harus salah satu %s" % sorted(CDN))
    payload = json.dumps({"labels": list(labels), "datasets": datasets},
                         ensure_ascii=False)
    esc_payload = payload.replace("<", "\\u003c")
    body = {
        "chartjs": "<canvas id=\"chart\"></canvas><script>\n"
                   "var chart = new Chart(document.getElementById('chart'), "
                   "{type: 'line', data: __DATA__, options: {responsive: true}});"
                   "\n</script>",
        "echarts": "<div id=\"chart\" style=\"width:100%;height:60vh\"></div>"
                   "<script>\nvar chart = echarts.init("
                   "document.getElementById('chart'));"
                   "chart.setOption({tooltip: {}, xAxis: {data: __DATA__.labels},"
                   " yAxis: {}, series: __DATA__.datasets.map(function (s) {"
                   " return {name: s.label, type: 'line', data: s.data}; })});"
                   "\n</script>",
        "plotly": "<div id=\"chart\" style=\"width:100%;height:60vh\"></div>"
                  "<script>\nvar layout = {margin: {t: 40}};"
                  "var d0 = __DATA__;"
                  "Plotly.newPlot('chart', d0.datasets.map(function (s) {"
                  " return {x: d0.labels, y: s.data, name: s.label,"
                  " type: 'scatter', mode: 'lines+markers'}; }), layout);"
                  "\n</script>",
    }[engine]
    update = {"chartjs": _chartjs_update(), "echarts": _echarts_update(),
              "plotly": _plotly_update()}[engine]
    refresh = (_JS_FETCH_REFRESH.replace("__DATA_URL__", data_url)
               .replace("__UPDATE__", update)
               .replace("__REFRESH_MS__", str(max(2, refresh_sec) * 1000)))
    return """<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title><script src="__CDN__"
onerror="document.getElementById('net-err').textContent='CDN tidak terjangkau — mode offline'"></script>
<style>body{font:14px/1.5 sans-serif;margin:0;padding:16px}
h1{font-size:18px}#net-err{color:#b91c1c;min-height:18px}</style></head><body>
<h1>__TITLE__</h1><div id="net-err"></div>
__BODY__
<script>__REFRESH__</script></body></html>""".replace(
        "__TITLE__", _html.escape(title)).replace(
        "__CDN__", CDN[engine]).replace(
        "__BODY__", body.replace("__DATA__", esc_payload)).replace(
        "__REFRESH__", refresh)


def rewrite_data(out_dir: Path | str, labels: List[Any],
                 datasets: List[Dict[str, Any]]) -> Path:
    """Tulis ulang ``data.json`` — dashboard akan mengambilnya otomatis."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "data.json"
    p.write_text(json.dumps({"labels": list(labels), "datasets": datasets},
                            ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def dashboard_from_csv(csv_path: Path | str, x_col: str, y_cols: List[str],
                       engine: str = "chartjs", out_dir: Path | str = ".",
                       title: str = "Dashboard Data", refresh_sec: int = 30
                       ) -> Path:
    """Pipeline CSV → dashboard (index.html + data.json)."""
    header, rows = read_csv(csv_path)
    missing = [c for c in [x_col] + y_cols if c not in header]
    if missing:
        raise KeyError("kolom tidak ada di CSV: %s" % missing)
    labels = [r[x_col] for r in rows]
    datasets = []
    for yc in y_cols:
        try:
            data = [float(r[yc]) for r in rows]
        except ValueError:
            data = [r[yc] for r in rows]
        datasets.append({"label": yc, "data": data})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(dashboard_html(
        engine, title, labels, datasets, refresh_sec=refresh_sec),
        encoding="utf-8")
    return out / "index.html"


def dashboard_from_sqlite(db_path: Path | str, query: str,
                          engine: str = "chartjs", out_dir: Path | str = ".",
                          title: str = "Dashboard SQLite",
                          refresh_sec: int = 30) -> Path:
    """Pipeline SQLite → dashboard (kolom pertama = label sumbu-X)."""
    cols, rows = read_sqlite(db_path, query)
    if not cols:
        raise ValueError("query tidak mengembalikan kolom")
    labels = [str(r[0]) for r in rows]
    datasets = _series_from_columns(labels, cols, rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(dashboard_html(
        engine, title, labels, datasets, refresh_sec=refresh_sec),
        encoding="utf-8")
    return out / "index.html"


# --------------------------------------------------------------- Teknik 14.13

def math_sandbox_html(title: str, expressions: List[str],
                      params: List[Dict[str, Any]],
                      mode: str = "geogebra") -> str:
    """Sandbox matematika: KaTeX + GeoGebra/Desmos + slider parameter.

    :param expressions: ekspresi LaTeX berisi nama parameter, mis.
        ``"y = a x^2 + b x"``.
    :param params: daftar ``{"name","min","max","step","value"}``.
    :param mode: ``geogebra`` | ``desmos``.
    """
    if mode not in ("geogebra", "desmos"):
        raise ValueError("mode harus geogebra atau desmos")
    param_defs = []
    for p in params:
        param_defs.append(
            '<div class="param"><label>%s = <output id="val-%s">%s</output>'
            '</label><input type="range" id="in-%s" min="%s" max="%s" '
            'step="%s" value="%s"></div>'
            % (_html.escape(str(p["name"])), _html.escape(str(p["name"])),
               _html.escape(str(p["value"])), _html.escape(str(p["name"])),
               p["min"], p["max"], p.get("step", 0.1), p["value"]))
    embed = {
        "geogebra": (
            '<div id="ggb-applet"></div><script>'
            'var ggbApp = new GGBApplet({"appName": "graphing", "width": 720,'
            ' "height": 480, "showToolBar": false, "showAlgebraInput": true,'
            ' "appletOnLoad": function (api) { window.ggb = api; refresh(); }});'
            'ggbApp.inject("ggb-applet");</script>'),
        "desmos": (
            '<div id="calculator" style="width:100%;height:480px"></div>'
            '<script>var calc = Desmos.GraphingCalculator('
            'document.getElementById("calculator")); refresh();</script>'),
    }[mode]
    return """<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js"
 onerror="document.getElementById('net-err').textContent='KaTeX CDN offline'"></script>
<script src="__EMBED_SRC__"
 onerror="document.getElementById('net-err').textContent='Embed CDN offline — cek koneksi'"></script>
<style>body{font:14px/1.5 sans-serif;margin:0;padding:16px;max-width:760px}
h1{font-size:18px}.param{margin:6px 0}.eq{background:#f1f5f9;border-radius:8px;
padding:10px;margin:8px 0;font-size:16px}#net-err{color:#b91c1c;min-height:18px}</style>
</head><body><h1>__TITLE__</h1><div id="net-err"></div>
<div class="params">__PARAMS__</div>
<div id="eqs"></div>__EMBED__
<script>
var EXPRS = __EXPRS__;
var PARAMS = __PARAM_NAMES__;
function currentValues() {
  var v = {};
  PARAMS.forEach(function (n) {
    var el = document.getElementById('in-' + n);
    v[n] = el ? parseFloat(el.value) : 0;
  });
  return v;
}
function substituted(expr, v) {
  var out = expr;
  Object.keys(v).forEach(function (n) {
    out = out.split(n).join(String(v[n]));
  });
  return out;
}
function refresh() {
  var v = currentValues(), eqs = document.getElementById('eqs');
  eqs.innerHTML = '';
  EXPRS.forEach(function (e) {
    var div = document.createElement('div'); div.className = 'eq';
    if (window.katex) { katex.render(substituted(e, v), div,
      {throwOnError: false}); }
    else { div.textContent = substituted(e, v); }
    eqs.appendChild(div);
  });
  if (window.ggb) { EXPRS.forEach(function (e, i) {
    window.ggb.evalCommand(substituted(e, v)); }); }
  if (window.calc) { EXPRS.forEach(function (e) {
    window.calc.setExpression({latex: substituted(e, v)}); }); }
}
document.querySelectorAll('input[type=range]').forEach(function (el) {
  el.addEventListener('input', function () {
    document.getElementById('val-' + el.id.slice(3)).textContent = el.value;
    refresh();
  });
});
</script></body></html>""".replace(
        "__TITLE__", _html.escape(title)).replace(
        "__PARAMS__", "\n".join(param_defs)).replace(
        "__EMBED_SRC__",
        "https://www.geogebra.org/apps/deployggb.js" if mode == "geogebra"
        else "https://www.desmos.com/api/v1.9/calculator.js?apiKey=dcb31709b452b1cf9dc26972add0fda6"
    ).replace("__EMBED__", embed).replace(
        "__EXPRS__", json.dumps(expressions, ensure_ascii=False)).replace(
        "__PARAM_NAMES__", json.dumps([str(p["name"]) for p in params]))

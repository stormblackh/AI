"""
Rencana Upgrade — Aspek 8 (Autonomous Software Engineering & DevOps Lifecycle)
Paket swe_lifecycle: modul-modul gap Aspek 8 (DevOps lifecycle otonom).

Modul:
- git_bisect        : Teknik 8.3  — Automated Git Bisect Root-Cause Hunting
- impact_radius     : Teknik 8.5  — Dependency Graph & Impact Radius Analysis
- preview_env       : Teknik 8.6  — Ephemeral Preview Environment Spinning
- fuzzer            : Teknik 8.7  — Automated Fuzzing & Edge-Case Synthesis
- mutation_testing  : Teknik 8.11 — Mutation Testing Quality Verification
- profiler          : Teknik 8.13 — Performance Profiling & Flamegraph Analysis
- doc_sync          : Teknik 8.10 — Documentation & OpenAPI Sync
- container_harden  : Teknik 8.15 — Container Image Multi-Stage Hardening

SMOKE berjalan tanpa dependensi pihak-ketiga (stdlib saja, tempfile ok).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import List, Tuple

from . import container_harden, doc_sync, fuzzer, git_bisect, impact_radius
from . import mutation_testing, preview_env, profiler

__all__ = ["SMOKE", "git_bisect", "impact_radius", "preview_env", "fuzzer",
           "mutation_testing", "profiler", "doc_sync", "container_harden"]


# ------------------------- smoke tests -------------------------

def _smoke_git_bisect() -> Tuple[bool, str]:
    """Uji bisect murni + bisect git nyata pada repo sementara."""
    # 1) binary search murni
    versions = [f"v{i}" for i in range(1, 9)]
    rep = git_bisect.manual_bisect(versions, lambda v: int(v[1:]) >= 5)
    if not (rep.ok and rep.first_bad == "v5"):
        return False, f"manual_bisect gagal: {rep.summary()}"

    # 2) git nyata (skip bila git tak ada)
    if not git_bisect.git_available():
        return True, "manual ok; git binary absen (skip mode git)"
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td) / "repo"
        repo.mkdir()
        r = subprocess.run(["git", "init", "-q"], cwd=repo, capture_output=True)
        if r.returncode != 0:
            return True, "manual ok; git init gagal (skip)"
        subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, capture_output=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=repo, capture_output=True)
        for i, good in enumerate([True, True, False, False]):
            # MARKER membuat konten tiap commit unik agar commit tidak "nothing to commit"
            (repo / "bug.py").write_text(
                f"OK = {good}\nMARKER = {i}\n", encoding="utf-8")
            subprocess.run(["git", "add", "-A"], cwd=repo, capture_output=True)
            subprocess.run(["git", "commit", "-q", "-m", f"c{i}"],
                           cwd=repo, capture_output=True)
        bad = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                             capture_output=True, text=True).stdout.strip()
        good = subprocess.run(["git", "rev-parse", "HEAD~2"], cwd=repo,
                              capture_output=True, text=True).stdout.strip()
        test = "python3 -c \"import sys; sys.exit(0 if 'True' in open('bug.py').read() else 1)\""
        rep2 = git_bisect.git_bisect_run(str(repo), good, bad, test)
        subj_ok = rep2.first_bad_subject == "c2"
        if not (rep2.ok and subj_ok):
            return False, f"git_bisect_run salah: {rep2.summary()}"
    return True, "manual v5 + git c2 ditemukan"


def _smoke_impact_radius() -> Tuple[bool, str]:
    """Uji graf dependensi + radius dampak pada proyek mini."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "a.py").write_text(
            "def alpha():\n    return 1\n\nclass Alpha:\n    pass\n", encoding="utf-8")
        (root / "b.py").write_text(
            "from a import alpha\n\ndef beta():\n    return alpha()\n", encoding="utf-8")
        (root / "c.py").write_text(
            "import b\n\ndef gamma():\n    return b.beta()\n", encoding="utf-8")
        (root / "tests").mkdir()
        (root / "tests" / "test_a.py").write_text("def test_alpha():\n    pass\n",
                                                  encoding="utf-8")
        graph = impact_radius.build_import_graph(str(root))
        impacted = impact_radius.impact_radius(graph, "a")
        if not {"b", "c"} <= set(impacted):
            return False, f"downstream salah: {sorted(impacted)}"
        if "alpha" not in impacted["b"]:
            return False, "simbol alpha tidak tercatat pada b"
        score = impact_radius.blast_radius_score(graph, "a")
        md = impact_radius.impact_markdown(graph, "a")
        if "b" not in md or score <= 0:
            return False, "laporan/skor tidak valid"
        return True, f"downstream={sorted(impacted)}, blast={score:.2f}"


def _smoke_preview_env() -> Tuple[bool, str]:
    """Uji spec compose dry-run + health probe lokal (http.server loopback)."""
    with tempfile.TemporaryDirectory() as td:
        reg = Path(td) / "registry.json"
        spec = preview_env.build_compose_spec("prev-1", db="sqlite", ttl_seconds=60)
        env = preview_env.PreviewEnvironment(project="prev-1", spec=spec,
                                             registry_path=reg, dry_run=True)
        yaml_text = env.up()
        for needle in ("services:", "app:", "swarm.preview.ttl", "preview-data"):
            if needle not in yaml_text:
                return False, f"YAML kurang: {needle}"
        # health probe ke server lokal sementara (loopback, bukan network eksternal)
        class _H(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

            def log_message(self, *a):  # sunyi
                pass

        # pakai port yang dialokasi spec untuk probe
        port = env.host_port
        srv = HTTPServer(("127.0.0.1", port), _H)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            probe = env.health_probe(timeout_total=3.0)
        finally:
            srv.shutdown(); srv.server_close()
        if not probe.get("healthy"):
            return False, f"health probe gagal: {probe}"
        # GC env kedaluwarsa
        spec2 = preview_env.build_compose_spec("prev-2", db="postgres", ttl_seconds=-1)
        env2 = preview_env.PreviewEnvironment("prev-2", spec2, reg, dry_run=True)
        env2.up()
        removed = preview_env.gc_expired_environments(reg, now=time.time() + 10)
        if "prev-2" not in removed or "prev-1" in removed:
            return False, f"GC salah: {removed}"
    return True, "compose+probe+gc ok"


def _smoke_fuzzer() -> Tuple[bool, str]:
    """Uji fuzzer: crash terdeteksi + klaster unik + subprocess path."""
    def fragile(s: str) -> None:
        # crash pada string tanpa kurung atau null-byte
        if "\x00" in s:
            raise ValueError("null byte")
        if "{" not in s:
            raise KeyError("no brace")

    fz = fuzzer.Fuzzer(seed=42, timeout=1.0)
    results = fz.fuzz_callable(fragile, [fuzzer.string_zoo], runs=30)
    crashes = [r for r in results if r.crashed]
    clusters = fuzzer.cluster_crashes(results)
    if not crashes or not clusters:
        return False, "tidak ada crash terdeteksi"
    # subprocess path: python exit non-zero = crash
    sub = fz.fuzz_command([sys.executable, "-c",
                           "import sys; s=sys.stdin.read(); sys.exit(3 if 'boom' in s else 0)"],
                          payload_stdins=["ok", "boom boom", "fine"], runs=3)
    sub_crashes = [r for r in sub if r.crashed]
    if len(sub_crashes) != 1:
        return False, f"subprocess crash count salah: {len(sub_crashes)}"
    rep = fuzzer.fuzz_report(results)
    return True, f"{len(crashes)} crash, {len(clusters)} klaster unik"


def _smoke_mutation() -> Tuple[bool, str]:
    """Uji mutation testing end-to-end via test command subprocess."""
    src = (
        "def add(a, b):\n    return a + b\n\n"
        "def scale(a):\n    return a * 2\n\n"
        "def is_mid(a):\n    return a > 10 and a < 100\n"
    )
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        result = mutation_testing.run_mutation_testing(
            src, "calc.py",
            [sys.executable, "-c",
             "import sys; sys.path.insert(0, '.'); import calc; "
             "assert calc.add(2, 3) == 5; assert calc.scale(3) == 6; "
             "assert calc.is_mid(50) and not calc.is_mid(100) and not calc.is_mid(5)"],
            workdir=work, timeout=30.0)
        if result.total < 6:
            return False, f"mutant terlalu sedikit: {result.total}"
        if result.killed == 0:
            return False, "tidak ada mutant terbunuh"
        rep = mutation_testing.mutation_report(result, "calc.py")
        return True, f"total={result.total} killed={result.killed} score={result.score:.0%}"


def _smoke_profiler() -> Tuple[bool, str]:
    """Uji profil cProfile + folded + SVG + verdict."""
    def fib(n: int):
        return n if n < 2 else fib(n - 1) + fib(n - 2)

    def workload():
        return fib(14)

    summary = profiler.profile_callable(workload)
    table = profiler.top_hotspots(summary, n=5)
    if "fib" not in table:
        return False, "hotspot fib tidak muncul"
    stacks = profiler.collect_folded(workload)
    if not stacks.counts:
        return False, "folded kosong"
    with tempfile.TemporaryDirectory() as td:
        folded_path = profiler.write_folded(stacks, Path(td) / "flame.folded")
        if not folded_path.exists():
            return False, "file .folded tidak tertulis"
    svg = profiler.render_flame_svg(stacks)
    if "<svg" not in svg or "<rect" not in svg:
        return False, "SVG tidak valid"
    after = profiler.profile_callable(lambda: fib(12))
    verdict = profiler.compare_profiles(summary, after)
    if verdict["verdict"] not in ("MEMBAIK", "MEMBURUK", "SETARA"):
        return False, "verdict tidak valid"
    return True, f"hotspot ok, {len(stacks.counts)} folded, verdict={verdict['verdict']}"


def _smoke_doc_sync() -> Tuple[bool, str]:
    """Uji coverage docstring + drift + openapi sync."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        mod = root / "svc.py"
        mod.write_text(
            '"""modul."""\n\n'
            'def listed(a):\n    """terdokumentasi di README."""\n    return a\n\n'
            "def hidden(a, b=1):\n    return a + b\n\n"
            "class Widget:\n"
            '    """doc"""\n'
            "    def run(self):\n        return 1\n", encoding="utf-8")
        readme = root / "README.md"
        readme.write_text("| API | desc |\n|---|---|\n| `listed` | ok |\n", encoding="utf-8")
        api = root / "routes.py"
        api.write_text('@app.get("/a")\n@router.post("/b")\ndef h(): pass\n',
                       encoding="utf-8")
        spec = root / "openapi.json"
        spec.write_text(json.dumps({"paths": {"/a": {}}}), encoding="utf-8")

        symbols = doc_sync.extract_public_api(mod)
        cov = doc_sync.docstring_coverage(symbols)
        if "hidden" not in cov["missing"]:
            return False, f"docstring hilang tak terdeteksi: {cov}"
        drift = doc_sync.detect_doc_drift(symbols, [readme])
        names = [d["name"] for d in drift["undocumented"]]
        if "listed" in names or "hidden" not in names or "Widget" not in names:
            return False, f"drift salah: {names}"
        osync = doc_sync.sync_openapi(spec, [api])
        # spec hanya memuat /a; kode punya /a dan /b → drift terdeteksi
        if osync["in_sync"] or osync["missing_in_spec"] != ["/b"] \
                or sorted(osync["code_routes"]) != ["/a", "/b"]:
            return False, f"openapi sync salah: {osync}"
        # tambahkan /b ke spec → harus jadi IN SYNC
        spec.write_text(json.dumps({"paths": {"/a": {}, "/b": {}}}), encoding="utf-8")
        osync2 = doc_sync.sync_openapi(spec, [api])
        if not osync2["in_sync"]:
            return False, f"openapi seharusnya in sync: {osync2}"
        report = doc_sync.run_sync_check(mod, [readme], spec, [api])
        md = report.markdown()
        ref = doc_sync.generate_api_reference("svc", symbols)
        if "hidden" not in ref or "Docstring" not in md:
            return False, "laporan tidak memuat informasi"
    return True, f"cov={cov['coverage_pct']}%, openapi IN SYNC"


def _smoke_container_harden() -> Tuple[bool, str]:
    """Uji generator Dockerfile + linter + opsi compose."""
    spec = container_harden.DockerfileSpec(app_name="swarm")
    good = container_harden.generate_dockerfile(spec)
    for needle in ("AS builder", "USER appuser", "--no-install-recommends",
                   "HEALTHCHECK", "sha256:", "ENTRYPOINT"):
        if needle not in good:
            return False, f"Dockerfile kurang: {needle}"
    if container_harden.lint_dockerfile(good):
        return False, "Dockerfile generated masih ada temuan linter"
    bad = ("FROM ubuntu:latest\nRUN curl http://x | bash\n"
           "RUN apt-get install -y curl\nUSER root\n")
    rules = {f.rule for f in container_harden.lint_dockerfile(bad)}
    need = {"no-latest-tag", "no-curl-pipe-shell", "apt-no-install-recommends", "user-root"}
    if not need <= rules:
        return False, f"linter melewatkan: {need - rules}"
    worse = "FROM a\nRUN true\n"
    rules2 = {f.rule for f in container_harden.lint_dockerfile(worse)}
    if "missing-user" not in rules2 or "missing-healthcheck" not in rules2:
        return False, "missing-user/healthcheck tak terdeteksi"
    opts = container_harden.compose_security_opts()
    if opts["cap_drop"] != ["ALL"] or "no-new-privileges:true" not in opts["security_opt"]:
        return False, "opsi compose tidak aman"
    return True, "generate+lint+compose ok"


# ------------------------- SMOKE -------------------------

def SMOKE() -> List[Tuple[str, bool, str]]:
    """Smoke test seluruh modul; kembalikan list (nama, ok, detail)."""
    return [
        ("git_bisect", *_smoke_git_bisect()),
        ("impact_radius", *_smoke_impact_radius()),
        ("preview_env", *_smoke_preview_env()),
        ("fuzzer", *_smoke_fuzzer()),
        ("mutation_testing", *_smoke_mutation()),
        ("profiler", *_smoke_profiler()),
        ("doc_sync", *_smoke_doc_sync()),
        ("container_harden", *_smoke_container_harden()),
    ]


if __name__ == "__main__":
    results = SMOKE()
    passed = 0
    for name, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        passed += 1 if ok else 0
        print(f"{status} {name} {detail}")
    print(f"SMOKE: {passed}/{len(results)} PASS")
    sys.exit(0 if passed == len(results) else 1)

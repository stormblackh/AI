"""
Runner CLI Headless Godot / Unity — Build, Ekspor & Uji Otomatis.

Rencana Upgrade — Aspek 16 (Autonomous Game Design, Procedural Worlds & NPC
Simulation), Teknik 16.1: Headless Godot / Unity CLI Build & Test Runner —
pembangun perintah Godot (--headless --import --export-release), runner uji
gut/gdunit, pembangun perintah Unity (batchmode -runTests -testPlatform
EditMode), pemindai proyek (deteksi engine + framework uji), parse exit code
+ ringkasan uji dari stdout, dan laporan BuildReport. Binari eksternal
dipanggil lewat subprocess hanya saat metode run() — tidak ada network,
tidak ada proses saat import.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Binari eksternal (Godot / Unity) — jalur murni-simulasi dipakai bila tidak ada.
GODOT_BINARY_DEFAULT = "godot"
UNITY_BINARY_DEFAULT = "Unity"


@dataclass
class BuildReport:
    """Laporan hasil satu perintah build/ekspor/uji (dipakai kedua runner)."""
    engine: str                                  # "godot" | "unity"
    command: List[str]                           # argv lengkap yang dibangun
    exit_code: Optional[int] = None              # None bila dry-run / binari absen
    success: bool = False
    tests: Dict[str, Optional[int]] = field(     # total/passed/failed (bisa None)
        default_factory=lambda: {"total": None, "passed": None, "failed": None})
    duration_ms: float = 0.0
    dry_run: bool = True
    stdout_tail: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {"engine": self.engine, "command": self.command,
                "exit_code": self.exit_code, "success": self.success,
                "tests": self.tests, "duration_ms": round(self.duration_ms, 1),
                "dry_run": self.dry_run, "stdout_tail": self.stdout_tail[-2000:]}


def parse_test_summary(text: str) -> Dict[str, Optional[int]]:
    """Parse ringkasan uji dari stdout. Mendukung format gut maupun gdUnit:

    - gut:     'Totals: Tests: 12, Passed: 10, Failed: 2'
    - gdUnit4: 'TOTALS: TESTS:12 PASSED:10 FAILED:2 ERRORS:0'
    - generik: 'Passed: 3' / 'FAILED 4' (fallback longgar, case-insensitive)
    """
    out: Dict[str, Optional[int]] = {"total": None, "passed": None, "failed": None}
    m = re.search(r"Tests:\s*(\d+)", text, re.IGNORECASE)
    if m:
        out["total"] = int(m.group(1))
    m = re.search(r"Passed:\s*(\d+)", text, re.IGNORECASE)
    if m:
        out["passed"] = int(m.group(1))
    m = re.search(r"Failed:\s*(\d+)", text, re.IGNORECASE)
    if m:
        out["failed"] = int(m.group(1))
    return out


def scan_project(root: str) -> Tuple[str, List[str]]:
    """Deteksi engine & framework uji dari struktur direktori proyek.

    Return (engine, catatan): engine = "godot" | "unity" | "unknown".
    """
    notes: List[str] = []
    godot_marker = os.path.join(root, "project.godot")
    unity_markers = [os.path.join(root, "Assets"),
                     os.path.join(root, "ProjectSettings", "ProjectVersion.txt")]
    if os.path.isfile(godot_marker):
        notes.append("ditemukan project.godot")
        addons = os.path.join(root, "addons")
        if os.path.isdir(addons):
            for fw in ("gut", "gdUnit4", "gdUnit3"):
                if os.path.isdir(os.path.join(addons, fw)):
                    notes.append(f"framework uji: {fw}")
        return "godot", notes
    if all(os.path.exists(p) for p in unity_markers):
        notes.append("ditemukan Assets/ + ProjectSettings/ProjectVersion.txt")
        for sln in sorted(os.listdir(root)):
            if sln.endswith(".sln"):
                notes.append(f"solution: {sln}")
                break
        return "unity", notes
    if os.path.isdir(unity_markers[0]) and any(
            f.endswith(".sln") for f in os.listdir(root) if os.path.isfile(
                os.path.join(root, f))):
        notes.append("ditemukan Assets/ + *.sln")
        return "unity", notes
    notes.append("tidak ada penanda proyek yang dikenali")
    return "unknown", notes


class GodotRunner:
    """Pembangun perintah & runner Godot headless (build/ekspor/uji)."""

    GUT_SCRIPT = "res://addons/gut/gut_cmdln.gd"
    GDUNIT_SCRIPT = "res://addons/gdUnit4/bin/GdUnitCmd.tscn"

    def __init__(self, project_dir: str = ".", godot_bin: str = GODOT_BINARY_DEFAULT,
                 timeout_sec: float = 600.0) -> None:
        self.project_dir = project_dir
        self.godot_bin = godot_bin
        self.timeout_sec = timeout_sec

    def _base(self) -> List[str]:
        """Awalan wajib: headless + arah proyek."""
        return [self.godot_bin, "--headless", "--path", self.project_dir]

    def import_cmd(self) -> List[str]:
        """Impor aset proyek (wajib sekali sebelum ekspor/uji headless)."""
        return self._base() + ["--import"]

    def export_cmd(self, preset: str, output_path: str) -> List[str]:
        """Ekspor rilis: --export-release <preset> <output>."""
        return self._base() + ["--export-release", preset, output_path]

    def test_cmd(self, framework: str = "gut", script: Optional[str] = None,
                 test_names: Optional[List[str]] = None) -> List[str]:
        """Perintah uji via gut atau gdUnit (argumen skrip -s)."""
        if framework == "gut":
            cmd = self._base() + ["-s", script or self.GUT_SCRIPT, "-gdir=res://tests", "-gexit"]
        elif framework in ("gdunit", "gdUnit4"):
            cmd = self._base() + ["-s", script or self.GDUNIT_SCRIPT]
        else:
            raise ValueError(f"framework uji tak dikenal: {framework}")
        if test_names:
            cmd += ["-gselect=" + ",".join(test_names)]
        return cmd

    def run(self, cmd: List[str], dry_run: bool = False) -> BuildReport:
        """Jalankan perintah; bila binari absen atau dry_run -> laporan simulasi."""
        if not dry_run and shutil.which(self.godot_bin):
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=self.timeout_sec)
            report = BuildReport(
                engine="godot", command=cmd, exit_code=proc.returncode,
                success=proc.returncode == 0, dry_run=False,
                duration_ms=(time.time() - t0) * 1000.0,
                stdout_tail=(proc.stdout or "")[-2000:])
            report.tests = parse_test_summary(proc.stdout or "")
            return report
        note = "dry-run: binari '%s' tidak dieksekusi (install Godot 4.x, mis. " \
               "'apt install godot' / unduh dari godotengine.org)" % self.godot_bin
        return BuildReport(engine="godot", command=cmd, dry_run=True,
                           stdout_tail=note)

    def run_tests(self, framework: str = "gut", dry_run: bool = True) -> BuildReport:
        """Import aset lalu jalankan uji (urutan lazim CI Godot)."""
        import_report = self.run(self.import_cmd(), dry_run=dry_run)
        if not import_report.success and not import_report.dry_run:
            return import_report
        return self.run(self.test_cmd(framework), dry_run=dry_run)


class UnityRunner:
    """Pembangun perintah & runner Unity batchmode (EditMode/PlayMode tests)."""

    def __init__(self, project_dir: str = ".", unity_bin: str = UNITY_BINARY_DEFAULT,
                 test_platform: str = "EditMode", results_path: str = "test-results.xml",
                 timeout_sec: float = 1800.0) -> None:
        self.project_dir = project_dir
        self.unity_bin = unity_bin
        self.test_platform = test_platform  # "EditMode" | "PlayMode"
        self.results_path = results_path
        self.timeout_sec = timeout_sec

    def test_cmd(self) -> List[str]:
        """Perintah uji: -batchmode -runTests -testPlatform EditMode."""
        return [self.unity_bin, "-batchmode", "-runTests",
                "-testPlatform", self.test_platform,
                "-projectPath", self.project_dir,
                "-testResults", self.results_path,
                "-quit", "-logFile", "-"]

    def build_cmd(self, build_path: str, build_target: str = "Win64",
                  execute_method: str = "BuildScript.PerformBuild") -> List[str]:
        """Perintah build lewat metode editor (umum di CI Unity)."""
        return [self.unity_bin, "-batchmode", "-quit",
                "-projectPath", self.project_dir,
                "-buildTarget", build_target,
                "-executeMethod", execute_method,
                "-buildPath", build_path, "-logFile", "-"]

    def run(self, cmd: List[str], dry_run: bool = False) -> BuildReport:
        """Jalankan perintah Unity; hasil uji diparse dari log stdout / file XML ringkas."""
        if not dry_run and shutil.which(self.unity_bin):
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=self.timeout_sec)
            report = BuildReport(
                engine="unity", command=cmd, exit_code=proc.returncode,
                success=proc.returncode == 0, dry_run=False,
                duration_ms=(time.time() - t0) * 1000.0,
                stdout_tail=(proc.stdout or "")[-2000:])
            report.tests = parse_test_summary(proc.stdout or "")
            return report
        note = "dry-run: binari '%s' tidak dieksekusi (install Unity Hub + editor " \
               "dengan modul CLI)" % self.unity_bin
        return BuildReport(engine="unity", command=cmd, dry_run=True, stdout_tail=note)


def make_engine_runner(project_dir: str, godot_bin: str = GODOT_BINARY_DEFAULT,
                       unity_bin: str = UNITY_BINARY_DEFAULT
                       ) -> Tuple[Optional[object], str, List[str]]:
    """Scan proyek lalu kembalikan runner yang cocok (None bila tak dikenali)."""
    engine, notes = scan_project(project_dir)
    if engine == "godot":
        return GodotRunner(project_dir, godot_bin), engine, notes
    if engine == "unity":
        return UnityRunner(project_dir, unity_bin), engine, notes
    return None, engine, notes

"""
Rencana Upgrade — Aspek 8 (Autonomous Software Engineering & DevOps Lifecycle),
Teknik 8.3: Automated Git Bisect Root-Cause Hunting

Otomasi `git bisect` non-interaktif untuk melokalisasi commit pertama yang
memperkenalkan regresi:
- Mode git : jalankan `git bisect start/good/bad/run` lewat subprocess,
  parse keluaran "X is the first bad commit", lalu `git bisect reset`.
- Mode murni: binary search manual atas daftar sekuens terverisi dengan
  callable penguji `is_bad(rev) -> bool` — bekerja tanpa git sama sekali.
"""

from __future__ import annotations

import subprocess
import shutil
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Union

__all__ = ["BisectReport", "git_available", "run_git", "git_bisect_run", "manual_bisect"]


@dataclass
class BisectReport:
    """Hasil sesi bisect."""
    ok: bool                                   # apakah first-bad-commit ditemukan
    first_bad: Optional[str] = None            # commit pertama yang buruk
    first_bad_subject: Optional[str] = None    # subjek commit first-bad
    commits_checked: List[str] = field(default_factory=list)
    log: List[str] = field(default_factory=list)
    mode: str = "manual"                       # "git" | "manual"
    error: Optional[str] = None

    def summary(self) -> str:
        """Ringkasan satu-baris untuk laporan."""
        if self.ok and self.first_bad:
            subj = f" ({self.first_bad_subject})" if self.first_bad_subject else ""
            return f"first bad commit: {self.first_bad[:12]}{subj} [{self.mode}]"
        return f"bisect gagal: {self.error or 'first bad tidak ditemukan'}"


def git_available() -> bool:
    """Cek keberadaan biner git tanpa melempar exception."""
    return shutil.which("git") is not None


def run_git(repo: str, *args: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
    """Helper subprocess git; selalu mengembalikan CompletedProcess (tidak raise)."""
    cmd = ["git", "-C", repo, *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _normalize_test_cmd(test_cmd: Union[str, Sequence[str]]) -> List[str]:
    """Ubah perintah uji menjadi argv list yang bisa dipakai `git bisect run`."""
    if isinstance(test_cmd, str):
        return ["sh", "-c", test_cmd]
    return list(test_cmd)


def git_bisect_run(
    repo_path: str,
    good: str,
    bad: str,
    test_cmd: Union[str, Sequence[str]],
    timeout_per_step: float = 60.0,
) -> BisectReport:
    """
    Jalankan `git bisect` non-interaktif di repo nyata.

    Args:
        repo_path: path repo git.
        good: rev yang diketahui baik (test lolos).
        bad: rev yang diketahui buruk (test gagal).
        test_cmd: perintah uji; exit 0 = baik, exit != 0 = buruk.

    Returns:
        BisectReport dengan first_bad bila ditemukan.
    """
    report = BisectReport(ok=False, mode="git")
    if not git_available():
        report.error = "biner git tidak tersedia (apt install git)"
        return report

    argv = _normalize_test_cmd(test_cmd)

    def _bisect(*args: str) -> subprocess.CompletedProcess:
        # setiap langkah di-log agar bisa diaudit
        proc = run_git(repo_path, "bisect", *args, timeout=timeout_per_step)
        report.log.append(f"$ git bisect {' '.join(args)} -> rc={proc.returncode}")
        if proc.stdout.strip():
            report.log.extend(proc.stdout.strip().splitlines())
        return proc

    try:
        _bisect("start")
        _bisect("bad", bad)
        _bisect("good", good)
        run = _bisect("run", *argv)
        out = run.stdout
        for line in out.splitlines():
            if "is the first bad commit" in line:
                report.first_bad = line.split(" ")[0].strip()
                report.ok = True
                break
        if report.first_bad:
            subj = run_git(repo_path, "log", "-1", "--format=%s", report.first_bad)
            report.first_bad_subject = subj.stdout.strip()
            # daftar commit pada rentang yang diperiksa (good..first_bad]
            checked = run_git(
                repo_path, "log", "--format=%H",
                f"{good}..{report.first_bad}",
            )
            report.commits_checked = checked.stdout.split()
    except subprocess.TimeoutExpired as exc:
        report.error = f"timeout git bisect: {exc}"
    except Exception as exc:  # pragma: no cover - jaring pengaman
        report.error = f"git bisect error: {exc}"
    finally:
        try:
            _bisect("reset")
        except Exception:
            pass
    return report


def manual_bisect(
    versions: Sequence[str],
    is_bad: Callable[[str], bool],
    assume_ends: bool = True,
) -> BisectReport:
    """
    Binary search murni atas sekuens terverisi (urut dari paling lama ke
    terbaru). `is_bad(rev)` dipanggil minimal (O(log n)).

    Args:
        versions: daftar rev urut waktu (index 0 paling lama).
        is_bad: callable pengujian; True berarti rev buruk.
        assume_ends: jika True, versions[0] diasumsikan baik dan
            versions[-1] diasumsikan buruk tanpa memanggil is_bad.

    Returns:
        BisectReport dengan first_bad.
    """
    report = BisectReport(ok=False, mode="manual")
    if not versions:
        report.error = "daftar versi kosong"
        return report

    lo, hi = 0, len(versions) - 1
    if assume_ends:
        # cari di rentang (0, hi] karena versi pertama dianggap baik
        lo = 1
        if hi < 1:
            report.error = "butuh minimal 2 versi"
            return report
    else:
        # pastikan ujung-ujungnya secara eksplisit
        if is_bad(versions[0]):
            report.first_bad = versions[0]
            report.ok = True
            report.commits_checked = [versions[0]]
            return report
        if not is_bad(versions[hi]):
            report.error = "versi terakhir tidak buruk; tidak ada regresi"
            report.commits_checked = [versions[hi]]
            return report

    checked: List[str] = []
    # invariant: versions[lo-1] baik, versions[hi] buruk
    while lo <= hi:
        mid = (lo + hi) // 2
        rev = versions[mid]
        checked.append(rev)
        report.log.append(f"uji {rev} -> {'bad' if is_bad(rev) else 'good'}")
        if is_bad(rev):
            hi = mid - 1
        else:
            lo = mid + 1

    report.commits_checked = checked
    if lo < len(versions) and (lo > 0 or assume_ends):
        report.first_bad = versions[lo]
        report.ok = True
    else:
        report.error = "first bad tidak dapat dilokalisasi"
    return report

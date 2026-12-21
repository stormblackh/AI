"""
Rencana Upgrade — Aspek 10 (Security & Governance Ops),
Teknik 10.15: Zero-Trust Ephemeral Secret Injection

Injeksi secret ephemeral zero-trust:
- provider secret: parser file .env dengan redaksi saat print,
- injeksi ke env subprocess HANYA selama eksekusi lalu wipe (scrub),
- filter never-print: masking nilai secret di log/output (regex + konteks),
- canary token: deteksi kebocoran secret di keluaran proses,
- runner subprocess dengan pesan exception yang dimasking.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

__all__ = ["SecretProvider", "SecretVault", "mask_secrets", "SubprocessSecretRunner",
           "parse_env_file", "CANARY_KEY"]


CANARY_KEY = "__CANARY_TOKEN__"
# pola secret generik untuk masking (meski nilai spesifik tak diketahui)
_GENERIC_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{16,}"),                 # API key style openai
    re.compile(r"AKIA[0-9A-Z]{16}"),                    # AWS access key
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{16,}"),   # bearer token
    re.compile(r"(?i)(api[_-]?key|token|password|secret)\s*[=:]\s*\S+"),
]


def parse_env_file(path: Path) -> Dict[str, str]:
    """Parser file .env sederhana: KEY=VALUE, abaikan komentar/kosong."""
    secrets: Dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        secrets[key.strip()] = value.strip().strip('"').strip("'")
    return secrets


@dataclass
class SecretVault:
    """Penampung secret in-memory dengan redaksi aman."""
    secrets: Dict[str, str] = field(default_factory=dict)
    canary_value: str = "CANARY-LEAK-7f3a9"

    @classmethod
    def from_env_file(cls, path: Path, inject_canary: bool = True) -> "SecretVault":
        """Bangun vault dari file env; canary otomatis ditambahkan."""
        data = parse_env_file(path)
        return cls.from_dict(data, inject_canary=inject_canary)

    @classmethod
    def from_dict(cls, data: Dict[str, str], inject_canary: bool = True) -> "SecretVault":
        vault = cls(secrets=dict(data))
        if inject_canary:
            vault.secrets[CANARY_KEY] = vault.canary_value
        return vault

    # ---------------- redaksi ----------------
    def redacted(self) -> Dict[str, str]:
        """Salinan secret yang sudah di-redaksi untuk logging aman."""
        return {k: ("<set>" if v else "<empty>") for k, v in self.secrets.items()}

    def __repr__(self) -> str:  # pragma: no cover - keamanan tampilan
        return f"SecretVault({self.redacted()})"

    def values(self) -> List[str]:
        """Daftar nilai secret (dipakai untuk masking)."""
        return list(self.secrets.values())


def mask_secrets(text: str, secrets: Optional[List[str]] = None) -> str:
    """Masking semua nilai secret + pola generik dalam teks."""
    out = text
    if secrets:
        for value in sorted(secrets, key=len, reverse=True):
            if value:
                out = out.replace(value, "***REDACTED***")
    for pattern in _GENERIC_PATTERNS:
        out = pattern.sub(lambda m: m.group(0).split("=")[0] + "=***REDACTED***"
                          if "=" in m.group(0) else "***REDACTED***", out)
    return out


def check_canary(text: str, canary_value: str) -> bool:
    """True bila canary token bocor ke dalam teks keluaran."""
    return canary_value in text


@dataclass
class SecretRunResult:
    """Hasil eksekusi subprocess dengan secret ephemeral."""
    returncode: int
    stdout_masked: str
    stderr_masked: str
    canary_leak: bool
    env_wiped: bool


class SubprocessSecretRunner:
    """
    Runner subprocess zero-trust:
    secret hanya hadir di env proses selama eksekusi, lalu di-wipe
    (overwrite + del) segera setelahnya.
    """

    def __init__(self, vault: SecretVault, timeout: float = 30.0) -> None:
        self.vault = vault
        self.timeout = timeout

    def _build_env(self, base_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """Env gabungan base + secret (salinan terpisah agar bisa di-scrub)."""
        env = dict(base_env if base_env is not None else os.environ)
        env.update(self.vault.secrets)
        return env

    @staticmethod
    def _scrub(env: Dict[str, str], keys: List[str]) -> bool:
        """Wipe: overwrite nilai lalu hapus key dari dict env."""
        for key in keys:
            if key in env:
                env[key] = "0" * 32  # overwrite memori sebelum del
                del env[key]
        return all(key not in env for key in keys)

    def run(self, cmd: Union[str, List[str]],
            base_env: Optional[Dict[str, str]] = None) -> SecretRunResult:
        """Jalankan cmd; stdout/stdr kembali dalam bentuk sudah dimasking."""
        argv = [cmd] if isinstance(cmd, str) else list(cmd)
        env = self._build_env(base_env)
        secret_keys = list(self.vault.secrets.keys())
        try:
            proc = subprocess.run(argv, env=env, capture_output=True, text=True,
                                  timeout=self.timeout)
            rc, out, err = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            rc, out, err = 124, str(exc.stdout or ""), str(exc)
        except OSError as exc:
            # pesan exception juga harus dimasking
            rc, out, err = 127, "", f"{type(exc).__name__}: {exc}"
        finally:
            wiped = self._scrub(env, secret_keys)

        secret_values = self.vault.values()
        out_m = mask_secrets(out, secret_values)
        err_m = mask_secrets(err, secret_values)
        leak = check_canary(out + err, self.vault.canary_value)
        return SecretRunResult(returncode=rc, stdout_masked=out_m,
                               stderr_masked=err_m, canary_leak=leak, env_wiped=wiped)

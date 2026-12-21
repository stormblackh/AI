"""
Rencana Upgrade — Aspek 8 (Autonomous Software Engineering & DevOps Lifecycle),
Teknik 8.15: Container Image Multi-Stage Hardening

Hardening container:
- generator Dockerfile multi-stage (builder → runtime), USER non-root,
  --no-install-recommends, placeholder digest pin, HEALTHCHECK, LABEL,
  read-only-rootfs friendly (TMPDIR + tmpfs),
- linter Dockerfile: USER root, tag latest, curl|bash, USER/HEALTHCHECK hilang,
- opsi keamanan compose: cap_drop ALL, no-new-privileges, read_only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

__all__ = ["DockerfileSpec", "generate_dockerfile", "LintFinding", "lint_dockerfile",
           "compose_security_opts", "hardening_checklist", "lint_summary"]


@dataclass
class DockerfileSpec:
    """Parameter pembangkit Dockerfile yang di-hardening."""
    app_name: str = "app"
    builder_image: str = "python:3.12-slim@sha256:<PIN-DIGEST-BUILDER>"
    runtime_image: str = "python:3.12-slim@sha256:<PIN-DIGEST-RUNTIME>"
    requirements: str = "requirements.txt"
    entrypoint: str = "python -m app"
    healthcheck_cmd: str = (
        "python -c \"import urllib.request,sys; sys.exit(0 if "
        "urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)\""
    )
    healthcheck_interval: int = 30
    nonroot_user: str = "appuser"
    extra_labels: Optional[Dict[str, str]] = None


def generate_dockerfile(spec: DockerfileSpec) -> str:
    """Bangkitkan Dockerfile multi-stage yang sudah di-hardening."""
    labels = {
        "org.opencontainers.image.title": spec.app_name,
        "org.opencontainers.image.source": "internal",
        "swarm.hardened": "true",
        **(spec.extra_labels or {}),
    }
    label_lines = "\n".join(f'LABEL {k}="{v}"' for k, v in sorted(labels.items()))
    health = spec.healthcheck_cmd.replace('"', '\\"')
    entrypoint_json = ", ".join(json.dumps(p) for p in spec.entrypoint.split())
    return f"""# Dihasilkan otomatis — Teknik 8.15 Container Hardening
# ---------- Stage 1: builder ----------
FROM {spec.builder_image} AS builder
WORKDIR /build
# dependensi build dipisah agar layer cache optimal
COPY {spec.requirements} .
RUN pip install --no-cache-dir --prefix=/install -r {spec.requirements}
COPY . .

# ---------- Stage 2: runtime (hardened) ----------
FROM {spec.runtime_image} AS runtime
{label_lines}
# tanpa paket rekomendasi & tanpa cache apt
RUN apt-get update \\
 && apt-get install -y --no-install-recommends ca-certificates \\
 && rm -rf /var/lib/apt/lists/*
# user non-root khusus
RUN groupadd -r {spec.nonroot_user} && useradd -r -g {spec.nonroot_user} {spec.nonroot_user}
WORKDIR /app
COPY --from=builder /install /usr/local
COPY --from=builder /build /app
# rootfs read-only friendly: hanya TMPDIR yang perlu writable
ENV TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER {spec.nonroot_user}
EXPOSE 8000
HEALTHCHECK --interval={spec.healthcheck_interval}s --timeout=5s --retries=3 \\
  CMD {health}
ENTRYPOINT [{entrypoint_json}]
"""


@dataclass
class LintFinding:
    """Satu temuan linter Dockerfile."""
    rule: str
    severity: str   # "error" | "warning"
    line: Optional[int]
    message: str
    fix: str


def lint_dockerfile(content: str) -> List[LintFinding]:
    """Lint Dockerfile terhadap aturan hardening dasar."""
    findings: List[LintFinding] = []
    lines = content.splitlines()
    has_user = False
    user_root_line: Optional[int] = None
    has_healthcheck = False
    for i, line in enumerate(lines, start=1):
        stripped = line.strip()
        upper = stripped.upper()
        if ":latest" in stripped:
            findings.append(LintFinding("no-latest-tag", "warning", i,
                                        "image memakai tag :latest (tidak reproducible)",
                                        "pin versi atau digest sha256"))
        if upper.startswith("USER"):
            has_user = True
            if stripped.split(maxsplit=1)[1].strip() in ("root", "0"):
                user_root_line = i
        if upper.startswith("HEALTHCHECK"):
            has_healthcheck = True
        if "curl" in stripped and ("| bash" in stripped or "| sh" in stripped):
            findings.append(LintFinding("no-curl-pipe-shell", "error", i,
                                        "curl disalurkan ke shell (remote code exec risk)",
                                        "unduh → verifikasi checksum → jalankan"))
        if upper.startswith("RUN") and "apt-get install" in stripped \
                and "--no-install-recommends" not in stripped:
            findings.append(LintFinding("apt-no-install-recommends", "warning", i,
                                        "apt-get install tanpa --no-install-recommends",
                                        "tambahkan --no-install-recommends"))
    if user_root_line is not None:
        findings.append(LintFinding("user-root", "error", user_root_line,
                                    "container berjalan sebagai root",
                                    "buat USER non-root (mis. USER appuser)"))
    if not has_user:
        findings.append(LintFinding("missing-user", "error", None,
                                    "tidak ada direktif USER (default root)",
                                    "tambahkan USER <nonroot>"))
    if not has_healthcheck:
        findings.append(LintFinding("missing-healthcheck", "warning", None,
                                    "tidak ada HEALTHCHECK",
                                    "tambahkan HEALTHCHECK CMD ..."))
    return findings


def compose_security_opts(service_extra: Optional[Dict] = None) -> Dict:
    """
    Opsi keamanan untuk service compose: cap_drop ALL, no-new-privileges,
    read_only rootfs + tmpfs /tmp.
    """
    base = {
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
        "read_only": True,
        "tmpfs": ["/tmp:size=64m,mode=1777"],
    }
    if service_extra:
        base.update(service_extra)
    return base


def hardening_checklist() -> List[str]:
    """Checklist hardening untuk review manual / CI gate."""
    return [
        "[x] multi-stage build (builder terpisah dari runtime)",
        "[x] image base dipin ke digest sha256",
        "[x] USER non-root (bukan root / uid 0)",
        "[x] apt-get --no-install-recommends + bersihkan apt lists",
        "[x] tidak ada curl|bash / remote script exec",
        "[x] HEALTHCHECK didefinisikan",
        "[x] LABEL metadata OCI",
        "[x] compose: cap_drop ALL + no-new-privileges + read_only rootfs",
        "[ ] secret tidak di-bake ke layer (gunakan secret injection runtime)",
        "[ ] scan image (trivy/grype; pip install tidak dibutuhkan) lolos tanpa CVE critical",
    ]


def lint_summary(findings: List[LintFinding]) -> str:
    """Ringkasan linter satu baris per temuan."""
    if not findings:
        return "OK: Dockerfile lolos semua aturan hardening"
    out = []
    for f in findings:
        loc = f"line {f.line}" if f.line else "global"
        out.append(f"[{f.severity.upper()}] {loc}: {f.rule} — {f.message} (fix: {f.fix})")
    return "\n".join(out)

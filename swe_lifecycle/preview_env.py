"""
Rencana Upgrade — Aspek 8 (Autonomous Software Engineering & DevOps Lifecycle),
Teknik 8.6: Ephemeral Preview Environment Spinning

Pembangun spec docker-compose untuk lingkungan preview ephemeral:
- service app + db (postgres, atau sqlite fallback berbasis volume),
- alokasi port bebas via bind port 0,
- wrapper `docker compose up -d` dengan project name + label TTL
  (dry-run: hanya mencetak YAML),
- health probe loop via urllib,
- teardown + GC env kedaluwarsa berdasarkan registry JSON.
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.error import URLError
from urllib.request import urlopen

__all__ = ["find_free_port", "build_compose_spec", "compose_yaml", "PreviewEnvironment",
           "docker_available", "gc_expired_environments"]


def docker_available() -> bool:
    """Cek biner docker (client saja; daemon mungkin tetap tidak jalan)."""
    return shutil.which("docker") is not None


def find_free_port() -> int:
    """Alokasi port bebas dengan bind port 0 lalu lepas (race kecil bisa diterima)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def build_compose_spec(
    project: str,
    app_image: str = "python:3.12-slim",
    app_port: Optional[int] = None,
    db: str = "postgres",
    ttl_seconds: int = 3600,
    env_vars: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Bangun spec compose (dict) untuk preview env.

    Args:
        project: nama project compose (sekalian jadi prefix container).
        app_image: image service aplikasi.
        app_port: port host; None = alokasi otomatis.
        db: "postgres" | "sqlite" (sqlite = service file-sidecar dengan volume).
        ttl_seconds: TTL env; disimpan sebagai label + metadata registry.
        env_vars: environment tambahan untuk service app.
    """
    port = app_port or find_free_port()
    now = int(time.time())
    services: Dict[str, Any] = {
        "app": {
            "image": app_image,
            "ports": [f"{port}:8000"],
            "environment": {
                "PREVIEW_PROJECT": project,
                "DATABASE_URL": (
                    "postgresql://preview:preview@db:5432/preview"
                    if db == "postgres" else "sqlite:////data/preview.db"
                ),
                **(env_vars or {}),
            },
            "labels": {
                "swarm.preview": "true",
                "swarm.preview.ttl": str(ttl_seconds),
                "swarm.preview.expires": str(now + ttl_seconds),
            },
        },
    }
    if db == "postgres":
        services["db"] = {
            "image": "postgres:16-alpine",
            "environment": {"POSTGRES_USER": "preview", "POSTGRES_PASSWORD": "preview",
                            "POSTGRES_DB": "preview"},
            "labels": {"swarm.preview": "true"},
        }
    elif db == "sqlite":
        services["db"] = {
            "image": "busybox:stable",
            "command": "sleep infinity",
            "volumes": ["preview-data:/data"],
            "labels": {"swarm.preview": "true"},
        }
    else:
        raise ValueError(f"db tidak dikenal: {db!r} (gunakan 'postgres' atau 'sqlite')")

    spec: Dict[str, Any] = {
        "name": project,
        "services": services,
        "volumes": {"preview-data": {}} if db == "sqlite" else {},
    }
    return spec


def _yaml_scalar(value: Any) -> str:
    """Serialisasi skalar YAML sederhana."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    s = str(value)
    # kutip bila mengandung karakter berisiko
    if any(c in s for c in ":#{}[]&*!|>'\"%@`,"):
        return json.dumps(s)
    return s


def compose_yaml(spec: Dict[str, Any], indent: int = 0) -> str:
    """Emitter YAML minimalis untuk spec compose bersarang (dict/list/str)."""
    lines: List[str] = []
    pad = "  " * indent
    for key, value in spec.items():
        if isinstance(value, dict):
            if value:
                lines.append(f"{pad}{key}:")
                lines.append(compose_yaml(value, indent + 1))
            else:
                lines.append(f"{pad}{key}: {{}}")
        elif isinstance(value, list):
            if value:
                lines.append(f"{pad}{key}:")
                for item in value:
                    if isinstance(item, dict):
                        # item dict dirender inline satu level: {k: v, ...}
                        inner = ", ".join(f"{k}: {_yaml_scalar(v)}" for k, v in item.items())
                        lines.append(f"{pad}  - {inner}")
                    else:
                        lines.append(f"{pad}  - {_yaml_scalar(item)}")
            else:
                lines.append(f"{pad}{key}: []")
        else:
            lines.append(f"{pad}{key}: {_yaml_scalar(value)}")
    return "\n".join(lines)


@dataclass
class PreviewEnvironment:
    """Satu preview env: spec, registry, dan siklus hidupnya."""
    project: str
    spec: Dict[str, Any]
    registry_path: Path
    dry_run: bool = True
    host_port: int = 0
    status: str = "planned"
    proc: Optional[subprocess.Popen] = field(default=None, repr=False)

    # ---------- registry ----------
    def _load_registry(self) -> List[Dict[str, Any]]:
        if self.registry_path.exists():
            return json.loads(self.registry_path.read_text(encoding="utf-8"))
        return []

    def _save_registry(self, entries: List[Dict[str, Any]]) -> None:
        self.registry_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    def _register(self) -> None:
        entries = self._load_registry()
        entries = [e for e in entries if e["project"] != self.project]
        expires = int(self.spec["services"]["app"]["labels"]["swarm.preview.expires"])
        entries.append({"project": self.project, "port": self.host_port,
                        "expires": expires, "status": self.status})
        self._save_registry(entries)

    # ---------- lifecycle ----------
    def up(self, compose_file: Optional[Path] = None) -> str:
        """Naikkan env (atau cetak YAML pada dry-run)."""
        self.host_port = int(str(self.spec["services"]["app"]["ports"][0]).split(":")[0])
        yaml_text = compose_yaml(self.spec)
        if self.dry_run or not docker_available():
            self.status = "dry-run"
            self._register()
            return yaml_text
        cf = compose_file or Path(f"/tmp/preview-{self.project}.compose.yaml")
        cf.write_text(yaml_text, encoding="utf-8")
        self.proc = subprocess.run(
            ["docker", "compose", "-p", self.project, "-f", str(cf), "up", "-d"],
            capture_output=True, text=True, timeout=300,
        )
        self.status = "running" if self.proc.returncode == 0 else "failed"
        self._register()
        return yaml_text

    def health_probe(self, path: str = "/health", timeout_total: float = 5.0,
                     interval: float = 0.2) -> Dict[str, Any]:
        """Polling health endpoint via urllib sampai timeout."""
        url = f"http://127.0.0.1:{self.host_port}{path}"
        deadline = time.time() + timeout_total
        last_err: Optional[str] = None
        while time.time() < deadline:
            try:
                with urlopen(url, timeout=1.0) as resp:  # nosec - endpoint lokal preview
                    if resp.status == 200:
                        return {"healthy": True, "url": url}
            except (URLError, OSError) as exc:
                last_err = str(exc)
            time.sleep(interval)
        return {"healthy": False, "url": url, "error": last_err or "timeout"}

    def teardown(self) -> bool:
        """Turunkan env + hapus dari registry."""
        if not self.dry_run and docker_available():
            res = subprocess.run(
                ["docker", "compose", "-p", self.project, "down", "-v"],
                capture_output=True, text=True, timeout=120,
            )
            if res.returncode != 0:
                return False
        entries = [e for e in self._load_registry() if e["project"] != self.project]
        self._save_registry(entries)
        self.status = "stopped"
        return True


def gc_expired_environments(registry_path: Path, now: Optional[float] = None) -> List[str]:
    """GC env kedaluwarsa: teardown proyek docker (bila ada) + bersihkan registry."""
    now = now or time.time()
    if not registry_path.exists():
        return []
    entries = json.loads(registry_path.read_text(encoding="utf-8"))
    expired = [e for e in entries if e.get("expires", 0) <= now]
    alive = [e for e in entries if e.get("expires", 0) > now]
    removed: List[str] = []
    for entry in expired:
        if docker_available():
            subprocess.run(["docker", "compose", "-p", entry["project"], "down", "-v"],
                           capture_output=True, text=True, timeout=120)
        removed.append(entry["project"])
    registry_path.write_text(json.dumps(alive, indent=2), encoding="utf-8")
    return removed

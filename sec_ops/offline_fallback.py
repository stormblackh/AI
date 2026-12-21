"""
Rencana Upgrade — Aspek 10 (Security & Governance Ops),
Teknik 10.10: Graceful Degradation & Offline Local Fallback

Degradasi anggun + fallback offline:
- provider health tracker (skor EWMA sukses/gagal),
- circuit breaker (closed → open setelah N gagal; open → half-open setelah
  cooldown; half-open → closed saat sukses / open saat gagal),
- rantai fallback: cloud → Ollama lokal (http://127.0.0.1:11434, urllib,
  offline-safe) → template respons kaleng (canned),
- matriks degradasi kapabilitas (task type → cara degradasi),
- laporan mode ONLINE/DEGRADED/OFFLINE.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.error import URLError
from urllib.request import urlopen

__all__ = ["HealthTracker", "CircuitState", "CircuitBreaker", "probe_ollama",
           "FallbackChain", "DEGRADATION_MATRIX", "mode_report", "run_with_fallback"]


class CircuitState(Enum):
    """State circuit breaker."""
    CLOSED = "closed"        # normal
    OPEN = "open"            # trip, tolak cepat
    HALF_OPEN = "half_open"  # uji coba setelah cooldown


class HealthTracker:
    """Skor kesehatan provider dengan EWMA (0..1)."""

    def __init__(self, alpha: float = 0.3) -> None:
        self.alpha = alpha
        self.scores: Dict[str, float] = {}
        self.events: Dict[str, int] = {}

    def record(self, provider: str, success: bool) -> float:
        """Catat hasil satu panggilan; return skor terbaru."""
        prev = self.scores.get(provider, 1.0)
        new = (1.0 if success else 0.0)
        self.scores[provider] = self.alpha * new + (1 - self.alpha) * prev
        self.events[provider] = self.events.get(provider, 0) + 1
        return self.scores[provider]

    def score(self, provider: str) -> float:
        """Skor terkini provider."""
        return self.scores.get(provider, 1.0)


class CircuitBreaker:
    """Circuit breaker per provider."""

    def __init__(self, failure_threshold: int = 3, cooldown: float = 5.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown = cooldown
        self.states: Dict[str, CircuitState] = {}
        self.failures: Dict[str, int] = {}
        self.opened_at: Dict[str, float] = {}

    def state(self, provider: str) -> CircuitState:
        """State saat ini (dengan transisi open→half_open otomatis)."""
        st = self.states.get(provider, CircuitState.CLOSED)
        if st is CircuitState.OPEN:
            if time.time() - self.opened_at.get(provider, 0) >= self.cooldown:
                self.states[provider] = CircuitState.HALF_OPEN
                return CircuitState.HALF_OPEN
        return st

    def allow(self, provider: str) -> bool:
        """Bolehkah panggilan provider dilewatkan sekarang?"""
        return self.state(provider) is not CircuitState.OPEN

    def record(self, provider: str, success: bool) -> CircuitState:
        """Catat hasil; kelola transisi state."""
        st = self.state(provider)
        if success:
            self.failures[provider] = 0
            self.states[provider] = CircuitState.CLOSED
            return CircuitState.CLOSED
        # gagal
        if st is CircuitState.HALF_OPEN:
            self.states[provider] = CircuitState.OPEN
            self.opened_at[provider] = time.time()
            return CircuitState.OPEN
        self.failures[provider] = self.failures.get(provider, 0) + 1
        if self.failures[provider] >= self.failure_threshold:
            self.states[provider] = CircuitState.OPEN
            self.opened_at[provider] = time.time()
            return CircuitState.OPEN
        return st


def probe_ollama(timeout: float = 0.5, model: Optional[str] = None,
                 prompt: str = "ping") -> Optional[str]:
    """
    Probe/panggil Ollama lokal via urllib (offline-safe: error → None).
    Tanpa model: cek kesehatan endpoint /api/tags.
    """
    try:
        if model is None:
            with urlopen("http://127.0.0.1:11434/api/tags", timeout=timeout) as resp:  # nosec
                data = json.loads(resp.read().decode("utf-8"))
                return json.dumps({"ok": True, "models": [m.get("name")
                                                          for m in data.get("models", [])]})
        # panggilan generate minimal
        payload = json.dumps({"model": model, "prompt": prompt,
                              "stream": False}).encode("utf-8")
        import urllib.request as _rq
        req = _rq.Request("http://127.0.0.1:11434/api/generate", data=payload,
                          headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=timeout) as resp:  # nosec
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "")
    except (URLError, OSError, ValueError):
        return None


# ---------------- matriks degradasi ----------------

DEGRADATION_MATRIX: Dict[str, Dict[str, str]] = {
    "chat": {"cloud": "full LLM", "local": "Ollama lokal (kualitas turun)",
             "offline": "template respons statis"},
    "code_gen": {"cloud": "full LLM", "local": "Ollama code-model lokal",
                 "offline": "snippet template + TODO manual"},
    "summarize": {"cloud": "full LLM", "local": "Ollama kecil",
                  "offline": "ekstraksi kalimat pertama + heuristik"},
    "reasoning": {"cloud": "full LLM + CoT", "local": "CoT lokal ringkas",
                  "offline": "aturan deterministik / lookup cache"},
    "translate": {"cloud": "full LLM", "local": "Ollama",
                  "offline": "kamus frasa statis (best effort)"},
}


CANNED_TEMPLATES: Dict[str, str] = {
    "chat": "[MODE OFFLINE] Respons kaleng: koneksi cloud tidak tersedia; "
            "permintaan dicatat dan akan diproses saat online.",
    "code_gen": "[MODE OFFLINE] Tidak bisa generate kode; gunakan template "
                "dasar dan lengkapi manual.",
    "default": "[MODE OFFLINE] Kapabilitas '{task}' didegradasi; hasil kaleng.",
}


@dataclass
class FallbackResult:
    """Hasil satu eksekusi lewat rantai fallback."""
    provider: str
    output: str
    mode: str          # "cloud" | "local" | "offline"
    tried: List[str] = field(default_factory=list)


class FallbackChain:
    """
    Rantai fallback cloud → local (Ollama) → canned.

    Providers: list (nama, callable) dipanggil berurutan; callable harus
    mengembalikan str atau melempar exception.
    """

    def __init__(self, providers: List[Tuple[str, Callable[[], str]]],
                 health: Optional[HealthTracker] = None,
                 breaker: Optional[CircuitBreaker] = None,
                 task_type: str = "chat") -> None:
        self.providers = providers
        self.health = health or HealthTracker()
        self.breaker = breaker or CircuitBreaker()
        self.task_type = task_type

    def run(self) -> FallbackResult:
        """Coba tiap provider; akhiri dengan canned template bila semua gagal."""
        tried: List[str] = []
        for name, fn in self.providers:
            if not self.breaker.allow(name):
                tried.append(f"{name}(breaker-open)")
                continue
            tried.append(name)
            try:
                out = fn()
                if out is None:
                    raise RuntimeError("output kosong")
                self.health.record(name, True)
                self.breaker.record(name, True)
                mode = "local" if "ollama" in name.lower() or "local" in name.lower() else "cloud"
                return FallbackResult(name, out, mode, tried)
            except Exception as exc:
                self.health.record(name, False)
                self.breaker.record(name, False)
                tried[-1] = f"{name}(fail:{type(exc).__name__})"
        canned = CANNED_TEMPLATES.get(self.task_type, CANNED_TEMPLATES["default"])
        return FallbackResult("canned", canned.format(task=self.task_type), "offline", tried)


def mode_report(chain: FallbackChain) -> Dict[str, Any]:
    """Laporan mode operasi berdasarkan kesehatan provider rantai."""
    details = []
    healthy = 0
    for name, _ in chain.providers:
        score = chain.health.score(name)
        state = chain.breaker.state(name).value
        healthy += 1 if (score >= 0.5 and state != "open") else 0
        details.append({"provider": name, "health": round(score, 2), "circuit": state})
    if healthy >= len(chain.providers) and chain.providers:
        mode = "ONLINE"
    elif healthy > 0:
        mode = "DEGRADED"
    else:
        mode = "OFFLINE"
    return {"mode": mode, "providers": details,
            "degradation": DEGRADATION_MATRIX.get(chain.task_type, {})}


def run_with_fallback(task_type: str = "chat",
                      cloud_fn: Optional[Callable[[], str]] = None,
                      local_model: Optional[str] = None) -> FallbackResult:
    """Helper satu-shot: cloud (default: raise simulasi) → Ollama → canned."""
    def default_cloud() -> str:
        raise ConnectionError("cloud tidak tersedia (simulasi offline)")

    def ollama_local() -> str:
        out = probe_ollama(model=local_model)
        if out is None:
            raise ConnectionError("Ollama lokal tidak merespons")
        return out

    chain = FallbackChain(
        [("cloud", cloud_fn or default_cloud), ("ollama-local", ollama_local)],
        task_type=task_type)
    return chain.run()

"""conftest pytest — env hermetic + reset state router antar test.

Tanpa ini, test akan menulis models/router_health.json asli, memakai
scheduler kuota produksi, dan cooldown/health model bocor antar test
(cabang timeout v12 menaruh cooldown 120s per nama model)."""
import os

os.environ.setdefault("SWARM_HEALTH_PERSIST", "0")   # health hanya in-memory saat test
os.environ.setdefault("SWARM_QUOTA_ENABLED", "0")    # tanpa pacing kuota
os.environ.setdefault("SWARM_DIR", os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

import nvidia_key_router as router  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_router_state(monkeypatch):
    monkeypatch.setattr(router, "MODEL_HEALTH", {})
    monkeypatch.setattr(router, "MODEL_COOLDOWN", {})
    for counter in ("empty_response_rotations", "empty_stream_rotations",
                    "stream_probe_rotations", "client_error_rotations",
                    "timeout_rotations", "tools_stripped_fallback"):
        router.REQUEST_METRICS[counter] = 0
    yield

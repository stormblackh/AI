import asyncio
import json
import time

import httpx
import pytest
from starlette.requests import Request

import nvidia_key_router as router


def _request():
    return Request({
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [],
        "server": ("test", 80),
        "client": ("test", 1234),
    })


def _patch_route(monkeypatch, key, targets):
    async def resolve_targets(_asked, _body):
        return targets, "test"

    def partition_targets(resolved, _body):
        return resolved, [], {"required_tokens": 1}

    def acquire_key(_provider, _used, _model):
        return key, None, 0.0, []

    monkeypatch.setattr(router, "_resolve_targets", resolve_targets)
    monkeypatch.setattr(router, "_partition_targets", partition_targets)
    monkeypatch.setattr(router, "acquire_key", acquire_key)


def test_stalled_nonstream_request_returns_504_and_releases_key(monkeypatch):
    key = router.Key(1, "test", "nvidia", "unused")
    _patch_route(monkeypatch, key, [("nvidia", "test/model")])
    monkeypatch.setattr(router, "REQUEST_DEADLINE_S", 0.02, raising=False)
    monkeypatch.setattr(router, "ATTEMPT_TIMEOUT_S", 0.2, raising=False)
    monkeypatch.setattr(router, "MAX_ATTEMPTS", 1)

    async def stalled_attempt(*_args):
        await asyncio.sleep(0.2)

    monkeypatch.setattr(router, "_send_attempt", stalled_attempt)
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "N_ai", "messages": [{"role": "user", "content": "hello"}]},
    ))

    assert response.status_code == 504
    assert json.loads(response.body)["error"]["code"] == 504
    assert key.in_flight == 0


def test_upstream_attempt_timeout_is_shorter_than_request_deadline(monkeypatch):
    key = router.Key(1, "test", "nvidia", "unused")
    _patch_route(monkeypatch, key, [("nvidia", "test/model")])
    monkeypatch.setattr(router, "REQUEST_DEADLINE_S", 0.2, raising=False)
    monkeypatch.setattr(router, "ATTEMPT_TIMEOUT_S", 0.02, raising=False)
    monkeypatch.setattr(router, "MAX_ATTEMPTS", 1)

    async def stalled_attempt(*_args):
        await asyncio.sleep(0.2)

    monkeypatch.setattr(router, "_send_attempt", stalled_attempt)
    started = time.monotonic()
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "N_ai", "messages": [{"role": "user", "content": "hello"}]},
    ))

    assert response.status_code == 503
    assert time.monotonic() - started < 0.1
    assert key.in_flight == 0


def test_router_stops_after_five_upstream_attempts(monkeypatch):
    targets = [("nvidia", f"test/model-{index}") for index in range(8)]
    _patch_route(monkeypatch, router.Key(1, "test", "nvidia", "unused"), targets)

    keys = [router.Key(index, f"test-{index}", "nvidia", "unused") for index in range(1, 9)]
    acquired = 0

    def acquire_key(_provider, _used, _model):
        nonlocal acquired
        key = keys[acquired]
        acquired += 1
        return key, None, 0.0, []

    monkeypatch.setattr(router, "acquire_key", acquire_key)
    calls = 0

    async def failed_attempt(*_args):
        nonlocal calls
        calls += 1
        return 500, {"error": {"message": "temporary upstream failure"}}, None, {}

    monkeypatch.setattr(router, "_send_attempt", failed_attempt)
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "N_ai", "messages": [{"role": "user", "content": "hello"}]},
    ))

    assert response.status_code == 503
    assert calls == 5
    assert all(key.in_flight == 0 for key in keys[:5])


def test_auto_continue_cannot_restart_request_deadline(monkeypatch):
    key = router.Key(1, "test", "nvidia", "unused")
    _patch_route(monkeypatch, key, [("nvidia", "test/model")])
    monkeypatch.setattr(router, "REQUEST_DEADLINE_S", 0.03, raising=False)
    monkeypatch.setattr(router, "ATTEMPT_TIMEOUT_S", 0.2, raising=False)

    calls = 0

    async def primary_then_stalled_continuation(*_args):
        nonlocal calls
        calls += 1
        if calls == 1:
            return 200, {
                "choices": [{
                    "message": {"content": "partial"},
                    "finish_reason": "length",
                }],
                "usage": {},
            }, None, {}
        await asyncio.sleep(0.2)

    monkeypatch.setattr(router, "_send_attempt", primary_then_stalled_continuation)
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "N_ai", "messages": [{"role": "user", "content": "hello"}]},
    ))

    assert response.status_code == 504
    assert calls == 2
    assert key.in_flight == 0


def test_stalled_sse_rotates_and_returns_error_when_no_fallback(monkeypatch):
    """v12: stream yang macet sebelum token pertama TIDAK dikommit ke klien.

    Router memutar ke kandidat berikutnya; bila tidak ada kandidat lagi,
    klien menerima error JSON yang bersih (503) — bukan stream 200 yang
    menggantung sampai deadline (perilaku lama yang membuat Kilo stuck)."""
    key = router.Key(1, "test", "nvidia", "unused")
    _patch_route(monkeypatch, key, [("nvidia", "test/model")])
    monkeypatch.setattr(router, "REQUEST_DEADLINE_S", 2.0, raising=False)
    monkeypatch.setattr(router, "ATTEMPT_TIMEOUT_S", 0.2, raising=False)
    monkeypatch.setattr(router, "STREAM_PROBE_TIMEOUT_S", 0.1)

    class StalledStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(0.5)
            yield b"data: [DONE]\n\n"

    upstream = httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=StalledStream(),
    )

    async def streaming_attempt(*_args):
        return 200, None, upstream, {}

    monkeypatch.setattr(router, "_send_attempt", streaming_attempt)

    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={
            "model": "N_ai",
            "stream": True,
            "messages": [{"role": "user", "content": "hello"}],
        },
    ))

    assert response.status_code == 503
    assert key.in_flight == 0
    assert upstream.is_closed


def test_text_auto_routing_places_verified_model_after_two_preferred(monkeypatch):
    monkeypatch.setattr(router, "ROLE_CACHE", {})
    monkeypatch.setitem(router.CATALOG, "nvidia", {
        "moonshotai/kimi-k3.1-pro",
        "nvidia/nemotron-3-ultra-550b-a55b",
        "poolside/laguna-xs-2.1",
        "z-ai/glm-5.3-flash",
    })

    candidates = router.role_candidates("nvidia", "auto")

    assert candidates[:3] == [
        "moonshotai/kimi-k3.1-pro",
        "nvidia/nemotron-3-ultra-550b-a55b",
        "poolside/laguna-xs-2.1",
    ]


def test_vision_routing_excludes_text_fallback(monkeypatch):
    monkeypatch.setattr(router, "ROLE_CACHE", {})
    monkeypatch.setitem(router.CATALOG, "nvidia", {
        "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "poolside/laguna-xs-2.1",
    })
    monkeypatch.setitem(router.CATALOG, "openrouter", set())

    targets, _kind = asyncio.run(router._resolve_targets("N_ai", {
        "messages": [{
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}],
        }],
    }))

    assert targets == [("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b")]


def test_unknown_model_still_returns_fast_404(monkeypatch):
    monkeypatch.setitem(router.CATALOG, "nvidia", set())
    monkeypatch.setitem(router.CATALOG, "openrouter", set())
    monkeypatch.setitem(router.CATALOG_ALIVE, "nvidia", True)
    monkeypatch.setitem(router.CATALOG_ALIVE, "openrouter", True)

    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "not-a-live-model", "messages": [{"role": "user", "content": "hello"}]},
    ))

    assert response.status_code == 404


def test_degraded_tool_model_rotates_without_dropping_tool_definitions(monkeypatch):
    """v12: DEGRADED → rotasi ke kandidat berikutnya dengan tools UTUH.

    Model pertama sengaja model pin tool (laguna) supaya urutan kandidat
    tidak diubah _reorder_targets — yang diuji adalah rotasi DEGRADED."""
    first_model = "poolside/laguna-xs-2.1"
    fallback_model = "moonshotai/kimi-k3.1-pro"
    key = router.Key(1, "test", "nvidia", "unused")
    tool = {
        "type": "function",
        "function": {
            "name": "swarm_status",
            "description": "Check swarm status",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    _patch_route(monkeypatch, key, [
        ("nvidia", first_model),
        ("nvidia", fallback_model),
    ])
    monkeypatch.setattr(router, "MODEL_COOLDOWN", {})
    monkeypatch.setattr(router, "MAX_ATTEMPTS", 5)
    monkeypatch.setattr(router, "MODEL_ATTEMPT_BUDGET", 2)

    calls = []

    async def attempts(_key, model, body, _stream):
        calls.append((model, body.get("tools")))
        if model == first_model:
            return 400, {
                "error": {
                    "message": "Function id 'swarm_status': DEGRADED function cannot be invoked"
                }
            }, None, {}
        return 200, {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call-status",
                        "type": "function",
                        "function": {"name": "swarm_status", "arguments": "{}"},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {},
        }, None, {}

    monkeypatch.setattr(router, "_send_attempt", attempts)
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={
            "model": "N_ai",
            "messages": [{"role": "user", "content": "Check my swarm status"}],
            "tools": [tool],
            "tool_choice": "auto",
        },
    ))

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert [model for model, _tools in calls] == [first_model, fallback_model]
    assert all(tools == [tool] for _model, tools in calls)
    assert payload["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "swarm_status"

"""Test N-AI v12 "TOOLCALL-SAFE" (nvidia_key_router.py).

Menguji perbaikan akar bug 'N-AI tidak bisa memanggil tool / langsung
berhenti saat panggil tool':
  1.  Alias keluarga N-AI (N_ai_fast dkk) dikenali router (dulu 404).
  2.  Respons 200 kosong (EMPTY200) → rotasi model berikutnya.
  3.  Stream kosong / macet sebelum token pertama → rotasi SEBELUM komit.
  4.  Error 4xx upstream → rotasi; error asli hanya bila semua kandidat gagal.
  5.  Model hang (timeout) → 1 attempt per model + cooldown panjang.
  6.  Health-aware ordering + prioritas model tool-capable + persist file.
  7.  DEGRADED function-calling: rotasi tools utuh; strip hanya pass terakhir.
"""
import asyncio
import json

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


def _ok_payload(content="pong", tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message, "finish_reason":
                         "tool_calls" if tool_calls else "stop"}], "usage": {}}


def _empty_payload():
    return {"choices": [{"message": {"role": "assistant", "content": ""},
                         "finish_reason": "stop"}], "usage": {}}


# Reset state antar test ditangani fixture autouse `_reset_router_state`
# di conftest.py (berlaku untuk file test lama + baru).


# --------------------------------------------------------------------------
# 1. Alias keluarga N-AI
# --------------------------------------------------------------------------

def test_parse_nai_alias_matrix():
    assert router._parse_nai_alias("N_ai") == ""
    assert router._parse_nai_alias("nai") == ""
    assert router._parse_nai_alias("n-ai") == ""
    assert router._parse_nai_alias("N_ai_fast") == "fast"
    assert router._parse_nai_alias("nai:fast") == "fast"
    assert router._parse_nai_alias("n-ai-heavy") == "heavy"
    assert router._parse_nai_alias("N_AI_CODE") == "code"
    assert router._parse_nai_alias("nai_visual") == "visual"
    assert router._parse_nai_alias("Nai-Fast") == "fast"
    # suffix bukan role → BUKAN alias (tidak boleh membajak model literal)
    assert router._parse_nai_alias("nai_turbo") is None
    assert router._parse_nai_alias("poolside/laguna-xs-2.1") is None
    assert router._parse_nai_alias("nvidia/nemotron-3-ultra") is None
    assert router._parse_nai_alias("") is None


def test_nai_fast_alias_resolves_role_fast(monkeypatch):
    monkeypatch.setattr(router, "ROLE_CACHE", {})
    monkeypatch.setitem(router.CATALOG, "nvidia", {
        "poolside/laguna-xs-2.1",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        "moonshotai/kimi-k3.1-pro",
    })
    monkeypatch.setitem(router.CATALOG, "openrouter", set())

    targets, kind = asyncio.run(router._resolve_targets(
        "N_ai_fast", {"messages": [{"role": "user", "content": "hi"}]}))

    assert kind == "nai-role"
    assert [m for _p, m in targets] == [
        "nvidia/nemotron-3.5-lightning-30b-a3b",   # role-fit fast #1
        "moonshotai/kimi-k3.1-pro",                # role-fit fast #2
        "poolside/laguna-xs-2.1",                  # fallback cepat di posisi 3
    ]


def test_nai_suffix_unknown_role_is_not_alias(monkeypatch):
    monkeypatch.setitem(router.CATALOG, "nvidia", set())
    monkeypatch.setitem(router.CATALOG, "openrouter", set())
    monkeypatch.setitem(router.CATALOG_ALIVE, "nvidia", True)
    monkeypatch.setitem(router.CATALOG_ALIVE, "openrouter", True)

    targets, kind = asyncio.run(router._resolve_targets(
        "N_ai_turbo", {"messages": [{"role": "user", "content": "hi"}]}))

    assert targets == []  # literal tidak dikenal → 404 cepat (bukan alias)


# --------------------------------------------------------------------------
# 2. Respons 200 kosong (EMPTY200) → rotasi
# --------------------------------------------------------------------------

def test_empty_assistant_response_rotates_to_next_model(monkeypatch):
    key = router.Key(1, "test", "nvidia", "unused")
    _patch_route(monkeypatch, key, [
        ("nvidia", "bad/empty-model"),
        ("nvidia", "good/model"),
    ])
    calls = []

    async def attempts(_key, model, body, _stream):
        calls.append(model)
        if model == "bad/empty-model":
            return 200, _empty_payload(), None, {}
        return 200, _ok_payload("pong"), None, {}

    monkeypatch.setattr(router, "_send_attempt", attempts)
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "N_ai",
                       "messages": [{"role": "user", "content": "hello"}]},
    ))

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["choices"][0]["message"]["content"] == "pong"
    assert calls == ["bad/empty-model", "good/model"]
    assert response.headers["X-Swarm-Model"] == "good/model"
    assert router.REQUEST_METRICS["empty_response_rotations"] == 1
    # model kosong dicooldown + health negatif
    assert ("nvidia", "bad/empty-model") in router.MODEL_COOLDOWN
    assert router._health_score("nvidia", "bad/empty-model") < 0
    assert router._health_score("nvidia", "good/model") > 0


def test_reasoning_only_response_is_not_empty(monkeypatch):
    """Reasoning model menaruh isi di reasoning_content — bukan jawaban kosong."""
    key = router.Key(1, "test", "nvidia", "unused")
    _patch_route(monkeypatch, key, [("nvidia", "reasoning/model")])

    payload = {"choices": [{"message": {"role": "assistant", "content": None,
                                        "reasoning_content": "berpikir dulu..."},
                            "finish_reason": "stop"}], "usage": {}}

    async def attempts(_key, _model, _body, _stream):
        return 200, payload, None, {}

    monkeypatch.setattr(router, "_send_attempt", attempts)
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "N_ai",
                       "messages": [{"role": "user", "content": "hello"}]},
    ))

    assert response.status_code == 200
    # reasoning dipromosikan jadi content supaya klien tidak menerima kosong
    assert json.loads(response.body)["choices"][0]["message"]["content"]


# --------------------------------------------------------------------------
# 3. Stream: probe token pertama sebelum komit
# --------------------------------------------------------------------------

class _Stream(httpx.AsyncByteStream):
    def __init__(self, chunks, delay_before=0.0):
        self.chunks = chunks
        self.delay_before = delay_before

    async def __aiter__(self):
        if self.delay_before:
            await asyncio.sleep(self.delay_before)
        for chunk in self.chunks:
            yield chunk


def _sse_response(*chunks, delay_before=0.0):
    return httpx.Response(200, headers={"content-type": "text/event-stream"},
                          stream=_Stream(list(chunks), delay_before))


GOOD_SSE = [
    b'data: {"id":"x","object":"chat.completion.chunk","model":"good/model","choices":[{"index":0,"delta":{"role":"assistant","content":"pong"},"finish_reason":null}]}\n\n',
    b'data: {"id":"x","object":"chat.completion.chunk","model":"good/model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
    b"data: [DONE]\n\n",
]


def test_stream_empty_rotates_before_commit(monkeypatch):
    """Stream 200 yang langsung [DONE] tanpa isi → TIDAK dikirim ke klien."""
    key = router.Key(1, "test", "nvidia", "unused")
    empty_upstream = _sse_response(b"data: [DONE]\n\n")
    good_upstream = _sse_response(*GOOD_SSE)
    _patch_route(monkeypatch, key, [
        ("nvidia", "bad/empty-stream"),
        ("nvidia", "good/model"),
    ])
    calls = []

    async def attempts(_key, model, body, _stream):
        calls.append(model)
        if model == "bad/empty-stream":
            return 200, None, empty_upstream, {}
        return 200, None, good_upstream, {}

    monkeypatch.setattr(router, "_send_attempt", attempts)

    async def consume():
        response = await router.chat_completions(
            _request(),
            prepared_body={"model": "N_ai", "stream": True,
                           "messages": [{"role": "user", "content": "hello"}]},
        )
        chunks = [chunk async for chunk in response.body_iterator]
        return response, b"".join(chunks)

    response, body = asyncio.run(consume())

    assert response.status_code == 200
    assert response.headers["X-Swarm-Model"] == "good/model"
    assert calls == ["bad/empty-stream", "good/model"]
    assert b"pong" in body
    assert body.count(b"[DONE]") == 1  # stream kosong tidak bocor ke klien
    assert router.REQUEST_METRICS["empty_stream_rotations"] == 1
    assert empty_upstream.is_closed
    assert key.in_flight == 0


def test_stream_probe_timeout_rotates_to_next_model(monkeypatch):
    """Stream 200 lalu MACET sebelum token pertama → rotasi (anti stuck)."""
    key = router.Key(1, "test", "nvidia", "unused")
    stalled_upstream = _sse_response(b"data: [DONE]\n\n", delay_before=2.0)
    good_upstream = _sse_response(*GOOD_SSE)
    _patch_route(monkeypatch, key, [
        ("nvidia", "bad/stalled-stream"),
        ("nvidia", "good/model"),
    ])
    monkeypatch.setattr(router, "STREAM_PROBE_TIMEOUT_S", 0.2)
    calls = []

    async def attempts(_key, model, body, _stream):
        calls.append(model)
        if model == "bad/stalled-stream":
            return 200, None, stalled_upstream, {}
        return 200, None, good_upstream, {}

    monkeypatch.setattr(router, "_send_attempt", attempts)

    async def consume():
        response = await router.chat_completions(
            _request(),
            prepared_body={"model": "N_ai", "stream": True,
                           "messages": [{"role": "user", "content": "hello"}]},
        )
        chunks = [chunk async for chunk in response.body_iterator]
        return response, b"".join(chunks)

    response, body = asyncio.run(consume())

    assert response.status_code == 200
    assert response.headers["X-Swarm-Model"] == "good/model"
    assert b"pong" in body
    assert router.REQUEST_METRICS["stream_probe_rotations"] == 1
    assert stalled_upstream.is_closed
    assert key.in_flight == 0


def test_stream_tool_call_probe_passes_and_relays(monkeypatch):
    """Stream tool-call: chunk tool_calls dianggap bermakna & diteruskan."""
    key = router.Key(1, "test", "nvidia", "unused")
    tool_upstream = _sse_response(
        b'data: {"id":"x","object":"chat.completion.chunk","model":"good/model","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"ping","arguments":"{}"}}]},"finish_reason":null}]}\n\n',
        b'data: {"id":"x","object":"chat.completion.chunk","model":"good/model","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n',
        b"data: [DONE]\n\n",
    )
    _patch_route(monkeypatch, key, [("nvidia", "good/model")])

    async def attempts(_key, _model, _body, _stream):
        return 200, None, tool_upstream, {}

    monkeypatch.setattr(router, "_send_attempt", attempts)

    async def consume():
        response = await router.chat_completions(
            _request(),
            prepared_body={"model": "N_ai", "stream": True,
                           "messages": [{"role": "user", "content": "call ping"}]},
        )
        chunks = [chunk async for chunk in response.body_iterator]
        return response, b"".join(chunks)

    response, body = asyncio.run(consume())

    assert response.status_code == 200
    assert b'"tool_calls"' in body
    assert b'"ping"' in body
    assert body.count(b"[DONE]") == 1
    # tool-capability tercatat di health → request ber-tools berikutnya
    # otomatis memprioritaskan model ini
    assert router.MODEL_HEALTH[("nvidia", "good/model")].get("tools_ok") is True


# --------------------------------------------------------------------------
# 4. Error 4xx → rotasi, bukan mati
# --------------------------------------------------------------------------

def test_client_error_rotates_to_next_model(monkeypatch):
    key = router.Key(1, "test", "nvidia", "unused")
    _patch_route(monkeypatch, key, [
        ("nvidia", "bad/err400"),
        ("nvidia", "good/model"),
    ])
    calls = []

    async def attempts(_key, model, body, _stream):
        calls.append(model)
        if model == "bad/err400":
            return 400, {"error": {"message": "Bad Request (param aneh)"}}, None, {}
        return 200, _ok_payload("pong"), None, {}

    monkeypatch.setattr(router, "_send_attempt", attempts)
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "N_ai",
                       "messages": [{"role": "user", "content": "hello"}]},
    ))

    assert response.status_code == 200
    assert json.loads(response.body)["choices"][0]["message"]["content"] == "pong"
    assert calls == ["bad/err400", "good/model"]
    assert router.REQUEST_METRICS["client_error_rotations"] == 1


def test_client_error_all_fail_returns_last_error(monkeypatch):
    """Bila SEMUA kandidat 4xx → error ASLI terakhir dikembalikan (bukan 503)."""
    key = router.Key(1, "test", "nvidia", "unused")
    _patch_route(monkeypatch, key, [
        ("nvidia", "bad/err400"),
        ("nvidia", "bad/err422"),
    ])

    async def attempts(_key, model, body, _stream):
        if model == "bad/err400":
            return 400, {"error": {"message": "bad request"}}, None, {}
        return 422, {"error": {"message": "unprocessable"}}, None, {}

    monkeypatch.setattr(router, "_send_attempt", attempts)
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "N_ai",
                       "messages": [{"role": "user", "content": "hello"}]},
    ))

    assert response.status_code == 422
    assert json.loads(response.body)["error"]["message"] == "unprocessable"
    assert response.headers["X-Swarm-Model"] == "bad/err422"


# --------------------------------------------------------------------------
# 5. Model hang → 1 attempt + cooldown panjang
# --------------------------------------------------------------------------

def test_timeout_rotates_after_single_attempt(monkeypatch):
    key = router.Key(1, "test", "nvidia", "unused")
    _patch_route(monkeypatch, key, [
        ("nvidia", "bad/hang"),
        ("nvidia", "good/model"),
    ])
    per_model = {}

    async def attempts(_key, model, body, _stream):
        per_model[model] = per_model.get(model, 0) + 1
        if model == "bad/hang":
            return 0, None, "ReadTimeout", {}
        return 200, _ok_payload("pong"), None, {}

    monkeypatch.setattr(router, "_send_attempt", attempts)
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "N_ai",
                       "messages": [{"role": "user", "content": "hello"}]},
    ))

    assert response.status_code == 200
    assert per_model == {"bad/hang": 1, "good/model": 1}  # hang TIDAK dicoba 2x
    assert router.REQUEST_METRICS["timeout_rotations"] == 1
    assert ("nvidia", "bad/hang") in router.MODEL_COOLDOWN


# --------------------------------------------------------------------------
# 6. Health-aware ordering + tool-pin + persist
# --------------------------------------------------------------------------

def test_reorder_prefers_healthy_and_tool_capable(monkeypatch):
    targets = [("nvidia", "a/first"), ("nvidia", "b/healthy")]
    body_plain = {"messages": [{"role": "user", "content": "hi"}]}

    # belum ada data → urutan role-fit dipertahankan
    assert router._reorder_targets(targets, body_plain) == targets

    # b sehat → naik ke depan
    router._health_event("nvidia", "b/healthy", ok=True)
    assert router._reorder_targets(targets, body_plain)[0] == ("nvidia", "b/healthy")

    # request ber-tools → model pin (laguna) didahulukan walau tak ada skor
    tool = {"type": "function", "function": {"name": "ping",
            "parameters": {"type": "object", "properties": {}}}}
    body_tools = {"messages": [{"role": "user", "content": "hi"}], "tools": [tool]}
    ordered = router._reorder_targets(
        [("nvidia", "a/first"), ("nvidia", "poolside/laguna-xs-2.1")], body_tools)
    assert ordered[0] == ("nvidia", "poolside/laguna-xs-2.1")


def test_health_persistence_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(router, "HEALTH_PERSIST", True)
    monkeypatch.setattr(router, "HEALTH_FILE", str(tmp_path / "router_health.json"))

    router._health_event("nvidia", "m/x", ok=True, tool_call_success=True)
    router._health_save(force=True)

    monkeypatch.setattr(router, "MODEL_HEALTH", {})
    router._health_load()

    restored = router.MODEL_HEALTH.get(("nvidia", "m/x"))
    assert restored is not None
    assert restored["ok"] > 0
    assert restored["tools_ok"] is True


def test_exclude_models_filtered_from_role_candidates(monkeypatch):
    monkeypatch.setattr(router, "ROLE_CACHE", {})
    monkeypatch.setattr(router, "EXCLUDE_MODELS", {"bad/blocked-model"})
    monkeypatch.setitem(router.CATALOG, "nvidia", {
        "bad/blocked-model", "good/model"})
    monkeypatch.setitem(router.CATALOG, "openrouter", set())

    candidates = router.role_candidates("nvidia", "auto")

    assert "bad/blocked-model" not in candidates
    assert "good/model" in candidates


# --------------------------------------------------------------------------
# 7. DEGRADED function-calling: rotasi tools utuh; strip hanya pass terakhir
# --------------------------------------------------------------------------

TOOL_DEF = {"type": "function", "function": {
    "name": "ping", "description": "reply pong",
    "parameters": {"type": "object", "properties": {}}}}


def test_degraded_rotates_with_tools_intact_then_next_model_serves_tools(monkeypatch):
    key = router.Key(1, "test", "nvidia", "unused")
    _patch_route(monkeypatch, key, [
        ("nvidia", "bad/degraded"),
        ("nvidia", "good/model"),
    ])
    calls = []

    async def attempts(_key, model, body, _stream):
        calls.append((model, bool(body.get("tools"))))
        if model == "bad/degraded":
            return 400, {"error": {"message":
                "Function id 'abc': DEGRADED function cannot be invoked"}}, None, {}
        return 200, _ok_payload(None, tool_calls=[{
            "id": "call-1", "type": "function",
            "function": {"name": "ping", "arguments": "{}"}}]), None, {}

    monkeypatch.setattr(router, "_send_attempt", attempts)
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "N_ai",
                       "messages": [{"role": "user", "content": "call ping"}],
                       "tools": [TOOL_DEF], "tool_choice": "auto"},
    ))

    payload = json.loads(response.body)
    assert response.status_code == 200
    # tools TETAP dikirim ke model berikutnya (tidak ada strip di tengah)
    assert calls == [("bad/degraded", True), ("good/model", True)]
    assert payload["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "ping"
    assert "X-Swarm-Tools-Stripped" not in response.headers


def test_degraded_all_models_tools_stripped_as_last_resort(monkeypatch):
    """Semua kandidat DEGRADED → pass terakhir TANPA tools (chat tetap jalan)."""
    key = router.Key(1, "test", "nvidia", "unused")
    _patch_route(monkeypatch, key, [("nvidia", "bad/degraded")])
    calls = []

    async def attempts(_key, model, body, _stream):
        calls.append((model, bool(body.get("tools"))))
        if body.get("tools"):
            return 400, {"error": {"message":
                "Function id 'abc': DEGRADED function cannot be invoked"}}, None, {}
        return 200, _ok_payload("fallback chat tanpa tools"), None, {}

    monkeypatch.setattr(router, "_send_attempt", attempts)
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "N_ai",
                       "messages": [{"role": "user", "content": "call ping"}],
                       "tools": [TOOL_DEF]},
    ))

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["choices"][0]["message"]["content"] == "fallback chat tanpa tools"
    # pass pertama dgn tools → gagal; pass kedua tanpa tools → sukses
    assert calls == [("bad/degraded", True), ("bad/degraded", False)]
    assert response.headers.get("X-Swarm-Tools-Stripped") == "1"
    assert router.REQUEST_METRICS["tools_stripped_fallback"] == 1


# --------------------------------------------------------------------------
# 8. End-to-end: N_ai_fast + rantai model sakit (audit 2026-12-20)
# --------------------------------------------------------------------------

def _set_catalog(monkeypatch):
    monkeypatch.setattr(router, "ROLE_CACHE", {})
    monkeypatch.setitem(router.CATALOG, "nvidia", {
        "nvidia/nemotron-3.5-lightning-30b-a3b",  # EMPTY200 di audit
        "moonshotai/kimi-k3.1-pro",               # HANG di audit
        "poolside/laguna-xs-2.1",                 # TOOLS_OK di audit
    })
    monkeypatch.setitem(router.CATALOG, "openrouter", set())


def _patch_acquire(monkeypatch):
    key = router.Key(1, "test", "nvidia", "unused")

    def acquire_key(_provider, _used, _model):
        return key, None, 0.0, []

    monkeypatch.setattr(router, "acquire_key", acquire_key)
    return key


def test_e2e_nai_fast_survives_sick_chain_without_tools(monkeypatch):
    _set_catalog(monkeypatch)
    _patch_acquire(monkeypatch)
    calls = []

    async def attempts(_key, model, body, _stream):
        calls.append(model)
        if model == "nvidia/nemotron-3.5-lightning-30b-a3b":
            return 200, _empty_payload(), None, {}          # EMPTY200
        if model == "moonshotai/kimi-k3.1-pro":
            return 0, None, "ReadTimeout", {}                # HANG
        return 200, _ok_payload("pong"), None, {}            # laguna sehat

    monkeypatch.setattr(router, "_send_attempt", attempts)
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "N_ai_fast",
                       "messages": [{"role": "user", "content": "reply pong"}]},
    ))

    assert response.status_code == 200
    assert json.loads(response.body)["choices"][0]["message"]["content"] == "pong"
    assert response.headers["X-Swarm-Model"] == "poolside/laguna-xs-2.1"
    assert router.REQUEST_METRICS["empty_response_rotations"] == 1
    assert router.REQUEST_METRICS["timeout_rotations"] == 1


def test_e2e_nai_fast_tool_call_pinned_to_tool_model(monkeypatch):
    _set_catalog(monkeypatch)
    _patch_acquire(monkeypatch)
    calls = []

    async def attempts(_key, model, body, _stream):
        calls.append(model)
        if model == "poolside/laguna-xs-2.1":
            return 200, _ok_payload(None, tool_calls=[{
                "id": "call-1", "type": "function",
                "function": {"name": "swarm_status", "arguments": "{}"}}]), None, {}
        return 200, _empty_payload(), None, {}

    monkeypatch.setattr(router, "_send_attempt", attempts)
    response = asyncio.run(router.chat_completions(
        _request(),
        prepared_body={"model": "N_ai_fast",
                       "messages": [{"role": "user", "content": "cek status swarm"}],
                       "tools": [TOOL_DEF]},
    ))

    payload = json.loads(response.body)
    assert response.status_code == 200
    # model tool-capable (pin laguna) langsung didahulukan — 1 attempt
    assert calls == ["poolside/laguna-xs-2.1"]
    assert payload["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "swarm_status"
    assert response.headers["X-Swarm-Model"] == "poolside/laguna-xs-2.1"


def test_e2e_second_request_hits_healthy_model_first(monkeypatch):
    """Setelah request pertama belajar, request kedua LANGSUNG ke model sehat."""
    _set_catalog(monkeypatch)
    _patch_acquire(monkeypatch)
    calls = []

    async def attempts(_key, model, body, _stream):
        calls.append(model)
        if model == "nvidia/nemotron-3.5-lightning-30b-a3b":
            return 200, _empty_payload(), None, {}
        if model == "moonshotai/kimi-k3.1-pro":
            return 0, None, "ReadTimeout", {}
        return 200, _ok_payload("pong"), None, {}

    monkeypatch.setattr(router, "_send_attempt", attempts)

    async def run_twice():
        first = await router.chat_completions(
            _request(),
            prepared_body={"model": "N_ai_fast",
                           "messages": [{"role": "user", "content": "hi"}]})
        calls.clear()
        second = await router.chat_completions(
            _request(),
            prepared_body={"model": "N_ai_fast",
                           "messages": [{"role": "user", "content": "hi"}]})
        return first, second

    first, second = asyncio.run(run_twice())

    assert first.status_code == 200 and second.status_code == 200
    # request kedua: health sudah tahu laguna sehat → langsung 1 attempt
    assert calls == ["poolside/laguna-xs-2.1"]

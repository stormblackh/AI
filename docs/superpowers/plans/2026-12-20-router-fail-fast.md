# N-AI Router Fail-fast Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep Kilo's full N-AI routing while returning a clear failure within about 150 seconds when upstream models stall.

**Architecture:** Keep existing per-role model ranking and multimodal/tool routing, but enforce a 150-second per-request deadline (including SSE and auto-continue), a 30-second per-upstream-attempt limit, and at most five upstream attempts. For text-only routes, place the verified tool-capable `poolside/laguna-xs-2.1` after the first two preferred candidates as a fallback. Restore Kilo's selected and agent model IDs to the defined `swarm/N_ai`.

**Tech Stack:** Python asyncio, FastAPI, HTTPX, pytest, Kilo JSONC config.

**Spec:** `docs/superpowers/specs/2026-12-20-router-fail-fast-design.md`

## Global Constraints

- Use asyncio/httpx already in the project; do not add dependencies.
- Bound the entire request, including SSE relay and auto-continue, to about 150 seconds.
- Bound each upstream attempt to about 30 seconds.
- Preserve dynamic role priorities, vision routing, and tool-call behavior; do not pin all chats to one fast model.
- Use `poolside/laguna-xs-2.1` only as a text fallback after preferred candidates; do not route image requests to it without verified vision support.
- Change only model references in the Kilo config; do not alter credentials.
- Expired requests must cancel/close upstream responses and release key slots; non-stream requests return JSON HTTP 504, while an already-started SSE response emits an explicit OpenAI-style error frame followed by `[DONE]`.

## Review Focus

- A stalled non-stream upstream must produce an explicit 504 before the total deadline; test the timeout path with a short monkeypatched deadline.
- A stalled SSE stream must be closed and release its key slot; test generator cancellation/timeout cleanup.
- Auto-continue must share the original request deadline; test that continuation cannot restart the full timeout.
- Image requests must never receive the text-only fallback; test role target ordering with image content.
- Unknown model IDs must remain a quick 404 rather than being misreported as an upstream timeout; test the existing unknown-model behavior.

---

### Task 1: Bound router attempts without reducing N-AI capabilities

**Files:**
- Modify: `nvidia_key_router.py`
- Create: `test_nvidia_key_router.py`

**Interfaces:**
- Consumes: Existing `_resolve_targets`, `role_candidates`, `_send_attempt`, `_sse_continue_relay`, and `_release`.
- Produces: Configurable request-deadline and per-attempt timeout constants; bounded non-stream and streaming chat handling that returns an OpenAI-compatible 504 error when the request deadline expires; text-only fallback ordering for `poolside/laguna-xs-2.1`.

- [ ] **Step 1: Add focused failing tests**

Add tests that assert: timed-out non-stream requests return JSON HTTP 504; deadline expiry emits an explicit SSE error frame, closes the upstream stream, and releases the key; auto-continue cannot outlive the parent request; text fallback follows two role-preferred models; and image routing excludes the text fallback.

- [ ] **Step 2: Run the focused tests and verify they fail**

Run: `.venv/bin/python -m pytest test_nvidia_key_router.py -q`
Expected: FAIL because deadline handling and fallback ordering are not implemented.

- [ ] **Step 3: Implement bounded request and attempt handling**

In `nvidia_key_router.py`, set capped defaults of 150 seconds total, 30 seconds per upstream attempt, and at most five attempts. Enforce the remaining total budget across candidate retries, non-stream responses, SSE relay, and auto-continue. On expiry, close upstream streams and release key/quota reservations; return JSON HTTP 504 before a non-stream response, or an explicit OpenAI-style SSE error frame followed by `[DONE]` after streaming has started. Keep existing role preferences and put the verified text fallback after the first two preferred candidates; exclude it from image routes.

- [ ] **Step 4: Run focused tests and verify they pass**

Run: `.venv/bin/python -m pytest test_nvidia_key_router.py -q`
Expected: PASS, including timeout cleanup and image-routing cases.

### Task 2: Correct Kilo's configured model identifiers

**Files:**
- Modify: `/home/stormblackh/.config/kilo/kilo.jsonc`

**Interfaces:**
- Consumes: The registered `provider.swarm.models.N_ai` entry.
- Produces: Top-level selected model and every agent model reference use `swarm/N_ai`.

- [ ] **Step 1: Replace stale model references**

Change only `swarm/N_ai_fast` references in the selected model and agent definitions to `swarm/N_ai`; leave credentials, prompts, MCP servers, and permissions unchanged.

- [ ] **Step 2: Validate JSONC and model references**

Run a small Python check using `patch_kilo_config.strip_jsonc` to parse the Kilo config, assert `provider.swarm.models.N_ai` exists, assert the selected model is `swarm/N_ai`, and assert all agent model references resolve to a defined provider model.
Expected: validation succeeds without contacting any provider.

### Final verification

- [ ] Run `.venv/bin/python -m pytest test_nvidia_key_router.py -q`.
- [ ] Run the Kilo JSONC/model-reference validation from Task 2.
- [ ] Inspect `./swarmctl.sh status` to confirm no request remains in flight. Do not send a live upstream test request as part of validation.

**Workspace note:** The supplied workspace is not a Git repository, so do not create commits.
